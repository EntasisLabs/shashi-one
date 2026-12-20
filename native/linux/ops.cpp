#include "fused.cpp"

// Row-major groups of 16 adjacent outputs. Reproduce the reduction tree
// of the reference NumPy einsum on Zen 4, including BF16 residual rounding.
extern "C" void residual(int m, int n, float *y, const float *u, const float *rank,
                         const float *factor, const float *scale) {
#pragma omp parallel for if (m > 3)
    for (int j = 0; j < n; j += 16) {
        for (int i = 0; i < m; ++i) {
            const float *r = rank + i * 16;
            const float *w = u + j * 16;
            __m512 z[4];
            for (int k = 0; k < 4; ++k) {
                auto a = _mm512_set1_ps(r[k + 12]) * _mm512_loadu_ps(w + (k + 12) * 16);
                for (int t = 8; t >= 0; t -= 4)
                    a += _mm512_set1_ps(r[k + t]) * _mm512_loadu_ps(w + (k + t) * 16);
                z[k] = a;
            }
            auto c = (z[0] + z[1]) + (z[2] + z[3]);
            auto out = y + i * n + j;
            auto base = _mm512_loadu_ps(out);
            if (scale)
                base *= _mm512_loadu_ps(factor + j) * _mm512_set1_ps(scale[i]);
            _mm512_storeu_ps(out, bf(bf(base) + bf(c)));
        }
    }
}

// 32 pair IDs per group, with the two most significant bits of the
// second sixteen stored as masks. No approximation of V11's indices.
extern "C" void pack5(int groups, const uint8_t *src, uint8_t *dst) {
#pragma omp parallel for
    for (int i = 0; i < groups; ++i) {
        const auto a = _mm_loadu_si128((const __m128i *)(src + i * 32));
        const auto b = _mm_loadu_si128((const __m128i *)(src + i * 32 + 16));
        auto small = _mm_or_si128(a, _mm_slli_epi16(_mm_and_si128(b, _mm_set1_epi8(7)), 5));
        _mm_storeu_si128((__m128i *)(dst + i * 20), small);
        unsigned mask = _mm_movemask_epi8(_mm_slli_epi16(b, 4)) |
                        (unsigned(_mm_movemask_epi8(_mm_slli_epi16(b, 3))) << 16);
        memcpy(dst + i * 20 + 16, &mask, 4);
    }
}
template <int M>
static void compact(int n, int k, const uint8_t *code, const uint8_t *levels, const int16_t *book,
                    const int16_t *x, float *y) {
#pragma omp parallel for
    for (int r = 0; r < n; ++r) {
        __m512i sums[M] = {};
        for (int j = 0; j < k; j += 64) {
            const int group = (r * k + j) / 64;
            auto level = levels[group];
            const int16_t *a = book + (level & 15) * 64;
            const int16_t *b = book + (level >> 4) * 64;
            auto ids = indices(code + 20 * group);
            auto u =
                _mm512_permutex2var_epi32(_mm512_loadu_si512(a), ids, _mm512_loadu_si512(a + 32));
            unsigned masks;
            memcpy(&masks, code + 20 * group + 16, 4);
            auto upper = _mm512_srli_epi32(ids, 5);
            upper = _mm512_mask_add_epi32(upper, masks, upper, _mm512_set1_epi32(8));
            upper = _mm512_mask_add_epi32(upper, masks >> 16, upper, _mm512_set1_epi32(16));
            auto v =
                _mm512_permutex2var_epi32(_mm512_loadu_si512(b), upper, _mm512_loadu_si512(b + 32));
            for (int i = 0; i < M; ++i) {
                sums[i] = _mm512_dpwssd_epi32(sums[i], u, _mm512_loadu_si512(x + i * k + j));
                sums[i] = _mm512_dpwssd_epi32(sums[i], v, _mm512_loadu_si512(x + i * k + j + 32));
            }
        }
        for (int i = 0; i < M; i++) {
            auto lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sums[i]));
            auto hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sums[i], 1));
            y[i * n + r] = float(_mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi)));
        }
    }
}

template <int M>
static void integer_rows(int n, int k, int bits, const uint8_t *code, const uint8_t *levels,
                         const int16_t *book, const int16_t *x, float *y) {
    if (bits == 0)
        compact<M>(n, k, code, levels, book, x, y);
    else if (bits == 5)
        multi<M, 5>(n, k, code, levels, book, x, y);
    else
        multi<M, 6>(n, k, code, levels, book, x, y);
}

#define WIDTHS(OP)                                                                                 \
    switch (m) {                                                                                   \
    case 1:                                                                                        \
        OP(1);                                                                                     \
        break;                                                                                     \
    case 2:                                                                                        \
        OP(2);                                                                                     \
        break;                                                                                     \
    case 3:                                                                                        \
        OP(3);                                                                                     \
        break;                                                                                     \
    case 4:                                                                                        \
        OP(4);                                                                                     \
        break;                                                                                     \
    case 5:                                                                                        \
        OP(5);                                                                                     \
        break;                                                                                     \
    }
extern "C" void rows(int n, int k, int bits, int m, const uint8_t *code, const uint8_t *levels,
                     const int16_t *book, const int16_t *x, float *y) {
#define EVAL(M) integer_rows<M>(n, k, bits, code, levels, book, x, y)
    WIDTHS(EVAL)
#undef EVAL
}
extern "C" void affine_rows(int n, int k, int m, const uint8_t *code, const u16 *lookup,
                            const u16 *x, float *y) {
#define EVAL(M) grouped<M>(n, k, code, lookup, x, y)
    WIDTHS(EVAL)
#undef EVAL
}
extern "C" void tail_rows(int m, int n, const uint16_t *masks, const float *levels, const float *x,
                          float *out) {
#define EVAL(M) signs<M>(n, masks, levels, x, out)
    WIDTHS(EVAL)
#undef EVAL
}

// Each position has a private rank reduction. Preserve the original order
// within that reduction while sharing the same OpenMP pool as the projection.
extern "C" void prepare_check(int m, int k, const float *x, const float *inv, const float *v,
                              short *dst, float *rank, float *scale) {
#pragma omp parallel for if (m > 1)
    for (int i = 0; i < m; ++i) {
        prepare(1, k, x + i * k, inv, v, dst + i * k, rank + i * 16, scale + i);
    }
}

// Score the complete vocabulary in physical row order. Break all ties in
// original token-ID order, matching the reference gather followed by argmax.
// Cold coefficients are blocked as [ceil(n/16),8,16] with zero padding.
extern "C" void choose_ids(int m, int nh, int nc, const float *hot, const float *cold,
                           const float *scale, const float *r, const float *u, const int *ids,
                           int *result) {
    float peak[5];
    for (int i = 0; i < m; i++) {
        peak[i] = -INFINITY;
        result[i] = INT32_MAX;
    }
#pragma omp parallel
    {
        float best[5];
        int token[5];
        for (int i = 0; i < m; i++) {
            best[i] = -INFINITY;
            token[i] = INT32_MAX;
        }
#pragma omp for nowait
        for (int block = 0; block < (nh + 15) / 16 + (nc + 15) / 16; block++) {
            const bool tail = block >= (nh + 15) / 16;
            const int j = tail ? nh + (block - (nh + 15) / 16) * 16 : block * 16;
            const unsigned mask = (1u << std::min((tail ? nh + nc : nh) - j, 16)) - 1;
            for (int i = 0; i < m; i++) {
                __m512 y;
                if (tail) {
                    const auto w = u + (j - nh) * 8;
                    const auto row = r + i * 8;
                    __m512 z[4];
                    for (int k = 0; k < 4; k++) {
                        z[k] = _mm512_loadu_ps(w + k * 16) * _mm512_set1_ps(row[k]) +
                               _mm512_loadu_ps(w + (k + 4) * 16) * _mm512_set1_ps(row[k + 4]);
                    }
                    auto correction = bf((z[0] + z[1]) + (z[2] + z[3]));
                    auto raw = _mm512_maskz_loadu_ps(mask, cold + i * nc + j - nh);
                    y = bf(bf(bf(raw) * _mm512_set1_ps(scale[0])) + correction);
                } else {
                    y = _mm512_maskz_loadu_ps(mask, hot + i * nh + j);
                }
                auto possible = mask & _mm512_cmp_ps_mask(y, _mm512_set1_ps(best[i]), _CMP_GE_OQ);
                if (!possible)
                    continue;
                alignas(64) float values[16];
                _mm512_store_ps(values, y);
                for (; possible; possible &= possible - 1) {
                    int lane = __builtin_ctz(possible);
                    int id = ids[j + lane];
                    float val = values[lane];
                    if (val > best[i] || (val == best[i] && id < token[i])) {
                        best[i] = val;
                        token[i] = id;
                    }
                }
            }
        }
#pragma omp critical
        for (int i = 0; i < m; i++) {
            if (best[i] > peak[i] || (best[i] == peak[i] && token[i] < result[i])) {
                peak[i] = best[i];
                result[i] = token[i];
            }
        }
    }
}
