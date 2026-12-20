// V11 x86-64 inference. All dimensions come from the verified bundle.
// One byte per pair in RAM, with one four-bit level per 32 channels.

#include <cstdint>
#include <immintrin.h>

extern "C" void expand(int count, int bits, const uint8_t *src, uint8_t *dst) {
#pragma omp parallel for
    for (int i = 0; i < count; i += 8) {
        uint64_t v = 0;
        for (int j = 0; j < bits; ++j)
            v |= uint64_t(src[i / 8 * bits + j]) << (8 * j);
        for (int j = 0; j < 8; ++j)
            dst[i + j] = (v >> (j * bits)) & ((1 << bits) - 1);
    }
}

static inline __m512i indices(const uint8_t *code) {
    return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)code));
}

// Each of the 16 lanes holds a pair of signed 16-bit weights. Each lane
// sums at most 768 * 119 * 2047, well within int32. Reduce in int64.
extern "C" void decode(int n, int k, int bits, const uint8_t *code, const uint8_t *levels,
                       const int16_t *book, const int16_t *x, float *out) {
#pragma omp parallel for
    for (int r = 0; r < n; ++r) {
        __m512i sum = _mm512_setzero_si512();
        for (int j = 0; j < k; j += 32) {
            int level = (levels[(r * k + j) / 64] >> ((j / 8) & 4)) & 15;
            auto ids = indices(code + (r * k + j) / 2);
            const int16_t *lut = book + (level << (bits + 1));
            auto w = _mm512_permutex2var_epi32(_mm512_loadu_si512(lut), ids,
                                               _mm512_loadu_si512(lut + 32));
            if (bits == 6) {
                auto upper = _mm512_permutex2var_epi32(_mm512_loadu_si512(lut + 64), ids,
                                                       _mm512_loadu_si512(lut + 96));
                w = _mm512_mask_blend_epi32(_mm512_cmpge_epi32_mask(ids, _mm512_set1_epi32(32)), w,
                                            upper);
            }
            sum = _mm512_dpwssd_epi32(sum, w, _mm512_loadu_si512(x + j));
        }
        auto low = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum));
        auto high = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sum, 1));
        out[r] = float(_mm512_reduce_add_epi64(_mm512_add_epi64(low, high)));
    }
}

// Restore at most one BF16 weight row per worker, reused across the prompt.
extern "C" void project(int n, int k, int m, const uint16_t *x, float *out, const uint16_t *dense,
                        const uint8_t *code, const uint8_t *levels, const uint32_t *table,
                        const float *scales) {
#pragma omp parallel for
    for (int r = 0; r < n; ++r) {
        alignas(64) uint16_t row[12288];
        if (code) {
            for (int j = 0; j < k; j += 32) {
                int level = (levels[(r * k + j) / 64] >> ((j / 8) & 4)) & 15;
                auto s = _mm512_set1_ps(scales[16 * r + level]);
                auto ids = indices(code + (r * k + j) / 2);
                auto pairs = _mm512_i32gather_epi32(ids, table, 4);
                auto a = _mm512_cvtph_ps(_mm512_castsi512_si256(pairs));
                auto b = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(pairs, 1));
                auto w = _mm512_cvtne2ps_pbh(_mm512_mul_ps(b, s), _mm512_mul_ps(a, s));
                _mm512_store_si512(row + j, (__m512i)w);
            }
        }
        auto w = code ? row : dense + r * k;
        if (m == 1) {
            __m512 acc = {};
            for (int j = 0; j < k; j += 32)
                acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(w + j),
                                       (__m512bh)_mm512_loadu_si512(x + j));
            out[r] = _mm512_reduce_add_ps(acc);
            continue;
        }
        for (int t = 0; t < m; t += 8) {
            __m512 acc[8] = {};
            for (int j = 0; j < k; j += 32) {
                auto a = (__m512bh)_mm512_loadu_si512(w + j);
                for (int i = 0; i < 8; ++i) {
                    auto b = (__m512bh)_mm512_loadu_si512(x + (t + i) * k + j);
                    acc[i] = _mm512_dpbf16_ps(acc[i], a, b);
                }
            }
            for (int i = 0; i < 8; ++i)
                out[(t + i) * n + r] = _mm512_reduce_add_ps(acc[i]);
        }
    }
}

extern "C" void delta(int m, const float *q, const float *k, const float *v, const float *g,
                      const float *beta, float *state, float *out) {
#pragma omp parallel for
    for (int i = 0; i < 4096; ++i) {
        float *s = state + 128 * i;
        for (int t = 0; t < m; ++t) {
            int h = t * 32 + i / 128, p = 128 * (h / 2);
            float pred = 0, value = 0;
#pragma omp simd reduction(+ : pred)
            for (int j = 0; j < 128; ++j) {
                s[j] *= g[h];
                pred += s[j] * k[p + j];
            }
            float update = (v[t * 4096 + i] - pred) * beta[h];
#pragma omp simd reduction(+ : value)
            for (int j = 0; j < 128; ++j) {
                s[j] += k[p + j] * update;
                value += s[j] * q[p + j];
            }
            out[t * 4096 + i] = value;
        }
    }
}

// Two masks per sixteen trits. Zero lanes contribute nothing and the
// negative mask flips the sign of the corresponding activation.
extern "C" void ternary(int n, const uint16_t *masks, const float *levels, const float *x,
                        float *out) {
#pragma omp parallel for
    for (int r = 0; r < n; ++r) {
        float result = 0;
        for (int j = 0; j < 4096; j += 256) {
            __m512 pos = {}, neg = {};
            for (int i = 0; i < 256; i += 16) {
                auto a = _mm512_loadu_ps(x + j + i);
                const uint16_t *pair = masks + (r * 4096 + j + i) / 8;
                pos = _mm512_mask_add_ps(pos, pair[0], pos, a);
                neg = _mm512_mask_add_ps(neg, pair[1], neg, a);
            }
            result += _mm512_reduce_add_ps(_mm512_sub_ps(pos, neg)) * levels[r * 16 + j / 256];
        }
        out[r] = result;
    }
}
