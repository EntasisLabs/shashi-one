// CPU extensions to the serial decoder. Use GCC on Zen 4.
#include "cpu.cpp"
#include <cmath>
#include <cstring>
#include <algorithm>
using u16 = uint16_t;
static inline __m512 bf(__m512 x) { return _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(x)); }
static inline float bf1(float x) {
    unsigned u;
    memcpy(&u, &x, 4);
    u = (u + 32767 + ((u >> 16) & 1)) & 0xffff0000;
    memcpy(&x, &u, 4);
    return x;
}
template <int S> static inline __m512 fold(__m512 x) {
    const auto ids = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    auto mask = _mm512_test_epi32_mask(ids, _mm512_set1_epi32(S));
    auto b = _mm512_permutexvar_ps(_mm512_xor_si512(ids, _mm512_set1_epi32(S)), x);
    return _mm512_mask_sub_ps(_mm512_add_ps(x, b), mask, b, x);
}
static inline __m512 block(const float *x, const float *inv, float *out) {
    __m512 v[8];
    for (int i = 0; i < 8; i++) {
        auto p = bf(_mm512_mul_ps(_mm512_loadu_ps(x + i * 16), _mm512_loadu_ps(inv + i * 16)));
        v[i] = fold<8>(fold<4>(fold<2>(fold<1>(p))));
    }
    for (int s = 1; s <= 4; s *= 2)
        for (int i = 0; i < 8; i += 2 * s)
            for (int j = i; j < i + s; j++) {
                auto a = v[j], b = v[j + s];
                v[j] = a + b;
                v[j + s] = a - b;
            }
    __m512 peak = {};
    for (int i = 0; i < 8; i++) {
        auto y = bf(v[i] * _mm512_set1_ps(0.08838834764831845f));
        peak = _mm512_max_ps(peak, _mm512_abs_ps(y));
        _mm512_storeu_ps(out + 16 * i, y);
    }
    return peak;
}
extern "C" void prepare(int m, int k, const float *x, const float *inv, const float *v, void *dst,
                        float *rank, float *scale) {
#pragma omp parallel for if (m > 3)
    for (int i = 0; i < m; i++) {
        alignas(64) float a[12288];
        __m512 peak = {};
        for (int j = 0; j < k; j += 128)
            peak = _mm512_max_ps(peak, block(x + i * k + j, inv + j, a + j));
        if (m <= 3) {
            float step = std::max(_mm512_reduce_max_ps(peak), 1e-20f) / 119.f;
            scale[i] = step;
            for (int j = 0; j < k; j += 16) {
                auto q = _mm512_cvtps_epi32(_mm512_load_ps(a + j) / _mm512_set1_ps(step));
                _mm256_storeu_si256((__m256i *)((short *)dst + i * k + j),
                                    _mm512_cvtepi32_epi16(q));
            }
        } else {
            for (int j = 0; j < k; j += 16)
                _mm256_storeu_si256((__m256i *)((u16 *)dst + i * k + j),
                                    (__m256i)_mm512_cvtneps_pbh(_mm512_load_ps(a + j)));
        }
        __m512 sum = {};
        for (int j = 0; j < k; j++)
            sum += _mm512_loadu_ps(v + j * 16) * _mm512_set1_ps(x[i * k + j]);
        _mm512_storeu_ps(rank + i * 16, bf(sum));
    }
}

extern "C" void finish(int m, int n, float *y, const float *u, const float *rank, const float *fac,
                       const float *scale) {
#pragma omp parallel for if (m > 3)
    for (int i = 0; i < m; i++) {
        auto r = rank ? _mm512_loadu_ps(rank + i * 16) : _mm512_setzero_ps();
        for (int j = 0; j < n; j++) {
            float value = y[i * n + j];
            if (m <= 3)
                value *= fac[j] * scale[i];
            float correction =
                rank ? _mm512_reduce_add_ps(r * _mm512_loadu_ps(u + 16 * j)) : u[i * n + j];
            y[i * n + j] = bf1(bf1(value) + bf1(correction));
        }
    }
}

// Restore row tiles in the cache and keep accumulators live across K.
template <int R, int M>
static inline void tile(int k, int n, const u16 *w, const u16 *x, float *y) {
    __m512 a[R][M] = {};
    for (int j = 0; j < k; j += 32) {
        __m512bh v[R];
        for (int i = 0; i < R; i++)
            v[i] = (__m512bh)_mm512_loadu_si512(w + i * k + j);
        for (int t = 0; t < M; t++) {
            auto q = (__m512bh)_mm512_loadu_si512(x + t * k + j);
            for (int i = 0; i < R; i++)
                a[i][t] = _mm512_dpbf16_ps(a[i][t], v[i], q);
        }
    }
    for (int i = 0; i < R; i++)
        for (int t = 0; t < M; t++)
            y[t * n + i] = _mm512_reduce_add_ps(a[i][t]);
}

extern "C" void batch(int n, int k, int m, const u16 *x, float *out, const u16 *dense,
                      const uint8_t *code, const uint8_t *levels, const uint32_t *table,
                      const float *scales, int bits) {
#pragma omp parallel for
    for (int r = 0; r < n; r += 4) {
        alignas(64) u16 row[4 * 12288];
        if (code) {
            auto lo = _mm512_loadu_si512(table), hi = _mm512_loadu_si512(table + 16);
            for (int i = r; i < r + 4; i++)
                for (int j = 0; j < k; j += 32) {
                    int level = (levels[(i * k + j) / 64] >> ((j / 8) & 4)) & 15;
                    auto s = _mm512_set1_ps(scales[16 * i + level]);
                    auto ids = indices(code + (i * k + j) / 2);
                    auto pairs = _mm512_permutex2var_epi32(lo, ids, hi);
                    if (bits == 6) {
                        auto upper = _mm512_permutex2var_epi32(_mm512_loadu_si512(table + 32), ids,
                                                               _mm512_loadu_si512(table + 48));
                        pairs = _mm512_mask_blend_epi32(
                            _mm512_cmpge_epi32_mask(ids, _mm512_set1_epi32(32)), pairs, upper);
                    }
                    auto a = _mm512_cvtph_ps(_mm512_castsi512_si256(pairs));
                    auto b = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(pairs, 1));
                    auto w = _mm512_cvtne2ps_pbh(_mm512_mul_ps(b, s), _mm512_mul_ps(a, s));
                    _mm512_store_si512(row + (i - r) * k + j, (__m512i)w);
                }
        }
        auto w = code ? row : dense + r * k;
        for (int i = 0; i < m; i += 4)
            tile<4, 4>(k, n, w, x + i * k, out + i * n + r);
    }
}

// Read and decode the V11 weight only once per verified block.
template <int M, int B>
static void multi(int n, int k, const uint8_t *code, const uint8_t *levels, const int16_t *book,
                  const int16_t *x, float *y) {
#pragma omp parallel for
    for (int r = 0; r < n; r++) {
        __m512i sums[M] = {};
        for (int j = 0; j < k; j += 32) {
            int level = (levels[(r * k + j) / 64] >> ((j / 8) & 4)) & 15;
            auto ids = indices(code + (r * k + j) / 2);
            auto lut = book + (level << (B + 1));
            auto w = _mm512_permutex2var_epi32(_mm512_loadu_si512(lut), ids,
                                               _mm512_loadu_si512(lut + 32));
            if constexpr (B == 6) {
                auto upper = _mm512_permutex2var_epi32(_mm512_loadu_si512(lut + 64), ids,
                                                       _mm512_loadu_si512(lut + 96));
                w = _mm512_mask_blend_epi32(_mm512_cmpge_epi32_mask(ids, _mm512_set1_epi32(32)), w,
                                            upper);
            }
            for (int i = 0; i < M; i++)
                sums[i] = _mm512_dpwssd_epi32(sums[i], w, _mm512_loadu_si512(x + i * k + j));
        }
        for (int i = 0; i < M; i++) {
            auto lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sums[i]));
            auto hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sums[i], 1));
            y[i * n + r] = float(_mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi)));
        }
    }
}
extern "C" void verify(int n, int k, int bits, int m, const uint8_t *code, const uint8_t *levels,
                       const int16_t *book, const int16_t *x, float *y) {
#define CALL(M)                                                                                    \
    if (bits == 5)                                                                                 \
        multi<M, 5>(n, k, code, levels, book, x, y);                                               \
    else                                                                                           \
        multi<M, 6>(n, k, code, levels, book, x, y)
    if (m == 1) {
        CALL(1);
    } else if (m == 2) {
        CALL(2);
    } else {
        CALL(3);
    }
}

// Keep the first verified state in-place. Additional states are provisional.
extern "C" void stages(int m, const float *q, const float *k, const float *v, const float *g,
                       const float *beta, float *state, float *out, float *trail,
                       decltype(&delta) update) {
    // Use the installed runtime's kernel and reduction order for every prefix.
    for (int t = 0; t < m; t++) {
        float *next = t == 0 ? state : trail + (t - 1) * 524288;
        if (t > 0)
            memcpy(next, state, 524288 * sizeof(float));
        update(1, q + t * 2048, k + t * 2048, v + t * 4096, g + t * 32, beta + t * 32, next,
               out + t * 4096);
        state = next;
    }
}

template <int M>
static void grouped(int n, int k, const uint8_t *code, const u16 *lookup, const u16 *x,
                    float *out) {
#pragma omp parallel for
    for (int i = 0; i < n; i++) {
        __m512 acc[M] = {};
        for (int j = 0; j < k; j += 64) {
            int base = i * k + j;
            auto ids = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(code + base / 2)));
            auto table =
                _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(lookup + base / 4)));
            auto a = (__m512bh)_mm512_permutexvar_epi16(ids, table);
            auto b = (__m512bh)_mm512_permutexvar_epi16(_mm512_srli_epi16(ids, 4), table);
            for (int m = 0; m < M; m++) {
                auto u = (__m512bh)_mm512_loadu_si512(x + m * k + j);
                auto v = (__m512bh)_mm512_loadu_si512(x + m * k + j + 32);
                acc[m] = _mm512_dpbf16_ps(acc[m], a, u);
                acc[m] = _mm512_dpbf16_ps(acc[m], b, v);
            }
        }
        for (int m = 0; m < M; m++)
            out[m * n + i] = _mm512_reduce_add_ps(acc[m]);
    }
}
extern "C" void compressed(int n, int k, int m, const uint8_t *code, const u16 *lookup,
                           const u16 *x, float *out) {
    if (m == 1)
        grouped<1>(n, k, code, lookup, x, out);
    if (m == 2)
        grouped<2>(n, k, code, lookup, x, out);
    if (m == 3)
        grouped<3>(n, k, code, lookup, x, out);
}

template <int M>
static void signs(int n, const uint16_t *masks, const float *levels, const float *x, float *out) {
#pragma omp parallel for
    for (int r = 0; r < n; r++) {
        float result[M] = {};
        for (int j = 0; j < 4096; j += 256) {
            __m512 pos[M] = {}, neg[M] = {};
            for (int i = 0; i < 256; i += 16) {
                auto pair = masks + (r * 4096 + j + i) / 8;
                for (int t = 0; t < M; t++) {
                    auto a = _mm512_loadu_ps(x + t * 4096 + j + i);
                    pos[t] = _mm512_mask_add_ps(pos[t], pair[0], pos[t], a);
                    neg[t] = _mm512_mask_add_ps(neg[t], pair[1], neg[t], a);
                }
            }
            for (int t = 0; t < M; t++)
                result[t] = std::fma(_mm512_reduce_add_ps(pos[t] - neg[t]),
                                     levels[r * 16 + j / 256], result[t]);
        }
        for (int t = 0; t < M; t++)
            out[t * n + r] = result[t];
    }
}
extern "C" void score(int m, int n, const uint16_t *masks, const float *levels, const float *x,
                      float *out) {
    if (m == 1)
        signs<1>(n, masks, levels, x, out);
    if (m == 2)
        signs<2>(n, masks, levels, x, out);
    if (m == 3)
        signs<3>(n, masks, levels, x, out);
}
