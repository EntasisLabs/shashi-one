// Linux native plugin. One synchronous inference owner, including all scratch.
#include "ops.cpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>
using u8 = uint8_t;
using uint = unsigned;
using std::vector;
#ifdef SHASHI_HIP
extern "C" int upload(void *, int, int, void *, void *);
extern "C" int predict(void *, int, void *, void *, void *);
extern "C" int init(void *, int, int, int, void *, void *, void *, void *, void *);
extern "C" int compute(void *, int, int, void *, void *, int);
extern "C" int collect(void *, int, void *);
static void hip_check(int rc) {
    if (rc)
        throw std::runtime_error("HIP operation failed, code " + std::to_string(rc));
}
#endif
namespace {
struct Buffer {
    std::unique_ptr<u8[]> raw;
    size_t bytes;
};
Buffer arena[8192];
std::string ops[64];
uint count = 0;
size_t bytes = 0;
bool use_rocm = false, drafting = false, failure = false;
uint64_t prefill_count = 0, draft_count = 0;
inline float tofloat(u16 x) {
    unsigned b = unsigned(x) << 16;
    float y;
    memcpy(&y, &b, 4);
    return y;
}
inline u16 word(float x) {
    unsigned b;
    memcpy(&b, &x, 4);
    return (b + 32767 + ((b >> 16) & 1)) >> 16;
}
template <class T = float> inline T *buf(uint id) {
    return reinterpret_cast<T *>(arena[id].raw.get());
}
inline void discard(uint id) {
    arena[id].raw.reset();
    bytes -= arena[id].bytes;
    arena[id].bytes = 0;
}
inline void round_out(float *y, int n) {
    for (int i = 0; i < n; i += 16)
        _mm512_storeu_ps(y + i, bf(_mm512_loadu_ps(y + i)));
}
struct Projection {
    vector<u8> code, packed;
    vector<float> scales, transposed;
    vector<u16> lookup, dense;
#ifdef SHASHI_HIP
    alignas(64) u8 device[128] = {};
    int gpu_rows = 0;
    bool on_device = false;
#endif
};
std::unique_ptr<Projection> matrices[8192];
alignas(64) u16 input[64 * 12288];
#ifdef SHASHI_HIP
alignas(64) float partial[64 * 12288], tile_out[64 * 12288];
#endif
void initialize_pair(const uint *ids, int n, int k, int bits) {
    auto &w = *(matrices[ids[0]] = std::make_unique<Projection>());
    w.code.resize(n * k / 2);
    expand(n * k / 2, bits, buf<u8>(ids[0]), w.code.data());
    // The decoded stream is shared by the prefill path and the HIP uploader.
    discard(ids[0]);
    if (bits == 5) {
        w.packed.resize(n * k / 64 * 20);
        pack5(n * k / 64, w.code.data(), w.packed.data());
    }
    w.scales.resize(n * 16);
    auto row = buf<_Float16>(ids[3]), lut = buf<_Float16>(ids[4]);
    auto u = buf(ids[6]);
    w.transposed.resize(n * 16);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 16; j++) {
            w.scales[i * 16 + j] = float(_Float16(row[i] * lut[j]));
            w.transposed[(i / 16) * 256 + j * 16 + i % 16] = u[i * 16 + j];
        }
#ifdef SHASHI_HIP
    if (use_rocm) {
        int r = w.gpu_rows = std::max(128, n / 256 * 128);
        vector<uint64_t> tiled(r * k / 16);
        vector<u8> levels(r * k / 64);
        auto lv = buf<u8>(ids[1]);
        for (int j = 0; j < k / 16; j++)
            for (int i = 0; i < r; i++)
                memcpy(&tiled[j * r + i], w.code.data() + i * k / 2 + j * 8, 8);
        for (int j = 0; j < k / 64; j++)
            for (int i = 0; i < r; i++)
                levels[j * r + i] = lv[i * k / 64 + j];
        hip_check(init(w.device, r, k, bits, tiled.data(), levels.data(), buf(ids[2]), buf(ids[5]),
                       w.scales.data()));
    }
#endif
}
void initialize_affine(const uint *ids, int n, int k) {
    auto &w = *(matrices[ids[0]] = std::make_unique<Projection>());
    auto a = buf<u8>(ids[0]);
    auto sc = buf<u16>(ids[1]), bias = buf<u16>(ids[2]);
    int groups = n * k / 64;
    w.packed.resize(groups * 32);
    w.lookup.resize(groups * 16);
    if (n != 29000)
        w.dense.resize(n * k);
#pragma omp parallel for
    for (int i = 0; i < groups; i++) {
        auto lut = w.lookup.data() + 16 * i;
        for (int j = 0; j < 16; j++)
            lut[j] = word(tofloat(sc[i]) * j + tofloat(bias[i]));
        for (int j = 0; j < 32; j++) {
            int p = i * 32 + j / 2;
            auto lo = (a[p] >> (j % 2 * 4)) & 15, hi = (a[p + 16] >> (j % 2 * 4)) & 15;
            w.packed[i * 32 + j] = lo | (hi << 4);
            if (n != 29000) {
                w.dense[i * 64 + j] = lut[lo];
                w.dense[i * 64 + j + 32] = lut[hi];
            }
        }
    }
    discard(ids[0]);
}
void affine(const uint *ids, int n, int k, int m) {
    auto &w = *matrices[ids[0]];
    float *x = buf(ids[3]), *y = buf(ids[4]);
#ifdef SHASHI_HIP
    if (use_rocm && drafting && m <= 3) {
        int g = k / 64;
        if (!w.on_device) {
            vector<float> affine(n * g * 2);
            vector<u8> tiled(n * g * 32);
            int high = (k == 12288 || n == 12288) ? 7 : 15;
            for (int i = 0; i < n * g; i++) {
                const auto lut = w.lookup.data() + i * 16;
                affine[2 * i] = (tofloat(lut[high]) - tofloat(lut[0])) / high;
                affine[2 * i + 1] = tofloat(lut[0]);
                for (int j = 0; j < 2; j++)
                    memcpy(tiled.data() + (i / g * 2 * g + j * g + i % g) * 16,
                           w.packed.data() + i * 32 + j * 16, 16);
            }
            hip_check(upload(w.device, n, k, tiled.data(), affine.data()));
            w.on_device = true;
        }
        auto q = reinterpret_cast<int8_t *>(input);
        for (int i = 0; i < m * g; i++) {
            float peak = 1.e-20f, sum = 0;
            for (int j = 0; j < 64; j++)
                peak = std::max(peak, std::abs(x[i * 64 + j]));
            float step = peak / 127;
            for (int j = 0; j < 64; j++) {
                q[i * 64 + j] = int8_t(std::nearbyint(x[i * 64 + j] / step));
                sum += q[i * 64 + j];
            }
            partial[2 * i] = step;
            partial[2 * i + 1] = sum * step;
        }
        hip_check(predict(w.device, m, q, partial, y));
        draft_count++;
        round_out(y, n * m);
        return;
    }
#endif
    for (int i = 0; i < m * k; i++)
        input[i] = word(x[i]);
    if (m <= 4)
        affine_rows(n, k, m, w.packed.data(), w.lookup.data(), input, y);
    else {
        int size = (m + 3) & ~3;
        std::fill(input + m * k, input + size * k, 0);
        batch(n, k, size, input, y, w.dense.data(), nullptr, nullptr, nullptr, nullptr, 0);
    }
    round_out(y, n * m);
}
void prefill(const uint *ids, int n, int k, int m, int bits) {
    auto &w = *matrices[ids[0]];
    auto x = buf<u16>(ids[5]);
    auto y = buf(ids[6]);
    auto levels = buf<u8>(ids[1]);
    auto table = buf<uint32_t>(ids[4]);
#ifdef SHASHI_HIP
    if (use_rocm && m == 64) {
        int r = w.gpu_rows;
        hip_check(compute(w.device, m, 0, x, nullptr, 1));
        batch(n - r, k, m, x, partial, nullptr, w.code.data() + r * k / 2, levels + r * k / 64,
              table, w.scales.data() + 16 * r, bits);
        hip_check(collect(w.device, m, tile_out));
        prefill_count++;
        for (int i = 0; i < m; i++) {
            memcpy(y + i * n, tile_out + i * r, r * 4);
            memcpy(y + i * n + r, partial + i * (n - r), (n - r) * 4);
        }
        return;
    }
#endif
    int size = (m + 3) & ~3;
    std::fill(x + m * k, x + size * k, 0);
    batch(n, k, size, x, y, nullptr, w.code.data(), levels, table, w.scales.data(), bits);
}
} // namespace
extern "C" int gpu_init(const char *backend) {
    use_rocm = strcmp(backend, "rocm") == 0;
#ifndef SHASHI_HIP
    if (use_rocm)
        return 0;
#endif
    if (!std::getenv("OMP_NUM_THREADS"))
        omp_set_num_threads(std::min(6, omp_get_max_threads()));
    return 1;
}
extern "C" int gpu_pipeline(uint index, const char *name) {
    if (index >= 64)
        return 0;
    ops[index] = name;
    return 1;
}
extern "C" size_t gpu_size() {
    // CPU tensor and scratch bytes only. Excludes the mapped archive, driver and device memory.
    size_t total = bytes + sizeof input;
#ifdef SHASHI_HIP
    if (use_rocm)
        total += sizeof partial + sizeof tile_out;
#endif
    for (const auto &w : matrices)
        if (w) {
            total += w->code.capacity() + w->packed.capacity() +
                     sizeof(float) * (w->scales.capacity() + w->transposed.capacity()) +
                     sizeof(u16) * (w->lookup.capacity() + w->dense.capacity());
        }
    return total;
}
extern "C" uint gpu_buf(const void *p, size_t n) {
    if (count >= 8191 || !n)
        return 0;
    auto mem = std::unique_ptr<u8[]>(new (std::nothrow) u8[n]());
    if (!mem)
        return 0;
    if (p)
        memcpy(mem.get(), p, n);
    bytes += n;
    arena[++count] = {std::move(mem), n};
    return count;
}
extern "C" void gpu_zero(uint b) { memset(buf(b), 0, arena[b].bytes); }
extern "C" float *gpu_ptr(uint b) { return buf(b); }
extern "C" void gpu_begin() {}
extern "C" void gpu_flush() {}
extern "C" int gpu_end() { return !failure; }
extern "C" void linux_draft(int d) { drafting = d; }
extern "C" uint64_t hip_calls(int d) { return d ? draft_count : prefill_count; }

static inline float inverse_norm(const float *x, int width) {
    float ss = 0;
#pragma omp simd reduction(+ : ss)
    for (int j = 0; j < width; j++)
        ss += x[j] * x[j];
    return 1.f / std::sqrt(ss / float(width) + 1e-6f);
}
static inline float sigmoid(float a) { return 1.f / (1.f + std::exp(std::clamp(-a, -87.f, 87.f))); }
static inline void rms(float *y, const float *x, const float *w) {
    float scale = inverse_norm(x, 4096);
    for (int j = 0; j < 4096; j++)
        y[j] = bf1(x[j] * scale * w[j]);
}
static const float *current_u;
static void run(const std::string &op, int groups, const uint *p, const uint *a) {
    int pos = p[0], k = p[0], n = p[1], m = p[2], bits = p[3];
    auto f = [&](int j) { return buf(a[j]); };
    if (op == "pair_init") {
        initialize_pair(a, n, k, bits);
        return;
    }
    if (op == "aff_init") {
        initialize_affine(a, n, k);
        return;
    }
    if (op.compare(0, 3, "aff") == 0) {
        affine(a, n, k, m);
        return;
    }
    if (op == "prepare") {
        if (m <= 4)
            prepare_check(m, k, f(0), f(2), f(1), buf<int16_t>(a[4]), f(3), f(5));
        else
            prepare(m, k, f(0), f(2), f(1), f(6), f(3), nullptr);
        return;
    }
    if (op.compare(0, 4, "pair") == 0) {
        auto &w = *matrices[a[0]];
        rows(n, k, bits == 5 ? 0 : bits, m, bits == 5 ? w.packed.data() : w.code.data(),
             buf<u8>(a[1]), buf<int16_t>(a[2]), buf<int16_t>(a[3]), f(8));
        residual(m, n, f(8), w.transposed.data(), f(6), f(5), f(4));
        return;
    }
    if (op == "prefill") {
        prefill(a, n, k, m, bits);
        current_u = matrices[a[0]]->transposed.data();
        return;
    }
    if (op == "correct") {
        residual(m, n, f(0), current_u, f(1), nullptr, nullptr);
        return;
    }
    if (op == "sums16")
        return;
    if (op.compare(0, 4, "cold") == 0) {
        tail_rows(m, n, buf<u16>(a[0]), f(1), f(3), f(4));
        return;
    }
    if (op == "basis") {
        for (int r = 0; r < groups; r++) {
            float sum = 0;
            auto x = f(0) + 4096 * (r / 8), w = f(1) + 4096 * (r % 8);
#pragma omp simd reduction(+ : sum)
            for (int i = 0; i < 4096; i++)
                sum += x[i] * w[i];
            f(2)[r] = bf1(sum);
        }
        return;
    }
    if (op == "select_ids") {
        choose_ids(groups / n, 29000, k - 29000, f(0), f(1), f(4), f(2), f(3), buf<int>(a[5]),
                   buf<int>(a[6]));
        return;
    }
    if (op == "winner") {
        memcpy(f(1), f(0), groups * 4);
        return;
    }
    if (op == "draft_margin") {
        uint *result = buf<uint>(a[2]);
        uint *ids = buf<uint>(a[1]);
        float best = -INFINITY, second = -INFINITY;
        uint alt = UINT32_MAX;
        for (int i = 0; i < 29000; i++) {
            float v = f(0)[i];
            if (ids[i] == result[0])
                best = v;
            else if (v > second || (v == second && ids[i] < alt)) {
                alt = ids[i];
                second = v;
            }
        }
        float gap = best - second;
        result[1] = alt;
        memcpy(result + 2, &gap, 4);
        return;
    }
    if (op == "rms") {
#pragma omp parallel for if (groups >= 8)
        for (int i = 0; i < groups; i++)
            rms(f(2) + (n + i) * 4096, f(0) + (i + pos) * 4096, f(1));
        return;
    }
    if (op == "splice") {
        for (int i = 0; i < groups; i++)
            rms(f(4) + i * 4096, f(i % 2) + i / 2 * 4096, f(2 + i % 2));
        return;
    }
    if (op == "take_last") {
        memcpy(f(0), f(0) + 4096 * pos, 4096 * 4);
        return;
    }
    if (op == "add_residual") {
        auto y = f(0), x = f(1);
        for (int i = 0; i < groups * 32; i += 16)
            _mm512_storeu_ps(y + i, bf(_mm512_loadu_ps(y + i) + _mm512_loadu_ps(x + i)));
        return;
    }
    if (op == "gated") {
        auto y = f(0), x = f(1);
#pragma omp parallel for if (groups >= 768)
        for (int i = 0; i < groups * 32; i++)
            y[i] = bf1(y[i] * sigmoid(y[i]) * x[i]);
        return;
    }
    if (op == "conv") {
        auto state = f(1), x = f(0), w = f(2);
#pragma omp parallel for
        for (int i = 0; i < 8192; i++) {
            auto h = state + (pos & 3) * 24576 + i;
            float u = h[0], v = h[8192], c = h[16384];
            for (int t = 0; t < m; t++) {
                float d = x[t * 8192 + i];
                float z =
                    bf1(u * w[4 * i] + v * w[4 * i + 1] + c * w[4 * i + 2] + d * w[4 * i + 3]);
                x[t * 8192 + i] = bf1(z * sigmoid(z));
                u = v;
                v = c;
                c = d;
                if (m <= 4 || t == m - 1) {
                    auto next = state + ((pos + t + 1) & 3) * 24576 + i;
                    next[0] = u;
                    next[8192] = v;
                    next[16384] = c;
                }
            }
        }
        return;
    }
    if (op == "unitqk") {
#pragma omp parallel for if (groups > 128)
        for (int r = 0; r < groups; r++) {
            int h = r % 32;
            auto x = f(0) + 8192 * (r / 32) + 128 * h;
            float s = inverse_norm(x, 128);
            float factor = h < 16 ? 1.f / 128 : bf1(0.08838834764831845f);
            for (int j = 0; j < 128; j++)
                x[j] = bf1(bf1(x[j] * s) * factor);
        }
        return;
    }
    if (op == "decay") {
        for (int i = 0; i < groups * 32; i++) {
            float v = bf1(f(0)[i] + f(2)[i % 32]);
            float sp = bf1(std::max(0.f, v) + std::log1p(std::exp(-std::abs(v))));
            f(0)[i] = std::exp(-std::exp(f(3)[i % 32]) * sp);
            f(1)[i] = bf1(sigmoid(f(1)[i]));
        }
        return;
    }
    if (op == "delta") {
        auto x = f(0), g = f(1), beta = f(2), state = f(3), out = f(4);
#pragma omp parallel for
        for (int r = 0; r < 4096; r++) {
            alignas(64) float s[128];
            memcpy(s, state + (pos & 3) * 524288 + 128 * r, sizeof(s));
            for (int t = 0; t < m; t++) {
                auto q = x + t * 8192 + 128 * (r / 256), key = q + 2048;
                int h = t * 32 + r / 128;
                float pred = 0, value = 0;
#pragma omp simd reduction(+ : pred)
                for (int j = 0; j < 128; j++) {
                    s[j] *= g[h];
                    pred += s[j] * key[j];
                }
                float update = (x[t * 8192 + 4096 + r] - pred) * beta[h];
#pragma omp simd reduction(+ : value)
                for (int j = 0; j < 128; j++) {
                    s[j] += key[j] * update;
                    value += s[j] * q[j];
                }
                out[t * 4096 + r] = bf1(value);
                if (m <= 4 || t == m - 1)
                    memcpy(state + ((pos + t + 1) & 3) * 524288 + r * 128, s, sizeof(s));
            }
        }
        return;
    }
    if (op == "finish_delta") {
#pragma omp parallel for
        for (int r = 0; r < groups; r++) {
            auto y = f(0) + r * 128, z = f(1) + r * 128, w = f(2);
            float sc = inverse_norm(y, 128);
            for (int j = 0; j < 128; j++)
                y[j] = bf1(y[j] * sc * w[j] * (z[j] * sigmoid(z[j])));
        }
        return;
    }
    if (op == "rope_cache") {
        auto keys = buf<u16>(a[5]), values = buf<u16>(a[6]);
#pragma omp parallel for if (groups > 80)
        for (int r = 0; r < groups; r++) {
            int t = r / 20, h = r % 20;
            bool query = h < 16;
            if (query && t + n < m)
                continue;
            auto z = query ? f(0) + 8192 * t + h * 512 : f(1) + 1024 * t + (h - 16) * 256;
            auto w = query ? f(3) : f(4);
            float s = inverse_norm(z, 256);
            for (int j = 0; j < 256; j++)
                z[j] = bf1(z[j] * s * w[j]);
            for (int j = 0; j < 32; j++) {
                float angle = (pos + t) * std::pow(1.e7f, -float(j) / 32.f), c = std::cos(angle),
                      sn = std::sin(angle);
                float u = z[j], v = z[32 + j];
                z[j] = bf1(u * c - v * sn);
                z[32 + j] = bf1(u * sn + v * c);
            }
            if (!query)
                for (int j = 0; j < 256; j++) {
                    int ix = (pos + t) * 1024 + (h - 16) * 256 + j;
                    keys[ix] = word(z[j]);
                    values[ix] = word(f(2)[t * 1024 + (h - 16) * 256 + j]);
                }
        }
        return;
    }
    if (op == "attn_score") {
        auto keys = buf<u16>(a[1]);
        int stride = pos + m;
#pragma omp parallel for
        for (int r = 0; r < m * 16; r++) {
            auto z = f(0) + r * 512;
            for (int t = 0; t <= pos + r / 16; t++) {
                auto key = keys + t * 1024 + (r % 16) / 4 * 256;
                __m512 sum = {};
                for (int j = 0; j < 256; j += 16)
                    sum +=
                        _mm512_loadu_ps(z + j) *
                        _mm512_cvtpbh_ps((__m256bh)_mm256_loadu_si256((const __m256i *)(key + j)));
                f(2)[r * stride + t] = _mm512_reduce_add_ps(sum) / 16.f;
            }
        }
        return;
    }
    if (op == "attend") {
        auto values = buf<u16>(a[1]);
        int stride = pos + m;
#pragma omp parallel for
        for (int r = 0; r < m * 16; r++) {
            auto z = f(0) + r * 512 + 256, logit = f(2) + r * stride, y = f(3) + r * 256;
            int len = pos + r / 16 + 1;
            float mx = *std::max_element(logit, logit + len), sum = 0;
            for (int t = 0; t < len; t++) {
                logit[t] = std::exp(logit[t] - mx);
                sum += logit[t];
            }
            __m512 accum[16] = {};
            for (int t = 0; t < len; t++) {
                auto value = values + t * 1024 + (r % 16) / 4 * 256;
                auto prob = _mm512_set1_ps(logit[t] / sum);
                for (int j = 0; j < 16; j++)
                    accum[j] += prob * _mm512_cvtpbh_ps((__m256bh)_mm256_loadu_si256(
                                           (const __m256i *)(value + 16 * j)));
            }
            for (int j = 0; j < 16; j++)
                _mm512_storeu_ps(y + j * 16, bf(accum[j]));
            for (int j = 0; j < 256; j++)
                y[j] = bf1(y[j] * bf1(sigmoid(z[j])));
        }
        return;
    }
    if (op == "adjust") {
        auto idx = buf<uint>(a[1]);
#pragma omp parallel for if (groups > 128)
        for (int r = 0; r < groups; r++) {
            float s = 0;
            auto w = f(2) + (r % 64) * 512, x = f(0) + (r / 64) * 12288;
#pragma omp simd reduction(+ : s)
            for (int j = 0; j < 512; j++)
                s += x[idx[j]] * w[j];
            f(3)[r] = bf1(s);
        }
        return;
    }
    if (op == "frame_add") {
        for (int t = 0; t < groups / 128; t++) {
            float z[32];
            auto c = f(1) + t * 64;
            for (int i = 0; i < 32; i++)
                z[i] = bf1(c[i] * bf1(1.f + bf1(std::tanh(c[i + 32]))));
            for (int j = 0; j < 4096; j += 16) {
                __m512 accum = {};
                for (int i = 0; i < 32; i++)
                    accum += _mm512_set1_ps(z[i]) * _mm512_loadu_ps(f(2) + i * 4096 + j);
                auto y = f(0) + 4096 * t + j;
                _mm512_storeu_ps(y, bf(_mm512_loadu_ps(y) + bf(bf(accum) * _mm512_set1_ps(*f(3)))));
            }
        }
        return;
    }
    throw std::runtime_error("Unexpected dispatch: " + op);
}
extern "C" void gpu_call(uint index, uint groups, uint, const uint *p, const uint *a, uint) {
    if (failure)
        return;
    try {
        run(ops[index], groups, p, a);
    } catch (const std::exception &e) {
        fprintf(stderr, "Linux backend: %s\n", e.what());
        failure = true;
    }
}
