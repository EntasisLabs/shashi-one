// Single-sequence V11, CUDA sm_75. BF16 values live in float registers on Turing.
using U = unsigned;
using B = unsigned char;
using F = float;
#define KERNEL extern "C" __global__ void
#define DEV __device__ __forceinline__
#define T int(threadIdx.x)
#define IDX int(blockIdx.x * blockDim.x + threadIdx.x)
#define LANE (T & 31)
#define FULL 0xffffffffu
DEV F bf(F x) {
    U u = __float_as_uint(x);
    return __uint_as_float((u + 32767 + ((u >> 16) & 1)) & 0xffff0000);
}
DEV F sigmoid(F x) { return 1.f / (1.f + expf(-fminf(87.f, fmaxf(-87.f, x)))); }
DEV F warp(F x) {
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(FULL, x, i);
    return x;
}
DEV F warpmax(F x) {
    for (int i = 16; i; i >>= 1)
        x = fmaxf(x, __shfl_xor_sync(FULL, x, i));
    return x;
}
template <bool MAX = false> DEV F reduce(F x) {
    __shared__ F sm[32];
    x = MAX ? warpmax(x) : warp(x);
    if (!LANE)
        sm[T / 32] = x;
    __syncthreads();
    F v = LANE < blockDim.x / 32 ? sm[LANE] : 0.f;
    F r = MAX ? warpmax(v) : warp(v);
    __syncthreads();
    return r;
}
DEV void norm4096(const F *x, const F *w, F *out) {
    constexpr int n = 4096;
    F s = 0.f;
    for (int j = T; j < n; j += blockDim.x)
        s += x[j] * x[j];
    F inv = rsqrtf(reduce(s) / n + 1e-6f);
    for (int j = T; j < n; j += blockDim.x)
        out[j] = bf(x[j] * inv * w[j]);
}
KERNEL rms(const F *x, const F *w, F *out) {
    int row = blockIdx.x * 4096;
    norm4096(x + row, w, out + row);
}
KERNEL splice(const F *x, const F *h, const F *w, const F *v, F *out) {
    int row = blockIdx.x;
    norm4096((row & 1 ? h : x) + (row / 2) * 4096, row & 1 ? v : w, out + row * 4096);
}
// Rotate the input while the final four blocks per row compute its
// independent rank-16 correction, preserving the original lane order.
KERNEL rotate128(int k, const F *x, const F *inv, F *z, F *maxima, const F *w, F *y) {
    int blocks = k / 512 + 4;
    int m = blockIdx.x / blocks;
    int local = blockIdx.x % blocks;
    if (local >= blocks - 4) {
        int r = (local - (blocks - 4)) * 4 + T / 32;
        F sum = 0.f;
        for (int j = LANE; j < k; j += 32)
            sum += w[r * k + j] * x[m * k + j];
        sum = warp(sum);
        if (!LANE)
            y[m * 16 + r] = bf(sum);
        return;
    }
    x += k * m;
    z += 12288 * m;
    maxima += 96 * m;
    int group = local * 4 + T / 32;
    int base = group * 128 + LANE;
    if (base >= k)
        return;
    F a[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        int j = base + 32 * t;
        F v = bf(x[j] * inv[j]);
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            F q = __shfl_xor_sync(FULL, v, d);
            v = (LANE & d) ? q - v : v + q;
        }
        a[t] = v;
    }
    F b[] = {a[0] + a[1], a[0] - a[1], a[2] + a[3], a[2] - a[3]};
    F peak = 0;
#pragma unroll
    for (int t = 0; t < 4; t++) {
        F v = bf((t < 2 ? b[t] + b[t + 2] : b[t - 2] - b[t]) * .08838834764831845f);
        z[base + t * 32] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    peak = warpmax(peak);
    if (!LANE)
        maxima[group] = peak;
}
KERNEL quant(int k, const F *z, const F *maxima, signed char *q, F *scale) {
    int m = blockIdx.x;
    maxima += 96 * m;
    q += 12288 * m;
    z += 12288 * m;
    scale += m;
    F s = fmaxf(reduce<true>(T < k / 128 ? maxima[T] : 0.f), 1e-20f) / 119.f;
    if (!T)
        *scale = s;
    for (int j = T; j < k / 4; j += blockDim.x) {
        float4 v = ((const float4 *)z)[j];
        ((char4 *)q)[j] = make_char4(__float2int_rn(v.x / s), __float2int_rn(v.y / s),
                                     __float2int_rn(v.z / s), __float2int_rn(v.w / s));
    }
}
KERNEL matvec(int n, int k, const F *x, const F *w, F *y) {
    int m = IDX / (n * 32);
    x += k * m;
    y += n * m;
    int r = (IDX / 32) % n;
    if (r >= n)
        return;
    F sum = 0;
    for (int j = LANE; j < k; j += 32)
        sum += w[r * k + j] * x[j];
    sum = warp(sum);
    if (!LANE)
        y[r] = bf(sum);
}

// Prearrange the original pair IDs into two coalesced streams on upload.
// Six bytes per lane for Q5, eight for Q6. The level is embedded in a.
template <int Bits> DEV void pack(int k, const U *code, const B *levels, U *first, B *second) {
    int i = IDX, off = i * Bits;
    int shift = (off & 3) * 8;
    U p = code[off / 4], q = code[off / 4 + 1];
    U a = __funnelshift_r(p, q, shift);
    U b = __funnelshift_r(p, q, shift + 4 * Bits);
    if (shift + 4 * Bits >= 32)
        b = q >> (shift + 4 * Bits - 32);
    U level = (levels[i / 4] >> ((i & 2) * 2)) & 15;
    int cols = k / 16;
    int lane = i % cols;
    int row = i / cols;
    i = (row / 8) * 8 * cols + (lane / 4) * 32 + (row % 8) * 4 + (lane % 4);
    if (Bits == 5) {
        first[i] = (a & 0xffffffu) | (level << 24);
        ((unsigned short *)second)[i] = b >> 4;
    } else {
        first[i] = (a & 0xffffffu) | (level << 24);
        ((U *)second)[i] = b;
    }
}
KERNEL pack5(int k, const U *c, const B *l, U *a, B *b) { pack<5>(k, c, l, a, b); }
KERNEL pack6(int k, const U *c, const B *l, U *a, B *b) { pack<6>(k, c, l, a, b); }
// NativeFold. Represent each signed codebook coefficient as low + 256*high,
// where both digits are signed bytes. Preserve the full sum before scaling.
// Turing MMA layouts follow the PTX m8n8k16 fragment specification.
DEV void dot16(int a, int b, int &x, int &y) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(x), "+r"(y)
                 : "r"(a), "r"(b));
}
template <int Bits, int M>
DEV void pairs(int n, int k, const U *code, const B *levels, const int *book, const int4 *x,
               const F *scale, const F *factor, const F *rank, const F *u, F *y) {
    __shared__ int lut[16 << Bits];
    __shared__ int partial[8][65];
    for (int i = T; i < (16 << Bits); i += 256) {
        lut[i] = book[i];
    }
    __syncthreads();
    int part = T / 32, r = LANE / 4, c = LANE % 4;

    int lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
#pragma unroll 2
    for (int i = part * 4 + c; i < k / 16; i += 32) {
        int off = blockIdx.x * (k / 2) + (i / 4) * 32 + LANE;
        U a = code[off];
        U b = Bits == 5 ? (((a >> 20) & 15) | (U(((const unsigned short *)levels)[off]) << 4))
                        : ((const U *)levels)[off];
        int base = (a >> 24) << Bits;
        constexpr U mask = (1 << Bits) - 1;
        int lut0 = lut[base + (a & mask)], lut1 = lut[base + ((a >> Bits) & mask)];
        int lut2 = lut[base + ((a >> (Bits * 2)) & mask)],
            lut3 = lut[base + ((a >> (Bits * 3)) & mask)];
        int lut4 = lut[base + (b & mask)], lut5 = lut[base + ((b >> Bits) & mask)];
        int lut6 = lut[base + ((b >> (Bits * 2)) & mask)],
            lut7 = lut[base + ((b >> (Bits * 3)) & mask)];

        int4 v = x[(r < M ? r : 0) * 768 + i];
        int a0[] = {lut0, lut2, lut4, lut6};
        int a1[] = {lut1, lut3, lut5, lut7};
        int vec[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            dot16(__byte_perm(a0[j], a1[j], 0x5410), vec[j], lo0, lo1);
            dot16(__byte_perm(a0[j], a1[j], 0x7632), vec[j], hi0, hi1);
        }
    }
    partial[part][2 * LANE] = lo0 + 256 * hi0;
    partial[part][2 * LANE + 1] = lo1 + 256 * hi1;
    __syncthreads();
    int row = IDX / 32;
    // Each group of eight lanes covers one position. Preserve the serial
    // rank-16 butterfly (distance 8,4,2,1) and wide integer reduction.
    int j = LANE % 8;
#pragma unroll
    for (int z = 0; z < M; z += 4) {
        int t = z + LANE / 8;
        int it = t < M ? t : 0;
        long long total = partial[j][part * 8 + it];
        F residual =
            u[row * 16 + j] * rank[it * 16 + j] + u[row * 16 + j + 8] * rank[it * 16 + j + 8];
#pragma unroll
        for (int d = 4; d; d >>= 1) {
            total += __shfl_down_sync(FULL, total, d, 8);
            residual += __shfl_xor_sync(FULL, residual, d, 8);
        }
        if (j == 0 && t < M)
            y[t * n + row] = bf(bf(float(total) * (scale[t] * factor[row])) + bf(residual));
    }
}
#define PAIRS(bits, M)                                                                             \
    KERNEL pair##bits##_##M(int n, int k, const U *c, const B *l, const int *b, const int4 *x,     \
                            const F *s, const F *f, const F *r, const F *u, F *y) {                \
        pairs<bits, M>(n, k, c, l, b, x, s, f, r, u, y);                                           \
    }
PAIRS(5, 1)
PAIRS(6, 1)
PAIRS(5, 2)
PAIRS(6, 2)
PAIRS(5, 3)
PAIRS(6, 3)
PAIRS(5, 4)
PAIRS(6, 4)
PAIRS(5, 5)
PAIRS(6, 5)
PAIRS(5, 6)
PAIRS(6, 6)
PAIRS(5, 7)
PAIRS(6, 7)
PAIRS(5, 8)
PAIRS(6, 8)
template <int M, int Stride = 12288>
DEV void affine(int n, int k, const U *code, const F *sc, const F *bias, const F *x, F *out) {
    int r = IDX / 32;
    if (r >= n)
        return;
    F v[M] = {};
    for (int i = LANE; i < k / 8; i += 32) {
        int idx = r * (k / 8) + i;
        U packed = code[idx];
        F scale = sc[idx / 8], b = bias[idx / 8];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            F w[4];
#pragma unroll
            for (int t = 0; t < 4; t++)
                w[t] = bf(F((packed >> (16 * j + 4 * t)) & 15) * scale + b);
#pragma unroll
            for (int m = 0; m < M; m++) {
                float4 z = *((const float4 *)(x + m * k + i * 8) + j);
                v[m] += w[0] * z.x;
                v[m] += w[1] * z.y;
                v[m] += w[2] * z.z;
                v[m] += w[3] * z.w;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        F value = warp(v[m]);
        if (!LANE)
            out[m * n + r] = bf(value);
    }
}
#define AFFINE(M)                                                                                  \
    KERNEL affine_##M(int n, int k, const U *c, const F *s, const F *b, const F *x, F *y) {        \
        affine<M>(n, k, c, s, b, x, y);                                                            \
    }
AFFINE(1)
AFFINE(2)
AFFINE(3)
AFFINE(4)
AFFINE(5)
AFFINE(6)
AFFINE(7)
AFFINE(8)
KERNEL add(int n, F *h, const F *x) {
    if (IDX < n)
        h[IDX] = bf(h[IDX] + x[IDX]);
}
KERNEL gated(int n, F *g, const F *u) {
    if (IDX < n) {
        F v = g[IDX];
        g[IDX] = bf(v * sigmoid(v) * u[IDX]);
    }
}

// The inference stream serializes all position updates and graph launches.
__device__ int first_pos;
constexpr int RING_MASK = 3;
KERNEL cursor(int pos) { first_pos = pos; }
KERNEL copyrow(F *dst, const F *src) { dst[IDX] = src[IDX]; }
// Each lane owns one channel for all rows. Keep recurrence in registers
// and record the exact state of each row for rollback after rejection.
KERNEL conv(F *qkv, F *history, const F *w, int rows) {
    int j = IDX;
    const F *prior = history + (first_pos & RING_MASK) * 24576;
    F a = prior[j], b = prior[8192 + j], c = prior[16384 + j];
    w += 4 * j;
    for (int t = 0; t < rows; t++) {
        F *next = history + ((first_pos + t + 1) & RING_MASK) * 24576;
        F d = qkv[t * 8192 + j];
        next[j] = b;
        next[8192 + j] = c;
        next[16384 + j] = d;
        F v = bf(a * w[0] + b * w[1] + c * w[2] + d * w[3]);
        qkv[t * 8192 + j] = bf(v * sigmoid(v));
        a = b;
        b = c;
        c = d;
    }
}
KERNEL unitqk(F *buf) {
    buf += (IDX / 4096) * 8192;
    int j = IDX % 4096;
    F x = buf[j];
    F y = bf(x * rsqrtf(reduce(x * x) / 128.f + 1e-6f));
    buf[j] = bf(y * (j < 2048 ? 1.f / 128.f : bf(.08838834764831845f)));
}
KERNEL decay(F *a, F *b, const F *bias, const F *logA) {
    a += blockIdx.x * 32;
    b += blockIdx.x * 32;
    F v = bf(a[T] + bias[T]);
    F softplus = bf(fmaxf(v, 0.f) + log1pf(expf(-fabsf(v))));
    a[T] = expf(-expf(logA[T]) * softplus);
    b[T] = bf(sigmoid(b[T]));
}
// One warp per value channel. The two value heads share a key/query head.
KERNEL delta(const F *qkv, const F *g, const F *beta, float4 *state, F *out, int rows) {
    int i = IDX / 32, h = i / 128, j = (h / 2) * 128 + 4 * LANE;
    float4 s = state[(first_pos & RING_MASK) * 131072 + IDX];
    for (int t = 0; t < rows; t++) {
        float4 *next = state + ((first_pos + t + 1) & RING_MASK) * 131072;
        float4 q = *(const float4 *)(qkv + j), k = *(const float4 *)(qkv + 2048 + j);
        F a = g[h];
        s.x *= a;
        s.y *= a;
        s.z *= a;
        s.w *= a;
        F dot = warp(s.x * k.x + s.y * k.y + s.z * k.z + s.w * k.w);
        F v = (qkv[4096 + i] - dot) * beta[h];
        s.x += k.x * v;
        s.y += k.y * v;
        s.z += k.z * v;
        s.w += k.w * v;
        next[IDX] = s;
        F value = warp(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w);
        if (!LANE)
            out[i] = bf(value);
        out += 4096;
        qkv += 8192;
        g += 32;
        beta += 32;
    }
}
KERNEL finish_delta(F *y, const F *z, const F *w) {
    F x = y[IDX];
    F norm = x * rsqrtf(reduce(x * x) / 128.f + 1e-6f);
    F a = z[IDX];
    y[IDX] = bf(norm * w[T] * (a * sigmoid(a)));
}
KERNEL rope_cache(F *q, const F *k, const F *v, const F *qw, const F *kw, int pos, F *keys,
                  F *values, int width) {
    int row = blockIdx.x / width;
    pos += first_pos + row;
    q += row * 8192;
    k += row * 1024;
    v += row * 1024;
    __shared__ F norm[256];
    int h = blockIdx.x % width;
    if (width == 4)
        h += 16;
    bool query = h < 16;
    int j = query ? h * 512 + T : (h - 16) * 256 + T;
    F x = query ? q[j] : k[j];
    F s = rsqrtf(reduce(x * x) / 256.f + 1e-6f);
    F w = query ? qw[T] : kw[T];
    norm[T] = bf(x * s * w);
    __syncthreads();
    F y = norm[T];
    if (T < 64) {
        int t = T % 32;
        F angle = float(pos) * powf(1.e7f, -float(t) / 32.f);
        F c = cosf(angle), a = sinf(angle);
        y = bf(T < 32 ? norm[t] * c - norm[t + 32] * a : norm[t] * a + norm[t + 32] * c);
    }
    if (query)
        q[j] = y;
    else {
        keys[(pos) * 1024 + j] = y;
        values[(pos) * 1024 + j] = v[j];
    }
}
KERNEL qk(const F *q, const F *keys, int pos, F *logits, int capacity) {
    int row = blockIdx.x / 16, h = blockIdx.x % 16;
    q += row * 8192;
    logits += row * 16 * capacity;
    int n = first_pos + pos + row + 1;
    for (int t = T / 32; t < n; t += blockDim.x / 32) {
        F v = 0;
#pragma unroll
        for (int j = LANE; j < 256; j += 32)
            v += q[h * 512 + j] * keys[t * 1024 + (h / 4) * 256 + j];
        v = warp(v);
        if (!LANE)
            logits[h * capacity + t] = v / 16.f;
    }
}
KERNEL attend(const F *q, const F *values, int pos, F *logits, int capacity, F *out) {
    int row = blockIdx.x / 16, h = blockIdx.x % 16;
    q += row * 8192;
    logits += row * 16 * capacity;
    int n = first_pos + pos + row + 1;
    out += row * 4096;
    auto a = logits + h * capacity;
    F mx = -1.e30f;
    for (int t = T; t < n; t += 256)
        mx = fmaxf(a[t], mx);
    mx = reduce<true>(mx);
    F sum = 0;
    for (int t = T; t < n; t += 256) {
        a[t] = expf(a[t] - mx);
        sum += a[t];
    }
    sum = reduce(sum);
    F y = 0;
    for (int i = 0; i < n; i++)
        y += (a[i] / sum) * values[i * 1024 + (h / 4) * 256 + T];
    out[h * 256 + T] = bf(bf(y) * bf(sigmoid(q[h * 512 + 256 + T])));
}
KERNEL adjust(const F *z, const int *idx, const F *factor, F *coeff) {
    int r = IDX / 32;
    F a = 0;
    for (int j = LANE; j < 512; j += 32)
        a += z[idx[j]] * factor[r * 512 + j];
    a = warp(a);
    if (!LANE)
        coeff[r] = bf(a);
}
KERNEL frame_add(F *y, const F *c, const F *frame, const F *scale) {
    F sum = 0;
    for (int j = 0; j < 32; j++) {
        F x = bf(c[j] * bf(1.f + bf(tanhf(c[j + 32]))));
        sum += x * frame[j * 4096 + IDX];
    }
    y[IDX] = bf(y[IDX] + bf(bf(sum) * scale[0]));
}
// Each warp owns 256 ternary weights. Transpose their packed digits
// once at load time so each lane reads all eight of its digits in one load.
KERNEL stripe(unsigned short *codes) {
    U src = codes[IDX], dst = 0;
#pragma unroll
    for (int t = 0; t < 8; t++) {
        U packed = __shfl_sync(FULL, src, t * 4 + LANE / 8);
        dst |= ((packed >> (2 * (LANE % 8))) & 3) << (2 * t);
    }
    __syncwarp();
    codes[IDX] = dst;
}
// Share each mask and gain across all verified rows. Keep the original
// per-lane accumulation, warp shuffle order and BF16 rounding points.
template <int M>
DEV void cold_rows(const unsigned short *masks, const F *gain, const F *x, const F *rank,
                   const signed char *u, const F *scale, F *out) {
    int row = IDX >> 5;
    F s[M] = {};
#pragma unroll 1
    for (int j = 0; j < 16; j++) {
        U digits = masks[row * 512 + j * 32 + LANE];
        F gain_j = gain[row * 16 + j];
        F a[M] = {}, b[M] = {};
#pragma unroll
        for (int t = 0; t < 8; t++) {
            U digit = (digits >> (2 * t)) & 3;
#pragma unroll
            for (int m = 0; m < M; m++) {
                F v = x[m * 4096 + j * 256 + t * 32 + LANE];
                a[m] += digit == 2 ? v : 0.f;
                b[m] += digit == 0 ? v : 0.f;
            }
        }
#pragma unroll
        for (int m = 0; m < M; m++)
            s[m] = fmaf(warp(a[m] - b[m]), gain_j, s[m]);
    }
    F mult = LANE < 8 ? float(u[row * 8 + LANE]) : 0.f;
#pragma unroll
    for (int m = 0; m < M; m++) {
        F correction = warp(LANE < 8 ? rank[m * 8 + LANE] * mult : 0.f);
        if (!LANE)
            out[m * 219320 + row] = bf(bf(bf(s[m]) * scale[0]) + bf(correction));
    }
}
KERNEL cold_1(const unsigned short *masks, const F *gain, const F *x, const F *rank,
              const signed char *u, const F *scale, F *out) {
    cold_rows<1>(masks, gain, x, rank, u, scale, out);
}
KERNEL cold_2(const unsigned short *masks, const F *gain, const F *x, const F *rank,
              const signed char *u, const F *scale, F *out) {
    cold_rows<2>(masks, gain, x, rank, u, scale, out);
}
KERNEL cold_3(const unsigned short *masks, const F *gain, const F *x, const F *rank,
              const signed char *u, const F *scale, F *out) {
    cold_rows<3>(masks, gain, x, rank, u, scale, out);
}
KERNEL cold_4(const unsigned short *masks, const F *gain, const F *x, const F *rank,
              const signed char *u, const F *scale, F *out) {
    cold_rows<4>(masks, gain, x, rank, u, scale, out);
}
// Compare (score, -token) so ties agree across both reduction stages.
DEV void winner(F &v, int &token) {
    __shared__ F score[256];
    __shared__ int id[256];
    score[T] = v;
    id[T] = token;
    __syncthreads();
    for (int s = 128; s > 0; s /= 2) {
        if (T < s && (score[T + s] > score[T] || (score[T + s] == score[T] && id[T + s] < id[T]))) {
            score[T] = score[T + s];
            id[T] = id[T + s];
        }
        __syncthreads();
    }
    v = score[0];
    token = id[0];
}
KERNEL local_best(int n, const F *hot, const F *tail, const int *ids, int2 *partial) {
    int row = blockIdx.x / 256;
    F v = -1.e30f;
    int token = 0x7fffffff;
    for (int i = IDX % 65536; i < n; i += 65536) {
        F f = i < 29000 ? hot[row * 29000 + i] : tail[row * 219320 + i - 29000];
        int t = ids[i];
        if (f > v || (v == f && t < token)) {
            v = f;
            token = t;
        }
    }
    winner(v, token);
    if (!T)
        partial[blockIdx.x] = make_int2(__float_as_int(v), token);
}
KERNEL best(const int2 *partial, int *out) {
    int2 w = partial[IDX];
    F v = __int_as_float(w.x);
    winner(v, w.y);
    if (!T)
        out[blockIdx.x] = w.y;
}

KERNEL shortlist(const F *hot, const int *ids, int *out) {
    __shared__ F val[256];
    __shared__ int key[256];
    F high = 0;
    int skip = -1;
    for (int rank = 0; rank < 2; rank++) {
        F v = -1.e30f;
        int tok = 0x7fffffff;
        for (int i = T; i < 29000; i += 256) {
            int t = ids[i];
            F f = hot[i];
            if (t != skip && (f > v || (f == v && t < tok))) {
                v = f;
                tok = t;
            }
        }
        val[T] = v;
        key[T] = tok;
        __syncthreads();
        for (int d = 128; d; d >>= 1) {
            if (T < d && (val[T + d] > val[T] || (val[T + d] == val[T] && key[T + d] < key[T]))) {
                val[T] = val[T + d];
                key[T] = key[T + d];
            }
            __syncthreads();
        }
        skip = key[0];
        if (!T) {
            out[rank] = skip;
            if (!rank)
                high = val[0];
            else
                out[2] = __float_as_int(high - val[0]);
        }
        __syncthreads();
    }
}
