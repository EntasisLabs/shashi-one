#include <hip/hip_runtime.h>
#include <cstring>
#include <cstdio>
using Vec = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
using Pair = _Float16 __attribute__((ext_vector_type(2)));

struct Device {
    unsigned char *codes, *levels;
    short2 *book;
    Pair *table;
    float *scales;
    short *x;
    float *y;
    int n, k, bits;
};
#define CHECK(op)                                                                                  \
    do {                                                                                           \
        hipError_t s = (op);                                                                       \
        if (s != hipSuccess) {                                                                     \
            fprintf(stderr, "%s: %s\n", #op, hipGetErrorString(s));                                \
            return int(s);                                                                         \
        }                                                                                          \
    } while (0)
extern "C" int init(Device *d, int n, int k, int bits, void *code, void *levels, void *book,
                    void *table, void *scales) {
    d->n = n;
    d->k = k;
    d->bits = bits;
    if (n % 128 || k % 1024 || (bits != 5 && bits != 6))
        return -1;
    hipDeviceProp_t info;
    CHECK(hipGetDeviceProperties(&info, 0));
    if (strncmp(info.gcnArchName, "gfx1103", 7) || info.warpSize != 32)
        return -2;
    size_t available, total;
    CHECK(hipMemGetInfo(&available, &total));
    if (available < (size_t(512) << 20) + n * k)
        return -3;
    // One allocation per verified projection. Scratch is shared across calls.
    CHECK(hipMalloc(&d->codes, n * k / 2 + n * k / 64 + (68 << bits) + 64 * n));
    d->levels = d->codes + n * k / 2;
    d->book = (short2 *)(d->levels + n * k / 64);
    d->table = (Pair *)(d->book + (16 << bits));
    d->scales = (float *)(d->table + (1 << bits));
    CHECK(hipMemcpy(d->codes, code, n * k / 2, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d->levels, levels, n * k / 64, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d->book, book, 64 << bits, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d->table, table, 4 << bits, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d->scales, scales, 64 * n, hipMemcpyHostToDevice));
    return 0;
}
extern "C" int release(Device *d) {
    if (d->codes)
        CHECK(hipFree(d->codes));
    d->codes = nullptr;
    return 0;
}

template <int B, int STRIDE> __global__ void decode(Device d) {
    __shared__ short2 lut[16 << B];
    for (int i = threadIdx.x; i < (16 << B); i += 128)
        lut[i] = d.book[i];
    __syncthreads();
    const int row = (blockIdx.x * 128 + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k = d.k;
    int acc = 0;
    for (int j = lane * STRIDE; j < k / 2; j += 32 * STRIDE) {
        const int off = row * k / 2 + j;
        int base = ((d.levels[off / 32] >> ((j >> 2) & 4)) & 15) << B;
        using Pack = unsigned __attribute__((ext_vector_type(STRIDE / 4)));
        Pack ids = *(const Pack *)(d.codes + off);
        const short2 *in = (const short2 *)d.x + j;
#pragma unroll
        for (int i = 0; i < STRIDE; i++) {
            int id = base | ((ids[i / 4] >> (8 * (i % 4))) & 255);
            acc = amd_mixed_dot(lut[id], in[i], acc, false);
        }
    }
    long long sum = acc;
    for (int i = 16; i; i /= 2)
        sum += __shfl_down(sum, i, 32);
    if (!lane)
        d.y[row] = float(sum);
}

// Prefill keeps a second layout in GPU memory. Each contiguous group of
// 16 packed words feeds a whole WMMA tile, reducing strided VRAM reads.
__device__ inline short bf(float x) {
    unsigned u = __float_as_uint(x);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
template <int T> __global__ void prefill(Device d) {
    __shared__ Pair lut[64];
    if (threadIdx.x < (1 << d.bits))
        lut[threadIdx.x] = d.table[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x % 32, sub = lane % 16;
    const int first = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    const int r = first + sub;
    const int k = d.k;
    Acc acc[T] = {};
    for (int j = 0; j < k; j += 16) {
        int off = j * d.n + 16 * r;
        auto ids = *(const uint2 *)(d.codes + off / 2);
        float gain = d.scales[16 * r + ((d.levels[j / 64 * d.n + r] >> ((j / 8) & 4)) & 15)];
        Vec a;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            Pair p = lut[((i < 4 ? ids.x : ids.y) >> (8 * (i % 4))) & 255];
            a[i * 2] = bf(gain * float(p[0]));
            a[i * 2 + 1] = bf(gain * float(p[1]));
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            Vec b = *(const Vec *)(d.x + (t * 16 + sub) * k + j);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[t]);
        }
    }
    for (int t = 0; t < T; t++)
        for (int i = 0; i < 8; i++)
            d.y[(t * 16 + sub) * d.n + first + 2 * i + lane / 16] = acc[t][i];
}
extern "C" int compute(Device *p, int m, int mode, void *x, void *y, int repeat) {
    static short *input = nullptr;
    static float *out = nullptr;
    if (!input)
        CHECK(hipMalloc(&input, 64 * 12288 * sizeof(short)));
    if (!out)
        CHECK(hipMalloc(&out, 64 * 12288 * sizeof(float)));
    Device d = *p;
    d.x = input;
    d.y = out;
    CHECK(hipMemcpy(input, x, m * d.k * 2, hipMemcpyHostToDevice));
    for (int i = 0; i < repeat; i++) {
#define DEC(b)                                                                                     \
    if (mode == 4)                                                                                 \
        decode<b, 4><<<d.n / 4, 128>>>(d);                                                         \
    else if (mode == 8)                                                                            \
        decode<b, 8><<<d.n / 4, 128>>>(d);                                                         \
    else                                                                                           \
        decode<b, 16><<<d.n / 4, 128>>>(d)
        if (m == 1) {
            if (d.bits == 5) {
                DEC(5);
            } else {
                DEC(6);
            }
        } else if (m == 16)
            prefill<1><<<d.n / 64, 128>>>(d);
        else if (m == 32)
            prefill<2><<<d.n / 64, 128>>>(d);
        else if (m == 48)
            prefill<3><<<d.n / 64, 128>>>(d);
        else if (m == 64)
            prefill<4><<<d.n / 64, 128>>>(d);
        else
            return -1;
        CHECK(hipGetLastError());
    }
    p->y = out;
    if (y)
        CHECK(hipMemcpy(y, out, m * d.n * 4, hipMemcpyDeviceToHost));
    return 0;
}

extern "C" int collect(Device *p, int m, void *y) {
    CHECK(hipMemcpy(y, p->y, m * p->n * 4, hipMemcpyDeviceToHost));
    return 0;
}
