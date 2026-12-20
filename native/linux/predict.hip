// This low-precision affine path is used exclusively for speculative guesses.
// The V11 verifier still scores the entire vocabulary at its usual precision.
#include <hip/hip_runtime.h>
#include <cstring>
#include <cstdio>
struct Draft {
    int n, k;
    unsigned *codes;
    float2 *affine;
    unsigned *x;
    float2 *scales;
    float *out;
};
#define TRY(x)                                                                                     \
    do {                                                                                           \
        hipError_t rc = (x);                                                                       \
        if (rc != hipSuccess) {                                                                    \
            fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(rc));                                \
            return (int)rc;                                                                        \
        }                                                                                          \
    } while (0)
extern "C" int upload(Draft *d, int n, int k, void *codes, void *affine) {
    if (n <= 0 || n > 29000 || n % 4 || k % 2048 || k > 12288 || k <= 0)
        return -1;
    hipDeviceProp_t info;
    TRY(hipGetDeviceProperties(&info, 0));
    if (strncmp(info.gcnArchName, "gfx1103", 7) || info.warpSize != 32)
        return -2;
    d->n = n;
    d->k = k;
    int g = k / 64;
    size_t need = n * g * 40 + 3 * (k + g * 8 + n * 4);
    size_t free, total;
    TRY(hipMemGetInfo(&free, &total));
    if (free < need + (512ULL << 20))
        return -3;
    TRY(hipMalloc(&d->codes, need));
    d->affine = (float2 *)(d->codes + 8 * n * g);
    d->x = (unsigned *)(d->affine + n * g);
    d->scales = (float2 *)(d->x + 3 * k / 4);
    d->out = (float *)(d->scales + 3 * g);
    TRY(hipMemcpy(d->codes, codes, n * g * 32, hipMemcpyHostToDevice));
    TRY(hipMemcpy(d->affine, affine, n * g * 8, hipMemcpyHostToDevice));
    return 0;
}
extern "C" int dispose(Draft *d) {
    if (d->codes)
        TRY(hipFree(d->codes));
    d->codes = nullptr;
    return 0;
}

__device__ inline int dot(unsigned a, unsigned b, int acc) {
    return amd_mixed_dot(__builtin_bit_cast(char4, a), __builtin_bit_cast(char4, b), acc, false);
}

template <int M> __global__ void product(Draft d) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    float sum[M] = {};
    int groups = d.k / 64;
    for (int j = lane; j < groups; j += 32) {
        auto w = (uint4 *)d.codes + row * groups * 2 + j;
        auto a = w[0], b = w[groups];
        unsigned u[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float2 wb = d.affine[row * groups + j];
#pragma unroll
        for (int i = 0; i < M; i++) {
            const unsigned *v = d.x + (i * groups + j) * 16;
            float2 q = d.scales[i * groups + j];
            int s = 0;
#pragma unroll
            for (int t = 0; t < 8; t++) {
                s = dot(u[t] & 0x0f0f0f0f, v[t], s);
                s = dot((u[t] >> 4) & 0x0f0f0f0f, v[t + 8], s);
            }
            sum[i] += float(s) * (wb.x * q.x) + wb.y * q.y;
        }
    }
#pragma unroll
    for (int i = 0; i < M; i++) {
        for (int s = 16; s; s /= 2)
            sum[i] += __shfl_down(sum[i], s, 32);
        if (!lane)
            d.out[i * d.n + row] = sum[i];
    }
}
extern "C" int predict(Draft *d, int m, void *x, void *q, void *y) {
    if (m < 1 || m > 3 || !d->codes)
        return -1;
    TRY(hipMemcpy(d->x, x, d->k * m, hipMemcpyHostToDevice));
    TRY(hipMemcpy(d->scales, q, d->k * m / 8, hipMemcpyHostToDevice));
    if (m == 1)
        product<1><<<d->n / 4, 128>>>(*d);
    if (m == 2)
        product<2><<<d->n / 4, 128>>>(*d);
    if (m == 3)
        product<3><<<d->n / 4, 128>>>(*d);
    TRY(hipGetLastError());
    TRY(hipMemcpy(y, d->out, d->n * m * 4, hipMemcpyDeviceToHost));
    return 0;
}
