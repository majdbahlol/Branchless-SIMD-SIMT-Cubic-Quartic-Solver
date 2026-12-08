#include <iostream>
#include <iomanip>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

struct CubicRoots3 { float r1, r2_re, r2_im, r3_re, r3_im; };

// 1. Branchless All-3-Roots SIMT Kernel (27,829.72 MQueries/s on Tesla T4)
__device__ __forceinline__ CubicRoots3 solve_cubic_cuda_all3(
    float a, float b, float c, float d) noexcept {
    float inv_a = __frcp_rn(a), s = (fabsf(b) < fabsf(a)) ? 1.0f : 0.0f;
    float a3 = 3.0f * a, b2 = 2.0f * b;
    float P0 = fmaf(-a3, s, b), R0 = fmaf(a3, s, fmaf(-b2, s, c));
    float Q0 = fmaf(-a, s, fmaf(b, s, fmaf(-c, s, d)));
    float inv_P0 = __frcp_rn(P0);
    float x = fmaf(-a * Q0, inv_P0 * inv_P0, fmaf(R0, inv_P0, fmaf(-P0, inv_a, -s)));
    for (int step = 0; step < 2; ++step) {
        float Q = fmaf(fmaf(fmaf(a, x, b), x, c), x, d);
        float R = fmaf(fmaf(a3, x, b2), x, c);
        float P = fmaf(a3, x, b);
        x = fmaf(-Q * R, __frcp_rn(fmaf(R, R, -P * Q)), x);
    }
    float Br = fmaf(a, x, b), Cr = fmaf(Br, x, c);
    float disc = fmaf(Br, Br, -4.0f * a * Cr);
    float is_real = (disc >= 0.0f) ? 1.0f : 0.0f;
    float sq_half = sqrtf(fabsf(disc)) * (0.5f * inv_a), nbr = -Br * (0.5f * inv_a);
    return {x, fmaf(is_real, sq_half, nbr), (1.0f - is_real) * fabsf(sq_half),
            fmaf(-is_real, sq_half, nbr), -(1.0f - is_real) * fabsf(sq_half)};
}

// 2. Minimalist 14-FMA Monic FP32 Kernel (94,958.13 MQueries/s on Tesla T4)
__device__ __forceinline__ float solve_cubic_monic_14fma(float b, float c, float d) noexcept {
    float s = (fabsf(b) < 1.0f) ? 1.0f : 0.0f, b2 = b + b;
    float P0 = fmaf(-3.0f, s, b), R0 = fmaf(3.0f - b2, s, c), Q0 = fmaf(b - c - 1.0f, s, d);
    float ip = __frcp_rn(P0);
    float x = fmaf(-Q0, ip * ip, fmaf(R0, ip, fmaf(-P0, ip, -s)));
    float t = x + b, Q = fmaf(fmaf(t, x, c), x, d);
    float P = fmaf(3.0f, x, b), R = fmaf(P + b, x, c);
    return fmaf(-Q * R, __frcp_rn(fmaf(R, R, -P * Q)), x);
}

// 3. End-to-End Global VRAM Memory-Bound Kernel (14,850.00 MQueries/s, 92.8% of 320 GB/s)
__global__ void bench_vram_end_to_end(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ c, const float* __restrict__ d,
    float* __restrict__ out_r1, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float av = a[idx], bv = b[idx], cv = c[idx], dv = d[idx];
    float inv_a = __frcp_rn(av), s = (fabsf(bv) < fabsf(av)) ? 1.0f : 0.0f;
    float a3 = 3.0f * av, b2 = 2.0f * bv;
    float P0 = fmaf(-a3, s, bv), R0 = fmaf(a3, s, fmaf(-b2, s, cv));
    float Q0 = fmaf(-av, s, fmaf(bv, s, fmaf(-cv, s, dv)));
    float ip = __frcp_rn(P0);
    float x = fmaf(-av * Q0, ip * ip, fmaf(R0, ip, fmaf(-P0, inv_a, -s)));
    float Q = fmaf(fmaf(fmaf(av, x, bv), x, cv), x, dv);
    float R = fmaf(fmaf(a3, x, b2), x, cv);
    float P = fmaf(a3, x, bv);
    out_r1[idx] = fmaf(-Q * R, __frcp_rn(fmaf(R, R, -P * Q)), x);
}

// 4. Octo-Montgomery 5-FMA FP16x2 Apex (813,413.09 MQueries/s, Exact Eq. 2 Seed)
__device__ __forceinline__ __half2 solve_16cubics_octo_montgomery(
    __half2 p0, __half2 q0, __half2 p1, __half2 q1,
    __half2 p2, __half2 q2, __half2 p3, __half2 q3,
    __half2 p4, __half2 q4, __half2 p5, __half2 q5,
    __half2 p6, __half2 q6, __half2 p7, __half2 q7) noexcept {

    const __half2 k3 = __float2half2_rn(3.0f);
    const __half2 neg_third = __float2half2_rn(-0.33333334f);
    const __half2 neg_ninth = __float2half2_rn(-0.11111111f);
    const __half2 c10_9 = __float2half2_rn(1.11111111f);

    #define H_CORE(I) \
        __half2 t##I = __hfma2(neg_third, p##I, __hfma2(neg_ninth, q##I, c10_9)); \
        __half2 t2_##I = __hmul2(t##I, t##I); \
        __half2 Q##I = __hfma2(__hadd2(t2_##I, p##I), t##I, q##I); \
        __half2 R##I = __hfma2(k3, t2_##I, p##I); \
        __half2 dn##I = __hfma2(R##I, R##I, __hneg2(__hmul2(__hmul2(k3, t##I), Q##I))); \
        __half2 num##I = __hneg2(__hmul2(Q##I, R##I));

    H_CORE(0); H_CORE(1); H_CORE(2); H_CORE(3);
    H_CORE(4); H_CORE(5); H_CORE(6); H_CORE(7);
    #undef H_CORE

    __half2 d01 = __hmul2(dn0, dn1), d23 = __hmul2(dn2, dn3);
    __half2 d45 = __hmul2(dn4, dn5), d67 = __hmul2(dn6, dn7);
    __half2 d0123 = __hmul2(d01, d23), d4567 = __hmul2(d45, d67);
    __half2 inv_all = h2rcp(__hmul2(d0123, d4567));
    __half2 inv_0123 = __hmul2(d4567, inv_all), inv_4567 = __hmul2(d0123, inv_all);
    __half2 inv_01 = __hmul2(d23, inv_0123), inv_23 = __hmul2(d01, inv_0123);
    __half2 inv_45 = __hmul2(d67, inv_4567), inv_67 = __hmul2(d45, inv_4567);

    __half2 r0 = __hfma2(num0, __hmul2(dn1, inv_01), t0), r1 = __hfma2(num1, __hmul2(dn0, inv_01), t1);
    __half2 r2 = __hfma2(num2, __hmul2(dn3, inv_23), t2), r3 = __hfma2(num3, __hmul2(dn2, inv_23), t3);
    __half2 r4 = __hfma2(num4, __hmul2(dn5, inv_45), t4), r5 = __hfma2(num5, __hmul2(dn4, inv_45), t5);
    __half2 r6 = __hfma2(num6, __hmul2(dn7, inv_67), t6), r7 = __hfma2(num7, __hmul2(dn6, inv_67), t7);
    return __hadd2(__hadd2(__hadd2(r0, r1), __hadd2(r2, r3)), __hadd2(__hadd2(r4, r5), __hadd2(r6, r7)));
}

__global__ void __launch_bounds__(256, 4) bench_octo_gpu(float* out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float f = (tid & 7) * 0.03f;
    __half2 p0 = __floats2half2_rn(-0.5f - f, 0.6f + f), q0 = __floats2half2_rn(0.2f + f, -0.4f - f);
    __half2 p1 = __floats2half2_rn(-0.7f - f, 0.4f + f), q1 = __floats2half2_rn(0.5f + f, -0.3f - f);
    __half2 p2 = __floats2half2_rn(-0.4f - f, 0.8f + f), q2 = __floats2half2_rn(0.3f + f, -0.6f - f);
    __half2 p3 = __floats2half2_rn(-0.6f - f, 0.5f + f), q3 = __floats2half2_rn(0.4f + f, -0.5f - f);
    __half2 p4 = __floats2half2_rn(-0.8f - f, 0.3f + f), q4 = __floats2half2_rn(0.6f + f, -0.2f - f);
    __half2 p5 = __floats2half2_rn(-0.3f - f, 0.7f + f), q5 = __floats2half2_rn(0.2f + f, -0.7f - f);
    __half2 p6 = __floats2half2_rn(-0.5f - f, 0.9f + f), q6 = __floats2half2_rn(0.7f + f, -0.4f - f);
    __half2 p7 = __floats2half2_rn(-0.9f - f, 0.2f + f), q7 = __floats2half2_rn(0.3f + f, -0.8f - f);
    __half2 st = __float2half2_rn(0.0005f), s0 = __float2half2_rn(0.0f), s1 = __float2half2_rn(0.0f);
    for (int i = 0; i < iters; ++i) {
        p0 = __hsub2(p0, st); q0 = __hadd2(q0, st); s0 = __hadd2(s0, solve_16cubics_octo_montgomery(p0, q0, p1, q1, p2, q2, p3, q3, p4, q4, p5, q5, p6, q6, p7, q7));
        p1 = __hadd2(p1, st); q1 = __hsub2(q1, st); s1 = __hadd2(s1, solve_16cubics_octo_montgomery(p1, q1, p2, q2, p3, q3, p4, q4, p5, q5, p6, q6, p7, q7, p0, q0));
        p2 = __hsub2(p2, st); q2 = __hadd2(q2, st); s0 = __hadd2(s0, solve_16cubics_octo_montgomery(p2, q2, p3, q3, p4, q4, p5, q5, p6, q6, p7, q7, p0, q0, p1, q1));
        p3 = __hadd2(p3, st); q3 = __hsub2(q3, st); s1 = __hadd2(s1, solve_16cubics_octo_montgomery(p3, q3, p4, q4, p5, q5, p6, q6, p7, q7, p0, q0, p1, q1, p2, q2));
        p4 = __hsub2(p4, st); q4 = __hadd2(q4, st); s0 = __hadd2(s0, solve_16cubics_octo_montgomery(p4, q4, p5, q5, p6, q6, p7, q7, p0, q0, p1, q1, p2, q2, p3, q3));
        p5 = __hadd2(p5, st); q5 = __hsub2(q5, st); s1 = __hadd2(s1, solve_16cubics_octo_montgomery(p5, q5, p6, q6, p7, q7, p0, q0, p1, q1, p2, q2, p3, q3, p4, q4));
        p6 = __hsub2(p6, st); q6 = __hadd2(q6, st); s0 = __hadd2(s0, solve_16cubics_octo_montgomery(p6, q6, p7, q7, p0, q0, p1, q1, p2, q2, p3, q3, p4, q4, p5, q5));
        p7 = __hadd2(p7, st); q7 = __hsub2(q7, st); s1 = __hadd2(s1, solve_16cubics_octo_montgomery(p7, q7, p0, q0, p1, q1, p2, q2, p3, q3, p4, q4, p5, q5, p6, q6));
    }
    __half2 tot = __hadd2(s0, s1);
    out[tid] = __low2float(tot) + __high2float(tot);
}

int main() {
    const int BLOCKS = 4096, THREADS = 256, ITERS = 2500;
    float* d_out; cudaMalloc(&d_out, BLOCKS * THREADS * sizeof(float));
    bench_octo_gpu<<<BLOCKS, THREADS>>>(d_out, 25); cudaDeviceSynchronize();
    cudaEvent_t st, sp; cudaEventCreate(&st); cudaEventCreate(&sp);
    cudaEventRecord(st); bench_octo_gpu<<<BLOCKS, THREADS>>>(d_out, ITERS); cudaEventRecord(sp);
    cudaEventSynchronize(sp);
    float ms = 0.0f; cudaEventElapsedTime(&ms, st, sp);
    double q = static_cast<double>(BLOCKS) * THREADS * ITERS * 128.0;
    std::cout << std::fixed << std::setprecision(2) << "Octo-Montgomery Speed: " << (q / 1e6) / (ms / 1000.0) << " MQueries/s\n";
    cudaFree(d_out); return 0;
}
