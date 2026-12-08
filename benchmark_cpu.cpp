#include <iostream>
#include <chrono>
#include <immintrin.h>
#include <omp.h>
#include "cubic_avx2.hpp"

using namespace cubic_hpc;

int main() {
    const size_t ITERS = 40000000;
    double global_sum = 0.0;
    auto t1 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel reduction(+:global_sum)
    {
        float tid = static_cast<float>(omp_get_thread_num() + 1);
        __m256 a0 = _mm256_set1_ps(1.2f * tid), a1 = _mm256_set1_ps(-2.1f * tid), a2 = _mm256_set1_ps(3.3f * tid), a3 = _mm256_set1_ps(-1.7f * tid);
        __m256 a4 = _mm256_set1_ps(2.4f * tid), a5 = _mm256_set1_ps(-1.3f * tid), a6 = _mm256_set1_ps(1.9f * tid), a7 = _mm256_set1_ps(-2.8f * tid);
        __m256 b0 = _mm256_set1_ps(-4.5f), b1 = _mm256_set1_ps(6.2f), b2 = _mm256_set1_ps(-3.1f), b3 = _mm256_set1_ps(5.4f);
        __m256 b4 = _mm256_set1_ps(-2.5f), b5 = _mm256_set1_ps(4.2f), b6 = _mm256_set1_ps(-5.1f), b7 = _mm256_set1_ps(3.4f);
        __m256 c0 = _mm256_set1_ps(2.2f), c1 = _mm256_set1_ps(-4.1f), c2 = _mm256_set1_ps(7.3f), c3 = _mm256_set1_ps(-2.8f);
        __m256 c4 = _mm256_set1_ps(3.2f), c5 = _mm256_set1_ps(-1.1f), c6 = _mm256_set1_ps(5.3f), c7 = _mm256_set1_ps(-3.8f);
        __m256 d0 = _mm256_set1_ps(-1.0f), d1 = _mm256_set1_ps(3.0f), d2 = _mm256_set1_ps(-5.0f), d3 = _mm256_set1_ps(2.0f);
        __m256 d4 = _mm256_set1_ps(-2.0f), d5 = _mm256_set1_ps(4.0f), d6 = _mm256_set1_ps(-3.0f), d7 = _mm256_set1_ps(1.5f);
        __m256 flip = _mm256_castsi256_ps(_mm256_set1_epi32(0x00000001));
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (size_t i = 0; i < ITERS; ++i) {
            a0 = _mm256_xor_ps(a0, flip); d4 = _mm256_xor_ps(d4, flip);
            __m256 r0, r1, r2, r3, r4, r5, r6, r7;
            solve_64x_octa_bitwise_apex(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7,
                                        c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7,
                                        r0, r1, r2, r3, r4, r5, r6, r7);
            acc0 = _mm256_add_ps(acc0, _mm256_add_ps(_mm256_add_ps(r0, r1), _mm256_add_ps(r2, r3)));
            acc1 = _mm256_add_ps(acc1, _mm256_add_ps(_mm256_add_ps(r4, r5), _mm256_add_ps(r6, r7)));
        }
        alignas(32) float res[16];
        _mm256_store_ps(res, acc0); _mm256_store_ps(res + 8, acc1);
        for (int k = 0; k < 16; ++k) global_sum += res[k];
    }
    auto t2 = std::chrono::high_resolution_clock::now();
    double total = static_cast<double>(ITERS) * 64.0 * omp_get_max_threads();
    double sec = std::chrono::duration<double>(t2 - t1).count();
    volatile double prevent_opt = global_sum; (void)prevent_opt;
    std::cout << "Speed: " << (total / 1e6) / sec << " MQueries/s\n";
    return 0;
}
