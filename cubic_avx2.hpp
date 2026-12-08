#pragma once
#include <immintrin.h>
#include <cmath>

namespace cubic_hpc {

// 1. Octa-Stream 64-Wide Bitwise-AND Fused-Denominator AVX2 Kernel
inline void solve_64x_octa_bitwise_apex(
    __m256 a0, __m256 a1, __m256 a2, __m256 a3, __m256 a4, __m256 a5, __m256 a6, __m256 a7,
    __m256 b0, __m256 b1, __m256 b2, __m256 b3, __m256 b4, __m256 b5, __m256 b6, __m256 b7,
    __m256 c0, __m256 c1, __m256 c2, __m256 c3, __m256 c4, __m256 c5, __m256 c6, __m256 c7,
    __m256 d0, __m256 d1, __m256 d2, __m256 d3, __m256 d4, __m256 d5, __m256 d6, __m256 d7,
    __m256& o0, __m256& o1, __m256& o2, __m256& o3, __m256& o4, __m256& o5, __m256& o6, __m256& o7) noexcept {

    const __m256 sm = _mm256_set1_ps(-0.0f);
    const __m256 k3 = _mm256_set1_ps(3.0f), k2 = _mm256_set1_ps(2.0f);
    const __m256 neg_one = _mm256_set1_ps(-1.0f);

    #define BIT_LANE(N) \
        __m256 mask##N = _mm256_cmp_ps(_mm256_andnot_ps(sm, b##N), _mm256_andnot_ps(sm, a##N), _CMP_LT_OQ); \
        __m256 a3_##N = _mm256_mul_ps(k3, a##N), b2_##N = _mm256_mul_ps(k2, b##N); \
        __m256 P0_##N = _mm256_sub_ps(b##N, _mm256_and_ps(mask##N, a3_##N)); \
        __m256 R0_##N = _mm256_add_ps(c##N, _mm256_and_ps(mask##N, _mm256_sub_ps(a3_##N, b2_##N))); \
        __m256 Q0_##N = _mm256_add_ps(d##N, _mm256_and_ps(mask##N, _mm256_sub_ps(_mm256_sub_ps(b##N, c##N), a##N))); \
        __m256 neg_s##N = _mm256_and_ps(mask##N, neg_one); \
        __m256 inv_aP_##N = _mm256_rcp_ps(_mm256_mul_ps(a##N, P0_##N)); \
        __m256 ip_##N = _mm256_mul_ps(a##N, inv_aP_##N); \
        __m256 x##N = _mm256_fnmadd_ps(_mm256_mul_ps(a##N, Q0_##N), _mm256_mul_ps(ip_##N, ip_##N), \
                      _mm256_fmadd_ps(R0_##N, ip_##N, _mm256_fnmadd_ps(P0_##N, _mm256_mul_ps(P0_##N, inv_aP_##N), neg_s##N))); \
        __m256 Q_##N = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(a##N, x##N, b##N), x##N, c##N), x##N, d##N); \
        __m256 R_##N = _mm256_fmadd_ps(_mm256_fmadd_ps(a3_##N, x##N, b2_##N), x##N, c##N); \
        __m256 P_##N = _mm256_fmadd_ps(a3_##N, x##N, b##N); \
        __m256 dn_##N = _mm256_fmsub_ps(R_##N, R_##N, _mm256_mul_ps(P_##N, Q_##N)); \
        o##N = _mm256_fnmadd_ps(_mm256_mul_ps(Q_##N, R_##N), _mm256_rcp_ps(dn_##N), x##N);

    BIT_LANE(0); BIT_LANE(1); BIT_LANE(2); BIT_LANE(3);
    BIT_LANE(4); BIT_LANE(5); BIT_LANE(6); BIT_LANE(7);
    #undef BIT_LANE
}

// 2. Branchless 4-Wide AVX2 Double Kernel (All 3 roots, fp64)
inline void solve_cubic_avx2_4x(
    const double a_in[4], const double b_in[4], const double c_in[4], const double d_in[4],
    double r1_out[4], double r2_re[4], double r2_im[4], double r3_re[4], double r3_im[4]) noexcept {

    __m256d a = _mm256_loadu_pd(a_in), b = _mm256_loadu_pd(b_in);
    __m256d c = _mm256_loadu_pd(c_in), d = _mm256_loadu_pd(d_in);
    __m256d sm = _mm256_set1_pd(-0.0);
    __m256d abs_a = _mm256_andnot_pd(sm, a), abs_b = _mm256_andnot_pd(sm, b);
    __m256d abs_c = _mm256_andnot_pd(sm, c), abs_d = _mm256_andnot_pd(sm, d);
    __m256d inv_s = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_max_pd(_mm256_max_pd(abs_a, abs_b), _mm256_max_pd(abs_c, abs_d)));
    a = _mm256_mul_pd(a, inv_s); b = _mm256_mul_pd(b, inv_s); c = _mm256_mul_pd(c, inv_s); d = _mm256_mul_pd(d, inv_s);

    __m256d s = _mm256_and_pd(_mm256_cmp_pd(abs_b, abs_a, _CMP_LT_OQ), _mm256_set1_pd(1.0));
    __m256d c3 = _mm256_set1_pd(3.0), c2 = _mm256_set1_pd(2.0), c4 = _mm256_set1_pd(4.0);
    __m256d half = _mm256_set1_pd(0.5), one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
    __m256d s2 = _mm256_mul_pd(s, s), s3 = _mm256_mul_pd(s2, s);
    __m256d P0 = _mm256_fnmadd_pd(_mm256_mul_pd(c3, a), s, b);
    __m256d R0 = _mm256_fmadd_pd(_mm256_mul_pd(c3, a), s2, _mm256_fnmadd_pd(_mm256_mul_pd(c2, b), s, c));
    __m256d Q0 = _mm256_fnmadd_pd(a, s3, _mm256_fmadd_pd(b, s2, _mm256_fnmadd_pd(c, s, d)));

    __m256d x = _mm256_sub_pd(_mm256_sub_pd(zero, s), _mm256_div_pd(P0, a));
    x = _mm256_add_pd(x, _mm256_div_pd(R0, P0));
    x = _mm256_sub_pd(x, _mm256_div_pd(_mm256_mul_pd(a, Q0), _mm256_mul_pd(P0, P0)));

    __m256d eps = _mm256_set1_pd(1e-30), pert = _mm256_set1_pd(1e-5);
    for (int iter = 0; iter < 12; ++iter) {
        __m256d Q = _mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_fmadd_pd(a, x, b), x, c), x, d);
        __m256d R = _mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_mul_pd(c3, a), x, _mm256_mul_pd(c2, b)), x, c);
        __m256d P = _mm256_fmadd_pd(_mm256_mul_pd(c3, a), x, b);
        __m256d dn = _mm256_fmsub_pd(R, R, _mm256_mul_pd(P, Q));
        __m256d safe = _mm256_cmp_pd(_mm256_andnot_pd(sm, dn), eps, _CMP_GT_OQ);
        __m256d xh = _mm256_sub_pd(x, _mm256_div_pd(_mm256_mul_pd(Q, R), _mm256_blendv_pd(one, dn, safe)));
        __m256d xp = _mm256_fmadd_pd(pert, _mm256_add_pd(one, _mm256_andnot_pd(sm, x)), x);
        x = _mm256_blendv_pd(xp, xh, safe);
    }

    __m256d Br = _mm256_fmadd_pd(a, x, b), Cr = _mm256_fmadd_pd(Br, x, c);
    __m256d disc = _mm256_fmsub_pd(Br, Br, _mm256_mul_pd(_mm256_mul_pd(c4, a), Cr));
    __m256d pos = _mm256_cmp_pd(disc, zero, _CMP_GE_OQ);
    __m256d sq = _mm256_sqrt_pd(_mm256_andnot_pd(sm, disc));
    __m256d hia = _mm256_div_pd(half, a), nbr = _mm256_mul_pd(_mm256_sub_pd(zero, Br), hia);
    __m256d sqh = _mm256_mul_pd(sq, hia), imp = _mm256_mul_pd(sq, _mm256_andnot_pd(sm, hia));

    _mm256_storeu_pd(r1_out, x);
    _mm256_storeu_pd(r2_re, _mm256_blendv_pd(nbr, _mm256_add_pd(nbr, sqh), pos));
    _mm256_storeu_pd(r2_im, _mm256_blendv_pd(imp, zero, pos));
    _mm256_storeu_pd(r3_re, _mm256_blendv_pd(nbr, _mm256_sub_pd(nbr, sqh), pos));
    _mm256_storeu_pd(r3_im, _mm256_blendv_pd(_mm256_sub_pd(zero, imp), zero, pos));
}
} // namespace cubic_hpc
