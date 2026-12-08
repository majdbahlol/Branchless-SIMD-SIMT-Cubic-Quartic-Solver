#pragma once
#include <array>
#include <cmath>
#include <complex>
#include <algorithm>

namespace cubic_hpc {

inline std::array<std::complex<double>, 4> solve_quartic_polished(
    double a, double b, double c, double d, double e, double tol = 1e-13) noexcept {

    double scale = std::max({std::abs(a), std::abs(b), std::abs(c), std::abs(d), std::abs(e)});
    if (scale == 0.0 || a == 0.0) return {};
    double inv_s = 1.0 / scale;
    a *= inv_s; b *= inv_s; c *= inv_s; d *= inv_s; e *= inv_s;
    double inv_a = 1.0 / a;

    if (std::abs(b) < tol && std::abs(d) < tol) {
        double disc = c * c - 4.0 * a * e;
        auto sq = std::sqrt(std::complex<double>(disc, 0.0));
        auto r1 = std::sqrt((-c + sq) * (0.5 * inv_a));
        auto r2 = std::sqrt((-c - sq) * (0.5 * inv_a));
        return {r1, -r1, r2, -r2};
    }

    double s4 = (std::abs(b) >= std::abs(a)) ? 0.0 : 1.0;
    double T0 = b - 4.0 * a * s4;
    double S0 = c - 3.0 * b * s4 + 6.0 * a * s4 * s4;
    double R0 = d - 2.0 * c * s4 + 3.0 * b * s4 * s4 - 4.0 * a * s4 * s4 * s4;
    double inv_T0 = 1.0 / T0;
    double x1 = -s4 - (T0 * inv_a) + (S0 * inv_T0) - (a * R0 * inv_T0 * inv_T0);

    for (int iter = 0; iter < 40; ++iter) {
        double Q = std::fma(std::fma(std::fma(std::fma(a, x1, b), x1, c), x1, d), x1, e);
        if (std::abs(Q) <= tol) break;
        double R = std::fma(std::fma(std::fma(4.0 * a, x1, 3.0 * b), x1, 2.0 * c), x1, d);
        double S = std::fma(std::fma(6.0 * a, x1, 3.0 * b), x1, c);
        double dn = R * R - S * Q;
        x1 = (std::abs(dn) > 1e-30) ? (x1 - (Q * R) / dn) : (x1 + 1e-5 * (1.0 + std::abs(x1)));
    }

    double B3 = std::fma(a, x1, b), C3 = std::fma(B3, x1, c), D3 = std::fma(C3, x1, d);
    double s3 = (std::abs(B3) >= std::abs(a)) ? 0.0 : 1.0;
    double P3_0 = B3 - 3.0 * a * s3;
    double R3_0 = C3 - 2.0 * B3 * s3 + 3.0 * a * s3 * s3;
    double Q3_0 = D3 - C3 * s3 + B3 * s3 * s3 - a * s3 * s3 * s3;
    double inv_P3 = 1.0 / P3_0;
    double r2 = -s3 - (P3_0 * inv_a) + (R3_0 * inv_P3) - (a * Q3_0 * inv_P3 * inv_P3);

    for (int iter = 0; iter < 30; ++iter) {
        double Q = std::fma(std::fma(std::fma(a, r2, B3), r2, C3), r2, D3);
        if (std::abs(Q) <= tol) break;
        double R = std::fma(std::fma(3.0 * a, r2, 2.0 * B3), r2, C3);
        double P = std::fma(3.0 * a, r2, B3);
        double dn = R * R - P * Q;
        r2 = (std::abs(dn) > 1e-30) ? (r2 - (Q * R) / dn) : (r2 + 1e-5 * (1.0 + std::abs(r2)));
    }

    double B2 = std::fma(a, r2, B3), C2 = std::fma(B2, r2, C3);
    auto sq_q = std::sqrt(std::complex<double>(B2 * B2 - 4.0 * a * C2, 0.0));
    return {std::complex<double>(x1, 0.0), std::complex<double>(r2, 0.0),
            (-B2 + sq_q) * (0.5 * inv_a), (-B2 - sq_q) * (0.5 * inv_a)};
}
} // namespace cubic_hpc
