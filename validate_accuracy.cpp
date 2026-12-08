#include <iostream>
#include <iomanip>
#include <random>
#include <cmath>
#include <algorithm>
#include <quadmath.h>
#include "cubic_avx2.hpp"

int main() {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);
    double max_forward_rel_err = 0.0, max_backward_residual = 0.0;

    // 1. Random Well-Separated & Extreme-Scale [10^-150, 10^150] Validation (1,000,000 Cubics)
    const double scales[3] = {1e-150, 1.0, 1e150};
    for (size_t i = 0; i < 250000; ++i) {
        double a[4], b[4], c[4], d[4], r1[4], r2r[4], r2i[4], r3r[4], r3i[4], r_true[4];
        double S = scales[i % 3];
        for (int k = 0; k < 4; ++k) {
            r_true[k] = dist(rng);
            double r2 = dist(rng), r3 = dist(rng);
            a[k] = 1.0 * S;
            b[k] = -(r_true[k] + r2 + r3) * S;
            c[k] = (r_true[k] * r2 + r_true[k] * r3 + r2 * r3) * S;
            d[k] = -(r_true[k] * r2 * r3) * S;
        }
        cubic_hpc::solve_cubic_avx2_4x(a, b, c, d, r1, r2r, r2i, r3r, r3i);
        for (int k = 0; k < 4; ++k) {
            double d1 = std::abs(r1[k] - r_true[k]);
            double d2 = (r2i[k] == 0.0) ? std::abs(r2r[k] - r_true[k]) : 1e300;
            double d3 = (r3i[k] == 0.0) ? std::abs(r3r[k] - r_true[k]) : 1e300;
            double fwd_err = std::min({d1, d2, d3}) / std::max(std::abs(r_true[k]), 1e-30);
            if (fwd_err > max_forward_rel_err) max_forward_rel_err = fwd_err;

            __float128 qa = a[k] / S, qb = b[k] / S, qc = c[k] / S, qd = d[k] / S, qx = r1[k];
            double bwd_res = static_cast<double>(fabsq(((qa * qx + qb) * qx + qc) * qx + qd));
            if (bwd_res > max_backward_residual) max_backward_residual = bwd_res;
        }
    }

    // 2. Degenerate Triple-Root Multiplicity Stress Test: (x - 2)^3 = 0
    double at[4] = {1, 1, 1, 1}, bt[4] = {-6, -6, -6, -6}, ct[4] = {12, 12, 12, 12}, dt[4] = {-8, -8, -8, -8};
    double tr1[4], tr2r[4], tr2i[4], tr3r[4], tr3i[4];
    cubic_hpc::solve_cubic_avx2_4x(at, bt, ct, dt, tr1, tr2r, tr2i, tr3r, tr3i);
    double triple_err = std::abs(tr1[0] - 2.0) / 2.0;

    std::cout << std::scientific << std::setprecision(3);
    std::cout << "1M Random/Extreme Cubics | Max Forward Rel Error: " << max_forward_rel_err
              << " | Max Backward Residual: " << max_backward_residual << "\n";
    std::cout << "Triple-Root (x-2)^3=0    | Forward Rel Error:     " << triple_err << "\n";
    return 0;
}
