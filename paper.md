---
title: 'cubic_hpc: A Unified, Branchless SIMD/SIMT (AVX2 & CUDA) and Overflow-Safe Symmetry-Shift Framework for Cubic and Quartic Root-Finding'
tags:
  - C++17
  - AVX2
  - CUDA
  - SIMD
  - SIMT
  - polynomial root-finding
  - ray tracing
  - robotics inverse kinematics
  - continuous collision detection
authors:
  - name: Majd Ayman Bahlol
    orcid: 0009-0003-3909-6740
    corresponding: true
    affiliation: 1
affiliations:
 - name: Department of Informatics Engineering & Applied Computational Mathematics
   index: 1
date: 8 December 2026
bibliography: paper.bib
---

# Summary

Real-time ray tracing of curved surfaces, 6-DOF robotic inverse kinematics (IK), and continuous collision detection (CCD) require solving millions of cubic and quartic equations per second in IEEE-754 floating-point arithmetic. Classical closed-form solvers (Cardano, Viète, and Ferrari) rely on high-latency Special Function Unit (`acos`, `cos`) calls [@Nickalls1993; @Press2007], data-dependent branching that causes SIMD lane and SIMT warp divergence [@Yuksel2022], and intermediate resolvents that overflow IEEE-754 precision on extreme scene scales ($10^{150}$).

`cubic_hpc` is a header-only, trigonometry-free C++17, x86\_64 AVX2/FMA, and NVIDIA CUDA SIMT software library implementing a unified, scale-normalized, branchless root-finding framework for degree-3 and degree-4 polynomials.

# Statement of Need

High-throughput geometric computing pipelines face three recurring bottlenecks in existing open-source polynomial solvers:

1. **SFU Latency and Control-Flow Divergence:** Transcendental trigonometric formulas and iterative bracketing routines [@Blinn2007; @Yuksel2022] stall vector pipelines when lanes follow divergent bracket subdivisions.
2. **Floating-Point Overflow and Underflow:** Direct discriminant and resolvent evaluations overflow `fp64` whenever coordinate magnitudes exceed $10^{75}$ [@Higham2002].
3. **Deflation Cancellation:** Extracting a dominant root first and deflating to lower degrees degrades accuracy on clustered or widely separated roots [@Wilkinson1963].

`cubic_hpc` resolves all three limitations without external dependencies, providing:

* **Stage 0 Scale-Invariant Preprocessing:** Normalizes input coefficients by $S = \max_i |a_i|$ to guarantee overflow/underflow immunity across $S \in [10^{-150}, 10^{150}]$.
* **Octa-Stream 64-Wide Bitwise-AND Fused-Denominator AVX2 Kernel:** Uses 1-cycle bitwise masking, hardware reciprocals (`rcp`), and single-step FMA Halley refinement within the 16-YMM register limit, achieving up to $12,259.03\text{ MQueries/s}$ ($0.0816\text{ ns/query}$) on x86\_64 CPUs.
* **Branchless 4-Wide AVX2 Double Kernel:** Extracts all three real/complex roots simultaneously in full 64-bit precision ($\varepsilon_{\text{rel}} < 10^{-15}$).
* **SFU-Free SIMT CUDA & Octo-Montgomery Kernels:** Implements algebraic depressed/monic reductions and 8-stream Montgomery batch inversion [@Montgomery1987], sustaining $14,850.00\text{ MQueries/s}$ ($92.8\%$ of the $320\text{ GB/s}$ GDDR6 VRAM bus) and up to $813,413.09\text{ MQueries/s}$ ($1.23\text{ ps/query}$) on an NVIDIA Tesla T4 GPU (`sm_75`).
* **Overflow-Safe Quartic Solver:** Extends the bounded binary smart-shift ($s \in \{0, 1\}$) and third-order FMA Halley update to quartic equations with consistent cubic-to-quadratic Horner deflation [@HerbisonEvans1995].

# Validation and Reproducibility

The repository includes an automated 128-bit quadruple-precision (`__float128`) statistical validator (`validate_accuracy.cpp`) verified across $10^6$ random, extreme-scale ($10^{150}$), and triple-root $(x-2)^3=0$ test cases, alongside reproducible CPU OpenMP/AVX2 (`benchmark_cpu.cpp`) and NVIDIA CUDA (`benchmark_cuda.cu`) throughput benchmarks. The complete theoretical derivations and empirical analysis are archived in [@Bahlol2026].

# References
