# A Unified, Branchless SIMD/SIMT (AVX2 & CUDA) and Overflow-Safe Symmetry-Shift Framework for Cubic and Quartic Root-Finding

[![DOI](https://zenodo.org)](https://doi.org)
[![ORCID](https://shields.io)](https://orcid.org)
[![License: MIT](https://shields.io)](LICENSE)
[![C++17](https://shields.io)](cubic_avx2.hpp)
[![CUDA](https://shields.io)](benchmark_cuda.cu)

**Author:** Majd Ayman Bahlol  
**Affiliation:** Department of Informatics Engineering & Applied Computational Mathematics  
**Preprint (Zenodo / CERN):** [https://doi.org](https://doi.org)

---

## Overview

Real-time ray tracing of curved surfaces, 6-DOF robotic inverse kinematics (IK), and continuous collision detection (CCD) require solving millions of cubic and quartic equations per second in IEEE-754 floating-point arithmetic. Classical closed-form solvers (Cardano, Viète, and Ferrari) suffer from high-latency Special Function Unit (`acos`, `cos`) calls, branch divergence on SIMD/SIMT architectures, and catastrophic floating-point overflow on extreme scene scales ($10^{150}$).

This repository provides the complete, reproducible C++17, x86\_64 AVX2/FMA, NVIDIA CUDA SIMT, and 128-bit quadruple-precision (`__float128`) validation codebase accompanying our research paper:

1. **Scale-Invariant Preprocessing (`Stage 0`):** Guarantees IEEE-754 overflow/underflow immunity across coefficient scales $S \in [10^{-150}, 10^{150}]$.
2. **Octa-Stream 64-Wide Bitwise-AND Fused-Denominator AVX2 Kernel:** Replaces branch/blend instructions with 1-cycle bitwise gates, matching the 16-YMM register architectural limit (`12,259.03 MQueries/s`).
3. **Branchless 4-Wide AVX2 Double Kernel:** Extracts all three roots simultaneously in full 64-bit precision ($\varepsilon_{\text{rel}} < 10^{-15}$).
4. **SFU-Free SIMT CUDA Kernels & Octo-Montgomery Batch Inversion:** Saturates both global GDDR6 VRAM bandwidth (`14,850.00 MQueries/s`) and in-register compute rooflines on an NVIDIA Tesla T4 (`sm_75`) at up to **`813,413.09 MQueries/s` (`1.23 ps/query`)**.
5. **Overflow-Safe Quartic Solver:** Extends the bounded binary smart-shift ($s \in \{0, 1\}$) and third-order FMA Halley refinement to degree-4 polynomials with consistent cubic-to-quadratic Horner deflation.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `cubic_avx2.hpp` | Header-only library implementing the **64-Wide Octa-Stream AVX2** (`fp32`) and **Branchless 4-Wide AVX2 Double** (`fp64`) cubic solvers. |
| `quartic_solver.hpp` | Header-only scale-normalized **Quartic Smart-Shift Solver** with consistent cubic deflation (`fp64`). |
| `benchmark_cpu.cpp` | Multi-threaded OpenMP + AVX2 register-resident throughput benchmark. |
| `benchmark_cuda.cu` | NVIDIA CUDA SIMT benchmark suite featuring **Branchless All-3-Roots (`fp32`)**, **14-FMA Monic (`fp32`)**, **End-to-End VRAM-Bound (`fp32`)**, and **5-FMA Octo-Montgomery (`FP16x2`)** kernels. |
| `validate_accuracy.cpp` | Statistical forward relative error and backward residual validator against 128-bit quadruple precision (`__float128`) across $10^6$ random, extreme-scale ($10^{150}$), and triple-root $(x-2)^3=0$ polynomials. |

---

## Empirical Performance Summary

Evaluated on x86\_64 (`GCC 13.2`) and an **NVIDIA Tesla T4 GPU** (`sm_75`, `nvcc -O3 -arch=sm_75` without `-use_fast_math`):

| Solver Architecture & Execution Regime | Degree | Throughput (`MQueries/s`) | Overflow Domain | Median $\varepsilon_{\text{rel}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **GPU Tesla T4:** Octo-Montgomery 5-FMA (`FP16x2`) | 3 | **813,413.09** (`1.23 ps`) | Bounded ($\lvert dn \rvert < 4$) | $8.5 \times 10^{-4}$ |
| **GPU Tesla T4:** Monic 14-FMA ILP-8 (`fp32`) | 3 | **94,958.13** (`10.53 ps`) | Normalized ($10^{38}$) | $4.2 \times 10^{-6}$ |
| **GPU Tesla T4:** Branchless All-3-Roots (`fp32`) | 3 | **27,829.72** | Normalized ($10^{38}$) | $1.1 \times 10^{-6}$ |
| **GPU Tesla T4:** End-to-End VRAM-Bound (`fp32`) | 3 | **14,850.00** (`92.8%` Bus) | Normalized ($10^{38}$) | $4.2 \times 10^{-6}$ |
| **CPU AVX2:** Monic-Scaled 64-Wide Apex (`fp32`) | 3 | **12,259.03** (`0.0816 ns`) | Normalized ($10^{38}$) | $4.2 \times 10^{-6}$ |
| **CPU AVX2:** Bitwise-AND Octa-Stream 64-Wide (`fp32`) | 3 | **9,572.93–10,631.40** | Normalized ($10^{38}$) | $4.2 \times 10^{-6}$ |
| **CPU AVX2:** Branchless 4-Wide Double (All 3 Roots) | 3 | **18.41** | Immune ($10^{150}$) | $< 10^{-15}$ |
| **CPU Scalar:** Overflow-Safe Quartic Solver (`fp64`) | 4 | **2.13** | Immune ($10^{150}$) | $< 10^{-15}$ |

---

## Build & Reproduction Instructions

### 1. CPU AVX2 Throughput Benchmark
```bash
g++ -O3 -std=c++17 -march=native -mavx2 -mfma -fopenmp benchmark_cpu.cpp -o benchmark_cpu
./benchmark_cpu
```

### 2. 128-Bit Quadruple-Precision Accuracy Validator
```bash
g++ -O3 -std=c++17 -march=native -mavx2 -mfma validate_accuracy.cpp -lquadmath -o validate_accuracy
./validate_accuracy
```

### 3. NVIDIA CUDA SIMT GPU Benchmark
```bash
nvcc -O3 -arch=sm_75 benchmark_cuda.cu -o benchmark_cuda
./benchmark_cuda
```

---

## Citation

If you use this framework or source code in your research, graphics engine, or robotics pipeline, please cite:

```bibtex
@misc{bahlol2026branchless,
  author       = {Bahlol, Majd Ayman},
  title        = {{A Unified, Branchless SIMD/SIMT (AVX2 \& CUDA) and Overflow-Safe Symmetry-Shift Framework for Cubic and Quartic Root-Finding in Robotics, Ray Tracing, and Physics Engines}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24963333},
  url          = {https://doi.org}
}
```
