# Constrained Geometric Compression & Neural Reconstruction Engine (`C11 / C++20`)

Zero-dependency **C11 / C++20** scientific signal-processing and constrained deep-learning inference engine for compressing multidimensional fields via implicit $O(N \log N)$ operators and reconstructing them with **hard mathematical consistency** to acquired measurements.

## 1. Mathematical Paradigm (Range-Nullspace Decomposition)

Every reconstruction $\hat{x} \in \mathbb{R}^N$ from compressed measurements $y = \mathcal{A} x \in \mathbb{R}^M$ ($M \ll N$) decomposes orthogonally into the deterministic **Range** component and the **Null-Space** ($\ker \mathcal{A}$) generative neural prior $f_\theta$:

$$\hat{x} = \mathcal{A}^{\dagger} y + \left(I - \mathcal{A}^{\dagger} \mathcal{A}\right) f_\theta(y)$$

By construction ($\mathcal{A} \mathcal{A}^\dagger = I_M$), $\mathcal{A} \hat{x} = y$ holds to machine precision ($\|\mathcal{A}\hat{x} - y\|_2 \sim 10^{-6}$) **independently of the neural weights** $\theta$, confining the neural network strictly to recovering frequencies/directions in $\ker(\mathcal{A})$.

For coarse quantization (`INT4` / `1-Bit CS`), equality is generalized to exact Euclidean projection onto the $\ell_\infty$ quantization consistency box $\|\mathcal{A}\hat{x} - \tilde{y}\|_\infty \le \Delta / 2$ or the half-space sign cone $s_i (\mathcal{A}\hat{x})_i \ge \varepsilon$.

---

## 2. Repository Structure & Milestones

```
constrained-geo-compression/
├── CMakeLists.txt                       # Static C11/C++20 engine + shared .so bridge + CTest suite
├── include/ & src/
│   ├── memory_arena.hpp                 # M1: 64B-aligned MemoryArena + O(1) RAII ArenaScope + TensorView
│   ├── space_filling_kernels.{h,c}      # M1: Morton (BMI2 PDEP/PEXT) & Hilbert 2D/3D (L1 LUT + 4x4x4 AVX2 Tiling)
│   ├── implicit_operators_kernels.{h,c} # M2: Radix-8 AVX2 FWHT, branchless Rademacher XOR, Fused Null-Space, Q16.16 DDA Radon (CG + Ram-Lak FBP)
│   ├── implicit_operators.hpp           # M2/S4: LinearOperator, SRHTOperator, RadonOperator, L_inf/1-bit & CBF projectors
│   ├── router_kernels.{h,c}             # M3: Single-pass AVX2 Hurst/Autocorrelation, Spectral Gini, 2D/3D Structure Tensor
│   ├── analytical_router.hpp            # M3/S4: Rule-based AnalyticalRouter + 32-byte packed HYPR packet header
│   ├── adaptive_pipeline.hpp            # M3/S3/S4: Template Encoder/Decoder (FP32/INT8/INT4/1-Bit + POCS/ADMM)
│   ├── neural_inference_kernels.{h,c}   # M4: AVX2/FMA Linear, Conv1D, Conv2D, ReLU kernels
│   └── constrained_solver.{hpp,cpp}     # M4/S3/S4/S5: Zero-copy mmap CNNW v1..v4 (1D/2D, Primal-Dual ADMM) + static/runtime dispatch
├── python/
│   ├── constrained_unrolled_net.py      # 1D, ADMM [v,u], and 2D-CNN unrolled PyTorch modules + CNNW binary exporter
│   └── train_unrolled.py                # ctypes C-AVX2 SRHT autograd.Function bridge + training for all 4 models
├── models/                              # Trained flat-binary weights (v1 SRHT, v2 ADMM, v1 INT4-QAT, v3 2D-Tomography)
├── tests/test_milestones.cpp            # Formal algebraic & numerical invariant suite (bijectivity, adjoint, nullspace, ADMM, INT4/1-Bit)
└── benchmarks/
    ├── 01_static_tomography/            # M5.1: 64x64 Shepp-Logan 2D Tomography (SRHT + Radon FBP/fp64-CG + 2D-CNN)
    ├── 02_drone_swarm_mapping/          # M5.2: 8-Drone 3D Homomorphic Radio Fusion + ADMM v2 + CBF Flight Corridor Safety
    └── 03_roofline_profiler/            # QA: Empirical DRAM Bandwidth / Peak AVX2 GFLOP/s Roofline Model Profiler
```

---

## 3. Low-Level HPC Optimizations Implemented

1. **Zero-Allocation Hot Path (`MemoryArena` + `mmap`)**: 64-byte cache-line aligned bump allocator with `O(1)` `ArenaScope` checkpoints (`0 B` heap allocations during encode/decode) and zero-copy `mmap` loading of flat binary `.bin` weights (`CNNW v1..v4`).
2. **Radix-8 In-Register AVX2 FWHT + L1 Blocking**: First 3 butterfly stages executed in-register via `_mm256_permute_ps` / `_mm256_permute2f128_ps`, with L1-resident cache blocking.
3. **3D `4x4x4` In-Register SIMD Hilbert Tiling & Hardware BMI2**: Eliminates cache-line scatter/gather on 3D Hilbert folding/unfolding; hardware `_pdep_u64` / `_pext_u64` for branchless Morton codes.
4. **Zero-Branch IEEE-754 Rademacher Sign Flip**: Vectorized Xorshift masked with `0x80000000` and applied via single-cycle `_mm256_xor_ps`.
5. **Null-Space Epilogue Fusion & Non-Temporal Streaming Stores**: Fuses $x_{\text{range}} + f_y - \mathcal{A}^\dagger(\mathcal{A} f_y)$ directly into the final inverse butterfly stage and writes final buffers with `_mm256_stream_ps` + `_mm_sfence()`.
6. **Strength-Reduced Fixed-Point `Q16.16` DDA Radon**: Pure integer addition + `>> 16` ray stepping (exact algebraic adjoint $\langle \mathcal{A}x, y\rangle = \langle x, \mathcal{A}^T y\rangle$ to `3.6e-9`), paired with both analytical **Ram-Lak FBP** and **`fp64`-accumulated Conjugate Gradient**.

---

## 4. Build, Verification & Training

```bash
# Configure & build (C11 / C++20, AVX2 + FMA + BMI2)
cmake -B build
cmake --build build -j2

# Run full QA invariant suite + all 3 benchmarks via CTest
ctest --test-dir build --output-on-failure

# Run individual benchmarks & Roofline profiler
./build/bench_tomography
./build/bench_drone_swarm
./build/bench_roofline

# (Optional) Re-train all 4 specialized neural priors via the C-AVX2 PyTorch autograd bridge
python3 python/train_unrolled.py
```
