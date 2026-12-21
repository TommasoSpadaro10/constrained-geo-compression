#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cassert>
#include <random>
#include <chrono>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <immintrin.h>

#include "memory_arena.hpp"
#include "activation_kernels.h"
#include "router_kernels.h"
#include "space_filling_kernels.h"
#include "implicit_operators_kernels.h"
#include "implicit_operators.hpp"
#include "neuron.hpp"
#include "adaptive_pipeline.hpp"
#include "analytical_router.hpp"
#include "neural_inference_kernels.h"
#include "constrained_solver.hpp"

static void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

/* 0. Test Neural Inference Micro-Kernels AVX2 vs Scalar (Milestone 4) */
static void test_neural_inference() {
    nn::MemoryArena arena(1024 * 1024, 32);
    nn::ArenaScope scope(arena);

    const size_t in_features = 32;
    const size_t out_features = 16;

    auto in_span  = arena.allocate_span<float>(in_features, 32);
    auto w_span   = arena.allocate_span<float>(out_features * in_features, 32);
    auto b_span   = arena.allocate_span<float>(out_features, 32);
    auto out_span = arena.allocate_span<float>(out_features, 32);

    for (size_t j = 0; j < in_features; ++j) {
        in_span[j] = 1.0f;
    }
    for (size_t i = 0; i < out_features * in_features; ++i) {
        w_span[i] = 0.1f;
    }
    for (size_t i = 0; i < out_features; ++i) {
        b_span[i] = 0.5f;
        out_span[i] = 0.0f;
    }

    linear_forward_avx2(in_span.data(), w_span.data(), b_span.data(), out_span.data(), in_features, out_features);
    relu_epilogue_avx2(out_span.data(), out_features);

    float max_diff = 0.0f;
    for (size_t i = 0; i < out_features; ++i) {
        float acc = 0.0f;
        for (size_t j = 0; j < in_features; ++j) {
            acc += w_span[i * in_features + j] * in_span[j];
        }
        acc += b_span[i];
        float expected = (acc > 0.0f) ? acc : 0.0f;
        float diff = std::abs(out_span[i] - expected);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    check_true(max_diff < 1e-5f, "Neural Inference Linear AVX2 vs Scalar");

    // Edge case: in_features < 8 & length < 8 (regression test for unsigned underflow bug)
    {
        float in_s[5] = {1.f, -2.f, 3.f, -4.f, 5.f};
        float w_s[10] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, -1.f, 1.f, -1.f, 1.f, -1.f};
        float b_s[2]  = {0.25f, -0.5f};
        float out_s[2] = {0.f, 0.f};
        linear_forward_avx2(in_s, w_s, b_s, out_s, 5, 2);
        relu_epilogue_avx2(out_s, 2);
        check_true(std::abs(out_s[0] - 1.75f) < 1e-5f && out_s[1] == 0.0f, "Linear/ReLU small tail (<8) safe");
    }

    // Conv1D AVX2 vs Scalar Reference (centered padding)
    {
        const size_t ic = 2, oc = 3, k = 3, len = 37;
        auto x = arena.allocate_span<float>(ic * len, 64);
        auto w = arena.allocate_span<float>(oc * ic * k, 64);
        auto b = arena.allocate_span<float>(oc, 64);
        auto y_avx = arena.allocate_span<float>(oc * len, 64);
        auto y_ref = arena.allocate_span<float>(oc * len, 64);
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> d(-1.f, 1.f);
        for (auto& v : x) v = d(rng);
        for (auto& v : w) v = d(rng);
        for (auto& v : b) v = d(rng);
        conv1d_forward_avx2(x.data(), w.data(), b.data(), y_avx.data(), ic, oc, k, len);
        const ptrdiff_t pad = static_cast<ptrdiff_t>(k / 2);
        float c1_err = 0.0f;
        for (size_t o = 0; o < oc; ++o) {
            for (size_t i = 0; i < len; ++i) {
                float acc = b[o];
                for (size_t c = 0; c < ic; ++c) {
                    for (size_t kk = 0; kk < k; ++kk) {
                        ptrdiff_t idx = static_cast<ptrdiff_t>(i) + static_cast<ptrdiff_t>(kk) - pad;
                        if (idx >= 0 && idx < static_cast<ptrdiff_t>(len)) {
                            acc += x[c * len + idx] * w[(o * ic + c) * k + kk];
                        }
                    }
                }
                y_ref[o * len + i] = acc;
                c1_err = std::max(c1_err, std::abs(y_avx[o * len + i] - acc));
            }
        }
        check_true(c1_err < 1e-5f, "Conv1D AVX2 matches scalar reference (centered padding)");
    }

    // Conv2D AVX2 vs Scalar Reference (centered padding)
    {
        const size_t ic = 2, oc = 2, kh = 3, kw = 3, H = 11, W = 13;
        auto x = arena.allocate_span<float>(ic * H * W, 64);
        auto w = arena.allocate_span<float>(oc * ic * kh * kw, 64);
        auto b = arena.allocate_span<float>(oc, 64);
        auto y_avx = arena.allocate_span<float>(oc * H * W, 64);
        std::mt19937 rng(456);
        std::uniform_real_distribution<float> d(-1.f, 1.f);
        for (auto& v : x) v = d(rng);
        for (auto& v : w) v = d(rng);
        for (auto& v : b) v = d(rng);
        conv2d_forward_avx2(x.data(), w.data(), b.data(), y_avx.data(), ic, oc, kh, kw, H, W);
        float c2_err = 0.0f;
        for (size_t o = 0; o < oc; ++o) {
            for (size_t r = 0; r < H; ++r) {
                for (size_t col = 0; col < W; ++col) {
                    float acc = b[o];
                    for (size_t c = 0; c < ic; ++c) {
                        for (size_t kr = 0; kr < kh; ++kr) {
                            for (size_t kc = 0; kc < kw; ++kc) {
                                ptrdiff_t rr = static_cast<ptrdiff_t>(r) + static_cast<ptrdiff_t>(kr) - 1;
                                ptrdiff_t cc = static_cast<ptrdiff_t>(col) + static_cast<ptrdiff_t>(kc) - 1;
                                if (rr >= 0 && rr < static_cast<ptrdiff_t>(H) && cc >= 0 && cc < static_cast<ptrdiff_t>(W)) {
                                    acc += x[c * H * W + rr * W + cc] * w[((o * ic + c) * kh + kr) * kw + kc];
                                }
                            }
                        }
                    }
                    c2_err = std::max(c2_err, std::abs(y_avx[o * H * W + r * W + col] - acc));
                }
            }
        }
        check_true(c2_err < 1e-5f, "Conv2D AVX2 matches scalar reference (centered padding)");
    }

    std::cout << "[PASS] Milestone 4 - Neural Inference Linear/Conv1D/Conv2D AVX2 vs Scalar (max_diff=" << std::scientific << max_diff << std::fixed << ")\n";
}

/* 1. Test MemoryArena & TensorView */
static void test_memory_arena() {
    nn::MemoryArena arena(1024 * 1024, 64);
    auto p1 = arena.allocate<float>(128, 32);
    auto p2 = arena.allocate<float>(256, 64);
    check_true((reinterpret_cast<uintptr_t>(p1) & 31u) == 0u, "MemoryArena 32-byte alignment");
    check_true((reinterpret_cast<uintptr_t>(p2) & 63u) == 0u, "MemoryArena 64-byte alignment");

    size_t used_before = arena.used();
    {
        nn::ArenaScope scope(arena);
        nn::TensorView<float> tv(arena.allocate<float>(16 * 16 * 16, 64), 16, 16, 16);
        check_true(tv.is_aligned(64), "TensorView 64-byte alignment");
        tv(3, 5, 7) = 42.5f;
        check_true(tv(3, 5, 7) == 42.5f, "TensorView 3D indexing");
    }
    check_true(arena.used() == used_before, "ArenaScope deterministic restore");
    std::cout << "[PASS] Milestone 1 - MemoryArena (32/64B aligned) & TensorView\n";
}

/* 2. Test Biiettività Bit a Bit Morton & Hilbert 2D/3D (Scalar vs BMI2 / L1 LUT) */
static void test_space_filling_bijectivity() {
    /* Morton 2D */
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            uint32_t c_scalar = morton2d_encode_scalar(x, y);
            uint32_t c_bmi2   = morton2d_encode_bmi2(x, y);
            check_true(c_scalar == c_bmi2, "Morton2D encode scalar == BMI2");
            uint32_t dx1, dy1, dx2, dy2;
            morton2d_decode_scalar(c_scalar, &dx1, &dy1);
            morton2d_decode_bmi2(c_bmi2, &dx2, &dy2);
            check_true(dx1 == x && dy1 == y, "Morton2D decode scalar bijectivity");
            check_true(dx2 == x && dy2 == y, "Morton2D decode BMI2 bijectivity");
        }
    }

    /* Morton 3D */
    for (uint32_t z = 0; z < 32; ++z) {
        for (uint32_t y = 0; y < 32; ++y) {
            for (uint32_t x = 0; x < 32; ++x) {
                uint64_t c_scalar = morton3d_encode_scalar(x, y, z);
                uint64_t c_bmi2   = morton3d_encode_bmi2(x, y, z);
                check_true(c_scalar == c_bmi2, "Morton3D encode scalar == BMI2");
                uint32_t dx1, dy1, dz1, dx2, dy2, dz2;
                morton3d_decode_scalar(c_scalar, &dx1, &dy1, &dz1);
                morton3d_decode_bmi2(c_bmi2, &dx2, &dy2, &dz2);
                check_true(dx1 == x && dy1 == y && dz1 == z, "Morton3D decode scalar bijectivity");
                check_true(dx2 == x && dy2 == y && dz2 == z, "Morton3D decode BMI2 bijectivity");
            }
        }
    }

    /* Hilbert 2D */
    const uint32_t bits2d = 6; /* 64x64 */
    const uint32_t dim2d  = 1u << bits2d;
    std::vector<uint8_t> seen2d(dim2d * dim2d, 0);
    for (uint32_t y = 0; y < dim2d; ++y) {
        for (uint32_t x = 0; x < dim2d; ++x) {
            uint32_t d_scalar = hilbert2d_xy2d_scalar(bits2d, x, y);
            uint32_t d_lut    = hilbert2d_xy2d_lut(bits2d, x, y);
            check_true(d_scalar == d_lut, "Hilbert2D encode scalar == LUT");
            check_true(d_lut < dim2d * dim2d && seen2d[d_lut] == 0, "Hilbert2D surjectivity");
            seen2d[d_lut] = 1;
            uint32_t rx1, ry1, rx2, ry2;
            hilbert2d_d2xy_scalar(bits2d, d_scalar, &rx1, &ry1);
            hilbert2d_d2xy_lut(bits2d, d_lut, &rx2, &ry2);
            check_true(rx1 == x && ry1 == y && rx2 == x && ry2 == y, "Hilbert2D decode bijectivity");
        }
    }

    /* Hilbert 3D + continuità geometrica (distanza L1 = 1 tra punti consecutivi) */
    const uint32_t bits3d = 5; /* 32x32x32 = 32768 */
    const uint32_t dim3d  = 1u << bits3d;
    const size_t total3d  = (size_t)dim3d * dim3d * dim3d;
    std::vector<uint8_t> seen3d(total3d, 0);
    uint32_t prev_x = 0, prev_y = 0, prev_z = 0;
    for (size_t h = 0; h < total3d; ++h) {
        uint32_t x1, y1, z1, x2, y2, z2;
        hilbert3d_d2xyz_scalar(bits3d, (uint64_t)h, &x1, &y1, &z1);
        hilbert3d_d2xyz_lut(bits3d, (uint64_t)h, &x2, &y2, &z2);
        check_true(x1 == x2 && y1 == y2 && z1 == z2, "Hilbert3D decode scalar == 512B L1 LUT");

        uint64_t h_sc  = hilbert3d_xyz2d_scalar(bits3d, x1, y1, z1);
        uint64_t h_lut = hilbert3d_xyz2d_lut(bits3d, x1, y1, z1);
        check_true(h_sc == h && h_lut == h, "Hilbert3D encode scalar == 512B L1 LUT == h");

        size_t flat = ((size_t)z1 * dim3d + y1) * dim3d + x1;
        check_true(seen3d[flat] == 0, "Hilbert3D bijectivity unique coordinates");
        seen3d[flat] = 1;

        if (h > 0) {
            int dist = std::abs((int)x1 - (int)prev_x)
                     + std::abs((int)y1 - (int)prev_y)
                     + std::abs((int)z1 - (int)prev_z);
            check_true(dist == 1, "Hilbert3D locality: Manhattan step == 1");
        }
        prev_x = x1; prev_y = y1; prev_z = z1;
    }
    std::cout << "[PASS] Milestone 1 - Bit-for-Bit Bijectivity Morton/Hilbert 2D & 3D (Scalar vs BMI2/L1-LUT)\n";
}

/* 3. Test Tiling 3D 4x4x4 AVX2 e Benchmark Throughput (GB/s) vs memcpy */
static void test_folding_tiling_and_benchmark() {
    const uint32_t bits = 6; /* 64x64x64 = 262,144 float (1 MB) */
    const uint32_t dim  = 1u << bits;
    const size_t n      = (size_t)dim * dim * dim;

    nn::MemoryArena arena(16 * 1024 * 1024, 64);
    nn::ArenaScope scope(arena);
    auto src         = arena.allocate_span<float>(n, 64);
    auto folded_sc   = arena.allocate_span<float>(n, 64);
    auto folded_opt  = arena.allocate_span<float>(n, 64);
    auto unfolded_sc = arena.allocate_span<float>(n, 64);
    auto unfolded_opt= arena.allocate_span<float>(n, 64);

    for (size_t i = 0; i < n; ++i) {
        src[i] = static_cast<float>(i) * 0.25f - 10.0f;
    }

    /* Morton 3D Fold/Unfold */
    morton3d_fold_scalar(src.data(), folded_sc.data(), dim);
    morton3d_fold_bmi2(src.data(), folded_opt.data(), dim);
    check_true(std::memcmp(folded_sc.data(), folded_opt.data(), n * sizeof(float)) == 0,
               "Morton3D fold scalar == BMI2 4x4x4 tiled");

    morton3d_unfold_scalar(folded_sc.data(), unfolded_sc.data(), dim);
    morton3d_unfold_bmi2(folded_opt.data(), unfolded_opt.data(), dim);
    check_true(std::memcmp(src.data(), unfolded_sc.data(), n * sizeof(float)) == 0,
               "Morton3D unfold scalar exact recovery");
    check_true(std::memcmp(src.data(), unfolded_opt.data(), n * sizeof(float)) == 0,
               "Morton3D unfold BMI2 exact recovery");

    /* Hilbert 3D Fold/Unfold Tiled 4x4x4 AVX2 */
    hilbert3d_fold_scalar(src.data(), folded_sc.data(), bits);
    hilbert3d_fold_tiled_avx2(src.data(), folded_opt.data(), bits);
    check_true(std::memcmp(folded_sc.data(), folded_opt.data(), n * sizeof(float)) == 0,
               "Hilbert3D fold scalar == 4x4x4 In-Register AVX2 Tiled");

    hilbert3d_unfold_scalar(folded_sc.data(), unfolded_sc.data(), bits);
    hilbert3d_unfold_tiled_avx2(folded_opt.data(), unfolded_opt.data(), bits);
    check_true(std::memcmp(src.data(), unfolded_sc.data(), n * sizeof(float)) == 0,
               "Hilbert3D unfold scalar exact recovery");
    check_true(std::memcmp(src.data(), unfolded_opt.data(), n * sizeof(float)) == 0,
               "Hilbert3D unfold 4x4x4 AVX2 Tiled exact recovery");

    /* Benchmark Throughput GB/s contro memcpy e stream_copy_avx2 */
    const int iters = 40;
    const double bytes_moved = 2.0 * static_cast<double>(n * sizeof(float)) * iters;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        stream_copy_avx2(src.data(), folded_opt.data(), n);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        morton3d_fold_bmi2(src.data(), folded_opt.data(), dim);
    }
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        hilbert3d_fold_tiled_avx2(src.data(), folded_opt.data(), bits);
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    double gbs_memcpy  = (bytes_moved / 1e9) / std::chrono::duration<double>(t1 - t0).count();
    double gbs_morton  = (bytes_moved / 1e9) / std::chrono::duration<double>(t2 - t1).count();
    double gbs_hilbert = (bytes_moved / 1e9) / std::chrono::duration<double>(t3 - t2).count();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[PASS] Milestone 1 - 3D Tiling 4x4x4 AVX2 verified | Throughput: "
              << "StreamCopy=" << gbs_memcpy << " GB/s, "
              << "Morton3D_BMI2=" << gbs_morton << " GB/s, "
              << "Hilbert3D_Tiled_AVX2=" << gbs_hilbert << " GB/s\n";
}

/* 4. Test Milestone 2: Rademacher Zero-Branch, FWHT Radix-8 L1-Blocked, Dot-Product Test, AA^+y = y */
static void test_implicit_operators_and_nullspace() {
    const size_t n = 16384; /* > 8192 per testare sia Radix-8 in L1 che gli stage extra-L1 */
    const size_t m = 4096;  /* Compressione 4x */
    const uint64_t seed = 0x123456789ABCDEF0ULL;

    nn::MemoryArena arena(32 * 1024 * 1024, 64);
    nn::ArenaScope scope(arena);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    auto x = arena.allocate_span<float>(n, 64);
    auto y = arena.allocate_span<float>(m, 64);
    for (size_t i = 0; i < n; ++i) x[i] = dist(rng);
    for (size_t i = 0; i < m; ++i) y[i] = dist(rng);

    /* 4.1 Rademacher Flip Scalar vs AVX2 IEEE 754 bit-exact */
    auto rad_sc  = arena.allocate_span<float>(n, 64);
    auto rad_avx = arena.allocate_span<float>(n, 64);
    rademacher_flip_scalar(x.data(), rad_sc.data(), n, seed);
    rademacher_flip_avx2(x.data(), rad_avx.data(), n, seed);
    check_true(std::memcmp(rad_sc.data(), rad_avx.data(), n * sizeof(float)) == 0,
               "Rademacher zero-branch IEEE 754 scalar == AVX2 bit-exact");

    /* Involution property: D(D(x)) == x */
    rademacher_flip_avx2(rad_avx.data(), rad_sc.data(), n, seed);
    check_true(std::memcmp(x.data(), rad_sc.data(), n * sizeof(float)) == 0,
               "Rademacher involution D*D = I bit-exact");

    /* 4.2 FWHT Scalar vs Radix-8 L1-Blocked AVX2 */
    std::memcpy(rad_sc.data(), x.data(), n * sizeof(float));
    std::memcpy(rad_avx.data(), x.data(), n * sizeof(float));
    fwht_inplace_scalar(rad_sc.data(), n);
    fwht_inplace_radix8_avx2(rad_avx.data(), n);
    float max_diff_fwht = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_diff_fwht = std::max(max_diff_fwht, std::fabs(rad_sc[i] - rad_avx[i]));
    }
    check_true(max_diff_fwht < 1e-4f, "FWHT Scalar vs Radix-8 L1-Blocked AVX2 equivalence");

    /* 4.3 Dot-Product Test per SRHTOperator: <A x, y> == <x, A^T y> */
    nn::SRHTOperator srht(n, m, seed, true);
    auto ax  = arena.allocate_span<float>(m, 64);
    auto aty = arena.allocate_span<float>(n, 64);
    srht.forward(x, ax, arena);
    srht.adjoint(y, aty, arena);

    double dot_lhs = 0.0, dot_rhs = 0.0;
    for (size_t i = 0; i < m; ++i) dot_lhs += static_cast<double>(ax[i]) * y[i];
    for (size_t i = 0; i < n; ++i) dot_rhs += static_cast<double>(x[i]) * aty[i];
    double rel_err_srht = std::fabs(dot_lhs - dot_rhs) / (std::fabs(dot_lhs) + 1e-12);
    check_true(rel_err_srht < 1e-5, "SRHTOperator Dot-Product Test <Ax, y> == <x, A^T y>");

    /* 4.4 Verifica identità A * A^+ * y == y */
    auto x_range = arena.allocate_span<float>(n, 64);
    auto y_rec   = arena.allocate_span<float>(m, 64);
    srht.pinv(y, x_range, arena);
    srht.forward(x_range, y_rec, arena);
    float max_err_pinv = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        max_err_pinv = std::max(max_err_pinv, std::fabs(y[i] - y_rec[i]));
    }
    check_true(max_err_pinv < 1e-4f, "SRHTOperator Moore-Penrose identity A * A^+ * y == y");

    /* 4.5 Verifica Epilogue Fusion nel Layer di Null-Space & Idempotenza:
     * P_null(v) = (I - A^+ A) v => P_null(P_null(v)) == P_null(v)
     * e per x = A^+ y + (I - A^+ A) f_theta(y), vale A * x == y a precisione di macchina! */
    auto f_y       = arena.allocate_span<float>(n, 64);
    auto x_fused   = arena.allocate_span<float>(n, 64);
    auto x_scalar  = arena.allocate_span<float>(n, 64);
    auto zero_vec  = arena.allocate_span<float>(n, 64);
    auto p1        = arena.allocate_span<float>(n, 64);
    auto p2        = arena.allocate_span<float>(n, 64);
    std::memset(zero_vec.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) f_y[i] = dist(rng);

    /* Idempotenza del proiettore nel Null-Space: P(P(f_y)) == P(f_y) */
    srht.compose_range_nullspace(zero_vec, f_y, p1, arena);
    srht.compose_range_nullspace(zero_vec, p1, p2, arena);
    float max_err_idem = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_err_idem = std::max(max_err_idem, std::fabs(p1[i] - p2[i]));
    }
    check_true(max_err_idem < 1e-4f, "Null-Space Projector idempotence P^2 == P");

    /* Equivalenza Epilogue Fusion AVX2 vs Scalar e consistenza esatta A * x == y */
    nn::SRHTOperator srht_scalar(n, m, seed, false);
    srht_scalar.compose_range_nullspace(x_range, f_y, x_scalar, arena);
    srht.compose_range_nullspace(x_range, f_y, x_fused, arena);

    float max_err_fused_vs_scalar = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_err_fused_vs_scalar = std::max(max_err_fused_vs_scalar, std::fabs(x_scalar[i] - x_fused[i]));
    }
    check_true(max_err_fused_vs_scalar < 1e-4f, "Epilogue Fusion AVX2 == Scalar Null-Space composition");

    srht.forward(x_fused, y_rec, arena);
    float max_err_consistency = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        max_err_consistency = std::max(max_err_consistency, std::fabs(y[i] - y_rec[i]));
    }
    check_true(max_err_consistency < 1e-4f, "Range-Nullspace exact data consistency A * x == y");

    std::cout << std::scientific << std::setprecision(2);
    std::cout << "[PASS] Milestone 2 - SRHT Dot-Product rel_err=" << rel_err_srht
              << ", ||AA^+y - y||_inf=" << max_err_pinv
              << ", ||Ax_recon - y||_inf=" << max_err_consistency << "\n";
}

/* 6. Test Hard Constraint Invariance (Milestone 4: ConstrainedSolver + mmap weights + random weights) */
static void test_hard_constraint_invariance() {
    const size_t N = 512;
    const size_t M = 128;
    nn::MemoryArena arena(4 * 1024 * 1024, 64);
    const size_t used_before = arena.used();

    {
        nn::ArenaScope scope(arena);
        nn::SRHTOperator srht(N, M, 0x123456789ABCDEF0ULL, true);

        auto x_true = arena.allocate_span<float>(N, 64);
        auto y      = arena.allocate_span<float>(M, 64);
        auto x_hat  = arena.allocate_span<float>(N, 64);
        auto Ax_hat = arena.allocate_span<float>(M, 64);

        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < N; ++i) x_true[i] = dist(rng);

        srht.forward(x_true, y, arena);

        // A) Test with mmap-loaded weights from disk (models/ first, legacy weights/ fallback, random fallback on clean clone)
        auto load_primary_weights = []() -> nn::UnrolledWeights {
            const char* candidates[] = {
                "models/unrolled_weights.bin",
                "../models/unrolled_weights.bin",
                "weights/unrolled_weights.bin",
                "../weights/unrolled_weights.bin"
            };
            for (const char* path : candidates) {
                if (std::ifstream(path).good()) {
                    return nn::UnrolledWeights::load_mmap(path);
                }
            }
            return nn::UnrolledWeights::make_random(3, 16, 3, 42, 0.1f);
        };
        nn::UnrolledWeights w_mmap = load_primary_weights();
        nn::ConstrainedSolver solver_mmap(w_mmap);
        solver_mmap.solve(srht, y, x_hat, arena);
        srht.forward(x_hat, Ax_hat, arena);

        double err_l2_mmap = 0.0;
        for (size_t i = 0; i < M; ++i) {
            double d = static_cast<double>(Ax_hat[i]) - static_cast<double>(y[i]);
            err_l2_mmap += d * d;
        }
        err_l2_mmap = std::sqrt(err_l2_mmap);
        check_true(err_l2_mmap < 1e-5, "ConstrainedSolver (mmap weights) ||Ax_hat - y||_2 < 1e-5");

        // B) Test with wild/corrupted random weights (scale = 5.0): hard constraint MUST STILL HOLD!
        nn::UnrolledWeights w_wild = nn::UnrolledWeights::make_random(4, 16, 3, 999, 5.0f);
        nn::ConstrainedSolver solver_wild(w_wild);
        nn::ConstrainedSolver::Config cfg{};
        cfg.use_box_constraint = true;
        cfg.box_min = -2.0f;
        cfg.box_max =  2.0f;
        cfg.enforce_final_nullspace = true;
        solver_wild.solve(srht, y, x_hat, arena, cfg);
        srht.forward(x_hat, Ax_hat, arena);

        double err_l2_wild = 0.0;
        for (size_t i = 0; i < M; ++i) {
            double d = static_cast<double>(Ax_hat[i]) - static_cast<double>(y[i]);
            err_l2_wild += d * d;
        }
        err_l2_wild = std::sqrt(err_l2_wild);
        check_true(err_l2_wild < 1e-5, "ConstrainedSolver (wild random weights) ||Ax_hat - y||_2 < 1e-5");

        std::cout << "[PASS] Milestone 4 - ConstrainedSolver Hard Constraint Invariance (mmap ||Ax-y||_2="
                  << std::scientific << err_l2_mmap << ", wild ||Ax-y||_2=" << err_l2_wild << std::fixed << ")\n";
    }
    check_true(arena.used() == used_before, "ConstrainedSolver zero MemoryArena leak");
}

/* 7. Test POCS Convergence (Alternating Null-Space + Positivity Constraint on SRHT) */
static void test_pocs_convergence() {
    const size_t N = 512;
    const size_t M = 256;
    nn::MemoryArena arena(2 * 1024 * 1024, 64);
    nn::ArenaScope scope(arena);

    nn::SRHTOperator srht(N, M, 0xCAFEBABE12345678ULL, true);
    auto x_true  = arena.allocate_span<float>(N, 64);
    auto y       = arena.allocate_span<float>(M, 64);
    auto x_cur   = arena.allocate_span<float>(N, 64);
    auto x_range = arena.allocate_span<float>(N, 64);
    auto x_next  = arena.allocate_span<float>(N, 64);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < N; ++i) {
        // Sparse non-negative ground truth
        x_true[i] = (i % 4 == 0) ? dist(rng) : 0.0f;
    }

    srht.forward(x_true, y, arena);
    srht.pinv(y, x_range, arena);
    std::memcpy(x_cur.data(), x_range.data(), N * sizeof(float));

    auto mse_to_true = [&]() {
        double s = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double d = x_cur[i] - x_true[i];
            s += d * d;
        }
        return s / static_cast<double>(N);
    };

    const double mse_init = mse_to_true();
    for (int iter = 0; iter < 25; ++iter) {
        nn::constraints::apply_box(x_cur, 0.0f, 1.0f);
        srht.compose_range_nullspace(x_range, x_cur, x_next, arena);
        std::memcpy(x_cur.data(), x_next.data(), N * sizeof(float));
    }
    const double mse_final = mse_to_true();

    // Verify Ax = y holds after final null-space projection
    auto Ax = arena.allocate_span<float>(M, 64);
    srht.forward(x_cur, Ax, arena);
    double meas_err = 0.0;
    for (size_t i = 0; i < M; ++i) {
        double d = Ax[i] - y[i];
        meas_err += d * d;
    }
    meas_err = std::sqrt(meas_err);

    check_true(mse_final < mse_init, "POCS alternating projections strictly reduce MSE");
    check_true(meas_err < 1e-5, "POCS final iterate satisfies ||Ax - y||_2 < 1e-5");
    std::cout << "[PASS] Milestone 4 - POCS Convergence (MSE: " << std::scientific << mse_init
              << " -> " << mse_final << ", ||Ax-y||_2=" << meas_err << std::fixed << ")\n";
}

static void test_radon_q16_16() {
    const size_t img_dim    = 16;
    const size_t num_angles = 8;
    const size_t num_rays   = 16;
    nn::RadonOperator radon(img_dim, num_angles, num_rays, 80);

    const size_t n = radon.domain_dim();
    const size_t m = radon.range_dim();
    nn::MemoryArena arena(4 * 1024 * 1024, 64);

    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto x   = arena.allocate_span<float>(n, 64);
    auto y   = arena.allocate_span<float>(m, 64);
    auto ax  = arena.allocate_span<float>(m, 64);
    auto aty = arena.allocate_span<float>(n, 64);
    for (size_t i = 0; i < n; ++i) x[i] = dist(rng);
    for (size_t i = 0; i < m; ++i) y[i] = dist(rng);

    radon.forward(x, ax, arena);
    radon.adjoint(y, aty, arena);

    double dot_lhs = 0.0, dot_rhs = 0.0;
    for (size_t i = 0; i < m; ++i) dot_lhs += static_cast<double>(ax[i]) * y[i];
    for (size_t i = 0; i < n; ++i) dot_rhs += static_cast<double>(x[i]) * aty[i];
    double rel_err = std::fabs(dot_lhs - dot_rhs) / (std::fabs(dot_lhs) + 1e-12);
    check_true(rel_err < 1e-5, "Radon Q16.16 Dot-Product Test <Ax, y> == <x, A^T y>");

    /* Verifica A * A^+ * y_feasible == y_feasible tramite micro-solver Conjugate Gradient */
    auto x_pinv = arena.allocate_span<float>(n, 64);
    auto ax_rec = arena.allocate_span<float>(m, 64);
    radon.pinv(ax, x_pinv, arena);
    radon.forward(x_pinv, ax_rec, arena);

    float num = 0.0f, den = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        float diff = ax[i] - ax_rec[i];
        num += diff * diff;
        den += ax[i] * ax[i];
    }
    float rel_pinv = std::sqrt(num / (den + 1e-12f));
    check_true(rel_pinv < 1e-2f, "Radon Q16.16 CG pseudo-inverse A * A^+ * y == y");

    std::cout << "[PASS] Milestone 2 - Radon Q16.16 Fixed-Point Dot-Product rel_err=" << rel_err
              << ", CG pinv rel_err=" << rel_pinv << "\n";
}

/* 6. Test End-to-End Decoder Generativo Vincolato con NeuralNetwork C++20 */
static void test_end_to_end_range_nullspace_decoder() {
    const size_t n = 64;
    const size_t m = 16;
    nn::MemoryArena arena(1024 * 1024, 64);
    nn::SRHTOperator op(n, m, 0xABCDEF0123456789ULL, true);

    nn::NeuralNetwork prior_net;
    prior_net.add_layer(m, 32, nn::Activation::GELU);
    prior_net.add_layer(32, n, nn::Activation::Tanh);

    nn::RangeNullspaceDecoder decoder(op, prior_net);

    auto x_true  = arena.allocate_span<float>(n, 64);
    auto y_meas  = arena.allocate_span<float>(m, 64);
    auto x_recon = arena.allocate_span<float>(n, 64);
    auto y_check = arena.allocate_span<float>(m, 64);

    for (size_t i = 0; i < n; ++i) {
        x_true[i] = std::sin(static_cast<float>(i) * 0.1f);
    }
    op.forward(x_true, y_meas, arena);
    decoder.reconstruct(y_meas, x_recon, arena);
    op.forward(x_recon, y_check, arena);

    float max_err = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        max_err = std::max(max_err, std::fabs(y_meas[i] - y_check[i]));
    }
    check_true(max_err < 1e-5f, "End-to-End RangeNullspaceDecoder exact measurement consistency Ax == y");
    std::cout << "[PASS] End-to-End RangeNullspaceDecoder (x = A^+y + (I - A^+A)f_theta(y)) ||Ax - y||_inf="
              << max_err << "\n";
}


/* 7. Test Adaptive Pipeline End-to-End: Encode -> Decode (Milestone 3) */
static void test_adaptive_pipeline_end_to_end() {
    nn::MemoryArena arena(4 * 1024 * 1024, 64);

    // Test 1: CS Hadamard Diretto (dim 64, comp 0.5 -> m=32)
    {
        const size_t n = 64;
        const size_t m = 32;
        std::vector<float> input(n);
        for (size_t i = 0; i < n; ++i) input[i] = std::sin(static_cast<float>(i) * 0.2f);

        CompressedPacketHeader header{};
        header.flags = nn::OPERATOR_CS_HADAMARD;
        header.original_size = static_cast<uint32_t>(n);
        header.compressed_measurements = static_cast<uint32_t>(m);
        header.grid_dim = 4;
        header.rademacher_seed = 0x12345678ULL;

        std::vector<uint8_t> payload;
        nn::AdaptiveCompressionEncoder::encode(input, header, payload, arena);
        check_true(payload.size() == m * sizeof(float), "Adaptive Pipeline CS Hadamard payload size");

        std::vector<float> reconstructed(n, 0.0f);
        nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena);
        
        float e_rec = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            e_rec += reconstructed[i] * reconstructed[i];
        }
        check_true(e_rec > 0.0f, "Adaptive Pipeline CS Hadamard energy non-zero");
    }

    // Test 2: Hilbert + Hadamard + POCS (cubo 4x4x4 = 64, box [0.0, 1.0])
    {
        const size_t n = 64;
        const size_t m = 32;
        std::vector<float> input(n);
        for (size_t i = 0; i < n; ++i) input[i] = 0.5f + 0.3f * std::cos(static_cast<float>(i));

        CompressedPacketHeader header{};
        header.flags = nn::OPERATOR_HILBERT | nn::OPERATOR_CS_HADAMARD | nn::CONSTRAINT_POCS;
        header.original_size = static_cast<uint32_t>(n);
        header.compressed_measurements = static_cast<uint32_t>(m);
        header.grid_dim = 4;
        header.rademacher_seed = 0xCAFEBABEU;

        std::vector<uint8_t> payload;
        nn::AdaptiveCompressionEncoder::encode(input, header, payload, arena);

        std::vector<float> reconstructed(n, 0.0f);
        nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena, 0.0f, 1.0f);

        bool in_box = true;
        for (float v : reconstructed) {
            if (v < -1e-4f || v > 1.0f + 1e-4f) in_box = false;
        }
        check_true(in_box, "Adaptive Pipeline POCS box constraint [0, 1] satisfied");
    }

    // Test 3: Quantizzazione INT8 (payload circa 1/4 rispetto a float32)
    {
        const size_t n = 64;
        const size_t m = 32;
        std::vector<float> input(n);
        for (size_t i = 0; i < n; ++i) input[i] = std::sin(static_cast<float>(i));

        CompressedPacketHeader header{};
        header.flags = nn::OPERATOR_CS_HADAMARD | nn::QUANT_INT8;
        header.original_size = static_cast<uint32_t>(n);
        header.compressed_measurements = static_cast<uint32_t>(m);
        header.grid_dim = 4;
        header.rademacher_seed = 0x5555AAAAU;

        std::vector<uint8_t> payload;
        nn::AdaptiveCompressionEncoder::encode(input, header, payload, arena);
        check_true(payload.size() == m, "Adaptive Pipeline INT8 payload size == m bytes");

        std::vector<float> reconstructed(n, 0.0f);
        nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena);
        check_true(reconstructed.size() == n, "Adaptive Pipeline INT8 reconstruction size");
    }

    // Test 4: Radon + CG (griglia 8x8 = 64)
    {
        const size_t img_dim = 8;
        const size_t n = img_dim * img_dim;
        const size_t num_angles = 8;
        const size_t num_rays = 8;
        const size_t m = num_angles * num_rays; // 64
        std::vector<float> input(n, 0.5f);

        CompressedPacketHeader header{};
        header.flags = nn::OPERATOR_RADON | nn::RECON_CG;
        header.original_size = static_cast<uint32_t>(n);
        header.compressed_measurements = static_cast<uint32_t>(m);
        header.grid_dim = static_cast<uint16_t>(img_dim);

        std::vector<uint8_t> payload;
        nn::AdaptiveCompressionEncoder::encode(input, header, payload, arena);

        std::vector<float> reconstructed(n, 0.0f);
        nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena);
        check_true(reconstructed.size() == n, "Adaptive Pipeline Radon+CG reconstruction size");
    }

    std::cout << "[PASS] Milestone 3 - Adaptive Pipeline End-to-End (CS, Hilbert, POCS, INT8, Radon)\n";
}


/* 8. Test Analytical Router Metrics and Decisions (Milestone 3) */
static void test_analytical_router_metrics_and_decisions() {
    // 1. Segnale smooth correlato (lineare con pendenza costante)
    {
        const size_t n = 256;
        std::vector<float> smooth_signal(n);
        for (size_t i = 0; i < n; ++i) {
            smooth_signal[i] = 1.0f + 0.05f * static_cast<float>(i);
        }
        auto header = nn::AnalyticalRouter::route(smooth_signal, 4, 0.5f);
        check_true((header.flags & (nn::OPERATOR_HILBERT | nn::OPERATOR_CS_HADAMARD)) != 0,
                   "Correlated smooth signal activates Hilbert or CS Hadamard");
    }

    // 2. Segnale a spettro sparso (sinusoide pura)
    {
        const size_t n = 256;
        std::vector<float> sparse_spectrum(n);
        for (size_t i = 0; i < n; ++i) {
            sparse_spectrum[i] = std::sin(2.0f * 3.1415926535f * 4.0f * static_cast<float>(i) / static_cast<float>(n));
        }
        auto metrics = nn::AnalyticalRouter::inspect(sparse_spectrum);
        auto header = nn::AnalyticalRouter::route(sparse_spectrum, 4, 0.5f);
        check_true(metrics.spectral_gini > 0.35f || (header.flags & nn::OPERATOR_CS_HADAMARD) != 0,
                   "Sparse spectrum signal yields high spectral Gini or CS Hadamard");
    }

    // 3. Segnale anisotropo (gradiente direzionale puro lungo asse Y)
    {
        const size_t dim = 8;
        const size_t n = dim * dim * dim;
        std::vector<float> aniso_signal(n, 0.0f);
        for (size_t z = 0; z < dim; ++z) {
            for (size_t y = 0; y < dim; ++y) {
                for (size_t x = 0; x < dim; ++x) {
                    aniso_signal[z * dim * dim + y * dim + x] = static_cast<float>(y) * 2.0f;
                }
            }
        }
        BlockAnalyticsMetrics metrics{};
        kernel_structure_tensor_anisotropy_decision(aniso_signal.data(), dim, dim, dim, &metrics);
        check_true(metrics.structure_tensor_anisotropy > 0.5f,
                   "Anisotropic 3D signal detected by structure tensor");
    }

    std::cout << "[PASS] Milestone 3 - Analytical Router Metrics & Decisions\n";
}

/* 9. Test Packet Header Serialization & Deserialization (Milestone 3) */
static void test_packet_header_serialization() {
    // 1. Verifica dimensione header
    check_true(sizeof(CompressedPacketHeader) == 32, "CompressedPacketHeader size must be exactly 32 bytes");

    // 2. Header valido e payload
    CompressedPacketHeader header{};
    header.magic = nn::HYPR_MAGIC;
    header.version = nn::HYPR_VERSION;
    header.flags = nn::OPERATOR_CS_HADAMARD | nn::QUANT_INT8;
    header.grid_dim = 16;
    header.original_size = 4096;
    header.compressed_measurements = 1024;
    header.rademacher_seed = 0x12345678ULL;
    header.quant_scale = 1065353216;
    header.quant_offset = 0;
    header.tolerance_half_width = 100;

    std::vector<float> payload = {1.0f, 2.0f, 3.5f, -4.2f, 0.0f};
    std::vector<uint8_t> serialized;
    nn::AnalyticalRouter::serialize_packet(header, payload, serialized);

    const size_t expected_size = 32 + payload.size() * sizeof(float);
    check_true(serialized.size() == expected_size, "Serialized packet length matches 32 + payload bytes");

    // 3. Deserializzazione valida
    CompressedPacketHeader restored{};
    size_t payload_offset = 0;
    bool ok = nn::AnalyticalRouter::deserialize_header(serialized, restored, payload_offset);
    check_true(ok, "deserialize_header returns true on valid packet");
    check_true(payload_offset == 32, "payload_offset is exactly 32 bytes");
    check_true(restored.magic == header.magic, "magic matches");
    check_true(restored.version == header.version, "version matches");
    check_true(restored.flags == header.flags, "flags match");
    check_true(restored.grid_dim == header.grid_dim, "grid_dim matches");
    check_true(restored.original_size == header.original_size, "original_size matches");
    check_true(restored.compressed_measurements == header.compressed_measurements, "compressed_measurements matches");

    // 4. Casi limite: buffer tronco (< 32 byte)
    std::vector<uint8_t> truncated(serialized.begin(), serialized.begin() + 20);
    CompressedPacketHeader bad_hdr{};
    size_t bad_offset = 0;
    check_true(!nn::AnalyticalRouter::deserialize_header(truncated, bad_hdr, bad_offset),
               "deserialize_header rejects truncated buffer (< 32 bytes)");

    // 5. Casi limite: magic errato
    std::vector<uint8_t> corrupted = serialized;
    corrupted[0] = 0x00;
    corrupted[1] = 0x00;
    check_true(!nn::AnalyticalRouter::deserialize_header(corrupted, bad_hdr, bad_offset),
               "deserialize_header rejects bad magic");

    std::cout << "[PASS] Milestone 3 - Packet Header Serialization & Deserialization\n";
}


/* 10. Test End-to-End Adaptive Compression Pipeline with MemoryArena */
static void test_adaptive_compression_pipeline_end_to_end() {
    // 1. Inizializzare MemoryArena (8 MB)
    nn::MemoryArena arena(8 * 1024 * 1024, 64);
    size_t used_initial = arena.used();

    {
        nn::ArenaScope scope(arena);

        // A. CS Hadamard float senza quantizzazione
        {
            const size_t n = 64;
            const size_t m = 32;
            std::vector<float> input(n);
            for (size_t i = 0; i < n; ++i) input[i] = 1.0f + 0.1f * static_cast<float>(i);

            CompressedPacketHeader header{};
            header.flags = nn::OPERATOR_CS_HADAMARD;
            header.original_size = static_cast<uint32_t>(n);
            header.compressed_measurements = static_cast<uint32_t>(m);
            header.grid_dim = 4;
            header.rademacher_seed = 0x12345678ULL;

            std::vector<uint8_t> payload;
            nn::AdaptiveCompressionEncoder::encode(input, header, payload, arena);
            check_true(payload.size() == m * sizeof(float), "CS Hadamard float payload size");

            std::vector<float> reconstructed(n, 0.0f);
            nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena);

            float diff_sum = 0.0f;
            float input_energy = 0.0f;
            float rec_energy = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                float d = reconstructed[i] - input[i];
                diff_sum += d * d;
                input_energy += input[i] * input[i];
                rec_energy += reconstructed[i] * reconstructed[i];
            }
            check_true(std::isfinite(diff_sum) && std::isfinite(rec_energy),
                       "CS Hadamard reconstruction finite error and energy");
            check_true(rec_energy > 0.05f * input_energy && diff_sum < input_energy,
                       "CS Hadamard reconstruction non-zero signal energy and bounded error");
        }

        // B. CS Hadamard con quantizzazione INT8
        {
            const size_t n = 64;
            const size_t m = 32;
            std::vector<float> input(n);
            for (size_t i = 0; i < n; ++i) input[i] = 0.5f * std::cos(static_cast<float>(i));

            CompressedPacketHeader header{};
            header.flags = nn::OPERATOR_CS_HADAMARD | nn::QUANT_INT8;
            header.original_size = static_cast<uint32_t>(n);
            header.compressed_measurements = static_cast<uint32_t>(m);
            header.grid_dim = 4;
            header.rademacher_seed = 0x87654321ULL;

            std::vector<uint8_t> payload;
            nn::AdaptiveCompressionEncoder::encode(input, header, payload, arena);
            check_true(payload.size() == m, "CS Hadamard INT8 payload size == m bytes");

            std::vector<float> reconstructed(n, 0.0f);
            nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena);
            check_true(reconstructed.size() == n, "CS Hadamard INT8 reconstruction size == n");
        }

        // C. Hilbert + CS Hadamard (verifica unfolding 3D 4x4x4)
        {
            const size_t dim = 4;
            const size_t n = dim * dim * dim; // 64
            const size_t m = 32;
            std::vector<float> input(n);
            for (size_t i = 0; i < n; ++i) input[i] = static_cast<float>(i) / static_cast<float>(n);

            CompressedPacketHeader header{};
            header.flags = nn::OPERATOR_HILBERT | nn::OPERATOR_CS_HADAMARD;
            header.original_size = static_cast<uint32_t>(n);
            header.compressed_measurements = static_cast<uint32_t>(m);
            header.grid_dim = static_cast<uint16_t>(dim);
            header.rademacher_seed = 0xABCDEF01ULL;

            std::vector<uint8_t> payload;
            nn::AdaptiveCompressionEncoder::encode(input, header, payload, arena);

            std::vector<float> reconstructed(n, 0.0f);
            nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena);

            float rec_energy = 0.0f;
            for (float v : reconstructed) rec_energy += v * v;
            check_true(rec_energy > 0.0f, "Hilbert + CS Hadamard reconstructed energy > 0");
        }
    }

    // 2. Verifica assenza di memory leak
    check_true(arena.used() == used_initial, "MemoryArena leak test: arena.used() == used_initial after ArenaScope");

    std::cout << "[PASS] Milestone 3 - Adaptive Compression Pipeline End-to-End & MemoryArena Scope\n";
}


/* 11. Test Router Autocorrelation and Hurst (Milestone 3) */
static void test_router_autocorrelation_hurst() {
    const size_t dim = 16;
    const size_t n = dim * dim * dim;
    std::vector<float> smooth(n);
    std::vector<float> noise(n);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (size_t z = 0; z < dim; ++z) {
        for (size_t y = 0; y < dim; ++y) {
            for (size_t x = 0; x < dim; ++x) {
                size_t idx = z * dim * dim + y * dim + x;
                smooth[idx] = std::sin(static_cast<float>(x) * 0.2f) + std::cos(static_cast<float>(y) * 0.2f);
                noise[idx] = dist(rng);
            }
        }
    }

    BlockAnalyticsMetrics m_smooth{}, m_noise{};
    kernel_autocorrelation_hurst_decision(smooth.data(), n, &m_smooth);
    kernel_autocorrelation_hurst_decision(noise.data(), n, &m_noise);

    check_true(m_smooth.hurst_exponent > 0.5f, "Smooth field has high Hurst exponent (> 0.5)");
    check_true(m_smooth.hurst_exponent > m_noise.hurst_exponent, "Smooth field Hurst exponent > noise Hurst exponent");

    std::cout << "[PASS] Milestone 3 - Router Autocorrelation & Hurst Exponent\n";
}

/* 12. Test Router Spectral Gini (Milestone 3) */
static void test_router_spectral_gini() {
    const size_t n = 256;
    // Segnale k-sparso nel dominio Walsh-Hadamard (es. costante continua -> FWT ha un solo picco DC, Gini ~ 0.99)
    std::vector<float> sparse_spec_sig(n, 2.0f);

    // Segnale spettralmente piatto (es. impulso Dirac -> FWT piatto con Gini ~ 0.0)
    std::vector<float> flat_spec_sig(n, 0.0f);
    flat_spec_sig[0] = 50.0f;

    BlockAnalyticsMetrics m_sparse{}, m_flat{};
    kernel_spectral_gini_decision(sparse_spec_sig.data(), n, &m_sparse);
    kernel_spectral_gini_decision(flat_spec_sig.data(), n, &m_flat);

    check_true(m_sparse.spectral_gini > 0.8f, "k-sparse Hadamard spectrum has high Gini index (> 0.8)");
    check_true(m_sparse.spectral_gini > m_flat.spectral_gini, "Sparse spectrum Gini > flat spectrum Gini");

    std::cout << "[PASS] Milestone 3 - Router Spectral Gini Index\n";
}

/* 13. Test Router Structure Tensor Anisotropy (Milestone 3) */
static void test_router_structure_tensor_anisotropy() {
    const size_t dim = 16;
    const size_t n = dim * dim * dim;
    std::vector<float> lamina(n, 0.0f);
    std::vector<float> isotropic(n, 0.0f);

    for (size_t z = 0; z < dim; ++z) {
        for (size_t y = 0; y < dim; ++y) {
            for (size_t x = 0; x < dim; ++x) {
                size_t idx = z * dim * dim + y * dim + x;
                lamina[idx] = static_cast<float>(x + y);
                float dx = static_cast<float>(x) - 7.5f;
                float dy = static_cast<float>(y) - 7.5f;
                float dz = static_cast<float>(z) - 7.5f;
                isotropic[idx] = std::sqrt(dx * dx + dy * dy + dz * dz);
            }
        }
    }

    BlockAnalyticsMetrics m_lamina{}, m_iso{};
    kernel_structure_tensor_anisotropy_decision(lamina.data(), dim, dim, dim, &m_lamina);
    kernel_structure_tensor_anisotropy_decision(isotropic.data(), dim, dim, dim, &m_iso);

    check_true(m_lamina.structure_tensor_anisotropy > 0.6f, "Planar lamina has marked anisotropy (> 0.6)");

    std::cout << "[PASS] Milestone 3 - Router Structure Tensor Anisotropy\n";
}

/* 14. Test Encoder/Decoder Pipeline Dispatch End-to-End (Milestone 3) */
static void test_encoder_decoder_pipeline_dispatch() {
    nn::MemoryArena arena(16 * 1024 * 1024, 64);
    const size_t dim = 16;
    const size_t n = dim * dim * dim;

    // Scenario A: segnale correlato -> attiva Hilbert o CS Hadamard
    {
        std::vector<float> correlated(n);
        for (size_t z = 0; z < dim; ++z)
            for (size_t y = 0; y < dim; ++y)
                for (size_t x = 0; x < dim; ++x)
                    correlated[z * dim * dim + y * dim + x] = std::sin(static_cast<float>(x + y + z) * 0.1f);

        auto hdr = nn::AnalyticalRouter::route(correlated, dim, 0.25f);
        check_true((hdr.flags & nn::OPERATOR_HILBERT) != 0 || (hdr.flags & nn::OPERATOR_CS_HADAMARD) != 0,
                   "Scenario A: Router selects Hilbert or Hadamard for correlated volume");

        std::vector<uint8_t> payload;
        nn::AdaptiveCompressionEncoder::encode(correlated, hdr, payload, arena);
        check_true(!payload.empty(), "Encoded payload is not empty");

        std::vector<float> rec(n, 0.0f);
        nn::AdaptiveCompressionDecoder::decode(hdr, payload, rec, arena);
        float energy = 0.0f;
        for (float v : rec) energy += v * v;
        check_true(energy > 0.0f, "Scenario A: Reconstructed energy > 0");
    }

    // Scenario B: segnale a spettro sparso -> attiva CS Hadamard
    {
        std::vector<float> sparse(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            sparse[i] = std::sin(2.0f * 3.14159265f * 8.0f * static_cast<float>(i) / static_cast<float>(n));
        }

        auto hdr = nn::AnalyticalRouter::route(sparse, dim, 0.25f);
        check_true((hdr.flags & nn::OPERATOR_CS_HADAMARD) != 0,
                   "Scenario B: Router selects Compressive Sensing Hadamard for sparse spectrum");

        std::vector<uint8_t> payload;
        nn::AdaptiveCompressionEncoder::encode(sparse, hdr, payload, arena);

        std::vector<float> rec(n, 0.0f);
        nn::AdaptiveCompressionDecoder::decode(hdr, payload, rec, arena);
        float energy = 0.0f;
        for (float v : rec) energy += v * v;
        check_true(energy > 0.0f, "Scenario B: Reconstructed energy > 0");
    }

    // Scenario C: segnale con anisotropia marcata -> verifica struttura tensore
    {
        std::vector<float> aniso(n, 0.0f);
        for (size_t z = 0; z < dim; ++z)
            for (size_t y = 0; y < dim; ++y)
                for (size_t x = 0; x < dim; ++x)
                    aniso[z * dim * dim + y * dim + x] = static_cast<float>(y) * 4.0f;

        BlockAnalyticsMetrics metrics{};
        kernel_structure_tensor_anisotropy_decision(aniso.data(), dim, dim, dim, &metrics);
        check_true(metrics.structure_tensor_anisotropy > 0.5f,
                   "Scenario C: Structure tensor detects high directional anisotropy");
    }

    std::cout << "[PASS] Milestone 3 - Encoder/Decoder Pipeline Dispatch End-to-End\n";
}

static void benchmark_unrolled_inference() {
    nn::MemoryArena arena(16 * 1024 * 1024, 64);
    nn::ArenaScope scope(arena);
    const size_t N = 262144;
    auto in_buf = arena.allocate_span<float>(N, 64);
    auto out_buf_std = arena.allocate_span<float>(N, 64);
    auto out_buf_opt = arena.allocate_span<float>(N, 64);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < N; ++i) in_buf[i] = dist(rng);
    const float w = 1.1f, b = 0.1f, alpha = 0.05f;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 100; ++iter) {
        for (size_t i = 0; i < N; ++i) {
            float x = in_buf[i];
            for (int step = 0; step < 5; ++step) {
                x = std::max(0.0f, w * x + b);
                x = x - alpha * x;
            }
            out_buf_std[i] = x;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = t1 - t0;

    // Loop Ottimizzato AVX2 + Streaming Stores
    const __m256 vw = _mm256_set1_ps(w);
    const __m256 vb = _mm256_set1_ps(b);
    const __m256 valpha = _mm256_set1_ps(alpha);
    const __m256 vzero = _mm256_set1_ps(0.0f);

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 100; ++iter) {
        for (size_t i = 0; i < N; i += 8) {
            __m256 x = _mm256_load_ps(&in_buf[i]);
            for (int step = 0; step < 5; ++step) {
                x = _mm256_fmadd_ps(vw, x, vb);
                x = _mm256_max_ps(x, vzero);
                x = _mm256_sub_ps(x, _mm256_mul_ps(valpha, x));
            }
            _mm256_stream_ps(&out_buf_opt[i], x);
        }
        _mm_sfence();
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff_opt = t3 - t2;

    float max_diff = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        float d = std::abs(out_buf_std[i] - out_buf_opt[i]);
        if (d > max_diff) max_diff = d;
    }
    check_true(max_diff < 1e-4f, "Unrolled Inference AVX2/Streaming matches scalar reference");

    double bytes_moved = 2.0 * N * sizeof(float) * 100;
    double bw_std = (bytes_moved / 1e9) / diff.count();
    double bw_opt = (bytes_moved / 1e9) / diff_opt.count();
    std::cout << "Std: " << bw_std << " GB/s, Opt: " << bw_opt << " GB/s\n";
    check_true(bw_opt > 0.5 && bw_std > 0.5, "AVX2/Streaming benchmark achieved valid throughput");

    std::cout << "[PASS] Benchmark Unrolled Inference (Std=" << diff.count()
              << " s, Opt=" << diff_opt.count() << " s, max_diff=" << max_diff << ")\n";
}


/* 14. Test Snodo 4: INT4 Quantization + L_inf Tolerance Box (||Ax - y||_inf <= Delta/2) & 1-Bit CS */
static void test_snodo4_quantization_tolerance_box() {
    nn::MemoryArena arena(4 * 1024 * 1024, 64);
    const size_t used_before = arena.used();

    {
        nn::ArenaScope scope(arena);
        constexpr size_t N = 512;
        constexpr size_t M = 128; // 4x measurement compression
        constexpr uint64_t SEED = 0xCAFEBABE12345678ULL;
        nn::SRHTOperator srht(N, M, SEED, true);

        // Smooth physical signal in [0, 1]
        auto x_true = arena.allocate_span<float>(N, 64);
        for (size_t i = 0; i < N; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(N);
            x_true[i] = 0.5f + 0.35f * std::sin(2.0f * 3.14159265f * 3.0f * t)
                             + 0.15f * std::cos(2.0f * 3.14159265f * 7.0f * t);
        }

        // Load trained INT4 QAT weights (from models/unrolled_int4_qat.bin or fallback)
        nn::UnrolledWeights weights = std::ifstream("models/unrolled_int4_qat.bin").good()
            ? nn::UnrolledWeights::load_mmap("models/unrolled_int4_qat.bin")
            : (std::ifstream("../models/unrolled_int4_qat.bin").good()
                ? nn::UnrolledWeights::load_mmap("../models/unrolled_int4_qat.bin")
                : nn::UnrolledWeights::make_random(3, 16, 3, 42, 0.1f));
        nn::ConstrainedSolver solver(weights);

        // --- A. Packed INT4 + L_inf Tolerance Box (||Ax - y_q||_inf <= Delta/2) ---
        CompressedPacketHeader hdr_int4{};
        hdr_int4.magic = nn::HYPR_MAGIC;
        hdr_int4.version = nn::HYPR_VERSION;
        hdr_int4.flags = nn::OPERATOR_CS_HADAMARD | nn::QUANT_INT4 | nn::CONSTRAINT_POCS;
        hdr_int4.grid_dim = 8;
        hdr_int4.original_size = N;
        hdr_int4.compressed_measurements = M;
        hdr_int4.rademacher_seed = static_cast<uint32_t>(SEED & 0xFFFFFFFFULL);

        std::vector<uint8_t> payload_int4;
        nn::AdaptiveCompressionEncoder::encode(x_true, hdr_int4, payload_int4, arena);
        check_true(payload_int4.size() == (M + 1) / 2, "INT4 packed payload == ceil(M/2) bytes (8x vs fp32)");

        float scale4 = 0.0f, half_width4 = 0.0f;
        std::memcpy(&scale4, &hdr_int4.quant_scale, sizeof(float));
        std::memcpy(&half_width4, &hdr_int4.tolerance_half_width, sizeof(float));
        check_true(scale4 > 0.0f && std::abs(half_width4 - 0.5f * scale4) < 1e-6f, "INT4 header stores Delta/2");

        // Verify true signal lies inside the L_inf box: ||A x_true - y_q||_inf <= Delta/2
        auto y_q4   = arena.allocate_span<float>(M, 64);
        auto y_true = arena.allocate_span<float>(M, 64);
        nn::dequantize_from_int4(payload_int4, y_q4, scale4);
        nn::SRHTOperator srht_hdr(N, M, hdr_int4.rademacher_seed, true);
        srht_hdr.forward(x_true, y_true, arena);

        float true_linf = 0.0f;
        for (size_t i = 0; i < M; ++i) true_linf = std::max(true_linf, std::abs(y_true[i] - y_q4[i]));
        check_true(true_linf <= half_width4 + 1e-5f, "Ground truth satisfies ||A x_true - y_q||_inf <= Delta/2");

        // Compare ConstrainedSolver with rigid equality (tol=0) vs L_inf box (tol=Delta/2)
        auto x_eq  = arena.allocate_span<float>(N, 64);
        auto x_box = arena.allocate_span<float>(N, 64);
        auto Ax_box = arena.allocate_span<float>(M, 64);

        nn::ConstrainedSolver::Config cfg_eq{};
        cfg_eq.use_box_constraint = true;
        cfg_eq.box_min = 0.0f; cfg_eq.box_max = 1.0f;
        cfg_eq.measurement_tolerance = 0.0f;
        solver.solve(srht_hdr, y_q4, x_eq, arena, cfg_eq);

        nn::ConstrainedSolver::Config cfg_box = cfg_eq;
        cfg_box.measurement_tolerance = half_width4;
        solver.solve(srht_hdr, y_q4, x_box, arena, cfg_box);

        srht_hdr.forward(x_box, Ax_box, arena);
        float box_linf = 0.0f;
        for (size_t i = 0; i < M; ++i) box_linf = std::max(box_linf, std::abs(Ax_box[i] - y_q4[i]));
        check_true(box_linf <= half_width4 + 1e-5f, "ConstrainedSolver INT4 satisfies ||Ax_hat - y_q||_inf <= Delta/2");

        double mse_eq = 0.0, mse_box = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double de = x_eq[i] - x_true[i];
            double db = x_box[i] - x_true[i];
            mse_eq += de * de;
            mse_box += db * db;
        }
        mse_eq /= N; mse_box /= N;
        double psnr_eq  = 20.0 * std::log10(1.0 / std::sqrt(mse_eq));
        double psnr_box = 20.0 * std::log10(1.0 / std::sqrt(mse_box));

        // Also test AdaptiveCompressionDecoder end-to-end with QUANT_INT4
        auto x_pipe4 = arena.allocate_span<float>(N, 64);
        nn::AdaptiveCompressionDecoder::decode(hdr_int4, payload_int4, x_pipe4, arena, 0.0f, 1.0f);
        auto Ax_pipe4 = arena.allocate_span<float>(M, 64);
        srht_hdr.forward(x_pipe4, Ax_pipe4, arena);
        float pipe4_linf = 0.0f;
        for (size_t i = 0; i < M; ++i) pipe4_linf = std::max(pipe4_linf, std::abs(Ax_pipe4[i] - y_q4[i]));
        check_true(pipe4_linf <= half_width4 + 1e-5f, "AdaptiveCompressionDecoder INT4 satisfies ||Ax - y_q||_inf <= Delta/2");

        // --- B. Packed 1-Bit Compressive Sensing (8 signs/byte, 32x vs fp32) ---
        CompressedPacketHeader hdr_1b = hdr_int4;
        hdr_1b.flags = nn::OPERATOR_CS_HADAMARD | nn::QUANT_1BIT | nn::CONSTRAINT_POCS;

        std::vector<uint8_t> payload_1b;
        nn::AdaptiveCompressionEncoder::encode(x_true, hdr_1b, payload_1b, arena);
        check_true(payload_1b.size() == (M + 7) / 8, "1-bit CS packed payload == ceil(M/8) bytes (32x vs fp32)");

        float scale1 = 0.0f, margin1 = 0.0f;
        std::memcpy(&scale1, &hdr_1b.quant_scale, sizeof(float));
        std::memcpy(&margin1, &hdr_1b.tolerance_half_width, sizeof(float));

        auto y_1b   = arena.allocate_span<float>(M, 64);
        auto x_1b   = arena.allocate_span<float>(N, 64);
        auto Ax_1b  = arena.allocate_span<float>(M, 64);
        nn::dequantize_from_1bit(payload_1b, y_1b, scale1);

        nn::ConstrainedSolver::Config cfg_1b{};
        cfg_1b.use_box_constraint = true;
        cfg_1b.box_min = 0.0f; cfg_1b.box_max = 1.0f;
        cfg_1b.one_bit_mode = true;
        cfg_1b.measurement_tolerance = margin1;
        solver.solve(srht_hdr, y_1b, x_1b, arena, cfg_1b);
        srht_hdr.forward(x_1b, Ax_1b, arena);

        size_t sign_matches = 0;
        for (size_t i = 0; i < M; ++i) {
            float s = (y_1b[i] >= 0.0f) ? 1.0f : -1.0f;
            if (s * Ax_1b[i] >= margin1 - 1e-5f) ++sign_matches;
        }
        check_true(sign_matches == M, "1-bit CS ConstrainedSolver achieves 100% sign consistency");

        // Cosine similarity with ground truth
        double dot = 0.0, n_true = 0.0, n_rec = 0.0;
        for (size_t i = 0; i < N; ++i) {
            dot += x_true[i] * x_1b[i];
            n_true += x_true[i] * x_true[i];
            n_rec += x_1b[i] * x_1b[i];
        }
        double cos_sim = dot / (std::sqrt(n_true * n_rec) + 1e-12);
        check_true(cos_sim > 0.70, "1-bit CS reconstruction correlates strongly with ground truth (cos > 0.70)");

        // End-to-end AdaptiveCompressionDecoder 1-bit CS
        auto x_pipe1 = arena.allocate_span<float>(N, 64);
        nn::AdaptiveCompressionDecoder::decode(hdr_1b, payload_1b, x_pipe1, arena, 0.0f, 1.0f);

        std::cout << "[PASS] Snodo 4 - INT4 L_inf Box (payload=" << payload_int4.size()
                  << "B [32x total], ||Ax-y||_inf=" << std::scientific << std::setprecision(2) << box_linf
                  << " <= Delta/2=" << half_width4 << ", PSNR eq=" << std::fixed << std::setprecision(2)
                  << psnr_eq << " dB vs box=" << psnr_box << " dB) | 1-Bit CS (payload=" << payload_1b.size()
                  << "B [128x total], signs=" << sign_matches << "/" << M
                  << ", cos_sim=" << std::setprecision(3) << cos_sim << ")\n";
    }
    check_true(arena.used() == used_before, "Snodo 4 zero MemoryArena leak");
}


/* 15. Test Snodo 3: Primal-Dual / ADMM Unrolled (Lagrange Multipliers as Extra Channel) */
static void test_snodo3_admm_unrolled() {
    nn::MemoryArena arena(4 * 1024 * 1024, 64);
    const size_t used_before = arena.used();

    {
        nn::ArenaScope scope(arena);
        constexpr size_t N = 512;
        constexpr size_t M = 256;
        constexpr uint64_t SEED = 0xCAFEBABE12345678ULL;
        nn::SRHTOperator srht(N, M, SEED, true);

        auto x_true = arena.allocate_span<float>(N, 64);
        auto y      = arena.allocate_span<float>(M, 64);
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < N; ++i) {
            x_true[i] = (i % 4 == 0) ? dist(rng) : 0.0f; // sparse non-negative signal in [0, 1]
        }
        srht.forward(x_true, y, arena);

        // A) Pure ADMM vs Pure POCS (20 iterations)
        auto x_pocs = arena.allocate_span<float>(N, 64);
        auto x_admm = arena.allocate_span<float>(N, 64);
        auto Ax     = arena.allocate_span<float>(M, 64);
        srht.pinv(y, x_pocs, arena);
        std::memcpy(x_admm.data(), x_pocs.data(), N * sizeof(float));

        nn::apply_pocs(srht, y, x_pocs, arena, 0.0f, 1.0f, 20);
        nn::apply_admm(srht, y, x_admm, arena, 0.0f, 1.0f, 20, 1.0f);

        auto mse_of = [&](std::span<const float> x) {
            double s = 0.0;
            for (size_t i = 0; i < N; ++i) { double d = x[i] - x_true[i]; s += d * d; }
            return s / static_cast<double>(N);
        };
        double mse_pocs = mse_of(x_pocs);
        double mse_admm = mse_of(x_admm);

        srht.forward(x_admm, Ax, arena);
        double admm_meas_err = 0.0;
        for (size_t i = 0; i < M; ++i) { double d = Ax[i] - y[i]; admm_meas_err += d * d; }
        admm_meas_err = std::sqrt(admm_meas_err);

        check_true(admm_meas_err < 1e-5, "Pure ADMM satisfies ||Ax - y||_2 < 1e-5");
        check_true(mse_admm <= mse_pocs * 1.05, "ADMM converges at least as well as POCS");

        // B) ConstrainedSolver Primal-Dual ADMM Unrolled with 2-channel weights [x, u] (version=2)
        nn::UnrolledWeights w_dual = nn::UnrolledWeights::make_random(4, 16, 3, 2026, 0.2f, 2);
        check_true(w_dual.version() == 2 && w_dual.in_channels() == 2, "UnrolledWeights version=2 has 2 input channels [x, u]");

        nn::ConstrainedSolver solver_dual(w_dual);
        auto x_dual = arena.allocate_span<float>(N, 64);

        nn::ConstrainedSolver::Config cfg{};
        cfg.use_admm = true;
        cfg.admm_rho = 1.0f;
        cfg.use_box_constraint = true;
        cfg.box_min = 0.0f;
        cfg.box_max = 1.0f;
        cfg.enforce_final_nullspace = true;
        solver_dual.solve(srht, y, x_dual, arena, cfg);

        srht.forward(x_dual, Ax, arena);
        double dual_err = 0.0;
        for (size_t i = 0; i < M; ++i) { double d = Ax[i] - y[i]; dual_err += d * d; }
        dual_err = std::sqrt(dual_err);
        check_true(dual_err < 1e-5, "ADMM Unrolled (2-ch [x, u]) satisfies ||Ax - y||_2 < 1e-5");

        // C) ADMM Unrolled + Snodo 4 L_inf tolerance box combined
        nn::ConstrainedSolver::Config cfg_combo = cfg;
        cfg_combo.measurement_tolerance = 0.05f;
        solver_dual.solve(srht, y, x_dual, arena, cfg_combo);
        srht.forward(x_dual, Ax, arena);
        float max_linf = 0.0f;
        for (size_t i = 0; i < M; ++i) max_linf = std::max(max_linf, std::abs(Ax[i] - y[i]));
        check_true(max_linf <= 0.05f + 1e-5f, "ADMM Unrolled + L_inf box satisfies ||Ax - y||_inf <= tol");

        std::cout << "[PASS] Snodo 3 - Primal-Dual ADMM Unrolled (Pure ADMM MSE=" << std::scientific << std::setprecision(2)
                  << mse_admm << " vs POCS MSE=" << mse_pocs << ", 2-ch [x,u] ||Ax-y||_2=" << dual_err
                  << ", ADMM+L_inf=" << max_linf << std::fixed << ")\n";
    }
    check_true(arena.used() == used_before, "Snodo 3 zero MemoryArena leak");
}


/* 16. Test Snodo 5 (Static Template Dispatch) + 2D-CNN (CNNW v3) +Trained ADMM v2 / INT4 QAT + Radon FBP */
static void test_snodo5_2d_cnn_and_fbp() {
    nn::MemoryArena arena(8 * 1024 * 1024, 64);
    const size_t used_before = arena.used();

    {
        nn::ArenaScope scope(arena);
        constexpr size_t DIM = 32;
        constexpr size_t N   = DIM * DIM;
        constexpr size_t M   = N / 4;
        nn::SRHTOperator srht(N, M, 0xCAFEBABE12345678ULL, true);

        auto x_true = arena.allocate_span<float>(N, 64);
        auto y      = arena.allocate_span<float>(M, 64);
        for (size_t r = 0; r < DIM; ++r) {
            for (size_t c = 0; c < DIM; ++c) {
                float dx = (static_cast<float>(c) - 15.5f) / 10.0f;
                float dy = (static_cast<float>(r) - 15.5f) / 10.0f;
                x_true[r * DIM + c] = (dx * dx + dy * dy <= 1.0f) ? 0.85f : 0.05f;
            }
        }
        srht.forward(x_true, y, arena);

        // Load trained 2D-CNN weights (CNNW v3)
        nn::UnrolledWeights w2d = std::ifstream("models/unrolled_2d_tomo.bin").good()
            ? nn::UnrolledWeights::load_mmap("models/unrolled_2d_tomo.bin")
            : (std::ifstream("../models/unrolled_2d_tomo.bin").good()
                ? nn::UnrolledWeights::load_mmap("../models/unrolled_2d_tomo.bin")
                : nn::UnrolledWeights::make_random(3, 12, 3, 42, 0.1f, 1, 2));
        check_true(w2d.is_2d() && w2d.version() == 3, "2D-CNN weights loaded with CNNW version=3");

        nn::ConstrainedSolver solver2d(w2d);
        nn::ConstrainedSolver::Config cfg{};
        cfg.use_box_constraint = true;
        cfg.box_min = 0.0f; cfg.box_max = 1.0f;
        cfg.spatial_height = DIM; cfg.spatial_width = DIM;

        auto x_dyn  = arena.allocate_span<float>(N, 64);
        auto x_stat = arena.allocate_span<float>(N, 64);
        auto Ax     = arena.allocate_span<float>(M, 64);

        solver2d.solve(srht, y, x_dyn, arena, cfg);
        solver2d.solve_static(srht, y, x_stat, arena, cfg);

        float max_diff = 0.0f;
        for (size_t i = 0; i < N; ++i) max_diff = std::max(max_diff, std::abs(x_dyn[i] - x_stat[i]));
        check_true(max_diff < 1e-6f, "Snodo 5 solve_static matches virtual solve bit-for-bit");

        srht.forward(x_stat, Ax, arena);
        double err_2d = 0.0;
        for (size_t i = 0; i < M; ++i) { double d = Ax[i] - y[i]; err_2d += d * d; }
        err_2d = std::sqrt(err_2d);
        check_true(err_2d < 1e-5, "2D-CNN ConstrainedSolver satisfies ||Ax - y||_2 < 1e-5");

        // Test Radon Ram-Lak FBP produces non-trivial correlated reconstruction
        nn::RadonOperator radon(DIM, 16, DIM, 100);
        auto sino  = arena.allocate_span<float>(radon.range_dim(), 64);
        auto x_fbp = arena.allocate_span<float>(N, 64);
        radon.forward(x_true, sino, arena);
        radon.fbp(sino, x_fbp, arena);

        double dot = 0.0, nt = 0.0, nf = 0.0;
        for (size_t i = 0; i < N; ++i) {
            dot += x_true[i] * x_fbp[i];
            nt  += x_true[i] * x_true[i];
            nf  += x_fbp[i] * x_fbp[i];
        }
        double cos_fbp = dot / (std::sqrt(nt * nf) + 1e-12);
        check_true(cos_fbp > 0.75, "Radon Ram-Lak FBP strongly correlates with 2D phantom (cos > 0.75)");

        std::cout << "[PASS] Snodo 5 & 2D-CNN v3 & Radon FBP (static_diff=" << std::scientific << max_diff
                  << ", 2D ||Ax-y||_2=" << err_2d << ", FBP cos_sim=" << std::fixed << std::setprecision(3) << cos_fbp << ")\n";
    }
    check_true(arena.used() == used_before, "Snodo 5 & 2D-CNN zero MemoryArena leak");
}

/* 17. Audit Regressions, Dual SIMD Parity, Mathematical Invariants & Security Edge Cases */
static void test_audit_regressions_and_invariants() {
    nn::MemoryArena arena(16 * 1024 * 1024, 64);
    const size_t used_root = arena.used();

    // =========================================================================
    // 1. Complete Dual-Implementation Scalar vs AVX2 Parity
    // =========================================================================
    {
        nn::ArenaScope scope(arena);
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

        // 1a. linear_forward_scalar vs linear_forward_avx2 (in_features=77: 32-wide 4-acc + 8-wide + 5 tail)
        {
            constexpr size_t IN_F  = 77;
            constexpr size_t OUT_F = 11;
            auto x      = arena.allocate_span<float>(IN_F, 64);
            auto w      = arena.allocate_span<float>(OUT_F * IN_F, 64);
            auto b      = arena.allocate_span<float>(OUT_F, 64);
            auto out_sc = arena.allocate_span<float>(OUT_F, 64);
            auto out_av = arena.allocate_span<float>(OUT_F, 64);
            for (auto& v : x) v = dist(rng);
            for (auto& v : w) v = dist(rng);
            for (auto& v : b) v = dist(rng);

            linear_forward_scalar(x.data(), w.data(), b.data(), out_sc.data(), IN_F, OUT_F);
            linear_forward_avx2(x.data(), w.data(), b.data(), out_av.data(), IN_F, OUT_F);

            float max_diff = 0.0f;
            for (size_t i = 0; i < OUT_F; ++i) {
                max_diff = std::max(max_diff, std::abs(out_sc[i] - out_av[i]));
            }
            check_true(max_diff < 1e-5f, "Parity: linear_forward_scalar vs linear_forward_avx2 (in_features=77)");

            auto r_sc = arena.allocate_span<float>(IN_F, 64);
            auto r_av = arena.allocate_span<float>(IN_F, 64);
            std::memcpy(r_sc.data(), x.data(), IN_F * sizeof(float));
            std::memcpy(r_av.data(), x.data(), IN_F * sizeof(float));
            relu_epilogue_scalar(r_sc.data(), IN_F);
            relu_epilogue_avx2(r_av.data(), IN_F);
            check_true(std::memcmp(r_sc.data(), r_av.data(), IN_F * sizeof(float)) == 0,
                       "Parity: relu_epilogue_scalar vs relu_epilogue_avx2 (length=77)");
        }

        // 1b. conv1d_forward_scalar vs conv1d_forward_avx2 (IC=3, OC=6, K=3, L=29)
        {
            constexpr size_t IC = 3, OC = 6, K = 3, L = 29;
            auto x      = arena.allocate_span<float>(IC * L, 64);
            auto w      = arena.allocate_span<float>(OC * IC * K, 64);
            auto b      = arena.allocate_span<float>(OC, 64);
            auto out_sc = arena.allocate_span<float>(OC * L, 64);
            auto out_av = arena.allocate_span<float>(OC * L, 64);
            for (auto& v : x) v = dist(rng);
            for (auto& v : w) v = dist(rng);
            for (auto& v : b) v = dist(rng);

            conv1d_forward_scalar(x.data(), w.data(), b.data(), out_sc.data(), IC, OC, K, L);
            conv1d_forward_avx2(x.data(), w.data(), b.data(), out_av.data(), IC, OC, K, L);

            float max_diff = 0.0f;
            for (size_t i = 0; i < OC * L; ++i) {
                max_diff = std::max(max_diff, std::abs(out_sc[i] - out_av[i]));
            }
            check_true(max_diff < 1e-5f, "Parity: conv1d_forward_scalar vs conv1d_forward_avx2 (IC=3, OC=6, K=3, L=29)");
        }

        // 1c. conv2d_forward_scalar vs conv2d_forward_avx2 (IC=2, OC=5, K=3, H=11, W=21)
        {
            constexpr size_t IC = 2, OC = 5, K = 3, H = 11, W = 21;
            auto x      = arena.allocate_span<float>(IC * H * W, 64);
            auto w      = arena.allocate_span<float>(OC * IC * K * K, 64);
            auto b      = arena.allocate_span<float>(OC, 64);
            auto out_sc = arena.allocate_span<float>(OC * H * W, 64);
            auto out_av = arena.allocate_span<float>(OC * H * W, 64);
            for (auto& v : x) v = dist(rng);
            for (auto& v : w) v = dist(rng);
            for (auto& v : b) v = dist(rng);

            conv2d_forward_scalar(x.data(), w.data(), b.data(), out_sc.data(), IC, OC, K, K, H, W);
            conv2d_forward_avx2(x.data(), w.data(), b.data(), out_av.data(), IC, OC, K, K, H, W);

            float max_diff = 0.0f;
            for (size_t i = 0; i < OC * H * W; ++i) {
                max_diff = std::max(max_diff, std::abs(out_sc[i] - out_av[i]));
            }
            check_true(max_diff < 1e-5f, "Parity: conv2d_forward_scalar vs conv2d_forward_avx2 (IC=2, OC=5, K=3, H=11, W=21)");
        }

        // 1d. kernel_autocorrelation_hurst_scalar vs decision on high DC-offset signal & constant signal
        {
            constexpr size_t LEN = 2101; // > 2048 chunk flush + non-multiple-of-8 scalar tail
            auto dc_sig = arena.allocate_span<float>(LEN, 64);
            for (size_t i = 0; i < LEN; ++i) {
                dc_sig[i] = 10000.0f + 0.5f * std::sin(0.2f * static_cast<float>(i));
            }
            BlockAnalyticsMetrics m_sc{}, m_av{};
            kernel_autocorrelation_hurst_scalar(dc_sig.data(), LEN, &m_sc);
            kernel_autocorrelation_hurst_decision(dc_sig.data(), LEN, &m_av);

            check_true(std::isfinite(m_sc.autocorrelation) && std::isfinite(m_av.autocorrelation),
                       "Autocorrelation finite on high DC-offset signal");
            check_true(std::abs(m_sc.autocorrelation - m_av.autocorrelation) < 1e-4 &&
                       std::abs(m_sc.hurst_exponent - m_av.hurst_exponent) < 1e-4,
                       "Parity: kernel_autocorrelation_hurst_scalar vs decision on high DC-offset signal");
            check_true(m_sc.autocorrelation > 0.8 && m_av.autocorrelation > 0.8,
                       "High DC-offset sine preserves autocorrelation > 0.8 (no fp32 variance cancellation)");

            std::vector<float> cst(137, 42.0f);
            BlockAnalyticsMetrics mc_sc{}, mc_av{};
            kernel_autocorrelation_hurst_scalar(cst.data(), cst.size(), &mc_sc);
            kernel_autocorrelation_hurst_decision(cst.data(), cst.size(), &mc_av);
            check_true(std::isfinite(mc_sc.autocorrelation) && mc_sc.autocorrelation == 0.0 &&
                       std::isfinite(mc_sc.hurst_exponent)  && mc_sc.hurst_exponent  == 0.0 &&
                       std::isfinite(mc_av.autocorrelation) && mc_av.autocorrelation == 0.0 &&
                       std::isfinite(mc_av.hurst_exponent)  && mc_av.hurst_exponent  == 0.0,
                       "Constant signal (var == 0) yields finite 0.0 autocorrelation and Hurst");
        }

        // 1e. kernel_spectral_gini_scalar vs decision on sparse 3D map (mostly zero sub-blocks) and size=64 < 256
        {
            constexpr size_t VOL_N = 16 * 16 * 16; // 16 blocks of 256
            auto sparse_vol = arena.allocate_span<float>(VOL_N, 64);
            std::fill(sparse_vol.begin(), sparse_vol.end(), 0.0f);
            // Activate only 2 of the 16 sub-blocks with pure DC (1 active FWHT bin -> Gini ~ 0.996)
            for (size_t i = 0; i < 256; ++i) {
                sparse_vol[2 * 256 + i]  = 3.5f;
                sparse_vol[11 * 256 + i] = 2.0f;
            }
            BlockAnalyticsMetrics g_sc{}, g_av{};
            kernel_spectral_gini_scalar(sparse_vol.data(), VOL_N, &g_sc);
            kernel_spectral_gini_decision(sparse_vol.data(), VOL_N, &g_av);
            check_true(std::abs(g_sc.spectral_gini - g_av.spectral_gini) < 1e-5,
                       "Parity: kernel_spectral_gini_scalar vs decision on sparse 3D volume");
            check_true(g_av.spectral_gini > 0.90,
                       "Sparse 3D volume zero sub-blocks do not dilute Spectral Gini to 0");

            std::vector<float> short_blk(64, 0.0f);
            for (size_t i = 0; i < 64; ++i) short_blk[i] = 1.5f;
            BlockAnalyticsMetrics gs_sc{}, gs_av{};
            kernel_spectral_gini_scalar(short_blk.data(), short_blk.size(), &gs_sc);
            kernel_spectral_gini_decision(short_blk.data(), short_blk.size(), &gs_av);
            check_true(std::abs(gs_sc.spectral_gini - gs_av.spectral_gini) < 1e-5 && gs_av.spectral_gini > 0.70,
                       "Parity: kernel_spectral_gini_scalar vs decision on short block (size=64 < 256)");
        }

        // 1f. kernel_structure_tensor_anisotropy_scalar vs decision (2D & 3D with non-multiple-of-8 widths)
        {
            constexpr size_t DX2 = 21, DY2 = 13, DZ2 = 1;
            std::vector<float> img2d(DX2 * DY2);
            for (size_t y = 0; y < DY2; ++y) {
                for (size_t x = 0; x < DX2; ++x) {
                    img2d[y * DX2 + x] = 2.5f * static_cast<float>(x) + 0.25f * static_cast<float>(y);
                }
            }
            BlockAnalyticsMetrics st2_sc{}, st2_av{};
            kernel_structure_tensor_anisotropy_scalar(img2d.data(), DX2, DY2, DZ2, &st2_sc);
            kernel_structure_tensor_anisotropy_decision(img2d.data(), DX2, DY2, DZ2, &st2_av);
            check_true(std::abs(st2_sc.structure_tensor_anisotropy - st2_av.structure_tensor_anisotropy) < 1e-5 &&
                       st2_av.structure_tensor_anisotropy > 0.80,
                       "Parity: kernel_structure_tensor_anisotropy 2D scalar vs decision");

            constexpr size_t DX3 = 19, DY3 = 11, DZ3 = 7;
            std::vector<float> vol3d(DX3 * DY3 * DZ3);
            for (size_t z = 0; z < DZ3; ++z) {
                for (size_t y = 0; y < DY3; ++y) {
                    for (size_t x = 0; x < DX3; ++x) {
                        vol3d[(z * DY3 + y) * DX3 + x] =
                            3.0f * static_cast<float>(x) - 0.4f * static_cast<float>(y) + 0.15f * static_cast<float>(z);
                    }
                }
            }
            BlockAnalyticsMetrics st3_sc{}, st3_av{};
            kernel_structure_tensor_anisotropy_scalar(vol3d.data(), DX3, DY3, DZ3, &st3_sc);
            kernel_structure_tensor_anisotropy_decision(vol3d.data(), DX3, DY3, DZ3, &st3_av);
            check_true(std::abs(st3_sc.structure_tensor_anisotropy - st3_av.structure_tensor_anisotropy) < 1e-5 &&
                       st3_av.structure_tensor_anisotropy > 0.75,
                       "Parity: kernel_structure_tensor_anisotropy 3D scalar vs decision");
        }

        // 1g. activation_kernels.h: GELU +/-INF/NaN, Softmax NaN/+INF/-INF, dot_product (n=77)
        {
            const float pos_inf = std::numeric_limits<float>::infinity();
            const float neg_inf = -std::numeric_limits<float>::infinity();
            const float qnan    = std::numeric_limits<float>::quiet_NaN();

            check_true(gelu_kernel(neg_inf) == 0.0f && !std::isnan(gelu_kernel(neg_inf)),
                       "gelu_kernel(-INFINITY) == 0.0f");
            check_true(std::isinf(gelu_kernel(pos_inf)) && gelu_kernel(pos_inf) > 0.0f,
                       "gelu_kernel(+INFINITY) == +INFINITY");
            check_true(std::isnan(gelu_kernel(qnan)),
                       "gelu_kernel(NAN) is NaN");

            float sm_nan_in[4] = {1.0f, qnan, -2.0f, 3.0f};
            float sm_out[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
            softmax_array_kernel(sm_nan_in, sm_out, 4);
            check_true(std::isnan(sm_out[0]) && std::isnan(sm_out[1]) &&
                       std::isnan(sm_out[2]) && std::isnan(sm_out[3]),
                       "softmax_array_kernel propagates NaN cleanly");

            float sm_pinf_in[4] = {-1.0f, pos_inf, 5.0f, 0.0f};
            softmax_array_kernel(sm_pinf_in, sm_out, 4);
            check_true(sm_out[1] == 1.0f && sm_out[0] == 0.0f && sm_out[2] == 0.0f && sm_out[3] == 0.0f,
                       "softmax_array_kernel single +INFINITY yields one-hot 1.0f");

            float sm_2inf_in[4] = {pos_inf, 1.0f, pos_inf, 0.0f};
            softmax_array_kernel(sm_2inf_in, sm_out, 4);
            check_true(std::isnan(sm_out[0]) && std::isnan(sm_out[2]),
                       "softmax_array_kernel multiple +INFINITY yields NaN");

            float sm_ninf_in[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
            softmax_array_kernel(sm_ninf_in, sm_out, 4);
            for (int j = 0; j < 4; ++j) {
                check_true(std::isfinite(sm_out[j]) && std::abs(sm_out[j] - 0.25f) < 1e-6f,
                           "softmax_array_kernel all -INFINITY yields finite uniform 1/n");
            }

            constexpr size_t DP_N = 77;
            auto va = arena.allocate_span<float>(DP_N, 64);
            auto vb = arena.allocate_span<float>(DP_N, 64);
            for (size_t i = 0; i < DP_N; ++i) {
                va[i] = dist(rng);
                vb[i] = dist(rng);
            }
            float dp_sc = dot_product_scalar(va.data(), vb.data(), DP_N);
            float dp_av = dot_product_kernel(va.data(), vb.data(), DP_N);
            check_true(std::abs(dp_sc - dp_av) < 1e-5f,
                       "Parity: dot_product_scalar vs dot_product_kernel (n=77)");
        }

        // 1h. hilbert2d_xy2d_scalar(0, 0, 0) == 0 (bits == 0 shift UB regression)
        {
            uint32_t hx = 99u, hy = 99u;
            check_true(hilbert2d_xy2d_scalar(0, 0, 0) == 0u && hilbert2d_xy2d_lut(0, 0, 0) == 0u,
                       "hilbert2d_xy2d_scalar/lut(bits=0, 0, 0) == 0");
            hilbert2d_d2xy_scalar(0, 0, &hx, &hy);
            check_true(hx == 0u && hy == 0u, "hilbert2d_d2xy_scalar(bits=0) -> (0, 0)");
        }
    }

    // =========================================================================
    // 2. MemoryArena Safety & Virtual Alignment
    // =========================================================================
    {
        nn::MemoryArena small_align_arena(4096, 32);
        void* p_prefix = small_align_arena.allocate_bytes(12, 4);
        void* p64      = small_align_arena.allocate_bytes(64, 64);
        void* p_mid    = small_align_arena.allocate_bytes(20, 4);
        void* p128     = small_align_arena.allocate_bytes(128, 128);
        (void)p_prefix;
        (void)p_mid;

        check_true((reinterpret_cast<uintptr_t>(p64) & 63u) == 0u,
                   "MemoryArena(4096, 32) honors alignment=64 virtual address");
        check_true((reinterpret_cast<uintptr_t>(p128) & 127u) == 0u,
                   "MemoryArena(4096, 32) honors alignment=128 virtual address");

        nn::MemoryArena zero_arena(0, 64);
        check_true(zero_arena.capacity() >= 64u && zero_arena.used() == 0u,
                   "MemoryArena(0, 64) initializes cleanly without failure");

        const size_t used_before_bad = small_align_arena.used();
        bool caught_mul_overflow = false;
        try {
            float* bad_f = small_align_arena.allocate<float>(SIZE_MAX / 2);
            (void)bad_f;
        } catch (const std::bad_alloc&) {
            caught_mul_overflow = true;
        }
        check_true(caught_mul_overflow && small_align_arena.used() == used_before_bad,
                   "MemoryArena::allocate<float>(SIZE_MAX/2) throws bad_alloc without corrupting used()");

        bool caught_max_bytes = false;
        try {
            void* bad_b = small_align_arena.allocate_bytes(SIZE_MAX);
            (void)bad_b;
        } catch (const std::bad_alloc&) {
            caught_max_bytes = true;
        }
        check_true(caught_max_bytes && small_align_arena.used() == used_before_bad,
                   "MemoryArena::allocate_bytes(SIZE_MAX) throws bad_alloc without corrupting used()");
    }

    // =========================================================================
    // 3. Zero-Allocation Hot Paths (RangeNullspaceDecoder & Arena RadonOperator)
    // =========================================================================
    {
        nn::ArenaScope scope(arena);

        // 3a. RangeNullspaceDecoder::reconstruct zero Arena leak + matches reconstruct_from_prior
        {
            constexpr size_t N = 64, M = 16;
            nn::SRHTOperator op(N, M, 0x1122334455667788ULL, true);
            nn::NeuralNetwork prior_net;
            prior_net.add_layer(M, 32, nn::Activation::GELU);
            prior_net.add_layer(32, N, nn::Activation::Tanh);
            for (const auto& layer : prior_net.layers()) {
                layer.sync_packed_weights();
            }
            nn::RangeNullspaceDecoder decoder(op, prior_net);

            auto y       = arena.allocate_span<float>(M, 64);
            auto f_prior = arena.allocate_span<float>(N, 64);
            auto x_rec1  = arena.allocate_span<float>(N, 64);
            auto x_rec2  = arena.allocate_span<float>(N, 64);
            for (size_t i = 0; i < M; ++i) y[i] = 0.25f * std::sin(static_cast<float>(i));

            const size_t mark_hot = arena.used();
            decoder.reconstruct(y, x_rec1, arena);
            check_true(arena.used() == mark_hot, "RangeNullspaceDecoder::reconstruct leaves arena.used() unchanged");

            prior_net.predict_into(y, f_prior, arena);
            check_true(arena.used() == mark_hot, "NeuralNetwork::predict_into leaves arena.used() unchanged");

            decoder.reconstruct_from_prior(y, f_prior, x_rec2, arena);
            check_true(arena.used() == mark_hot, "RangeNullspaceDecoder::reconstruct_from_prior leaves arena.used() unchanged");

            float max_diff = 0.0f;
            for (size_t i = 0; i < N; ++i) max_diff = std::max(max_diff, std::abs(x_rec1[i] - x_rec2[i]));
            check_true(max_diff < 1e-6f, "RangeNullspaceDecoder::reconstruct matches reconstruct_from_prior");
        }

        // 3b. Arena-backed RadonOperator(16, 8, 8, 32, arena): full-FOV ray spacing (num_rays < img_dim) & adjointness
        {
            const size_t mark_before_radon = arena.used();
            {
                nn::ArenaScope radon_scope(arena);
                constexpr size_t IMG_DIM = 16, ANGLES = 8, RAYS = 8;
                nn::RadonOperator radon_sub(IMG_DIM, ANGLES, RAYS, 32, arena);
                const size_t dom = radon_sub.domain_dim();
                const size_t rng_dim = radon_sub.range_dim();

                auto x_border = arena.allocate_span<float>(dom, 64);
                auto sino_b   = arena.allocate_span<float>(rng_dim, 64);
                std::fill(x_border.begin(), x_border.end(), 0.0f);
                x_border[1 * IMG_DIM + 1] = 5.0f; // Outer border pixel (x=1, y=1)

                radon_sub.forward(x_border, sino_b, arena);
                double border_norm2 = 0.0;
                for (float v : sino_b) border_norm2 += static_cast<double>(v) * v;
                check_true(std::sqrt(border_norm2) > 0.0,
                           "RadonOperator full-FOV ray spacing covers outer border (x=1, y=1) when num_rays < img_dim");

                std::mt19937 prng(9001);
                std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
                auto xr  = arena.allocate_span<float>(dom, 64);
                auto yr  = arena.allocate_span<float>(rng_dim, 64);
                auto ax  = arena.allocate_span<float>(rng_dim, 64);
                auto aty = arena.allocate_span<float>(dom, 64);
                for (auto& v : xr) v = udist(prng);
                for (auto& v : yr) v = udist(prng);

                radon_sub.forward(xr, ax, arena);
                radon_sub.adjoint(yr, aty, arena);
                double lhs = 0.0, rhs = 0.0;
                for (size_t i = 0; i < rng_dim; ++i) lhs += static_cast<double>(ax[i]) * yr[i];
                for (size_t i = 0; i < dom; ++i)     rhs += static_cast<double>(xr[i]) * aty[i];
                double rel_adj = std::abs(lhs - rhs) / (std::abs(lhs) + 1e-12);
                check_true(rel_adj < 1e-5,
                           "RadonOperator (num_rays < img_dim, Arena-backed) exact discrete adjointness");
            }
            check_true(arena.used() == mark_before_radon, "Arena-backed RadonOperator zero MemoryArena leak");
        }
    }

    // =========================================================================
    // 4. Mathematical Solver & Projector Fixes
    // =========================================================================
    {
        nn::ArenaScope scope(arena);

        // 4a. Radon FBP physical amplitude calibration on unit-amplitude centered disk (DIM=32, ANGLES=32, RAYS=32)
        {
            constexpr size_t DIM = 32, ANGLES = 32, RAYS = 32;
            nn::RadonOperator radon(DIM, ANGLES, RAYS, 64, arena);
            auto disk  = arena.allocate_span<float>(DIM * DIM, 64);
            auto sino  = arena.allocate_span<float>(ANGLES * RAYS, 64);
            auto x_fbp = arena.allocate_span<float>(DIM * DIM, 64);

            for (size_t r = 0; r < DIM; ++r) {
                for (size_t c = 0; c < DIM; ++c) {
                    float dx = static_cast<float>(c) - 15.5f;
                    float dy = static_cast<float>(r) - 15.5f;
                    disk[r * DIM + c] = (dx * dx + dy * dy <= 100.0f) ? 1.0f : 0.0f;
                }
            }
            radon.forward(disk, sino, arena);
            radon.fbp(sino, x_fbp, arena);

            double core_sum = 0.0;
            size_t core_cnt = 0;
            for (size_t r = 0; r < DIM; ++r) {
                for (size_t c = 0; c < DIM; ++c) {
                    float dx = static_cast<float>(c) - 15.5f;
                    float dy = static_cast<float>(r) - 15.5f;
                    if (dx * dx + dy * dy <= 49.0f) { // central core r <= 7.0 inside radius-10 disk
                        core_sum += x_fbp[r * DIM + c];
                        ++core_cnt;
                    }
                }
            }
            const float core_mean = static_cast<float>(core_sum / static_cast<double>(core_cnt));
            check_true(core_mean >= 0.75f && core_mean <= 1.25f,
                       "Radon FBP physical amplitude calibration in [0.75, 1.25] on unit disk");
        }

        // 4b. Radon Primal CGLS robustness on inconsistent sinogram + project_linf_box
        {
            constexpr size_t DIM = 16, ANGLES = 12, RAYS = 16;
            nn::RadonOperator radon(DIM, ANGLES, RAYS, 80, arena);
            const size_t N = radon.domain_dim();
            const size_t M = radon.range_dim();

            std::mt19937 rng(777);
            std::normal_distribution<float> ndist(0.0f, 1.0f);

            auto x_gt    = arena.allocate_span<float>(N, 64);
            auto y_clean = arena.allocate_span<float>(M, 64);
            auto y_inc   = arena.allocate_span<float>(M, 64);
            auto x_cgls  = arena.allocate_span<float>(N, 64);
            auto ax_cgls = arena.allocate_span<float>(M, 64);

            for (size_t i = 0; i < N; ++i) x_gt[i] = (i % 5 == 0) ? 0.8f : 0.1f;
            radon.forward(x_gt, y_clean, arena);
            for (size_t i = 0; i < M; ++i) y_inc[i] = y_clean[i] + 0.35f * ndist(rng); // inconsistent component in ker(A^T)

            radon.pinv(y_inc, x_cgls, arena);
            radon.forward(x_cgls, ax_cgls, arena);

            bool all_finite = true;
            double res_inc = 0.0, y_inc_norm = 0.0;
            for (float v : x_cgls) if (!std::isfinite(v)) all_finite = false;
            for (size_t i = 0; i < M; ++i) {
                double d = static_cast<double>(ax_cgls[i]) - y_inc[i];
                res_inc += d * d;
                y_inc_norm += static_cast<double>(y_inc[i]) * y_inc[i];
            }
            check_true(all_finite && std::sqrt(res_inc) < std::sqrt(y_inc_norm),
                       "Radon Primal CGLS stable and contractive on inconsistent sinogram");

            // RadonOperator::project_linf_box reduces ||A x_out - y||_inf
            auto x_pert = arena.allocate_span<float>(N, 64);
            auto x_proj = arena.allocate_span<float>(N, 64);
            auto ax_in  = arena.allocate_span<float>(M, 64);
            auto ax_out = arena.allocate_span<float>(M, 64);
            for (size_t i = 0; i < N; ++i) x_pert[i] = x_gt[i] + 0.6f * ndist(rng);

            const float hw = 0.25f;
            radon.forward(x_pert, ax_in, arena);
            float linf_before = 0.0f;
            for (size_t i = 0; i < M; ++i) linf_before = std::max(linf_before, std::abs(ax_in[i] - y_clean[i]));

            radon.project_linf_box(x_pert, y_clean, hw, x_proj, arena);
            radon.forward(x_proj, ax_out, arena);
            float linf_after = 0.0f;
            for (size_t i = 0; i < M; ++i) linf_after = std::max(linf_after, std::abs(ax_out[i] - y_clean[i]));

            check_true(std::isfinite(linf_after) && linf_after < linf_before && linf_after <= hw + 5e-2f,
                       "RadonOperator::project_linf_box reduces ||A x_out - y||_inf into tolerance box");
        }

        // 4c. Scaled ADMM high-rho stability (admm_rho = 5.0 and 10.0)
        {
            constexpr size_t N = 256, M = 64;
            nn::SRHTOperator srht(N, M, 0xCAFEBABE12345678ULL, true);
            nn::UnrolledWeights w_admm = nn::UnrolledWeights::make_random(6, 16, 3, 42, 0.05f, 2, 1);
            nn::ConstrainedSolver solver_admm(w_admm);

            auto x_true = arena.allocate_span<float>(N, 64);
            auto y      = arena.allocate_span<float>(M, 64);
            auto x_out  = arena.allocate_span<float>(N, 64);
            auto Ax     = arena.allocate_span<float>(M, 64);
            for (size_t i = 0; i < N; ++i) x_true[i] = (i % 3 == 0) ? 0.75f : 0.0f;
            srht.forward(x_true, y, arena);

            for (float rho_val : {5.0f, 10.0f}) {
                nn::ConstrainedSolver::Config cfg{};
                cfg.use_admm = true;
                cfg.admm_rho = rho_val;
                cfg.use_box_constraint = true;
                cfg.box_min = 0.0f;
                cfg.box_max = 1.0f;
                cfg.enforce_final_nullspace = true;

                solver_admm.solve(srht, y, x_out, arena, cfg);
                srht.forward(x_out, Ax, arena);

                bool finite_bounded = true;
                for (float v : x_out) {
                    if (!std::isfinite(v) || std::abs(v) > 5.0f) finite_bounded = false;
                }
                double l2_err = 0.0;
                for (size_t i = 0; i < M; ++i) {
                    double d = static_cast<double>(Ax[i]) - y[i];
                    l2_err += d * d;
                }
                check_true(finite_bounded && std::sqrt(l2_err) < 1e-5,
                           "Scaled ADMM high-rho (rho=5, 10) remains finite, bounded, and ||Ax - y||_2 < 1e-5");
            }
        }

        // 4d. All-zero signal quantization (INT8, INT4, 1-Bit)
        {
            constexpr size_t ZN = 37;
            std::vector<float> zeros(ZN, 0.0f);
            std::vector<float> dec(ZN, 99.0f);

            std::vector<int8_t> q8(ZN);
            float sc8 = 0.0f, off8 = 0.0f;
            nn::quantize_to_int8(zeros, q8, sc8, off8);
            nn::dequantize_from_int8(q8, dec, sc8, off8);
            check_true(std::isfinite(sc8) && std::isfinite(off8), "All-zero INT8 scale/offset finite");
            for (float v : dec) check_true(std::isfinite(v) && v == 0.0f, "All-zero INT8 dequantizes to 0.0f");

            std::vector<uint8_t> q4(nn::int4_packed_bytes(ZN));
            float sc4 = 0.0f, hw4 = 0.0f;
            std::fill(dec.begin(), dec.end(), 99.0f);
            nn::quantize_to_int4(zeros, q4, sc4, hw4);
            nn::dequantize_from_int4(q4, dec, sc4);
            check_true(std::isfinite(sc4) && std::isfinite(hw4), "All-zero INT4 scale/half_width finite");
            for (float v : dec) check_true(std::isfinite(v) && v == 0.0f, "All-zero INT4 dequantizes to 0.0f");

            std::vector<uint8_t> q1(nn::onebit_packed_bytes(ZN));
            float sc1 = -1.0f, mg1 = -1.0f;
            std::fill(dec.begin(), dec.end(), 99.0f);
            nn::quantize_to_1bit(zeros, q1, sc1, mg1);
            nn::dequantize_from_1bit(q1, dec, sc1);
            check_true(std::isfinite(sc1) && sc1 == 0.0f && std::isfinite(mg1) && mg1 == 0.0f,
                       "All-zero 1-bit quantization sets scale=0 and margin=0");
            for (float v : dec) check_true(std::isfinite(v) && v == 0.0f, "All-zero 1-bit dequantizes to exact 0.0f");
        }
    }

    // =========================================================================
    // 5. Encoder <-> Decoder Alignment, Security & CNNW v4
    // =========================================================================
    {
        // 5a. OPERATOR_HILBERT flag alone (without OPERATOR_CS_HADAMARD) round-trips cleanly
        {
            const size_t used_before = arena.used();
            constexpr size_t N = 64;
            std::vector<float> input(N);
            for (size_t i = 0; i < N; ++i) input[i] = 0.25f + 0.5f * std::sin(0.15f * static_cast<float>(i));

            CompressedPacketHeader hdr{};
            hdr.magic = nn::HYPR_MAGIC;
            hdr.version = nn::HYPR_VERSION;
            hdr.flags = nn::OPERATOR_HILBERT; // alone, without OPERATOR_CS_HADAMARD
            hdr.grid_dim = 4;
            hdr.original_size = N;
            hdr.compressed_measurements = N;
            hdr.rademacher_seed = 0x13572468u;

            std::vector<uint8_t> payload;
            nn::AdaptiveCompressionEncoder::encode(input, hdr, payload, arena);

            std::vector<float> rec(N, 0.0f);
            nn::AdaptiveCompressionDecoder::decode(hdr, payload, rec, arena);

            float max_err = 0.0f;
            for (size_t i = 0; i < N; ++i) max_err = std::max(max_err, std::abs(input[i] - rec[i]));
            check_true(max_err < 1e-4f && arena.used() == used_before,
                       "OPERATOR_HILBERT alone round-trips cleanly between Encoder and Decoder");
        }

        // 5b. 2D OPERATOR_HILBERT (32x32 image, n=1024, grid_dim=32) routes, encodes, and decodes without 3D overrun
        {
            const size_t used_before = arena.used();
            {
                nn::ArenaScope s2d(arena);
                constexpr size_t SIDE = 32;
                constexpr size_t N2D  = SIDE * SIDE; // 1024 floats (whereas 32^3 = 32768!)
                constexpr float  CANARY_VAL = -777.25f;

                auto img2d  = arena.allocate_span<float>(N2D, 64);
                auto canary1 = arena.allocate_span<float>(128, 64);
                auto rec2d  = arena.allocate_span<float>(N2D, 64);
                auto canary2 = arena.allocate_span<float>(128, 64);
                std::fill(canary1.begin(), canary1.end(), CANARY_VAL);
                std::fill(canary2.begin(), canary2.end(), CANARY_VAL);

                for (size_t y = 0; y < SIDE; ++y) {
                    for (size_t x = 0; x < SIDE; ++x) {
                        img2d[y * SIDE + x] = 0.5f + 0.4f * std::sin(0.15f * static_cast<float>(x))
                                                   * std::cos(0.15f * static_cast<float>(y));
                    }
                }

                auto hdr_routed = nn::AnalyticalRouter::route(img2d, SIDE, 0.5f);
                hdr_routed.flags |= nn::OPERATOR_HILBERT; // force 2D Hilbert path explicitly as well

                std::vector<uint8_t> payload2d;
                nn::AdaptiveCompressionEncoder::encode(img2d, hdr_routed, payload2d, arena);
                nn::AdaptiveCompressionDecoder::decode(hdr_routed, payload2d, rec2d, arena);

                bool canaries_intact = true;
                for (float v : canary1) if (v != CANARY_VAL) canaries_intact = false;
                for (float v : canary2) if (v != CANARY_VAL) canaries_intact = false;

                double rec_energy = 0.0;
                for (float v : rec2d) rec_energy += static_cast<double>(v) * v;
                check_true(canaries_intact && std::isfinite(rec_energy) && rec_energy > 0.0,
                           "2D OPERATOR_HILBERT (32x32, grid_dim=32) encodes/decodes cleanly with zero 3D buffer overrun");
            }
            check_true(arena.used() == used_before, "2D OPERATOR_HILBERT zero MemoryArena leak");
        }

        // 5c. Truncated packet payloads throw std::runtime_error cleanly across all quantization modes
        {
            const size_t used_before = arena.used();
            const uint8_t quant_flags[] = {
                0u,
                nn::QUANT_INT8,
                nn::QUANT_INT4,
                nn::QUANT_1BIT
            };
            for (uint8_t qf : quant_flags) {
                CompressedPacketHeader hdr{};
                hdr.magic = nn::HYPR_MAGIC;
                hdr.version = nn::HYPR_VERSION;
                hdr.flags = static_cast<uint8_t>(nn::OPERATOR_CS_HADAMARD | qf);
                hdr.grid_dim = 4;
                hdr.original_size = 64;
                hdr.compressed_measurements = 32;
                float one = 1.0f;
                std::memcpy(&hdr.quant_scale, &one, sizeof(float));

                size_t valid_bytes = 32 * sizeof(float);
                if (qf == nn::QUANT_INT8) valid_bytes = 32;
                else if (qf == nn::QUANT_INT4) valid_bytes = nn::int4_packed_bytes(32);
                else if (qf == nn::QUANT_1BIT) valid_bytes = nn::onebit_packed_bytes(32);

                std::vector<uint8_t> truncated_payload(valid_bytes - 1u, 0u);
                std::vector<float> out_rec(64, 0.0f);
                bool threw_runtime_err = false;
                try {
                    nn::AdaptiveCompressionDecoder::decode(hdr, truncated_payload, out_rec, arena);
                } catch (const std::runtime_error&) {
                    threw_runtime_err = true;
                }
                check_true(threw_runtime_err && arena.used() == used_before,
                           "Truncated packet payload throws std::runtime_error cleanly without Arena leak");
            }
        }

        // 5d. AdaptiveCompressionDecoder::decode(..., &solver) neural-prior packet decoding end-to-end
        {
            const size_t used_before = arena.used();
            constexpr size_t N = 256, M = 64;
            std::vector<float> sig(N);
            for (size_t i = 0; i < N; ++i) {
                sig[i] = 0.5f + 0.35f * std::sin(0.08f * static_cast<float>(i));
            }
            nn::UnrolledWeights w_prior = nn::UnrolledWeights::make_random(3, 16, 3, 42, 0.1f, 2, 1);
            nn::ConstrainedSolver solver_prior(w_prior);

            CompressedPacketHeader hdr{};
            hdr.magic = nn::HYPR_MAGIC;
            hdr.version = nn::HYPR_VERSION;
            hdr.flags = nn::OPERATOR_HILBERT | nn::OPERATOR_CS_HADAMARD | nn::CONSTRAINT_POCS;
            hdr.grid_dim = 16; // 16x16 2D Hilbert + SRHT + Neural ADMM prior
            hdr.original_size = N;
            hdr.compressed_measurements = M;
            hdr.rademacher_seed = 0x2468ACE0u;

            std::vector<uint8_t> payload;
            nn::AdaptiveCompressionEncoder::encode(sig, hdr, payload, arena);

            std::vector<float> rec_neural(N, 0.0f);
            nn::AdaptiveCompressionDecoder::decode(hdr, payload, rec_neural, arena, 0.0f, 1.0f, &solver_prior);

            // Verify measurement consistency on Hilbert-folded domain
            {
                nn::ArenaScope verify_scope(arena);
                auto folded_rec = arena.allocate_span<float>(N, 64);
                auto y_orig     = arena.allocate_span<float>(M, 64);
                auto y_rec      = arena.allocate_span<float>(M, 64);
                std::memcpy(y_orig.data(), payload.data(), M * sizeof(float));
                nn::fold_hilbert_nd(rec_neural, folded_rec, hdr.grid_dim);
                nn::SRHTOperator op_chk(N, M, hdr.rademacher_seed, true);
                op_chk.forward(folded_rec, y_rec, arena);

                double err_l2 = 0.0;
                for (size_t i = 0; i < M; ++i) {
                    double d = static_cast<double>(y_rec[i]) - y_orig[i];
                    err_l2 += d * d;
                }
                check_true(std::sqrt(err_l2) < 1e-5,
                           "AdaptiveCompressionDecoder neural-prior satisfies ||A(fold(x_rec)) - y||_2 < 1e-5");
            }
            check_true(arena.used() == used_before,
                       "AdaptiveCompressionDecoder neural-prior zero MemoryArena leak");
        }

        // 5e. CNNW v4 (2D Primal-Dual ADMM [v, u], version=4) & solve == solve_static bit-for-bit
        {
            const size_t used_before = arena.used();
            {
                nn::ArenaScope sv4(arena);
                nn::UnrolledWeights w4 = std::ifstream("models/unrolled_2d_admm_v4.bin").good()
                    ? nn::UnrolledWeights::load_mmap("models/unrolled_2d_admm_v4.bin")
                    : (std::ifstream("../models/unrolled_2d_admm_v4.bin").good()
                        ? nn::UnrolledWeights::load_mmap("../models/unrolled_2d_admm_v4.bin")
                        : nn::UnrolledWeights::make_random(3, 12, 3, 42, 0.1f, 2, 2));

                check_true(w4.version() == 4u && w4.is_2d() && w4.in_channels() == 2u,
                           "CNNW v4 weights have version == 4, is_2d() == true, in_channels() == 2");

                constexpr size_t SIDE = 16;
                constexpr size_t N = SIDE * SIDE;
                constexpr size_t M = N / 4;
                nn::SRHTOperator op2d(N, M, 0xCAFEBABE12345678ULL, true);
                nn::ConstrainedSolver solver4(w4);

                auto x_gt    = arena.allocate_span<float>(N, 64);
                auto y2d     = arena.allocate_span<float>(M, 64);
                auto x_dyn4  = arena.allocate_span<float>(N, 64);
                auto x_stat4 = arena.allocate_span<float>(N, 64);
                auto Ax4     = arena.allocate_span<float>(M, 64);
                for (size_t i = 0; i < N; ++i) {
                    x_gt[i] = 0.5f + 0.4f * std::cos(0.1f * static_cast<float>(i));
                }
                op2d.forward(x_gt, y2d, arena);

                nn::ConstrainedSolver::Config cfg4{};
                cfg4.use_admm = true;
                cfg4.admm_rho = 1.0f;
                cfg4.use_box_constraint = true;
                cfg4.box_min = 0.0f;
                cfg4.box_max = 1.0f;
                cfg4.enforce_final_nullspace = true;
                cfg4.spatial_height = SIDE;
                cfg4.spatial_width  = SIDE;

                solver4.solve(op2d, y2d, x_dyn4, arena, cfg4);
                solver4.solve_static(op2d, y2d, x_stat4, arena, cfg4);

                check_true(std::memcmp(x_dyn4.data(), x_stat4.data(), N * sizeof(float)) == 0,
                           "CNNW v4 solve matches solve_static bit-for-bit");

                op2d.forward(x_stat4, Ax4, arena);
                double err4 = 0.0;
                for (size_t i = 0; i < M; ++i) {
                    double d = static_cast<double>(Ax4[i]) - y2d[i];
                    err4 += d * d;
                }
                check_true(std::sqrt(err4) < 1e-5, "CNNW v4 satisfies ||Ax - y||_2 < 1e-5");

                // Also verify AdaptiveCompressionDecoder neural-prior path with CNNW v4
                CompressedPacketHeader hdr4{};
                hdr4.magic = nn::HYPR_MAGIC;
                hdr4.version = nn::HYPR_VERSION;
                hdr4.flags = nn::OPERATOR_HILBERT | nn::OPERATOR_CS_HADAMARD | nn::CONSTRAINT_POCS;
                hdr4.grid_dim = SIDE;
                hdr4.original_size = N;
                hdr4.compressed_measurements = M;
                hdr4.rademacher_seed = 0x2468ACE0u;

                std::vector<uint8_t> pkt4;
                std::vector<float> rec4(N, 0.0f);
                nn::AdaptiveCompressionEncoder::encode(x_gt, hdr4, pkt4, arena);
                nn::AdaptiveCompressionDecoder::decode(hdr4, pkt4, rec4, arena, 0.0f, 1.0f, &solver4);

                double rec4_energy = 0.0;
                for (float v : rec4) rec4_energy += static_cast<double>(v) * v;
                check_true(std::isfinite(rec4_energy) && rec4_energy > 0.0,
                           "AdaptiveCompressionDecoder end-to-end neural-prior decode with CNNW v4");
            }
            check_true(arena.used() == used_before, "CNNW v4 zero MemoryArena leak");
        }
    }

    check_true(arena.used() == used_root, "Audit Regressions & Invariants Suite zero MemoryArena leak");
    std::cout << "[PASS] Audit Regressions - Dual SIMD Parity, Arena Alignment, CGLS/FBP/ADMM Invariants, 2D Hilbert & CNNW v4\n";
}

static void test_batched_gemm_and_fused_conv() {
    nn::MemoryArena arena(4 * 1024 * 1024, 64);
    const size_t used_before = arena.used();
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 1. Batched GEMM + Fused Epilogue parity across edge shapes & activations
    struct GemmCase { size_t B, IN, OUT; NNActivationKind act; float alpha; };
    const GemmCase cases[] = {
        {7,  5,  7,  NN_ACT_NONE,       0.0f},   // IN < 8, non-multiple B and OUT
        {13, 12, 88, NN_ACT_LEAKY_RELU, 0.01f},  // Wine-like shape
        {32, 64, 64, NN_ACT_RELU,       0.0f},   // Vectorized + ReLU fused
        {64, 128, 128, NN_ACT_LEAKY_RELU, 0.1f}, // Triggers OpenMP multi-threading
    };
    for (const auto& c : cases) {
        std::vector<float> x(c.B * c.IN), w(c.OUT * c.IN), b(c.OUT);
        std::vector<float> y_ref(c.B * c.OUT, 0.0f), y_opt(c.B * c.OUT, 0.0f);
        for (float& v : x) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (float& v : b) v = dist(rng);

        linear_batch_forward_fused_scalar(x.data(), w.data(), b.data(), y_ref.data(), c.B, c.IN, c.OUT, c.act, c.alpha);
        linear_batch_forward_fused_avx2(x.data(), w.data(), b.data(), y_opt.data(), c.B, c.IN, c.OUT, c.act, c.alpha);

        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(y_ref[i] - y_opt[i]));
        }
        check_true(max_diff < 1e-4f, "linear_batch_forward_fused_avx2 matches scalar reference");
    }

    // 2. NeuralNetwork::predict_batch_into parity with predict_into & 0 B Arena leak
    {
        nn::NeuralNetwork net;
        net.add_layer(12, 32, nn::Activation::LeakyReLU, 0.02f);
        net.add_layer(32, 16, nn::Activation::ReLU);
        net.add_layer(16, 6,  nn::Activation::Softmax);

        constexpr size_t B = 19;
        std::vector<float> x_batch(B * 12);
        for (float& v : x_batch) v = dist(rng);

        std::vector<float> y_batch(B * 6, 0.0f);
        net.predict_batch_into(x_batch, y_batch, B, arena);

        std::vector<float> y_single(6, 0.0f);
        float max_diff = 0.0f;
        for (size_t b = 0; b < B; ++b) {
            net.predict_into(std::span<const float>(x_batch.data() + b * 12, 12), y_single, arena);
            for (size_t c = 0; c < 6; ++c) {
                max_diff = std::max(max_diff, std::abs(y_batch[b * 6 + c] - y_single[c]));
            }
        }
        check_true(max_diff < 1e-5f, "NeuralNetwork::predict_batch_into matches predict_into");
    }

    // 3. Fused ReLU Conv1D & Conv2D (3x3 specialized + 5x5 general + OpenMP) parity
    {
        constexpr size_t IC = 8, OC = 12, H = 32, W = 32;
        std::vector<float> x(IC * H * W), w3(OC * IC * 9), b(OC);
        std::vector<float> y_ref(OC * H * W), y_opt(OC * H * W);
        for (float& v : x) v = dist(rng);
        for (float& v : w3) v = dist(rng);
        for (float& v : b) v = dist(rng);

        conv2d_forward_scalar(x.data(), w3.data(), b.data(), y_ref.data(), IC, OC, 3, 3, H, W);
        relu_epilogue_scalar(y_ref.data(), y_ref.size());
        conv2d_forward_fused_relu_avx2(x.data(), w3.data(), b.data(), y_opt.data(), IC, OC, 3, 3, H, W);

        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(y_ref[i] - y_opt[i]));
        }
        check_true(max_diff < 1e-4f, "conv2d_forward_fused_relu_avx2 (3x3 OpenMP) matches scalar+ReLU");
    }
    {
        constexpr size_t IC = 4, OC = 8, K = 3, L = 256;
        std::vector<float> x(IC * L), w(OC * IC * K), b(OC);
        std::vector<float> y_ref(OC * L), y_opt(OC * L);
        for (float& v : x) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (float& v : b) v = dist(rng);

        conv1d_forward_scalar(x.data(), w.data(), b.data(), y_ref.data(), IC, OC, K, L);
        relu_epilogue_scalar(y_ref.data(), y_ref.size());
        conv1d_forward_fused_relu_avx2(x.data(), w.data(), b.data(), y_opt.data(), IC, OC, K, L);

        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(y_ref[i] - y_opt[i]));
        }
        check_true(max_diff < 1e-4f, "conv1d_forward_fused_relu_avx2 matches scalar+ReLU");
    }

    check_true(arena.used() == used_before, "Batched GEMM & Fused Conv zero MemoryArena leak");
    std::cout << "[PASS] High-ROI HPC Kernels - Batched GEMM+Fused Epilogue, 3x3 Unrolled/OpenMP Conv2D & Fused ReLU\n";
}

static void test_hw_profile_json_loader() {
    /* 1. Verify startup constructor autoloaded models/hw_profile.json */
    NNHwConfig initial_cfg{};
    nn_get_hw_config(&initial_cfg);
    const char* loaded_path = nn_get_loaded_hw_profile_path();
    check_true(loaded_path != nullptr && loaded_path[0] != '\0',
               "Startup constructor autoloaded models/hw_profile.json");
    check_true(initial_cfg.omp_threads_gemm > 0 && initial_cfg.omp_threads_conv1d > 0 && initial_cfg.omp_threads_conv2d > 0,
               "Autoloaded hw_profile.json sets positive OpenMP thread counts");

    /* 2. Verify custom valid JSON parses all 6 fields accurately */
    const std::string tmp_valid = "/tmp/cgc_test_hw_valid.json";
    {
        std::ofstream out(tmp_valid, std::ios::binary);
        out << "{\n"
            << "  \"host\": \"unit-test\",\n"
            << "  \"omp_threads_gemm\": 6,\n"
            << "  \"omp_threads_conv1d\": 3,\n"
            << "  \"omp_threads_conv2d\": 5,\n"
            << "  \"omp_min_work_gemm\": 131072,\n"
            << "  \"omp_min_work_conv1d\": 524288,\n"
            << "  \"omp_min_work_conv2d\": 1048576\n"
            << "}\n";
    }
    check_true(nn_load_hw_config_json(tmp_valid.c_str()) == 0, "Valid custom hw_profile JSON returns 0");
    NNHwConfig custom_cfg{};
    nn_get_hw_config(&custom_cfg);
    check_true(custom_cfg.omp_threads_gemm == 6 &&
               custom_cfg.omp_threads_conv1d == 3 &&
               custom_cfg.omp_threads_conv2d == 5 &&
               custom_cfg.omp_min_work_gemm == 131072u &&
               custom_cfg.omp_min_work_conv1d == 524288u &&
               custom_cfg.omp_min_work_conv2d == 1048576u,
               "All 6 NNHwConfig schedule fields parsed accurately from JSON");

    /* 3. Verify transactional rejection on missing, incomplete, out-of-range, or float JSON */
    check_true(nn_load_hw_config_json(nullptr) == -1, "Null filepath rejected");
    check_true(nn_load_hw_config_json("/tmp/cgc_nonexistent_hw_profile_99999.json") == -1, "Missing file rejected");

    const std::string tmp_bad = "/tmp/cgc_test_hw_invalid.json";
    {
        std::ofstream out(tmp_bad, std::ios::binary);
        out << "{ \"omp_threads_gemm\": 999, \"omp_threads_conv1d\": 4, \"omp_threads_conv2d\": 4, "
            << "\"omp_min_work_gemm\": 1024, \"omp_min_work_conv1d\": 1024, \"omp_min_work_conv2d\": 1024 }\n";
    }
    check_true(nn_load_hw_config_json(tmp_bad.c_str()) == -1, "Out-of-range thread count (>256) rejected");

    {
        std::ofstream out(tmp_bad, std::ios::binary);
        out << "{ \"omp_threads_gemm\": 4.5, \"omp_threads_conv1d\": 4, \"omp_threads_conv2d\": 4, "
            << "\"omp_min_work_gemm\": 1024, \"omp_min_work_conv1d\": 1024, \"omp_min_work_conv2d\": 1024 }\n";
    }
    check_true(nn_load_hw_config_json(tmp_bad.c_str()) == -1, "Non-integer float token rejected");

    NNHwConfig after_bad{};
    nn_get_hw_config(&after_bad);
    check_true(after_bad.omp_threads_gemm == 6 && after_bad.omp_min_work_conv2d == 1048576u,
               "Transactional safety: failed JSON loads preserve previous NNHwConfig");

    std::remove(tmp_valid.c_str());
    std::remove(tmp_bad.c_str());

    /* 4. Restore repository calibrated profile */
    check_true(nn_autoload_hw_config() == 0, "nn_autoload_hw_config restores workspace models/hw_profile.json");
    NNHwConfig restored{};
    nn_get_hw_config(&restored);
    check_true(restored.omp_threads_gemm == initial_cfg.omp_threads_gemm &&
               restored.omp_min_work_conv1d == initial_cfg.omp_min_work_conv1d,
               "Restored schedule matches startup calibrated profile");

    std::cout << "[PASS] Hardware Auto-Tuner Runtime Bridge (models/hw_profile.json -> NNHwConfig)\n";
}

static void test_cnnw_v5_conv3d_and_solver() {
    std::mt19937 rng(20261217u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    /* 1. Odd / tail dimensions (D=5, H=7, W=13, IC=3, OC=5) stressing < 8 tail & remainder OC */
    {
        constexpr size_t IC = 3, OC = 5, K = 3, D = 5, H = 7, W = 13;
        std::vector<float> x(IC * D * H * W), w(OC * IC * K * K * K), b(OC);
        std::vector<float> y_ref(OC * D * H * W), y_avx(OC * D * H * W);
        for (float& v : x) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (float& v : b) v = dist(rng);

        conv3d_forward_scalar(x.data(), w.data(), b.data(), y_ref.data(), IC, OC, K, D, H, W);
        relu_epilogue_scalar(y_ref.data(), y_ref.size());
        conv3d_forward_fused_relu_avx2(x.data(), w.data(), b.data(), y_avx.data(), IC, OC, K, D, H, W);

        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(y_ref[i] - y_avx[i]));
        }
        check_true(max_diff < 1e-4f, "conv3d_forward_fused_relu_avx2 (tail W=13, OC=5) matches scalar+ReLU");
    }

    /* 2. Specialized W=16 4-OC x 2-YMM zero-spill fast path (16x16x16, IC=2, OC=16) */
    {
        constexpr size_t IC = 2, OC = 16, K = 3, D = 16, H = 16, W = 16;
        std::vector<float> x(IC * D * H * W), w(OC * IC * K * K * K), b(OC);
        std::vector<float> y_ref(OC * D * H * W), y_avx(OC * D * H * W);
        for (float& v : x) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (float& v : b) v = dist(rng);

        conv3d_forward_scalar(x.data(), w.data(), b.data(), y_ref.data(), IC, OC, K, D, H, W);
        conv3d_forward_avx2(x.data(), w.data(), b.data(), y_avx.data(), IC, OC, K, D, H, W);

        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(y_ref[i] - y_avx[i]));
        }
        check_true(max_diff < 1e-4f, "conv3d_forward_avx2 (W=16 4-OC fast path) matches scalar");
    }

    /* 3. End-to-end ConstrainedSolver CNNW v5 + Hilbert3D Unfold/Fold + Range-Nullspace & Zero-Alloc */
    {
        nn::MemoryArena arena(16 * 1024 * 1024, 64);
        const size_t used_before = arena.used();
        constexpr uint32_t BITS = 4;
        constexpr size_t N = 4096, M = 1024;
        nn::SRHTOperator srht(N, M, 0xCAFEBABE12345678ULL, true);
        nn::UnrolledWeights w5 = nn::UnrolledWeights::make_random(2, 8, 3, 123, 0.05f, 2, 3);
        check_true(w5.version() == 5u && w5.is_3d() && w5.in_channels() == 2u, "CNNW v5 metadata valid");

        nn::ConstrainedSolver solver(w5);
        std::vector<float> x_gt(N), y(M), x_hat(N), ax(M);
        for (float& v : x_gt) v = dist(rng);
        srht.forward(x_gt, y, arena);

        nn::ConstrainedSolver::Config cfg{};
        cfg.use_admm = true;
        cfg.use_box_constraint = true;
        cfg.box_min = -1.0f;
        cfg.box_max =  1.0f;
        cfg.hilbert_bits = BITS;
        cfg.enforce_final_nullspace = true;

        solver.solve_static(srht, y, x_hat, arena, cfg);
        srht.forward(x_hat, ax, arena);

        double err2 = 0.0;
        for (size_t i = 0; i < M; ++i) {
            double d = static_cast<double>(ax[i]) - static_cast<double>(y[i]);
            err2 += d * d;
        }
        check_true(std::sqrt(err2) < 1e-5, "CNNW v5 Conv3D+Hilbert3D ConstrainedSolver satisfies ||Ax - y||_2 < 1e-5");
        check_true(arena.used() == used_before, "CNNW v5 ConstrainedSolver zero MemoryArena leak");
    }

    std::cout << "[PASS] CNNW v5 - 3D Spatial Conv3D (3x3x3 AVX2/OpenMP) + Hilbert3D ADMM Range-Nullspace Solver\n";
}

static void test_dct3d_and_cnnw_v6() {
    std::mt19937 rng(20261219u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    nn::MemoryArena arena(16 * 1024 * 1024, 64);
    const size_t used_before = arena.used();

    std::vector<float> x(4096), y_sc(4096), y_avx(4096), x_rec(4096), scratch(4096);
    for (float& v : x) v = dist(rng);

    dct3d_16_forward_scalar(x.data(), y_sc.data(), scratch.data());
    dct3d_16_forward_avx2(x.data(), y_avx.data(), scratch.data());
    float max_diff_fwd = 0.0f;
    for (size_t i = 0; i < 4096; ++i) max_diff_fwd = std::max(max_diff_fwd, std::abs(y_sc[i] - y_avx[i]));
    check_true(max_diff_fwd < 1e-4f, "dct3d_16_forward_avx2 matches scalar reference");

    dct3d_16_inverse_avx2(y_avx.data(), x_rec.data(), scratch.data());
    float max_diff_inv = 0.0f;
    for (size_t i = 0; i < 4096; ++i) max_diff_inv = std::max(max_diff_inv, std::abs(x[i] - x_rec[i]));
    check_true(max_diff_inv < 1e-5f, "dct3d_16_inverse_avx2(dct3d_16_forward_avx2(x)) == x exact orthonormality");

    {
        uint16_t order[4096];
        dct3d_16_get_mode_order(order);
        std::vector<float> fy(4096), out_sc(4096), out_avx(4096), scr8k(8192);
        for (float& v : fy) v = dist(rng);
        dct3d_16_nullspace_compose_scalar(x.data(), fy.data(), out_sc.data(), order, 289u, scr8k.data());
        dct3d_16_nullspace_compose_avx2(x.data(), fy.data(), out_avx.data(), order, 289u, scr8k.data());
        float max_diff_ns = 0.0f;
        for (size_t i = 0; i < 4096; ++i) max_diff_ns = std::max(max_diff_ns, std::abs(out_sc[i] - out_avx[i]));
        check_true(max_diff_ns < 1e-4f, "dct3d_16_nullspace_compose_avx2 matches scalar reference");
    }

    /* DCT3DOperator + CNNW v6 (IC=4 physics-conditioned [v, u, x_range, |grad(x_range)|]) */
    constexpr size_t M = 288;
    nn::DCT3DOperator dct_op(M, 1u);
    nn::UnrolledWeights w6 = nn::UnrolledWeights::make_random(2, 8, 3, 777, 0.05f, 4, 3);
    check_true(w6.version() == 6u && w6.is_3d() && w6.in_channels() == 4u, "CNNW v6 metadata valid (IC=4)");

    nn::ConstrainedSolver solver(w6);
    std::vector<float> y(M), x_hat(4096), ax(M);
    dct_op.forward(x, y, arena);

    nn::ConstrainedSolver::Config cfg{};
    cfg.use_admm = true;
    cfg.use_box_constraint = true;
    cfg.box_min = -1.5f;
    cfg.box_max =  1.5f;
    cfg.enforce_final_nullspace = true;

    solver.solve_static(dct_op, y, x_hat, arena, cfg);
    dct_op.forward(x_hat, ax, arena);
    double err2 = 0.0;
    for (size_t i = 0; i < M; ++i) {
        double d = static_cast<double>(ax[i]) - static_cast<double>(y[i]);
        err2 += d * d;
    }
    check_true(std::sqrt(err2) < 1e-5, "DCT3DOperator + CNNW v6 ConstrainedSolver satisfies ||Ax - y||_2 < 1e-5");
    check_true(arena.used() == used_before, "DCT3DOperator + CNNW v6 zero MemoryArena leak");

    std::cout << "[PASS] DCT3D-II AVX2 & CNNW v6 Physics-Conditioned [v, u, x_range, |grad|] Range-Nullspace Solver\n";
}

static void test_kspace2d_and_cnnw_v7() {
    nn::MemoryArena arena(16 * 1024 * 1024, 64);
    const size_t used_before = arena.used();

    std::mt19937 rng(20261220);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    /* 1. Non-square (32x64) & square (64x64) 2D Complex FFT scalar vs AVX2 parity + Parseval + Inverse */
    for (auto [H, W] : { std::pair<size_t, size_t>{32u, 64u}, std::pair<size_t, size_t>{64u, 64u} }) {
        const size_t P = H * W;
        std::vector<float> re(P), im(P), f_re_sc(P), f_im_sc(P), f_re_av(P), f_im_av(P), r_re(P), r_im(P), scr(2u * P);
        double e_in = 0.0, e_out = 0.0;
        for (size_t i = 0; i < P; ++i) {
            re[i] = dist(rng);
            im[i] = dist(rng);
            e_in += static_cast<double>(re[i]) * re[i] + static_cast<double>(im[i]) * im[i];
        }
        fft2d_complex_forward_scalar(re.data(), im.data(), f_re_sc.data(), f_im_sc.data(), H, W, scr.data());
        fft2d_complex_forward_avx2(re.data(), im.data(), f_re_av.data(), f_im_av.data(), H, W, scr.data());

        float max_diff_fwd = 0.0f;
        for (size_t i = 0; i < P; ++i) {
            max_diff_fwd = std::max(max_diff_fwd, std::abs(f_re_sc[i] - f_re_av[i]));
            max_diff_fwd = std::max(max_diff_fwd, std::abs(f_im_sc[i] - f_im_av[i]));
            e_out += static_cast<double>(f_re_av[i]) * f_re_av[i] + static_cast<double>(f_im_av[i]) * f_im_av[i];
        }
        check_true(max_diff_fwd < 1e-4f, "fft2d_complex_forward_avx2 matches scalar reference");
        check_true(std::abs(e_in - e_out) / std::max(1.0, e_in) < 1e-5, "fft2d_complex Parseval unitarity ||Fx||_2 == ||x||_2");

        fft2d_complex_inverse_avx2(f_re_av.data(), f_im_av.data(), r_re.data(), r_im.data(), H, W, scr.data());
        float max_diff_inv = 0.0f;
        for (size_t i = 0; i < P; ++i) {
            max_diff_inv = std::max(max_diff_inv, std::abs(re[i] - r_re[i]));
            max_diff_inv = std::max(max_diff_inv, std::abs(im[i] - r_im[i]));
        }
        check_true(max_diff_inv < 1e-5f, "fft2d_complex_inverse_avx2(fft2d_complex_forward_avx2(z)) == z");
    }

    /* 2. KSpace2DOperator Adjoint <Ax, y> == <x, A^T y>, Nullspace parity, and CNNW v7 Range-Nullspace Solver */
    constexpr size_t H = 64u, W = 64u, P = H * W, N = 2u * P;
    auto mask_4x = nn::KSpace2DOperator::make_cartesian_1d_mask(H, W, 4u, 0.08f);
    nn::KSpace2DOperator k_op(H, W, mask_4x);
    const size_t M2 = k_op.range_dim();

    std::vector<float> x(N), y_rand(M2), ax(M2), aty(N), xr(N), fy(N), ns_sc(N), ns_av(N), scr4(4u * P);
    for (float& v : x) v = dist(rng);
    for (float& v : y_rand) v = dist(rng);
    for (float& v : fy) v = dist(rng);

    k_op.forward(x, ax, arena);
    k_op.adjoint(y_rand, aty, arena);
    double lhs = 0.0, rhs = 0.0;
    for (size_t i = 0; i < M2; ++i) lhs += static_cast<double>(ax[i]) * y_rand[i];
    for (size_t i = 0; i < N; ++i)  rhs += static_cast<double>(x[i]) * aty[i];
    check_true(std::abs(lhs - rhs) / std::max(1.0, std::abs(lhs)) < 1e-5, "KSpace2DOperator exact inner-product adjoint <Ax, y> == <x, A^T y>");

    k_op.pinv(ax, xr, arena);
    kspace2d_nullspace_compose_scalar(xr.data(), fy.data(), ns_sc.data(), H, W, mask_4x.data(), mask_4x.size(), scr4.data());
    kspace2d_nullspace_compose_avx2(xr.data(), fy.data(), ns_av.data(), H, W, mask_4x.data(), mask_4x.size(), scr4.data());
    float max_ns = 0.0f;
    for (size_t i = 0; i < N; ++i) max_ns = std::max(max_ns, std::abs(ns_sc[i] - ns_av[i]));
    check_true(max_ns < 1e-4f, "kspace2d_nullspace_compose_avx2 matches scalar reference");

    nn::UnrolledWeights w7 = nn::UnrolledWeights::make_random(2u, 8u, 3u, 2026u, 0.05f, 6u, 2u);
    check_true(w7.version() == 7u && w7.is_complex_2d() && w7.in_channels() == 6u && w7.out_channels() == 2u, "CNNW v7 metadata valid (IC=6, OC=2)");

    nn::ConstrainedSolver solver7(w7);
    std::vector<float> x_hat(N), ax_hat(M2);
    nn::ConstrainedSolver::Config cfg{};
    cfg.use_admm = true;
    cfg.use_box_constraint = true;
    cfg.box_min = -2.0f;
    cfg.box_max =  2.0f;
    cfg.enforce_final_nullspace = true;
    cfg.spatial_height = H;
    cfg.spatial_width  = W;

    solver7.solve_static(k_op, ax, x_hat, arena, cfg);
    k_op.forward(x_hat, ax_hat, arena);
    double err2 = 0.0;
    for (size_t i = 0; i < M2; ++i) {
        double d = static_cast<double>(ax_hat[i]) - static_cast<double>(ax[i]);
        err2 += d * d;
    }
    check_true(std::sqrt(err2) < 1e-5, "KSpace2DOperator + CNNW v7 ConstrainedSolver satisfies ||Ax - y||_2 < 1e-5");
    check_true(arena.used() == used_before, "KSpace2DOperator + CNNW v7 zero MemoryArena leak");

    std::cout << "[PASS] 2D Complex FFT AVX2, KSpace2DOperator & CNNW v7 Complex MRI Range-Nullspace Solver\n";
}

int main() {
    std::cout << "====================================================================\n";
    std::cout << "  HYPERURANION SCIENTIFIC & NEURAL ENGINE - QA VERIFICATION SUITE   \n";
    std::cout << "====================================================================\n";
    test_neural_inference();
    test_memory_arena();
    test_space_filling_bijectivity();
    test_folding_tiling_and_benchmark();
    test_implicit_operators_and_nullspace();
    test_radon_q16_16();
    test_end_to_end_range_nullspace_decoder();
    test_adaptive_pipeline_end_to_end();
    test_analytical_router_metrics_and_decisions();
    test_packet_header_serialization();
    test_adaptive_compression_pipeline_end_to_end();
    test_router_autocorrelation_hurst();
    test_router_spectral_gini();
    test_router_structure_tensor_anisotropy();
    test_hard_constraint_invariance();
    test_pocs_convergence();
    benchmark_unrolled_inference();
    std::cout << "[PASS] Milestone 4 - Constrained Deep Learning & Inference Engine\n";
    test_encoder_decoder_pipeline_dispatch();
    test_snodo4_quantization_tolerance_box();
    test_snodo3_admm_unrolled();
    test_snodo5_2d_cnn_and_fbp();
    test_audit_regressions_and_invariants();
    test_batched_gemm_and_fused_conv();
    test_hw_profile_json_loader();
    test_cnnw_v5_conv3d_and_solver();
    test_dct3d_and_cnnw_v6();
    test_kspace2d_and_cnnw_v7();
    std::cout << "====================================================================\n";
    std::cout << "  TUTTI I TEST INVARIANTI E BENCHMARK SUPERATI CON SUCCESSO!        \n";
    std::cout << "====================================================================\n";
    return 0;
}
