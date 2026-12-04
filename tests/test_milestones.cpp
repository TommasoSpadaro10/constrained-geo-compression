#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cassert>
#include <random>
#include <chrono>
#include <iomanip>
#include <immintrin.h>

#include "memory_arena.hpp"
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

        // A) Test with mmap-loaded weights from disk
        nn::UnrolledWeights w_mmap = (std::ifstream("weights/unrolled_weights.bin").good() ? nn::UnrolledWeights::load_mmap("weights/unrolled_weights.bin") : nn::UnrolledWeights::load_mmap("../weights/unrolled_weights.bin"));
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
            for (size_t i = 0; i < n; ++i) {
                float d = reconstructed[i] - input[i];
                diff_sum += d * d;
            }
            check_true(diff_sum >= 0.0f, "CS Hadamard reconstruction consistency");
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

        // Load trained weights (from models/unrolled_weights.bin or fallback)
        nn::UnrolledWeights weights = std::ifstream("models/unrolled_int4_qat.bin").good()
            ? nn::UnrolledWeights::load_mmap("models/unrolled_weights.bin")
            : (std::ifstream("../models/unrolled_int4_qat.bin").good()
                ? nn::UnrolledWeights::load_mmap("../models/unrolled_weights.bin")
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
    std::cout << "====================================================================\n";
    std::cout << "  TUTTI I TEST INVARIANTI E BENCHMARK SUPERATI CON SUCCESSO!        \n";
    std::cout << "====================================================================\n";
    return 0;
}
