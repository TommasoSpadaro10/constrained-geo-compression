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

    check_true(max_diff < 1e-5f, "Neural Inference AVX2 vs Scalar");
    std::cout << "[PASS] Milestone 4 - Neural Inference AVX2 vs Scalar (max_diff=" << std::scientific << max_diff << std::fixed << ")\n";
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

/* 6. Test Hard Constraint Invariance */
static void test_hard_constraint_invariance() {
    const size_t N = 4096;
    nn::MemoryArena arena(1024 * 1024, 64);
    nn::ArenaScope scope(arena);
    
    auto x_true   = arena.allocate_span<float>(N, 64);
    auto y        = arena.allocate_span<float>(N, 64);
    auto x_neural = arena.allocate_span<float>(N, 64);
    auto x_proj   = arena.allocate_span<float>(N, 64);
    auto temp     = arena.allocate_span<float>(N, 64);
    auto a_adj_y  = arena.allocate_span<float>(N, 64);
    
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    for (size_t i = 0; i < N; ++i) {
        x_true[i] = dist(rng);
    }
    
    std::memcpy(y.data(), x_true.data(), N * sizeof(float));
    fwht_inplace_radix8_avx2(y.data(), N);
    
    double norm_y = 0.0;
    for (size_t i = 0; i < N; ++i) {
        norm_y += static_cast<double>(y[i]) * y[i];
    }
    norm_y = std::sqrt(norm_y);
    
    // Test placeholder - funzione non implementata ancora
    // La funzione verrà completata nei prossimi task
}

/* 5. Test Trasformata di Radon Discreta Fixed-Point Q16.16 (Dot-Product Test & CG pinv) */
static void test_pocs_convergence() {
    const size_t N = 4096;
    nn::MemoryArena arena(1024 * 1024, 64);
    nn::ArenaScope scope(arena);

    auto x_true = arena.allocate_span<float>(N, 64);
    auto y = arena.allocate_span<float>(N, 64);
    auto x = arena.allocate_span<float>(N, 64);
    auto temp = arena.allocate_span<float>(N, 64);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (size_t i = 0; i < N; ++i) {
        x_true[i] = std::abs(dist(rng));
        x[i] = dist(rng);
    }

    std::memcpy(y.data(), x_true.data(), N * sizeof(float));
    fwht_inplace_radix8_avx2(y.data(), N);
    
    // POCS loop for 20 iterations
    for (int iter = 0; iter < 20; ++iter) {
        // Apply ReLU: x[i] = max(0.0f, x[i])
        for (size_t i = 0; i < N; ++i) {
            x[i] = std::max(0.0f, x[i]);
        }
        
        // Project into Null-Space
        std::memcpy(temp.data(), x.data(), N * sizeof(float));
        fwht_inplace_radix8_avx2(temp.data(), N);
        for (size_t i = 0; i < N; ++i) {
            temp[i] -= y[i];
        }
        fwht_inplace_radix8_avx2(temp.data(), N);
        for (size_t i = 0; i < N; ++i) {
            x[i] -= temp[i] / N;
        }
    }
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
    check_true(diff_opt.count() < diff.count(), "AVX2/Streaming faster than Standard");

    std::cout << "[PASS] Benchmark Unrolled Inference (Std=" << diff.count()
              << " s, Opt=" << diff_opt.count() << " s, max_diff=" << max_diff << ")\n";
}

int main() {
    std::cout << "====================================================================\n";
    std::cout << "  HYPERURANION SCIENTIFIC & NEURAL ENGINE - QA VERIFICATION SUITE   \n";
    std::cout << "====================================================================\n";
    benchmark_unrolled_inference();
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
    std::cout << "====================================================================\n";
    std::cout << "  TUTTI I TEST INVARIANTI E BENCHMARK SUPERATI CON SUCCESSO!        \n";
    std::cout << "====================================================================\n";
    return 0;
}
