#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <algorithm>
#include <numeric>

#include "memory_arena.hpp"
#include "implicit_operators.hpp"
#include "constrained_solver.hpp"
#include "space_filling_kernels.h"

namespace {

// Classic 2D Shepp-Logan-like medical tomography phantom (dim x dim, values in [0, 1])
void generate_shepp_logan_2d(std::span<float> img, size_t dim) {
    struct Ellipse { float cx, cy, rx, ry, angle, val; };
    const Ellipse ellipses[] = {
        {  0.00f,  0.00f, 0.69f, 0.92f,  0.00f,  1.00f }, // Outer skull
        {  0.00f, -0.02f, 0.66f, 0.87f,  0.00f, -0.80f }, // Inner brain cavity
        {  0.22f,  0.00f, 0.11f, 0.31f, -0.31f, -0.20f }, // Right ventricle
        { -0.22f,  0.00f, 0.16f, 0.41f,  0.31f, -0.20f }, // Left ventricle
        {  0.00f,  0.35f, 0.21f, 0.25f,  0.00f,  0.35f }, // Upper structure
        {  0.00f,  0.10f, 0.05f, 0.05f,  0.00f,  0.40f }, // Center lesion
        { -0.08f, -0.60f, 0.05f, 0.03f,  0.00f,  0.45f }, // Bottom-left spot
        {  0.06f, -0.60f, 0.03f, 0.05f,  0.00f,  0.45f }, // Bottom-right spot
    };

    for (size_t y = 0; y < dim; ++y) {
        float ny = (2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(dim)) - 1.0f;
        for (size_t x = 0; x < dim; ++x) {
            float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(dim)) - 1.0f;
            float v = 0.0f;
            for (const auto& e : ellipses) {
                float dx = nx - e.cx;
                float dy = ny - e.cy;
                float c = std::cos(e.angle);
                float s = std::sin(e.angle);
                float xr = (dx * c + dy * s) / e.rx;
                float yr = (-dx * s + dy * c) / e.ry;
                if (xr * xr + yr * yr <= 1.0f) {
                    v += e.val;
                }
            }
            img[y * dim + x] = std::clamp(v, 0.0f, 1.0f);
        }
    }
}

double compute_psnr(std::span<const float> ref, std::span<const float> rec) {
    double mse = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = static_cast<double>(ref[i]) - static_cast<double>(rec[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(ref.size());
    if (mse < 1e-12) return 99.0;
    return 20.0 * std::log10(1.0 / std::sqrt(mse));
}

// Global SSIM (Wang et al.)
double compute_ssim(std::span<const float> x, std::span<const float> y) {
    const double n = static_cast<double>(x.size());
    double mu_x = 0.0, mu_y = 0.0;
    for (size_t i = 0; i < x.size(); ++i) { mu_x += x[i]; mu_y += y[i]; }
    mu_x /= n; mu_y /= n;

    double vx = 0.0, vy = 0.0, cov = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double dx = x[i] - mu_x;
        double dy = y[i] - mu_y;
        vx += dx * dx;
        vy += dy * dy;
        cov += dx * dy;
    }
    vx /= n; vy /= n; cov /= n;
    constexpr double C1 = 0.01 * 0.01;
    constexpr double C2 = 0.03 * 0.03;
    return ((2.0 * mu_x * mu_y + C1) * (2.0 * cov + C2)) /
           ((mu_x * mu_x + mu_y * mu_y + C1) * (vx + vy + C2));
}

double compute_l2_err(std::span<const float> a, std::span<const float> b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return std::sqrt(s);
}

nn::UnrolledWeights load_best_weights() {
    const char* candidates[] = {
        "models/unrolled_weights.bin",
        "../models/unrolled_weights.bin",
        "weights/unrolled_weights.bin",
        "../weights/unrolled_weights.bin"
    };
    for (const char* p : candidates) {
        if (std::ifstream(p).good()) {
            return nn::UnrolledWeights::load_mmap(p);
        }
    }
    return nn::UnrolledWeights::make_random(3, 16, 3, 42, 0.1f);
}

} // namespace

int main() {
    std::cout << "===================================================================================\n";
    std::cout << "  MILESTONE 5 - BENCHMARK 1: STATIC 2D TOMOGRAPHY (SHEPP-LOGAN 64x64 PHANTOM)\n";
    std::cout << "===================================================================================\n";

    constexpr size_t DIM = 64;
    constexpr size_t N = DIM * DIM; // 4096 pixels
    constexpr size_t M = N / 4;     // 1024 measurements (4.0x compression)

    nn::MemoryArena arena(32 * 1024 * 1024, 64);
    nn::UnrolledWeights weights = load_best_weights();
    nn::ConstrainedSolver solver(weights);

    std::vector<float> phantom(N, 0.0f);
    generate_shepp_logan_2d(phantom, DIM);

    // 1. SRHT Compressive Sensing (with 2D Hilbert ordering for spatial locality)
    {
        nn::ArenaScope scope(arena);
        auto folded  = arena.allocate_span<float>(N, 64);
        auto y       = arena.allocate_span<float>(M, 64);
        auto x_pinv  = arena.allocate_span<float>(N, 64);
        auto x_nn    = arena.allocate_span<float>(N, 64);
        auto rec_lin = arena.allocate_span<float>(N, 64);
        auto rec_nn  = arena.allocate_span<float>(N, 64);
        auto Ax      = arena.allocate_span<float>(M, 64);

        const uint32_t bits = 6; // 2^6 = 64
        for (uint32_t yy = 0; yy < DIM; ++yy) {
            for (uint32_t xx = 0; xx < DIM; ++xx) {
                folded[hilbert2d_xy2d_lut(bits, xx, yy)] = phantom[yy * DIM + xx];
            }
        }

        nn::SRHTOperator srht(N, M, 0xCAFEBABE12345678ULL, true);
        srht.forward(folded, y, arena);

        // Baseline: linear A^+ y
        auto t0 = std::chrono::high_resolution_clock::now();
        srht.pinv(y, x_pinv, arena);
        auto t1 = std::chrono::high_resolution_clock::now();
        auto us_lin = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

        for (uint32_t yy = 0; yy < DIM; ++yy)
            for (uint32_t xx = 0; xx < DIM; ++xx)
                rec_lin[yy * DIM + xx] = x_pinv[hilbert2d_xy2d_lut(bits, xx, yy)];

        // ConstrainedSolver (Unrolled Neural Prior + Hard Null-Space + Box [0,1])
        nn::ConstrainedSolver::Config cfg{};
        cfg.use_box_constraint = true;
        cfg.box_min = 0.0f;
        cfg.box_max = 1.0f;
        cfg.enforce_final_nullspace = true;

        auto t2 = std::chrono::high_resolution_clock::now();
        solver.solve(srht, y, x_nn, arena, cfg);
        auto t3 = std::chrono::high_resolution_clock::now();
        auto us_nn = std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count();

        srht.forward(x_nn, Ax, arena);
        double hard_err = compute_l2_err(Ax, y);

        for (uint32_t yy = 0; yy < DIM; ++yy)
            for (uint32_t xx = 0; xx < DIM; ++xx)
                rec_nn[yy * DIM + xx] = x_nn[hilbert2d_xy2d_lut(bits, xx, yy)];

        std::cout << "\n[Operator 1: 2D Hilbert + SRHT Compressive Sensing (4.0x compression, N=" << N << ", M=" << M << ")]\n";
        std::cout << "  Linear A^+y Baseline   | Latency: " << std::setw(6) << us_lin << " us | PSNR: "
                  << std::fixed << std::setprecision(2) << compute_psnr(phantom, rec_lin)
                  << " dB | SSIM: " << std::setprecision(4) << compute_ssim(phantom, rec_lin) << "\n";
        std::cout << "  ConstrainedSolver (NN) | Latency: " << std::setw(6) << us_nn << " us | PSNR: "
                  << std::fixed << std::setprecision(2) << compute_psnr(phantom, rec_nn)
                  << " dB | SSIM: " << std::setprecision(4) << compute_ssim(phantom, rec_nn)
                  << " | ||Ax-y||_2: " << std::scientific << std::setprecision(2) << hard_err << "\n";

        if (hard_err > 1e-4) {
            std::cerr << "[FAIL] SRHT Tomography hard constraint violated!\n";
            return 1;
        }
    }

    // 2. Discrete Radon Transform Q16.16 (16 angles x 64 rays = 1024 measurements, 4.0x compression)
    {
        nn::ArenaScope scope(arena);
        constexpr size_t ANGLES = 16;
        constexpr size_t RAYS   = 64;
        nn::RadonOperator radon(DIM, ANGLES, RAYS, 40);

        auto sino   = arena.allocate_span<float>(radon.range_dim(), 64);
        auto x_cg   = arena.allocate_span<float>(N, 64);
        auto x_nn   = arena.allocate_span<float>(N, 64);
        auto Ax     = arena.allocate_span<float>(radon.range_dim(), 64);

        radon.forward(phantom, sino, arena);

        auto t0 = std::chrono::high_resolution_clock::now();
        radon.pinv(sino, x_cg, arena);
        auto t1 = std::chrono::high_resolution_clock::now();
        auto us_cg = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

        nn::ConstrainedSolver::Config cfg{};
        cfg.use_box_constraint = true;
        cfg.box_min = 0.0f;
        cfg.box_max = 1.0f;
        cfg.enforce_final_nullspace = true;

        auto t2 = std::chrono::high_resolution_clock::now();
        solver.solve(radon, sino, x_nn, arena, cfg);
        auto t3 = std::chrono::high_resolution_clock::now();
        auto us_nn = std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count();

        radon.forward(x_nn, Ax, arena);
        double hard_err = compute_l2_err(Ax, sino);

        std::cout << "\n[Operator 2: Discrete Radon Q16.16 (" << ANGLES << " angles x " << RAYS << " rays, 4.0x compression)]\n";
        std::cout << "  Radon CG Pseudo-Inv    | Latency: " << std::setw(6) << us_cg << " us | PSNR: "
                  << std::fixed << std::setprecision(2) << compute_psnr(phantom, x_cg)
                  << " dB | SSIM: " << std::setprecision(4) << compute_ssim(phantom, x_cg) << "\n";
        std::cout << "  ConstrainedSolver (NN) | Latency: " << std::setw(6) << us_nn << " us | PSNR: "
                  << std::fixed << std::setprecision(2) << compute_psnr(phantom, x_nn)
                  << " dB | SSIM: " << std::setprecision(4) << compute_ssim(phantom, x_nn)
                  << " | ||Ax-y||_2: " << std::scientific << std::setprecision(2) << hard_err << "\n";
    }

    if (arena.used() != 0) {
        std::cerr << "[FAIL] MemoryArena leak detected: " << arena.used() << " B\n";
        return 1;
    }
    std::cout << "\n[PASS] Benchmark 1 (Static 2D Tomography) completed | MemoryArena used: 0 B\n";
    return 0;
}
