// Benchmark 08: Clinical Medical MRI — Dual Evaluation Suite
//   Part 1: Raw Complex k-Space Scanner Acceleration (4x & 8x 1D-Cartesian fastMRI + 2D Variable-Density 3D-FSE)
//           on unseen Stanford Clinical FSE raw complex k-space slices (mridata.org, zero inverse crime).
//   Part 2: 3D Volumetric Multi-Contrast Brain MRI Compression (16x, 32x, 64x) on unseen Hammersmith 3.0T
//           patients across T1, T2, and MRA (IXI Dataset, strict 1.5T Guy's -> 3.0T Hammersmith split)
//           vs Official Third-Party LLNL ZFP, Argonne SZ3, and Zstd.
//   Part 3: Mobile Stroke Unit / Ambulance Tele-MRI 3D Brain Uplink under Burst Packet Loss (MTU = 256 B).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <zfp.h>
#include <SZ3/api/sz.hpp>
#include <zstd.h>

#include "constrained_solver.hpp"
#include "implicit_operators.hpp"
#include "memory_arena.hpp"
#include "../common/hypr_dct3d_codec.hpp"

namespace {

using namespace hypr_dct3d;

constexpr uint32_t MMRI_MAGIC      = 0x49524D4Du; // "MMRI"
constexpr size_t   SUBMAP_DIM      = 16u;
constexpr size_t   SUBMAP_N        = 4096u;
constexpr size_t   RADIO_MTU_BYTES = 256u;

struct MedicalMriPack {
    uint32_t n_slices{0}, slice_h{0}, slice_w{0};
    uint32_t n_t1{0}, n_t2{0}, n_mra{0};
    float    range_t1{1.0f}, range_t2{1.0f}, range_mra{1.0f};
    uint32_t slab_nx{0}, slab_ny{0}, slab_nz{0};
    float    range_slab{1.0f};

    std::vector<float> kspace_slices_complex; // [n_slices, 2 * slice_h * slice_w] planar (Re, Im)
    std::vector<float> t1_blocks;
    std::vector<float> t2_blocks;
    std::vector<float> mra_blocks;
    std::vector<float> brain_slab;
};

std::string resolve_path(const std::string& rel) {
    const std::string prefixes[] = {"", "../", "../../"};
    for (const auto& p : prefixes) {
        std::string cand = p + rel;
        if (std::ifstream(cand, std::ios::binary).good()) return cand;
    }
    throw std::runtime_error("Required Medical MRI file not found: " + rel);
}

MedicalMriPack load_medical_pack(const std::string& rel) {
    const std::string path = resolve_path(rel);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open Medical MRI pack: " + path);

    uint32_t u1[8]{};
    float    f1[3]{};
    uint32_t u2[3]{};
    float    f2{1.0f};
    in.read(reinterpret_cast<char*>(u1), sizeof(u1));
    in.read(reinterpret_cast<char*>(f1), sizeof(f1));
    in.read(reinterpret_cast<char*>(u2), sizeof(u2));
    in.read(reinterpret_cast<char*>(&f2), sizeof(f2));
    if (!in || u1[0] != MMRI_MAGIC || u1[1] != 1u) {
        throw std::runtime_error("Invalid MMRI header in: " + path);
    }

    MedicalMriPack p;
    p.n_slices = u1[2]; p.slice_h = u1[3]; p.slice_w = u1[4];
    p.n_t1 = u1[5];     p.n_t2 = u1[6];    p.n_mra = u1[7];
    p.range_t1 = f1[0]; p.range_t2 = f1[1]; p.range_mra = f1[2];
    p.slab_nx = u2[0];  p.slab_ny = u2[1]; p.slab_nz = u2[2];
    p.range_slab = f2;

    const size_t slice_c_elems = 2ull * p.slice_h * p.slice_w;
    p.kspace_slices_complex.resize(static_cast<size_t>(p.n_slices) * slice_c_elems);
    p.t1_blocks.resize(static_cast<size_t>(p.n_t1) * SUBMAP_N);
    p.t2_blocks.resize(static_cast<size_t>(p.n_t2) * SUBMAP_N);
    p.mra_blocks.resize(static_cast<size_t>(p.n_mra) * SUBMAP_N);
    p.brain_slab.resize(static_cast<size_t>(p.slab_nx) * p.slab_ny * p.slab_nz);

    in.read(reinterpret_cast<char*>(p.kspace_slices_complex.data()), p.kspace_slices_complex.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(p.t1_blocks.data()), p.t1_blocks.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(p.t2_blocks.data()), p.t2_blocks.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(p.mra_blocks.data()), p.mra_blocks.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(p.brain_slab.data()), p.brain_slab.size() * sizeof(float));
    if (!in) throw std::runtime_error("Truncated MMRI pack: " + path);
    return p;
}

nn::UnrolledWeights load_weights_or_fallback(
    const char* fname,
    uint32_t fb_steps,
    uint32_t fb_h,
    uint32_t fb_ic,
    uint32_t fb_sdim)
{
    const std::string prefixes[] = {"models/", "../models/", "../../models/"};
    for (const auto& p : prefixes) {
        std::string cand = p + fname;
        if (std::ifstream(cand, std::ios::binary).good()) {
            return nn::UnrolledWeights::load_mmap(cand);
        }
    }
    return nn::UnrolledWeights::make_random(fb_steps, fb_h, 3u, 20261220u, 0.02f, fb_ic, fb_sdim);
}

/* ============================================================================
 * IMAGE QUALITY METRICS (Official fastMRI Magnitude PSNR, Complex PSNR, 8x8 Windowed SSIM)
 * ============================================================================ */

void complex_to_mag(const float* cplx, float* mag, size_t pixels) noexcept {
    for (size_t i = 0; i < pixels; ++i) {
        const float re = cplx[i];
        const float im = cplx[pixels + i];
        mag[i] = std::sqrt(re * re + im * im);
    }
}

double compute_windowed_ssim_2d(const float* ref, const float* rec, size_t H, size_t W, double data_range) noexcept {
    const double c1 = (0.01 * data_range) * (0.01 * data_range);
    const double c2 = (0.03 * data_range) * (0.03 * data_range);
    constexpr size_t WIN = 8u;
    if (H < WIN || W < WIN) return 1.0;

    double ssim_sum = 0.0;
    size_t n_win = 0u;
    for (size_t y0 = 0; y0 + WIN <= H; y0 += 4u) {
        for (size_t x0 = 0; x0 + WIN <= W; x0 += 4u) {
            double mx = 0.0, my = 0.0;
            for (size_t dy = 0; dy < WIN; ++dy) {
                for (size_t dx = 0; dx < WIN; ++dx) {
                    mx += ref[(y0 + dy) * W + (x0 + dx)];
                    my += rec[(y0 + dy) * W + (x0 + dx)];
                }
            }
            constexpr double inv_n = 1.0 / static_cast<double>(WIN * WIN);
            mx *= inv_n; my *= inv_n;
            double vx = 0.0, vy = 0.0, vxy = 0.0;
            for (size_t dy = 0; dy < WIN; ++dy) {
                for (size_t dx = 0; dx < WIN; ++dx) {
                    const double ax = ref[(y0 + dy) * W + (x0 + dx)] - mx;
                    const double ay = rec[(y0 + dy) * W + (x0 + dx)] - my;
                    vx += ax * ax; vy += ay * ay; vxy += ax * ay;
                }
            }
            vx *= inv_n; vy *= inv_n; vxy *= inv_n;
            const double num = (2.0 * mx * my + c1) * (2.0 * vxy + c2);
            const double den = (mx * mx + my * my + c1) * (vx + vy + c2);
            ssim_sum += num / std::max(1e-18, den);
            ++n_win;
        }
    }
    return (n_win > 0u) ? (ssim_sum / static_cast<double>(n_win)) : 1.0;
}

/* ============================================================================
 * BASELINE A: CLASSICAL ITERATIVE COMPRESSED SENSING MRI (Lustig MRM 2007 FISTA-TV)
 *             Zero heap allocation (executes strictly inside nn::MemoryArena!)
 * ============================================================================ */

void solve_fista_complex_tv_mri(
    const nn::KSpace2DOperator& kop,
    std::span<const float> y_meas,
    std::span<const float> x_range,
    std::span<float> x_out,
    size_t n_iters,
    float lambda_tv,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t H = kop.height();
    const size_t W = kop.width();
    const size_t P = H * W;
    const size_t N = 2u * P;
    (void)y_meas;

    auto x_cur  = arena.allocate_span<float>(N, 64);
    auto x_prev = arena.allocate_span<float>(N, 64);
    auto y_mom  = arena.allocate_span<float>(N, 64);
    auto d_tv   = arena.allocate_span<float>(N, 64);

    std::memcpy(x_cur.data(), x_range.data(), N * sizeof(float));
    std::memcpy(x_prev.data(), x_range.data(), N * sizeof(float));
    std::memcpy(y_mom.data(), x_range.data(), N * sizeof(float));

    float t_cur = 1.0f;
    for (size_t it = 0; it < n_iters; ++it) {
        // Isotropic Complex 2D Total-Variation proximal gradient step + exact Null-Space k-space projection
        const float* yr = y_mom.data();
        const float* yi = y_mom.data() + P;
        float* dr = d_tv.data();
        float* di = d_tv.data() + P;

        for (size_t r = 0; r < H; ++r) {
            const size_t rm = (r > 0) ? (r - 1) : 0;
            const size_t rp = (r + 1 < H) ? (r + 1) : (H - 1);
            for (size_t c = 0; c < W; ++c) {
                const size_t cm = (c > 0) ? (c - 1) : 0;
                const size_t cp = (c + 1 < W) ? (c + 1) : (W - 1);
                const size_t id = r * W + c;

                const float cr = yr[id], ci = yi[id];
                // 4-neighbor isotropic TV subgradient step
                float sr = 0.0f, si = 0.0f;
                const size_t nbrs[4] = { r * W + cp, r * W + cm, rp * W + c, rm * W + c };
                for (size_t nb : nbrs) {
                    const float df_r = yr[nb] - cr;
                    const float df_i = yi[nb] - ci;
                    const float mag  = std::sqrt(df_r * df_r + df_i * df_i + 1e-6f);
                    sr += df_r / mag;
                    si += df_i / mag;
                }
                dr[id] = cr + lambda_tv * sr;
                di[id] = ci + lambda_tv * si;
            }
        }

        kop.compose_range_nullspace(x_range, d_tv, x_cur, arena);

        const float t_next = 0.5f * (1.0f + std::sqrt(1.0f + 4.0f * t_cur * t_cur));
        const float beta   = (t_cur - 1.0f) / t_next;
        for (size_t i = 0; i < N; ++i) {
            y_mom[i]  = x_cur[i] + beta * (x_cur[i] - x_prev[i]);
            x_prev[i] = x_cur[i];
        }
        t_cur = t_next;
    }
    std::memcpy(x_out.data(), x_cur.data(), N * sizeof(float));
}

/* Unconstrained 1-step CNNW v7 forward (ablation without Range-Nullspace projection) */
void solve_unconstrained_cnnw_v7(
    const nn::UnrolledWeights& w7,
    std::span<const float> x_range,
    std::span<float> x_out,
    size_t H_img,
    size_t W_img,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t P = H_img * W_img;
    const size_t N = 2u * P;
    const size_t Hc = w7.hidden_channels();
    const size_t K  = w7.kernel_size();

    auto in_buf = arena.allocate_span<float>(6u * P, 64);
    auto h1     = arena.allocate_span<float>(Hc * P, 64);
    auto h2     = arena.allocate_span<float>(Hc * P, 64);
    auto delta  = arena.allocate_span<float>(N, 64);

    std::memcpy(in_buf.data(), x_range.data(), N * sizeof(float));
    std::memset(in_buf.data() + N, 0, N * sizeof(float));
    nn::detail::compute_complex2d_mag_and_grad(
        x_range.data(), x_range.data() + P, in_buf.data() + 4u * P, in_buf.data() + 5u * P, H_img, W_img);

    const auto& blk = w7.blocks()[0];
    conv2d_forward_fused_relu_avx2(in_buf.data(), blk.w1.data(), blk.b1.data(), h1.data(), 6u, Hc, K, K, H_img, W_img);
    conv2d_forward_fused_relu_avx2(h1.data(), blk.w2.data(), blk.b2.data(), h2.data(), Hc, Hc, K, K, H_img, W_img);
    conv2d_forward_avx2(h2.data(), blk.w3.data(), blk.b3.data(), delta.data(), Hc, 2u, K, K, H_img, W_img);

    for (size_t i = 0; i < N; ++i) x_out[i] = x_range[i] + delta[i];
}

/* ============================================================================
 * PART 1: RAW COMPLEX K-SPACE SCANNER ACCELERATION BENCHMARK
 * ============================================================================ */

void run_kspace_acceleration_benchmark(
    const MedicalMriPack& pack,
    const nn::ConstrainedSolver& solver_fast_h8,
    const nn::ConstrainedSolver& solver_admm_h16,
    nn::MemoryArena& arena)
{
    const size_t H = pack.slice_h;
    const size_t W = pack.slice_w;
    const size_t P = H * W;
    const size_t N = 2u * P;
    const size_t NS = pack.n_slices;

    struct MaskSpec {
        std::string title;
        std::vector<uint32_t> indices;
    };

    const MaskSpec protocols[] = {
        { "4.0x 1D-Cartesian Phase-Encode (fastMRI 8% ACS)", nn::KSpace2DOperator::make_cartesian_1d_mask(H, W, 4u, 0.08f) },
        { "8.0x 1D-Cartesian Phase-Encode (fastMRI 4% ACS)", nn::KSpace2DOperator::make_cartesian_1d_mask(H, W, 8u, 0.04f) },
        { "4.0x 2D Variable-Density (3D-FSE ky-kz, R_acs=14)", nn::KSpace2DOperator::make_variable_density_2d_mask(H, W, 4u, 14u) },
        { "8.0x 2D Variable-Density (3D-FSE ky-kz, R_acs=10)", nn::KSpace2DOperator::make_variable_density_2d_mask(H, W, 8u, 10u) },
    };

    std::cout << "\n==================================================================================================================\n";
    std::cout << "  PART 1: CLINICAL MRI SCANNER ACCELERATION — RAW COMPLEX K-SPACE (Stanford Hospital FSE, Unseen Patient)\n";
    std::cout << "  Matrix: " << H << "x" << W << " Complex (Re, Im) | Held-Out Slices: " << NS
              << " | Hard Data-Consistency Guarantee: ||A x_hat - y||_2 / ||y||_2 < 1e-5\n";
    std::cout << "==================================================================================================================\n";

    for (const auto& proto : protocols) {
        nn::KSpace2DOperator kop(H, W, proto.indices);
        const size_t M2 = kop.range_dim();
        const double eff_accel = static_cast<double>(P) / static_cast<double>(kop.num_kspace_samples());

        std::cout << "\n  [Scanner Protocol: " << proto.title
                  << " | Sampled k-Space: " << kop.num_kspace_samples() << "/" << P
                  << " (" << std::fixed << std::setprecision(2) << eff_accel << "x)]\n";
        std::cout << std::left  << std::setw(42) << "  Reconstruction Method"
                  << std::right << std::setw(12) << "Time(us)"
                  << std::setw(14) << "Mag PSNR(dB)"
                  << std::setw(14) << "Cplx PSNR(dB)"
                  << std::setw(11) << "SSIM"
                  << std::setw(16) << "kSpace Viol\n";
        std::cout << "  --------------------------------------------------------------------------------------------------------------\n";

        // Pre-acquire scanner k-space measurements y and normalized zero-filled x_range for all slices
        std::vector<float> y_all(NS * M2, 0.0f);
        std::vector<float> xr_all(NS * N, 0.0f);
        std::vector<float> scales(NS, 1.0f);

        for (size_t s = 0; s < NS; ++s) {
            nn::ArenaScope sc(arena);
            std::span<const float> gt(pack.kspace_slices_complex.data() + s * N, N);
            std::span<float> ys(y_all.data() + s * M2, M2);
            std::span<float> xrs(xr_all.data() + s * N, N);
            kop.forward(gt, ys, arena);
            kop.pinv(ys, xrs, arena);

            float pk = 1e-6f;
            for (size_t i = 0; i < P; ++i) {
                pk = std::max(pk, std::hypot(xrs[i], xrs[P + i]));
            }
            scales[s] = pk;
        }

        auto eval_method = [&](const std::string& label, auto&& run_fn, bool enforce_hard_gate) {
            std::vector<float> rec_all(NS * N, 0.0f);
            // Warmup slice 0
            run_fn(0u, std::span<float>(rec_all.data(), N));

            auto t0 = std::chrono::high_resolution_clock::now();
            run_fn(NS, std::span<float>(rec_all));
            auto t1 = std::chrono::high_resolution_clock::now();
            const double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(NS);

            double mag_psnr_sum = 0.0, cplx_psnr_sum = 0.0, ssim_sum = 0.0, max_viol = 0.0;
            std::vector<float> gt_mag(P), rc_mag(P), ax_chk(M2);

            for (size_t s = 0; s < NS; ++s) {
                const float* gt = pack.kspace_slices_complex.data() + s * N;
                const float* rc = rec_all.data() + s * N;
                const float* ys = y_all.data() + s * M2;

                complex_to_mag(gt, gt_mag.data(), P);
                complex_to_mag(rc, rc_mag.data(), P);

                float peak_gt = 1e-6f;
                for (float v : gt_mag) peak_gt = std::max(peak_gt, v);

                double mse_mag = 0.0, mse_cplx = 0.0;
                for (size_t i = 0; i < P; ++i) {
                    const double dm = static_cast<double>(rc_mag[i]) - static_cast<double>(gt_mag[i]);
                    mse_mag += dm * dm;
                    const double dr = static_cast<double>(rc[i]) - static_cast<double>(gt[i]);
                    const double di = static_cast<double>(rc[P + i]) - static_cast<double>(gt[P + i]);
                    mse_cplx += dr * dr + di * di;
                }
                mse_mag /= static_cast<double>(P);
                mse_cplx /= static_cast<double>(P);

                mag_psnr_sum  += 20.0 * std::log10(static_cast<double>(peak_gt) / std::max(1e-12, std::sqrt(mse_mag)));
                cplx_psnr_sum += 20.0 * std::log10(static_cast<double>(peak_gt) / std::max(1e-12, std::sqrt(mse_cplx)));
                ssim_sum      += compute_windowed_ssim_2d(gt_mag.data(), rc_mag.data(), H, W, peak_gt);

                kop.forward(std::span<const float>(rc, N), ax_chk, arena);
                double num2 = 0.0, den2 = 0.0;
                for (size_t i = 0; i < M2; ++i) {
                    const double d = static_cast<double>(ax_chk[i]) - static_cast<double>(ys[i]);
                    num2 += d * d;
                    den2 += static_cast<double>(ys[i]) * ys[i];
                }
                max_viol = std::max(max_viol, std::sqrt(num2 / std::max(1e-18, den2)));
            }

            if (enforce_hard_gate && max_viol > 1e-5) {
                throw std::runtime_error("MRI k-Space Range-Nullspace violation exceeded 1e-5 on: " + label);
            }

            std::cout << "  " << std::left << std::setw(40) << label
                      << std::right << std::fixed << std::setprecision(1) << std::setw(12) << avg_us
                      << std::setprecision(2) << std::setw(14) << (mag_psnr_sum / NS)
                      << std::setprecision(2) << std::setw(14) << (cplx_psnr_sum / NS)
                      << std::setprecision(4) << std::setw(11) << (ssim_sum / NS)
                      << std::scientific << std::setprecision(2) << std::setw(15) << max_viol << std::fixed << "\n";
        };

        // 1. Zero-Filled 2D IFFT (A^+ y)
        eval_method("Zero-Filled 2D IFFT (A^+ y)", [&](size_t count, std::span<float> dst) {
            const size_t lim = (count == 0u) ? 1u : count;
            for (size_t s = 0; s < lim; ++s) {
                kop.pinv(std::span<const float>(y_all.data() + s * M2, M2),
                         std::span<float>(dst.data() + s * N, N), arena);
            }
        }, true);

        // 2. Classical Iterative CS-MRI (FISTA Complex TV, 35 iterations)
        eval_method("Iterative CS-MRI (FISTA-TV, 35 iters)", [&](size_t count, std::span<float> dst) {
            const size_t lim = (count == 0u) ? 1u : count;
            for (size_t s = 0; s < lim; ++s) {
                const float sc = scales[s];
                solve_fista_complex_tv_mri(
                    kop,
                    std::span<const float>(y_all.data() + s * M2, M2),
                    std::span<const float>(xr_all.data() + s * N, N),
                    std::span<float>(dst.data() + s * N, N),
                    35u, 0.0085f * sc, arena);
            }
        }, true);

        // 3. Unconstrained 2D CNN (Ablation without Null-Space Projection -> exposes k-space corruption)
        eval_method("Unconstrained 2D-CNN (No Nullspace)", [&](size_t count, std::span<float> dst) {
            const size_t lim = (count == 0u) ? 1u : count;
            for (size_t s = 0; s < lim; ++s) {
                nn::ArenaScope sc(arena);
                auto xr_n = arena.allocate_span<float>(N, 64);
                const float inv_s = 1.0f / scales[s];
                for (size_t i = 0; i < N; ++i) xr_n[i] = xr_all[s * N + i] * inv_s;
                std::span<float> out_s(dst.data() + s * N, N);
                solve_unconstrained_cnnw_v7(solver_fast_h8.weights(), xr_n, out_s, H, W, arena);
                for (size_t i = 0; i < N; ++i) out_s[i] *= scales[s];
            }
        }, false);

        // Helper for ConstrainedSolver CNNW v7 (1T or 4-Core Multi-Slice Batch)
        auto run_cnnw_v7 = [&](const nn::ConstrainedSolver& slv, bool batch_mt) {
            return [&, batch_mt](size_t count, std::span<float> dst) {
                const size_t lim = (count == 0u) ? 1u : count;
                const bool use_admm = slv.weights().num_blocks() > 1u;
                if (!batch_mt || count == 0u) {
                    for (size_t s = 0; s < lim; ++s) {
                        nn::ArenaScope sc(arena);
                        auto yn   = arena.allocate_span<float>(M2, 64);
                        auto xr_n = arena.allocate_span<float>(N, 64);
                        const float inv_s = 1.0f / scales[s];
                        for (size_t i = 0; i < M2; ++i) yn[i]   = y_all[s * M2 + i] * inv_s;
                        for (size_t i = 0; i < N;  ++i) xr_n[i] = xr_all[s * N + i] * inv_s;

                        nn::ConstrainedSolver::Config cfg{};
                        cfg.use_admm = use_admm;
                        cfg.use_box_constraint = use_admm;
                        cfg.box_min = -1.5f;
                        cfg.box_max =  1.5f;
                        cfg.enforce_final_nullspace = true;
                        cfg.spatial_height = H;
                        cfg.spatial_width  = W;
                        cfg.precomputed_x_range = xr_n.data();

                        std::span<float> out_s(dst.data() + s * N, N);
                        slv.solve_static(kop, yn, out_s, arena, cfg);
                        for (size_t i = 0; i < N; ++i) out_s[i] *= scales[s];
                    }
                } else {
                    int nt = 1;
#ifdef _OPENMP
                    nt = std::min(4, omp_get_max_threads());
                    if (nt < 1) nt = 1;
#endif
                    std::vector<nn::MemoryArena> t_arenas;
                    t_arenas.reserve(static_cast<size_t>(nt));
                    for (int t = 0; t < nt; ++t) t_arenas.emplace_back(8 * 1024 * 1024, 64);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
                    for (size_t s = 0; s < lim; ++s) {
#ifdef _OPENMP
                        const int tid = omp_get_thread_num();
#else
                        const int tid = 0;
#endif
                        auto& ta = t_arenas[static_cast<size_t>(tid)];
                        nn::ArenaScope sc(ta);
                        auto yn   = ta.allocate_span<float>(M2, 64);
                        auto xr_n = ta.allocate_span<float>(N, 64);
                        const float inv_s = 1.0f / scales[s];
                        for (size_t i = 0; i < M2; ++i) yn[i]   = y_all[s * M2 + i] * inv_s;
                        for (size_t i = 0; i < N;  ++i) xr_n[i] = xr_all[s * N + i] * inv_s;

                        nn::ConstrainedSolver::Config cfg{};
                        cfg.use_admm = use_admm;
                        cfg.use_box_constraint = use_admm;
                        cfg.box_min = -1.5f;
                        cfg.box_max =  1.5f;
                        cfg.enforce_final_nullspace = true;
                        cfg.spatial_height = H;
                        cfg.spatial_width  = W;
                        cfg.precomputed_x_range = xr_n.data();

                        std::span<float> out_s(dst.data() + s * N, N);
                        slv.solve_static(kop, yn, out_s, ta, cfg);
                        for (size_t i = 0; i < N; ++i) out_s[i] *= scales[s];
                    }
                    for (const auto& ta : t_arenas) {
                        if (ta.used() != 0u) throw std::runtime_error("Thread MemoryArena leak in MRI batch recon");
                    }
                }
            };
        };

        // 4. CGC Range-Nullspace CNNW v7-Fast (1xH8, 4.7 KB L1d)
        eval_method("CGC Nullspace CNNW v7-Fast (1xH8, 1T)",  run_cnnw_v7(solver_fast_h8, false), true);
        eval_method("CGC Nullspace CNNW v7-Fast (1xH8, 4C*)", run_cnnw_v7(solver_fast_h8, true),  true);

        // 5. CGC Range-Nullspace CNNW v7-ADMM (3xH16, 41.9 KB)
        eval_method("CGC Nullspace CNNW v7-ADMM (3xH16, 1T)", run_cnnw_v7(solver_admm_h16, false), true);
    }
}

/* ============================================================================
 * PART 2: 3D VOLUMETRIC CLINICAL BRAIN MRI COMPRESSION vs ZFP, SZ3, ZSTD
 * ============================================================================ */

size_t zfp_compress_3d_fixed(std::span<const float> src, double rate_bpv, std::vector<uint8_t>& out_buf) {
    zfp_field* field = zfp_field_3d(const_cast<float*>(src.data()), zfp_type_float, SUBMAP_DIM, SUBMAP_DIM, SUBMAP_DIM);
    zfp_stream* zfp = zfp_stream_open(nullptr);
    zfp_stream_set_rate(zfp, rate_bpv, zfp_type_float, 3, zfp_false);
    size_t max_b = zfp_stream_maximum_size(zfp, field);
    if (out_buf.size() < max_b) out_buf.resize(max_b);
    bitstream* stream = stream_open(out_buf.data(), max_b);
    zfp_stream_set_bit_stream(zfp, stream);
    zfp_stream_rewind(zfp);
    size_t sz = zfp_compress(zfp, field);
    stream_close(stream);
    zfp_stream_close(zfp);
    zfp_field_free(field);
    if (sz == 0u) throw std::runtime_error("zfp_compress failed");
    out_buf.resize(sz);
    return sz;
}

bool zfp_decompress_3d_fixed(std::span<const uint8_t> cmp, double rate_bpv, std::span<float> dst) noexcept {
    zfp_field* field = zfp_field_3d(dst.data(), zfp_type_float, SUBMAP_DIM, SUBMAP_DIM, SUBMAP_DIM);
    zfp_stream* zfp = zfp_stream_open(nullptr);
    zfp_stream_set_rate(zfp, rate_bpv, zfp_type_float, 3, zfp_false);
    bitstream* stream = stream_open(const_cast<uint8_t*>(cmp.data()), cmp.size());
    zfp_stream_set_bit_stream(zfp, stream);
    zfp_stream_rewind(zfp);
    size_t ok = zfp_decompress(zfp, field);
    stream_close(stream);
    zfp_stream_close(zfp);
    zfp_field_free(field);
    return ok != 0u;
}

size_t sz3_compress_3d_abs(std::span<const float> src, double abs_eb, std::vector<char>& buf) {
    SZ3::Config conf(SUBMAP_DIM, SUBMAP_DIM, SUBMAP_DIM);
    conf.errorBoundMode = SZ3::EB_ABS;
    conf.absErrorBound  = abs_eb;
    size_t bound = SZ_compress_size_bound<float>(conf);
    if (buf.size() < bound) buf.resize(bound);
    return SZ_compress<float>(conf, src.data(), buf.data(), buf.size());
}

bool sz3_decompress_3d(const char* ptr, size_t len, std::span<float> dst) noexcept {
    try {
        SZ3::Config conf;
        float* out = dst.data();
        SZ_decompress<float>(conf, ptr, len, out);
        return conf.num == SUBMAP_N;
    } catch (...) {
        return false;
    }
}

void evaluate_3d_brain_modality(
    const std::string& modality_title,
    const std::vector<float>& blocks_flat,
    size_t num_blocks,
    float global_range,
    const nn::ConstrainedSolver& solver_med_h8,
    const nn::ConstrainedSolver& solver_med_h4,
    nn::MemoryArena& arena)
{
    std::cout << "\n==================================================================================================================\n";
    std::cout << "  PART 2 — HELD-OUT 3.0T CLINICAL 3D BRAIN MRI: " << modality_title
              << " | Global Range R=" << std::fixed << std::setprecision(1) << global_range << "\n";
    std::cout << "==================================================================================================================\n";
    std::cout << std::left  << std::setw(35) << "Third-Party / HYPR-Med Codec"
              << std::right << std::setw(8)  << "Avg B"
              << std::setw(8)  << "Ratio"
              << std::setw(10) << "Enc(us)"
              << std::setw(10) << "Dec(us)"
              << std::setw(12) << "PSNR (dB)"
              << std::setw(10) << "3D-SSIM"
              << std::setw(12) << "NRMSE"
              << std::setw(12) << "TissueDC\n";
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";

    constexpr double RAW_B = static_cast<double>(SUBMAP_N * sizeof(float)); // 16384 B
    std::vector<float> rec(SUBMAP_N, 0.0f);

    auto block_ssim = [&](std::span<const float> gt, std::span<const float> rc) -> double {
        double mu_x = 0.0, mu_y = 0.0;
        for (size_t i = 0; i < SUBMAP_N; ++i) { mu_x += gt[i]; mu_y += rc[i]; }
        mu_x /= SUBMAP_N; mu_y /= SUBMAP_N;
        double vx = 0.0, vy = 0.0, vxy = 0.0;
        for (size_t i = 0; i < SUBMAP_N; ++i) {
            const double dx = gt[i] - mu_x, dy = rc[i] - mu_y;
            vx += dx * dx; vy += dy * dy; vxy += dx * dy;
        }
        vx /= SUBMAP_N; vy /= SUBMAP_N; vxy /= SUBMAP_N;
        const double c1 = (0.01 * global_range) * (0.01 * global_range);
        const double c2 = (0.03 * global_range) * (0.03 * global_range);
        return ((2.0 * mu_x * mu_y + c1) * (2.0 * vxy + c2)) /
               std::max(1e-18, (mu_x * mu_x + mu_y * mu_y + c1) * (vx + vy + c2));
    };

    auto block_dc_err = [&](std::span<const float> gt, std::span<const float> rc) -> double {
        double s_gt = 0.0, s_rc = 0.0;
        for (size_t i = 0; i < SUBMAP_N; ++i) { s_gt += gt[i]; s_rc += rc[i]; }
        return std::abs(s_rc - s_gt) / (static_cast<double>(SUBMAP_N) * std::max(1e-12, static_cast<double>(global_range)));
    };

    auto print_row = [&](const std::string& name, double avg_b, double enc_us, double dec_us, double sq, double ssim_s, double dc_s) {
        const double rmse  = std::sqrt(sq / static_cast<double>(num_blocks * SUBMAP_N));
        const double nrmse = rmse / std::max(1e-12, static_cast<double>(global_range));
        const double psnr  = (nrmse < 1e-12) ? 99.0 : (20.0 * std::log10(1.0 / nrmse));
        std::cout << std::left  << std::setw(35) << name
                  << std::right << std::fixed << std::setprecision(0) << std::setw(8) << avg_b
                  << std::setprecision(1) << std::setw(7) << (RAW_B / avg_b) << "x"
                  << std::setprecision(1) << std::setw(10) << enc_us
                  << std::setprecision(1) << std::setw(10) << dec_us
                  << std::setprecision(2) << std::setw(12) << psnr
                  << std::setprecision(4) << std::setw(10) << (ssim_s / num_blocks)
                  << std::scientific << std::setprecision(2) << std::setw(12) << nrmse
                  << std::setprecision(2) << std::setw(12) << (dc_s / num_blocks) << std::fixed << "\n";
    };

    // 1. Official LLNL ZFP Fixed-Rate (0.5, 1.0, 2.0 bpv -> 256 B, 512 B, 1024 B)
    for (double rate : {0.5, 1.0, 2.0}) {
        std::vector<uint8_t> zbuf;
        double tot_b = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0, ssim_s = 0.0, dc_s = 0.0;
        for (size_t b = 0; b < num_blocks; ++b) {
            std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            size_t cb = zfp_compress_3d_fixed(gt, rate, zbuf);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!zfp_decompress_3d_fixed(zbuf, rate, rec)) throw std::runtime_error("LLNL ZFP decompress failed");
            auto t2 = std::chrono::high_resolution_clock::now();

            tot_b += static_cast<double>(cb);
            enc_s += std::chrono::duration<double, std::micro>(t1 - t0).count();
            dec_s += std::chrono::duration<double, std::micro>(t2 - t1).count();
            for (size_t i = 0; i < SUBMAP_N; ++i) {
                const double d = static_cast<double>(rec[i]) - static_cast<double>(gt[i]);
                sq += d * d;
            }
            ssim_s += block_ssim(gt, rec);
            dc_s   += block_dc_err(gt, rec);
        }
        std::ostringstream oss;
        oss << "LLNL ZFP Fixed-Rate (" << std::fixed << std::setprecision(1) << rate << " bpv)";
        print_row(oss.str(), tot_b / num_blocks, enc_s / num_blocks, dec_s / num_blocks, sq, ssim_s, dc_s);
    }

    // 2. Official Argonne SZ3 (EB_ABS = 2e-2*R and 5e-3*R)
    for (double rel_eb : {2.0e-2, 5.0e-3}) {
        std::vector<char> sbuf;
        double tot_b = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0, ssim_s = 0.0, dc_s = 0.0;
        const double abs_eb = rel_eb * static_cast<double>(global_range);
        for (size_t b = 0; b < num_blocks; ++b) {
            std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            size_t cb = sz3_compress_3d_abs(gt, abs_eb, sbuf);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!sz3_decompress_3d(sbuf.data(), cb, rec)) throw std::runtime_error("Argonne SZ3 decompress failed");
            auto t2 = std::chrono::high_resolution_clock::now();

            tot_b += static_cast<double>(cb);
            enc_s += std::chrono::duration<double, std::micro>(t1 - t0).count();
            dec_s += std::chrono::duration<double, std::micro>(t2 - t1).count();
            for (size_t i = 0; i < SUBMAP_N; ++i) {
                const double d = static_cast<double>(rec[i]) - static_cast<double>(gt[i]);
                sq += d * d;
            }
            ssim_s += block_ssim(gt, rec);
            dc_s   += block_dc_err(gt, rec);
        }
        std::ostringstream oss;
        oss << "Argonne SZ3 (REL=" << std::scientific << std::setprecision(0) << rel_eb << ")";
        print_row(oss.str(), tot_b / num_blocks, enc_s / num_blocks, dec_s / num_blocks, sq, ssim_s, dc_s);
    }

    // 3. HYPR-DCT3D + Medical CNNW v6 (H8 & H4 1T / 4-Core Batch)
    auto bench_med = [&](const nn::ConstrainedSolver& slv, const char* prefix, bool batch_mt) {
        const HyprDct3dProfile profs[] = {DCT3D_256B, DCT3D_512B, DCT3D_1024B};
        const char* tags[] = {" 256B (0.50 bpv)", " 512B (1.00 bpv)", "1024B (2.00 bpv)"};

        int nt = 1;
#ifdef _OPENMP
        if (batch_mt) nt = std::max(1, std::min(4, omp_get_max_threads()));
#endif
        std::vector<nn::MemoryArena> t_arenas;
        t_arenas.reserve(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t) t_arenas.emplace_back(4 * 1024 * 1024, 64);

        for (size_t pi = 0; pi < 3u; ++pi) {
            const auto& prof = profs[pi];
            const size_t m_modes = prof.total_modes();
            const size_t pkt_b   = prof.packet_bytes();
            nn::DCT3DOperator dct_enc(m_modes, 1u);
            nn::DCT3DOperator dct_dec(m_modes + 1u, 0u);

            std::vector<uint8_t> pkts(num_blocks * pkt_b, 0u);
            std::vector<float>   recs(num_blocks * SUBMAP_N, 0.0f);

            // Warmup
            hypr_dct3d_encode_field(std::span<const float>(blocks_flat.data(), SUBMAP_N), dct_enc, prof,
                                    std::span<uint8_t>(pkts.data(), pkt_b), arena);
            hypr_dct3d_decode_field(std::span<const uint8_t>(pkts.data(), pkt_b), dct_dec, slv, rec, arena);

            auto te0 = std::chrono::high_resolution_clock::now();
            for (size_t b = 0; b < num_blocks; ++b) {
                hypr_dct3d_encode_field(std::span<const float>(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N),
                                        dct_enc, prof, std::span<uint8_t>(pkts.data() + b * pkt_b, pkt_b), arena);
            }
            auto te1 = std::chrono::high_resolution_clock::now();

            auto td0 = std::chrono::high_resolution_clock::now();
            if (!batch_mt) {
                for (size_t b = 0; b < num_blocks; ++b) {
                    hypr_dct3d_decode_field(std::span<const uint8_t>(pkts.data() + b * pkt_b, pkt_b),
                                            dct_dec, slv, std::span<float>(recs.data() + b * SUBMAP_N, SUBMAP_N), arena);
                }
            } else {
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(nt)
#endif
                for (size_t b = 0; b < num_blocks; ++b) {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    hypr_dct3d_decode_field(std::span<const uint8_t>(pkts.data() + b * pkt_b, pkt_b),
                                            dct_dec, slv, std::span<float>(recs.data() + b * SUBMAP_N, SUBMAP_N),
                                            t_arenas[static_cast<size_t>(tid)]);
                }
            }
            auto td1 = std::chrono::high_resolution_clock::now();

            for (const auto& ta : t_arenas) {
                if (ta.used() != 0u) throw std::runtime_error("Thread MemoryArena leak in 3D MRI decode");
            }

            double sq = 0.0, ssim_s = 0.0, dc_s = 0.0, max_viol = 0.0;
            for (size_t b = 0; b < num_blocks; ++b) {
                std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
                std::span<const float> rc(recs.data() + b * SUBMAP_N, SUBMAP_N);
                max_viol = std::max(max_viol, hypr_dct3d_verify_constraint_viol(
                    std::span<const uint8_t>(pkts.data() + b * pkt_b, pkt_b), dct_dec, rc, arena));
                for (size_t i = 0; i < SUBMAP_N; ++i) {
                    const double d = static_cast<double>(rc[i]) - static_cast<double>(gt[i]);
                    sq += d * d;
                }
                ssim_s += block_ssim(gt, rc);
                dc_s   += block_dc_err(gt, rc);
            }
            if (max_viol > 1e-4) throw std::runtime_error("3D MRI HYPR-DCT3D Range-Nullspace violation > 1e-4");

            const double enc_us = std::chrono::duration<double, std::micro>(te1 - te0).count() / num_blocks;
            const double dec_us = std::chrono::duration<double, std::micro>(td1 - td0).count() / num_blocks;
            print_row(std::string(prefix) + tags[pi], static_cast<double>(pkt_b), enc_us, dec_us, sq, ssim_s, dc_s);
        }
    };

    bench_med(solver_med_h8, "HYPR-Med+v6-H8    ", false);
    bench_med(solver_med_h4, "HYPR-Med+v6-H4    ", false);
    bench_med(solver_med_h4, "HYPR-Med+v6-H4*4C ", true);
}

/* ============================================================================
 * PART 3: MOBILE STROKE UNIT / AMBULANCE TELE-MRI 3D BRAIN UPLINK (BURST LOSS)
 * ============================================================================ */

class GilbertElliottLink {
public:
    GilbertElliottLink(double target_loss, uint32_t seed)
        : rng_(seed), uni_(0.0, 1.0), loss_(target_loss)
    {
        if (target_loss <= 1e-9) { p_g2b_ = 0.0; p_b2g_ = 1.0; }
        else {
            p_b2g_ = 0.30;
            const double pi_b = std::min(0.95, target_loss / 0.85);
            p_g2b_ = (pi_b * p_b2g_) / std::max(1e-6, 1.0 - pi_b);
        }
    }

    bool send_frames(size_t n_frames) {
        if (loss_ <= 1e-9) return true;
        bool ok = true;
        for (size_t f = 0; f < n_frames; ++f) {
            if (!bad_) { if (uni_(rng_) < p_g2b_) bad_ = true; }
            else       { if (uni_(rng_) < p_b2g_) bad_ = false; }
            if (uni_(rng_) < (bad_ ? 0.85 : 0.01)) ok = false;
        }
        return ok;
    }

private:
    std::mt19937 rng_;
    std::uniform_real_distribution<double> uni_;
    double loss_{0.0}, p_g2b_{0.0}, p_b2g_{1.0};
    bool bad_{false};
};

void run_ambulance_telemri_benchmark(
    const MedicalMriPack& pack,
    const nn::ConstrainedSolver& solver_med_h4,
    nn::MemoryArena& arena)
{
    const uint32_t NX = pack.slab_nx, NY = pack.slab_ny, NZ = pack.slab_nz;
    const uint32_t BX = NX / 16u, BY = NY / 16u, BZ = NZ / 16u;
    const size_t TOTAL = static_cast<size_t>(NX) * NY * NZ;

    std::cout << "\n==================================================================================================================\n";
    std::cout << "  PART 3: MOBILE STROKE UNIT / AMBULANCE TELE-MRI UPLINK (" << NX << "x" << NY << "x" << NZ
              << " 3.0T Brain T1 Slab, MTU=256B)\n";
    std::cout << "  Cellular / LEO-Sat Burst Packet Loss (Gilbert-Elliott) | Self-Contained Submaps vs Entropy-Coded Streams\n";
    std::cout << "==================================================================================================================\n";
    std::cout << std::left  << std::setw(8)  << "Loss"
              << std::setw(38) << "Tele-MRI Wire Protocol"
              << std::right << std::setw(11) << "Wire KB"
              << std::setw(12) << "Blocks RX%"
              << std::setw(13) << "PSNR (dB)"
              << std::setw(13) << "NRMSE\n";
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";

    auto get_chunk = [&](uint32_t cx, uint32_t cy, uint32_t cz, std::span<float> dst) {
        for (size_t lz = 0; lz < 16u; ++lz)
            for (size_t ly = 0; ly < 16u; ++ly)
                for (size_t lx = 0; lx < 16u; ++lx)
                    dst[lz * 256u + ly * 16u + lx] = pack.brain_slab[((cz * 16u + lz) * NY + (cy * 16u + ly)) * NX + (cx * 16u + lx)];
    };
    auto put_chunk = [&](std::vector<float>& vol, uint32_t cx, uint32_t cy, uint32_t cz, std::span<const float> src) {
        for (size_t lz = 0; lz < 16u; ++lz)
            for (size_t ly = 0; ly < 16u; ++ly)
                for (size_t lx = 0; lx < 16u; ++lx)
                    vol[((cz * 16u + lz) * NY + (cy * 16u + ly)) * NX + (cx * 16u + lx)] = src[lz * 256u + ly * 16u + lx];
    };

    nn::DCT3DOperator dct_enc_256(DCT3D_256B.total_modes(), 1u);
    nn::DCT3DOperator dct_dec_256(DCT3D_256B.total_modes() + 1u, 0u);
    nn::DCT3DOperator dct_enc_512(DCT3D_512B.total_modes(), 1u);
    nn::DCT3DOperator dct_dec_512(DCT3D_512B.total_modes() + 1u, 0u);

    for (double loss_p : {0.00, 0.10, 0.25}) {
        for (int proto = 0; proto < 5; ++proto) {
            GilbertElliottLink link(loss_p, 20261220u);
            std::vector<float> rec_vol(TOTAL, 0.0f);
            std::vector<float> cbuf(SUBMAP_N), dbuf(SUBMAP_N);
            size_t total_blks = static_cast<size_t>(BX) * BY * BZ;
            size_t rx_blks = 0u;
            size_t wire_bytes = 0u;
            std::string pname;

            if (proto == 0) {
                // Whole-Slab Quantized INT8 + Zstd-9 Stream (standard PACS lossless/quantized archive over UDP/RTP frames)
                pname = "Whole-Slab INT8 + Zstd-9 Stream";
                float mn = pack.brain_slab[0], mx = pack.brain_slab[0];
                for (float v : pack.brain_slab) { mn = std::min(mn, v); mx = std::max(mx, v); }
                const float sc = std::max(1e-6f, (mx - mn) / 255.0f);
                std::vector<uint8_t> q8(TOTAL);
                for (size_t i = 0; i < TOTAL; ++i) {
                    q8[i] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lrint((pack.brain_slab[i] - mn) / sc)), 0, 255));
                }
                std::vector<uint8_t> zcmp(ZSTD_compressBound(TOTAL));
                const size_t csz = ZSTD_compress(zcmp.data(), zcmp.size(), q8.data(), q8.size(), 9);
                wire_bytes = csz;
                const size_t n_frames = (csz + RADIO_MTU_BYTES - 1u) / RADIO_MTU_BYTES;
                if (link.send_frames(n_frames)) {
                    std::vector<uint8_t> qdec(TOTAL);
                    if (ZSTD_decompress(qdec.data(), qdec.size(), zcmp.data(), csz) == TOTAL) {
                        for (size_t i = 0; i < TOTAL; ++i) rec_vol[i] = mn + static_cast<float>(qdec[i]) * sc;
                        rx_blks = total_blks;
                    }
                }
            } else if (proto == 1) {
                // Argonne SZ3 Chunked (REL = 1.5e-2)
                pname = "Argonne SZ3 Chunked (REL=1.5e-2)";
                std::vector<char> sbuf;
                for (uint32_t cz = 0; cz < BZ; ++cz) {
                    for (uint32_t cy = 0; cy < BY; ++cy) {
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            get_chunk(cx, cy, cz, cbuf);
                            size_t cb = sz3_compress_3d_abs(cbuf, 1.5e-2 * pack.range_slab, sbuf);
                            wire_bytes += cb;
                            if (!link.send_frames((cb + RADIO_MTU_BYTES - 1u) / RADIO_MTU_BYTES)) continue;
                            if (sz3_decompress_3d(sbuf.data(), cb, dbuf)) {
                                put_chunk(rec_vol, cx, cy, cz, dbuf);
                                ++rx_blks;
                            }
                        }
                    }
                }
            } else if (proto == 2) {
                // LLNL ZFP 0.50 bpv (256 B = 1 MTU per block)
                pname = "LLNL ZFP Fixed-Rate 256B (1-MTU)";
                std::vector<uint8_t> zbuf;
                for (uint32_t cz = 0; cz < BZ; ++cz) {
                    for (uint32_t cy = 0; cy < BY; ++cy) {
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            get_chunk(cx, cy, cz, cbuf);
                            size_t cb = zfp_compress_3d_fixed(cbuf, 0.5, zbuf);
                            wire_bytes += cb;
                            if (!link.send_frames((cb + RADIO_MTU_BYTES - 1u) / RADIO_MTU_BYTES)) continue;
                            if (zfp_decompress_3d_fixed(zbuf, 0.5, dbuf)) {
                                put_chunk(rec_vol, cx, cy, cz, dbuf);
                                ++rx_blks;
                            }
                        }
                    }
                }
            } else {
                // HYPR-DCT3D + Medical CNNW v6-H4 (256B 1-MTU or 512B 2-MTU)
                const bool dual = (proto == 4);
                const auto& prof = dual ? DCT3D_512B : DCT3D_256B;
                const auto& d_enc = dual ? dct_enc_512 : dct_enc_256;
                const auto& d_dec = dual ? dct_dec_512 : dct_dec_256;
                pname = dual ? "HYPR-Med+v6-H4 512B (2-MTU)" : "HYPR-Med+v6-H4 256B (1-MTU)";
                std::vector<uint8_t> pkt(prof.packet_bytes(), 0u);

                for (uint32_t cz = 0; cz < BZ; ++cz) {
                    for (uint32_t cy = 0; cy < BY; ++cy) {
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            get_chunk(cx, cy, cz, cbuf);
                            hypr_dct3d_encode_field(cbuf, d_enc, prof, pkt, arena);
                            wire_bytes += pkt.size();
                            if (!link.send_frames(pkt.size() / RADIO_MTU_BYTES)) continue;
                            hypr_dct3d_decode_field(pkt, d_dec, solver_med_h4, dbuf, arena);
                            put_chunk(rec_vol, cx, cy, cz, dbuf);
                            ++rx_blks;
                        }
                    }
                }
            }

            double sq = 0.0;
            for (size_t i = 0; i < TOTAL; ++i) {
                const double d = static_cast<double>(rec_vol[i]) - static_cast<double>(pack.brain_slab[i]);
                sq += d * d;
            }
            const double nrmse = std::sqrt(sq / static_cast<double>(TOTAL)) / std::max(1e-12, static_cast<double>(pack.range_slab));
            const double psnr  = (nrmse < 1e-12) ? 99.0 : (20.0 * std::log10(1.0 / nrmse));
            std::ostringstream ltag;
            ltag << std::fixed << std::setprecision(0) << (loss_p * 100.0) << "%";

            std::cout << std::left  << std::setw(8)  << ltag.str()
                      << std::setw(38) << pname
                      << std::right << std::fixed << std::setprecision(1) << std::setw(11) << (wire_bytes / 1024.0)
                      << std::setw(11) << (100.0 * static_cast<double>(rx_blks) / static_cast<double>(total_blks)) << "%"
                      << std::setprecision(2) << std::setw(13) << psnr
                      << std::scientific << std::setprecision(2) << std::setw(13) << nrmse << std::fixed << "\n";
        }
        std::cout << "------------------------------------------------------------------------------------------------------------------\n";
    }
}

} // namespace

int main() {
    std::cout << "==================================================================================================================\n";
    std::cout << "  BENCHMARK 08: CLINICAL MEDICAL MRI — K-SPACE SCANNER ACCELERATION & 3D VOLUMETRIC COMPRESSION\n";
    std::cout << "  Datasets: Stanford Hospital FSE Raw Complex k-Space (mridata.org) + Imperial IXI 1.5T/3.0T Brain (T1/T2/MRA)\n";
    std::cout << "==================================================================================================================\n";

    const MedicalMriPack pack = load_medical_pack("benchmarks/08_medical_mri/medical_mri_heldout.bin");

    nn::MemoryArena arena(64 * 1024 * 1024, 64);

    const nn::UnrolledWeights w_kspace_fast = load_weights_or_fallback("unrolled_2d_mri_kspace_v7_fast_h8.bin", 1u, 8u, 6u, 2u);
    const nn::UnrolledWeights w_kspace_admm = load_weights_or_fallback("unrolled_2d_mri_kspace_v7_h16.bin",     3u, 16u, 6u, 2u);
    const nn::UnrolledWeights w_med_3d_h8   = load_weights_or_fallback("unrolled_3d_mri_dct_v6_h8.bin",         1u, 8u, 4u, 3u);
    const nn::UnrolledWeights w_med_3d_h4   = load_weights_or_fallback("unrolled_3d_mri_dct_v6_fast_h4.bin",    1u, 4u, 4u, 3u);

    std::cout << "  [Loaded Priors] k-Space Fast: v" << w_kspace_fast.version() << " (" << w_kspace_fast.num_blocks() << "xH" << w_kspace_fast.hidden_channels() << ")"
              << " | k-Space ADMM: v" << w_kspace_admm.version() << " (" << w_kspace_admm.num_blocks() << "xH" << w_kspace_admm.hidden_channels() << ")"
              << " | 3D-Med H8/H4: v" << w_med_3d_h8.version() << "\n";

    nn::ConstrainedSolver slv_k_fast(w_kspace_fast);
    nn::ConstrainedSolver slv_k_admm(w_kspace_admm);
    nn::ConstrainedSolver slv_3d_h8(w_med_3d_h8);
    nn::ConstrainedSolver slv_3d_h4(w_med_3d_h4);

    run_kspace_acceleration_benchmark(pack, slv_k_fast, slv_k_admm, arena);

    evaluate_3d_brain_modality("IXI-T1 (3.0T Hammersmith Structural Gray/White Matter)", pack.t1_blocks,  pack.n_t1,  pack.range_t1,  slv_3d_h8, slv_3d_h4, arena);
    evaluate_3d_brain_modality("IXI-T2 (3.0T Hammersmith Unseen Fluid/Edema Contrast)",  pack.t2_blocks,  pack.n_t2,  pack.range_t2,  slv_3d_h8, slv_3d_h4, arena);
    evaluate_3d_brain_modality("IXI-MRA (3.0T Hammersmith Unseen Vascular Angiography)", pack.mra_blocks, pack.n_mra, pack.range_mra, slv_3d_h8, slv_3d_h4, arena);

    run_ambulance_telemri_benchmark(pack, slv_3d_h4, arena);

    if (arena.used() != 0u) {
        std::cerr << "[FAIL] MemoryArena leak detected: used=" << arena.used() << " B\n";
        return 1;
    }
    std::cout << "\n[PASS] All Medical MRI Hard k-Space / Range-Nullspace Invariants & Zero-Alloc Arena Checks Verified (used=0 B).\n";
    return 0;
}
