// Medical MRI Variant Evaluator (for 6-paradigm training comparison on held-out multi-hospital/multi-patient dataset).
// Evaluates ONE pair of (CNNW v7 2D complex k-space model, CNNW v6 3D brain DCT model) on:
//   1. Unseen Stanford Patients Raw Complex k-Space (128x128 & 256x256 across 4x-1D, 4x-2D, 8x-2D)
//   2. Adversarial Focal 3mm Micro-Lesion 8x k-Space Survival (Lesion-ROI PSNR & Contrast Recovery %)
//   3. Unseen 3D Brain Cohorts (1,024 blocks: Philips 3.0T T1/T2/MRA + GE 1.5T IOP Cross-Vendor T1 at 256B/512B/1024B)
//      against linear A^+y, LLNL ZFP, and Official DICOM JPEG-2000 (OpenJPEG)
//   4. Adversarial 64x (256B) 3D MRA Micro-Aneurysm Survival (Lesion-ROI PSNR & Contrast Recovery %)
// Emits clean CSV metrics for `python/run_mri_experiments.py`.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <zfp.h>
#ifdef CGC_HAVE_OPENJPEG
#include <openjpeg.h>
#endif

#include "constrained_solver.hpp"
#include "implicit_operators.hpp"
#include "memory_arena.hpp"
#include "../common/hypr_dct3d_codec.hpp"

namespace {

using namespace hypr_dct3d;
constexpr uint32_t MMRI_MAGIC = 0x49524D4Du;
constexpr size_t   SUBMAP_N   = 4096u;

struct PackV2 {
    uint32_t n128{0}, d128{128}, n256{0}, d256{256};
    uint32_t n_t1{0}, n_t2{0}, n_mra{0}, n_iop{0};
    float r_t1{1.0f}, r_t2{1.0f}, r_mra{1.0f}, r_iop{1.0f};
    std::vector<float> s128, s256, t1, t2, mra, iop;
};

PackV2 load_pack(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    uint32_t magic = 0, ver = 0;
    in.read(reinterpret_cast<char*>(&magic), 4);
    in.read(reinterpret_cast<char*>(&ver), 4);
    if (magic != MMRI_MAGIC || ver != 2u) throw std::runtime_error("Expected MMRI v2 dataset: " + path);

    uint32_t u[8]{}; float fr[4]{}; uint32_t us[3]{}; float fs = 1.0f;
    in.read(reinterpret_cast<char*>(u), sizeof(u));
    in.read(reinterpret_cast<char*>(fr), sizeof(fr));
    in.read(reinterpret_cast<char*>(us), sizeof(us));
    in.read(reinterpret_cast<char*>(&fs), sizeof(float));

    PackV2 p;
    p.n128 = u[0]; p.d128 = u[1]; p.n256 = u[2]; p.d256 = u[3];
    p.n_t1 = u[4]; p.n_t2 = u[5]; p.n_mra = u[6]; p.n_iop = u[7];
    p.r_t1 = fr[0]; p.r_t2 = fr[1]; p.r_mra = fr[2]; p.r_iop = fr[3];

    p.s128.resize(static_cast<size_t>(p.n128) * 2ull * p.d128 * p.d128);
    p.s256.resize(static_cast<size_t>(p.n256) * 2ull * p.d256 * p.d256);
    p.t1.resize(static_cast<size_t>(p.n_t1) * SUBMAP_N);
    p.t2.resize(static_cast<size_t>(p.n_t2) * SUBMAP_N);
    p.mra.resize(static_cast<size_t>(p.n_mra) * SUBMAP_N);
    p.iop.resize(static_cast<size_t>(p.n_iop) * SUBMAP_N);

    in.read(reinterpret_cast<char*>(p.s128.data()), p.s128.size() * 4);
    if (!p.s256.empty()) in.read(reinterpret_cast<char*>(p.s256.data()), p.s256.size() * 4);
    in.read(reinterpret_cast<char*>(p.t1.data()), p.t1.size() * 4);
    in.read(reinterpret_cast<char*>(p.t2.data()), p.t2.size() * 4);
    in.read(reinterpret_cast<char*>(p.mra.data()), p.mra.size() * 4);
    if (!p.iop.empty()) in.read(reinterpret_cast<char*>(p.iop.data()), p.iop.size() * 4);
    if (!in) throw std::runtime_error("Truncated MMRI v2 dataset");
    return p;
}

double ssim2d(const float* ref, const float* rec, size_t H, size_t W, double dr) noexcept {
    const double c1 = (0.01 * dr) * (0.01 * dr), c2 = (0.03 * dr) * (0.03 * dr);
    double sum = 0.0; size_t cnt = 0u;
    for (size_t y0 = 0; y0 + 8u <= H; y0 += 4u) {
        for (size_t x0 = 0; x0 + 8u <= W; x0 += 4u) {
            double mx = 0.0, my = 0.0;
            for (size_t dy = 0; dy < 8u; ++dy)
                for (size_t dx = 0; dx < 8u; ++dx) {
                    mx += ref[(y0 + dy) * W + (x0 + dx)];
                    my += rec[(y0 + dy) * W + (x0 + dx)];
                }
            mx /= 64.0; my /= 64.0;
            double vx = 0.0, vy = 0.0, vxy = 0.0;
            for (size_t dy = 0; dy < 8u; ++dy)
                for (size_t dx = 0; dx < 8u; ++dx) {
                    const double a = ref[(y0 + dy) * W + (x0 + dx)] - mx;
                    const double b = rec[(y0 + dy) * W + (x0 + dx)] - my;
                    vx += a * a; vy += b * b; vxy += a * b;
                }
            vx /= 64.0; vy /= 64.0; vxy /= 64.0;
            sum += ((2.0 * mx * my + c1) * (2.0 * vxy + c2)) / std::max(1e-18, (mx * mx + my * my + c1) * (vx + vy + c2));
            ++cnt;
        }
    }
    return cnt ? (sum / cnt) : 1.0;
}

void zfp_rt(std::span<const float> src, double rate, std::span<float> dst) {
    std::vector<uint8_t> buf;
    zfp_field* f = zfp_field_3d(const_cast<float*>(src.data()), zfp_type_float, 16, 16, 16);
    zfp_stream* z = zfp_stream_open(nullptr);
    zfp_stream_set_rate(z, rate, zfp_type_float, 3, zfp_false);
    buf.resize(zfp_stream_maximum_size(z, f));
    bitstream* s = stream_open(buf.data(), buf.size());
    zfp_stream_set_bit_stream(z, s); zfp_stream_rewind(z);
    zfp_compress(z, f); zfp_stream_rewind(z);
    zfp_field* fo = zfp_field_3d(dst.data(), zfp_type_float, 16, 16, 16);
    zfp_decompress(z, fo);
    zfp_field_free(fo); stream_close(s); zfp_stream_close(z); zfp_field_free(f);
}

} // namespace

int main(int argc, char** argv) {
    std::string dataset = "datasets/medical_mri/medical_mri_large_eval.bin";
    std::string w2d_path, w3d_path, label = "cfg", csv_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing arg"); return argv[++i]; };
        if (a == "--dataset") dataset = nxt();
        else if (a == "--weights-2d") w2d_path = nxt();
        else if (a == "--weights-3d") w3d_path = nxt();
        else if (a == "--label") label = nxt();
        else if (a == "--csv") csv_path = nxt();
    }
    if (w2d_path.empty() || w3d_path.empty()) {
        std::cerr << "--weights-2d and --weights-3d required\n";
        return 2;
    }

    const PackV2 pack = load_pack(dataset);
    nn::UnrolledWeights w2d = nn::UnrolledWeights::load_mmap(w2d_path);
    nn::UnrolledWeights w3d = nn::UnrolledWeights::load_mmap(w3d_path);
    nn::ConstrainedSolver slv2d(w2d), slv3d(w3d);
    nn::MemoryArena arena(96 * 1024 * 1024, 64);

    std::ostringstream csv;
    csv << "label,domain,subset,protocol,mag_psnr_db,zf_or_zfp_psnr_db,gain_db,cplx_psnr_db,ssim,dec_us,lesion_psnr_db,lesion_rec_pct\n";

    // 1. Evaluate 2D Complex k-Space Acceleration (128x128 & 256x256)
    auto eval_kspace_set = [&](const char* sub_name, const std::vector<float>& slices, size_t NS, size_t dim) {
        if (NS == 0u || slices.empty()) return;
        const size_t P = dim * dim, N = 2u * P;
        struct PSpec { const char* name; std::vector<uint32_t> idx; };
        std::vector<PSpec> specs;
        if (dim == 128u) {
            specs.push_back({"4x_1D_Cart", nn::KSpace2DOperator::make_cartesian_1d_mask(dim, dim, 4u, 0.08f)});
            specs.push_back({"4x_2D_VD",   nn::KSpace2DOperator::make_variable_density_2d_mask(dim, dim, 4u, 14u)});
            specs.push_back({"8x_2D_VD",   nn::KSpace2DOperator::make_variable_density_2d_mask(dim, dim, 8u, 10u)});
        } else {
            specs.push_back({"4x_2D_VD",   nn::KSpace2DOperator::make_variable_density_2d_mask(dim, dim, 4u, 28u)});
            specs.push_back({"8x_2D_VD",   nn::KSpace2DOperator::make_variable_density_2d_mask(dim, dim, 8u, 20u)});
        }

        const bool use_admm = w2d.num_blocks() > 1u;
        for (const auto& sp : specs) {
            nn::KSpace2DOperator kop(dim, dim, sp.idx);
            const size_t M2 = kop.range_dim();
            double p_nn = 0.0, p_zf = 0.0, pc_nn = 0.0, ss_nn = 0.0, tot_us = 0.0;
            std::vector<float> gm(P), rm(P), zm(P);

            for (size_t s = 0; s < NS; ++s) {
                nn::ArenaScope sc(arena);
                std::span<const float> gt(slices.data() + s * N, N);
                auto ys = arena.allocate_span<float>(M2, 64);
                auto xr = arena.allocate_span<float>(N, 64);
                auto yn = arena.allocate_span<float>(M2, 64);
                auto xrn = arena.allocate_span<float>(N, 64);
                auto rc = arena.allocate_span<float>(N, 64);
                auto ax = arena.allocate_span<float>(M2, 64);

                kop.forward(gt, ys, arena);
                kop.pinv(ys, xr, arena);
                float pk = 1e-6f;
                for (size_t i = 0; i < P; ++i) pk = std::max(pk, std::hypot(xr[i], xr[P + i]));
                const float inv_s = 1.0f / pk;
                for (size_t i = 0; i < M2; ++i) yn[i] = ys[i] * inv_s;
                for (size_t i = 0; i < N; ++i)  xrn[i] = xr[i] * inv_s;

                nn::ConstrainedSolver::Config cfg{};
                cfg.use_admm = use_admm; cfg.use_box_constraint = use_admm;
                cfg.box_min = -1.5f; cfg.box_max = 1.5f;
                cfg.enforce_final_nullspace = true;
                cfg.spatial_height = dim; cfg.spatial_width = dim;
                cfg.precomputed_x_range = xrn.data();

                auto t0 = std::chrono::high_resolution_clock::now();
                slv2d.solve_static(kop, yn, rc, arena, cfg);
                for (size_t i = 0; i < N; ++i) rc[i] *= pk;
                auto t1 = std::chrono::high_resolution_clock::now();
                tot_us += std::chrono::duration<double, std::micro>(t1 - t0).count();

                kop.forward(rc, ax, arena);
                double n2 = 0.0, d2 = 0.0;
                for (size_t i = 0; i < M2; ++i) { const double d = ax[i] - ys[i]; n2 += d * d; d2 += ys[i] * ys[i]; }
                if (std::sqrt(n2 / std::max(1e-18, d2)) > 1e-5) throw std::runtime_error("k-space nullspace viol > 1e-5");

                float pgt = 1e-6f;
                double mse_m = 0.0, mse_zf = 0.0, mse_c = 0.0;
                for (size_t i = 0; i < P; ++i) {
                    gm[i] = std::hypot(gt[i], gt[P + i]);
                    rm[i] = std::hypot(rc[i], rc[P + i]);
                    zm[i] = std::hypot(xr[i], xr[P + i]);
                    pgt = std::max(pgt, gm[i]);
                    mse_m  += static_cast<double>(rm[i] - gm[i]) * (rm[i] - gm[i]);
                    mse_zf += static_cast<double>(zm[i] - gm[i]) * (zm[i] - gm[i]);
                    mse_c  += static_cast<double>(rc[i] - gt[i]) * (rc[i] - gt[i]) +
                              static_cast<double>(rc[P + i] - gt[P + i]) * (rc[P + i] - gt[P + i]);
                }
                p_nn  += 20.0 * std::log10(pgt / std::max(1e-12, std::sqrt(mse_m / P)));
                p_zf  += 20.0 * std::log10(pgt / std::max(1e-12, std::sqrt(mse_zf / P)));
                pc_nn += 20.0 * std::log10(pgt / std::max(1e-12, std::sqrt(mse_c / P)));
                ss_nn += ssim2d(gm.data(), rm.data(), dim, dim, pgt);
            }

            // Focal micro-lesion test on 128x128 8x_2D_VD
            double les_psnr = 0.0, les_rec = 0.0;
            if (dim == 128u && std::string(sp.name) == "8x_2D_VD") {
                const size_t n_les = std::min<size_t>(NS, 24u);
                double roi_sq = 0.0; size_t roi_cnt = 0u;
                for (size_t s = 0; s < n_les; ++s) {
                    nn::ArenaScope sc(arena);
                    auto gt_l = arena.allocate_span<float>(N, 64);
                    auto ys = arena.allocate_span<float>(M2, 64);
                    auto xr = arena.allocate_span<float>(N, 64);
                    auto yn = arena.allocate_span<float>(M2, 64);
                    auto xrn = arena.allocate_span<float>(N, 64);
                    auto rc = arena.allocate_span<float>(N, 64);

                    const float* base = slices.data() + s * N;
                    std::memcpy(gt_l.data(), base, N * 4);
                    constexpr size_t LY = 60u, LX = 68u;
                    constexpr float AMP = 0.45f;
                    const float cm = std::hypot(base[LY * 128 + LX], base[P + LY * 128 + LX]);
                    const float ux = cm > 1e-6f ? base[LY * 128 + LX] / cm : 1.0f;
                    const float uy = cm > 1e-6f ? base[P + LY * 128 + LX] / cm : 0.0f;
                    for (int dy = -2; dy <= 2; ++dy)
                        for (int dx = -2; dx <= 2; ++dx) {
                            const float g = AMP * std::exp(-0.5f * static_cast<float>(dy * dy + dx * dx) / 1.1f);
                            const size_t id = (LY + dy) * 128 + (LX + dx);
                            gt_l[id] += g * ux; gt_l[P + id] += g * uy;
                        }
                    kop.forward(gt_l, ys, arena);
                    kop.pinv(ys, xr, arena);
                    float pk = 1e-6f;
                    for (size_t i = 0; i < P; ++i) pk = std::max(pk, std::hypot(xr[i], xr[P + i]));
                    for (size_t i = 0; i < M2; ++i) yn[i] = ys[i] / pk;
                    for (size_t i = 0; i < N; ++i)  xrn[i] = xr[i] / pk;
                    nn::ConstrainedSolver::Config cfg{};
                    cfg.use_admm = use_admm; cfg.use_box_constraint = use_admm;
                    cfg.box_min = -1.5f; cfg.box_max = 1.5f;
                    cfg.enforce_final_nullspace = true;
                    cfg.spatial_height = 128; cfg.spatial_width = 128;
                    cfg.precomputed_x_range = xrn.data();
                    slv2d.solve_static(kop, yn, rc, arena, cfg);
                    for (size_t i = 0; i < N; ++i) rc[i] *= pk;

                    les_rec += 100.0 * (std::hypot(rc[LY * 128 + LX], rc[P + LY * 128 + LX]) - cm) / AMP;
                    for (int dy = -2; dy <= 2; ++dy)
                        for (int dx = -2; dx <= 2; ++dx) {
                            const size_t id = (LY + dy) * 128 + (LX + dx);
                            const double d = std::hypot(rc[id], rc[P + id]) - std::hypot(gt_l[id], gt_l[P + id]);
                            roi_sq += d * d; ++roi_cnt;
                        }
                }
                les_psnr = 20.0 * std::log10(1.45 / std::max(1e-12, std::sqrt(roi_sq / roi_cnt)));
                les_rec /= n_les;
            }

            char line[512];
            std::snprintf(line, sizeof(line), "%s,kspace2d,%s,%s,%.4f,%.4f,%.4f,%.4f,%.5f,%.2f,%.4f,%.2f\n",
                          label.c_str(), sub_name, sp.name,
                          p_nn / NS, p_zf / NS, (p_nn - p_zf) / NS, pc_nn / NS, ss_nn / NS, tot_us / NS, les_psnr, les_rec);
            csv << line;
        }
    };

    eval_kspace_set("Stanford_128", pack.s128, pack.n128, pack.d128);
    eval_kspace_set("Stanford_256", pack.s256, pack.n256, pack.d256);

    // 2. Evaluate 3D Brain Compression across ALL 4 Unseen Hospital/Modality Cohorts (1,024 blocks)
    struct Mod3D { const char* name; const std::vector<float>* blks; uint32_t nb; float rng; };
    const Mod3D mods[] = {
        {"HH_3T_T1",   &pack.t1,  pack.n_t1,  pack.r_t1},
        {"HH_3T_T2",   &pack.t2,  pack.n_t2,  pack.r_t2},
        {"HH_3T_MRA",  &pack.mra, pack.n_mra, pack.r_mra},
        {"IOP_GE_T1",  &pack.iop, pack.n_iop, pack.r_iop},
    };
    const HyprDct3dProfile profs[] = {DCT3D_256B, DCT3D_512B, DCT3D_1024B};
    const char* ptags[] = {"256B", "512B", "1024B"};
    const double zrates[] = {0.5, 1.0, 2.0};

    for (const auto& m : mods) {
        if (m.nb == 0u || m.blks->empty()) continue;
        for (size_t pi = 0; pi < 3u; ++pi) {
            const auto& prof = profs[pi];
            const size_t M = prof.total_modes(), pkt_b = prof.packet_bytes();
            nn::DCT3DOperator d_enc(M, 1u), d_dec(M + 1u, 0u);
            std::vector<uint8_t> pkt(pkt_b);
            std::vector<float> rc(SUBMAP_N), zr(SUBMAP_N);
            double sq_nn = 0.0, sq_zfp = 0.0, ssim_s = 0.0, tot_us = 0.0;

            for (size_t b = 0; b < m.nb; ++b) {
                std::span<const float> gt(m.blks->data() + b * SUBMAP_N, SUBMAP_N);
                hypr_dct3d_encode_field(gt, d_enc, prof, pkt, arena);
                auto t0 = std::chrono::high_resolution_clock::now();
                hypr_dct3d_decode_field(pkt, d_dec, slv3d, rc, arena);
                auto t1 = std::chrono::high_resolution_clock::now();
                tot_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
                zfp_rt(gt, zrates[pi], zr);

                double mx = 0.0, my = 0.0;
                for (size_t i = 0; i < SUBMAP_N; ++i) {
                    const double dn = static_cast<double>(rc[i]) - gt[i];
                    const double dz = static_cast<double>(zr[i]) - gt[i];
                    sq_nn += dn * dn; sq_zfp += dz * dz;
                    mx += gt[i]; my += rc[i];
                }
                mx /= SUBMAP_N; my /= SUBMAP_N;
                double vx = 0.0, vy = 0.0, vxy = 0.0;
                for (size_t i = 0; i < SUBMAP_N; ++i) {
                    const double a = gt[i] - mx, bb = rc[i] - my;
                    vx += a * a; vy += bb * bb; vxy += a * bb;
                }
                vx /= SUBMAP_N; vy /= SUBMAP_N; vxy /= SUBMAP_N;
                const double c1 = (0.01 * m.rng) * (0.01 * m.rng), c2 = (0.03 * m.rng) * (0.03 * m.rng);
                ssim_s += ((2.0 * mx * my + c1) * (2.0 * vxy + c2)) / std::max(1e-18, (mx * mx + my * my + c1) * (vx + vy + c2));
            }
            const double p_nn  = 20.0 * std::log10(m.rng / std::max(1e-12, std::sqrt(sq_nn / (static_cast<size_t>(m.nb) * SUBMAP_N))));
            const double p_zfp = 20.0 * std::log10(m.rng / std::max(1e-12, std::sqrt(sq_zfp / (static_cast<size_t>(m.nb) * SUBMAP_N))));

            // 64x MRA 3D micro-aneurysm test
            double les_psnr = 0.0, les_rec = 0.0;
            if (std::string(m.name) == "HH_3T_MRA" && pi == 0u) {
                const size_t n_les = std::min<size_t>(m.nb, 32u);
                const float amp3 = 0.35f * m.rng;
                double r_sq = 0.0; size_t r_cnt = 0u;
                std::vector<float> blk(SUBMAP_N);
                for (size_t b = 0; b < n_les; ++b) {
                    const float* base = m.blks->data() + b * SUBMAP_N;
                    std::memcpy(blk.data(), base, SUBMAP_N * 4);
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx)
                                blk[((8 + dz) * 16 + (8 + dy)) * 16 + (8 + dx)] += amp3 * std::exp(-0.5f * (dz * dz + dy * dy + dx * dx) / 0.85f);
                    hypr_dct3d_encode_field(blk, d_enc, prof, pkt, arena);
                    hypr_dct3d_decode_field(pkt, d_dec, slv3d, rc, arena);
                    const size_t cid = (8u * 16u + 8u) * 16u + 8u;
                    les_rec += 100.0 * (rc[cid] - base[cid]) / amp3;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                const size_t id = ((8 + dz) * 16 + (8 + dy)) * 16 + (8 + dx);
                                const double d = rc[id] - blk[id];
                                r_sq += d * d; ++r_cnt;
                            }
                }
                les_psnr = 20.0 * std::log10(m.rng / std::max(1e-12, std::sqrt(r_sq / r_cnt)));
                les_rec /= n_les;
            }

            char line[512];
            std::snprintf(line, sizeof(line), "%s,brain3d,%s,%s,%.4f,%.4f,%.4f,0.0,%.5f,%.2f,%.4f,%.2f\n",
                          label.c_str(), m.name, ptags[pi], p_nn, p_zfp, p_nn - p_zfp, ssim_s / m.nb, tot_us / m.nb, les_psnr, les_rec);
            csv << line;
        }
    }

    if (arena.used() != 0u) { std::cerr << "[FAIL] Arena leak\n"; return 1; }
    std::cout << csv.str();
    if (!csv_path.empty()) { std::ofstream o(csv_path); o << csv.str(); }
    return 0;
}
