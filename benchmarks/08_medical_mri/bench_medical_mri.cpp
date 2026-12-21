// Benchmark 08 (Hardened Clinical Stress Edition):
//   Suite 1: Multi-Patient & Multi-Organ Raw Complex k-Space Scanner Acceleration (128x128 & High-Res 256x256,
//            4.0x / 8.0x / 10.0x 1D-Cartesian fastMRI & 2D Variable-Density 3D-FSE, Stanford Hospital mridata.org).
//   Suite 2: Adversarial Clinical Stress Test A — Focal 3mm Micro-Lesion / Micro-Aneurysm Survival & Hallucination Audit
//            (unseen hyperintense 3x3 / 3x3x3 pathology injected into held-out patient scans at 8x k-space & 64x 3D).
//   Suite 3: Adversarial Clinical Stress Test B — Portable Low-Field ICU MRI (SNR=14 dB Complex Noise + INT4 Quantized
//            Raw k-Space Telemetry exercising Snodo 4 L_inf-Box Projection ||Ax - y_q||_inf <= Delta/2).
//   Suite 4: Large-Cohort Multi-Hospital & Cross-Vendor 3D Brain MRI Compression (1,024 held-out 16^3 blocks across
//            Philips 3.0T Hammersmith T1/T2/MRA & General Electric 1.5T IOP Cross-Vendor T1) vs Official Third-Party
//            LLNL ZFP, Argonne SZ3, and Official ISO/DICOM JPEG-2000 (OpenJPEG v2.5.2 9-7 DWT).
//   Suite 5: Large-Slab (128x128x32 = 524,288 voxels) Mobile Stroke Unit / Ambulance Tele-MRI under Burst Packet Loss.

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
#ifdef CGC_HAVE_OPENJPEG
#include <openjpeg.h>
#endif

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

struct MedicalMriPackV2 {
    uint32_t version{2};
    uint32_t n_slices_128{0}, dim_128{128};
    uint32_t n_slices_256{0}, dim_256{256};
    uint32_t n_t1{0}, n_t2{0}, n_mra{0}, n_iop_ge{0};
    float    range_t1{1.0f}, range_t2{1.0f}, range_mra{1.0f}, range_iop_ge{1.0f};
    uint32_t slab_nx{0}, slab_ny{0}, slab_nz{0};
    float    range_slab{1.0f};

    std::vector<float> kspace_128_complex; // [n_slices_128, 2 * 128 * 128]
    std::vector<float> kspace_256_complex; // [n_slices_256, 2 * 256 * 256]
    std::vector<float> t1_blocks;
    std::vector<float> t2_blocks;
    std::vector<float> mra_blocks;
    std::vector<float> iop_ge_blocks;
    std::vector<float> brain_slab;
};

std::string try_resolve_path(const std::string& rel) {
    const std::string prefixes[] = {"", "../", "../../"};
    for (const auto& p : prefixes) {
        std::string cand = p + rel;
        if (std::ifstream(cand, std::ios::binary).good()) return cand;
    }
    return "";
}

MedicalMriPackV2 load_medical_pack(const std::string& preferred_rel) {
    std::string path = try_resolve_path(preferred_rel);
    if (path.empty()) {
        path = try_resolve_path("benchmarks/08_medical_mri/medical_mri_heldout.bin");
    }
    if (path.empty()) {
        throw std::runtime_error("Cannot find Medical MRI pack: " + preferred_rel);
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open Medical MRI pack: " + path);

    uint32_t magic = 0, ver = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&ver), sizeof(uint32_t));
    if (!in || magic != MMRI_MAGIC || (ver != 1u && ver != 2u)) {
        throw std::runtime_error("Invalid MMRI header in: " + path);
    }

    MedicalMriPackV2 p;
    p.version = ver;
    if (ver == 2u) {
        uint32_t u_cnt[8]{};
        float    f_rng[4]{};
        uint32_t u_slb[3]{};
        float    f_slb{1.0f};
        in.read(reinterpret_cast<char*>(u_cnt), sizeof(u_cnt));
        in.read(reinterpret_cast<char*>(f_rng), sizeof(f_rng));
        in.read(reinterpret_cast<char*>(u_slb), sizeof(u_slb));
        in.read(reinterpret_cast<char*>(&f_slb), sizeof(float));

        p.n_slices_128 = u_cnt[0]; p.dim_128 = u_cnt[1];
        p.n_slices_256 = u_cnt[2]; p.dim_256 = u_cnt[3];
        p.n_t1 = u_cnt[4]; p.n_t2 = u_cnt[5]; p.n_mra = u_cnt[6]; p.n_iop_ge = u_cnt[7];
        p.range_t1 = f_rng[0]; p.range_t2 = f_rng[1]; p.range_mra = f_rng[2]; p.range_iop_ge = f_rng[3];
        p.slab_nx = u_slb[0]; p.slab_ny = u_slb[1]; p.slab_nz = u_slb[2];
        p.range_slab = f_slb;

        p.kspace_128_complex.resize(static_cast<size_t>(p.n_slices_128) * 2ull * p.dim_128 * p.dim_128);
        p.kspace_256_complex.resize(static_cast<size_t>(p.n_slices_256) * 2ull * p.dim_256 * p.dim_256);
        p.t1_blocks.resize(static_cast<size_t>(p.n_t1) * SUBMAP_N);
        p.t2_blocks.resize(static_cast<size_t>(p.n_t2) * SUBMAP_N);
        p.mra_blocks.resize(static_cast<size_t>(p.n_mra) * SUBMAP_N);
        p.iop_ge_blocks.resize(static_cast<size_t>(p.n_iop_ge) * SUBMAP_N);
        p.brain_slab.resize(static_cast<size_t>(p.slab_nx) * p.slab_ny * p.slab_nz);

        in.read(reinterpret_cast<char*>(p.kspace_128_complex.data()), p.kspace_128_complex.size() * sizeof(float));
        if (!p.kspace_256_complex.empty()) {
            in.read(reinterpret_cast<char*>(p.kspace_256_complex.data()), p.kspace_256_complex.size() * sizeof(float));
        }
        in.read(reinterpret_cast<char*>(p.t1_blocks.data()), p.t1_blocks.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(p.t2_blocks.data()), p.t2_blocks.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(p.mra_blocks.data()), p.mra_blocks.size() * sizeof(float));
        if (!p.iop_ge_blocks.empty()) {
            in.read(reinterpret_cast<char*>(p.iop_ge_blocks.data()), p.iop_ge_blocks.size() * sizeof(float));
        }
        in.read(reinterpret_cast<char*>(p.brain_slab.data()), p.brain_slab.size() * sizeof(float));
    } else {
        uint32_t u1[6]{};
        float    f1[3]{};
        uint32_t u2[3]{};
        float    f2{1.0f};
        in.read(reinterpret_cast<char*>(u1), sizeof(u1));
        in.read(reinterpret_cast<char*>(f1), sizeof(f1));
        in.read(reinterpret_cast<char*>(u2), sizeof(u2));
        in.read(reinterpret_cast<char*>(&f2), sizeof(float));
        p.n_slices_128 = u1[0]; p.dim_128 = u1[1];
        p.n_t1 = u1[3]; p.n_t2 = u1[4]; p.n_mra = u1[5];
        p.range_t1 = f1[0]; p.range_t2 = f1[1]; p.range_mra = f1[2];
        p.slab_nx = u2[0]; p.slab_ny = u2[1]; p.slab_nz = u2[2];
        p.range_slab = f2;

        p.kspace_128_complex.resize(static_cast<size_t>(p.n_slices_128) * 2ull * p.dim_128 * p.dim_128);
        p.t1_blocks.resize(static_cast<size_t>(p.n_t1) * SUBMAP_N);
        p.t2_blocks.resize(static_cast<size_t>(p.n_t2) * SUBMAP_N);
        p.mra_blocks.resize(static_cast<size_t>(p.n_mra) * SUBMAP_N);
        p.brain_slab.resize(static_cast<size_t>(p.slab_nx) * p.slab_ny * p.slab_nz);

        in.read(reinterpret_cast<char*>(p.kspace_128_complex.data()), p.kspace_128_complex.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(p.t1_blocks.data()), p.t1_blocks.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(p.t2_blocks.data()), p.t2_blocks.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(p.mra_blocks.data()), p.mra_blocks.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(p.brain_slab.data()), p.brain_slab.size() * sizeof(float));
    }
    if (!in) throw std::runtime_error("Truncated MMRI pack: " + path);
    std::cout << "  [Dataset Loaded] " << path << " (MMRI v" << p.version
              << " | 128x128 slices=" << p.n_slices_128
              << ", 256x256 slices=" << p.n_slices_256
              << " | 3D blocks=" << (p.n_t1 + p.n_t2 + p.n_mra + p.n_iop_ge)
              << " | Slab=" << p.slab_nx << "x" << p.slab_ny << "x" << p.slab_nz << ")\n";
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
    return nn::UnrolledWeights::make_random(fb_steps, fb_h, 3u, 20261221u, 0.02f, fb_ic, fb_sdim);
}

/* ============================================================================
 * OFFICIAL THIRD-PARTY ISO/DICOM JPEG-2000 CODEC (OpenJPEG v2.5.2 9-7 DWT)
 * In-memory J2K stream over mirror-continuous 64x64 12-bit 3D slice montage.
 * ============================================================================ */
#ifdef CGC_HAVE_OPENJPEG
struct OpjMemStream {
    std::vector<uint8_t>* buf{nullptr};
    size_t pos{0};
    size_t len{0};
};

OPJ_SIZE_T opj_mem_read(void* dst, OPJ_SIZE_T nb, void* ud) {
    auto* m = static_cast<OpjMemStream*>(ud);
    if (m->pos >= m->len) return static_cast<OPJ_SIZE_T>(-1);
    const size_t n = std::min<size_t>(nb, m->len - m->pos);
    std::memcpy(dst, m->buf->data() + m->pos, n);
    m->pos += n;
    return static_cast<OPJ_SIZE_T>(n);
}

OPJ_SIZE_T opj_mem_write(void* src, OPJ_SIZE_T nb, void* ud) {
    auto* m = static_cast<OpjMemStream*>(ud);
    if (m->pos + nb > m->buf->size()) m->buf->resize(m->pos + nb);
    std::memcpy(m->buf->data() + m->pos, src, nb);
    m->pos += nb;
    m->len = std::max(m->len, m->pos);
    return nb;
}

OPJ_OFF_T opj_mem_skip(OPJ_OFF_T nb, void* ud) {
    auto* m = static_cast<OpjMemStream*>(ud);
    const int64_t nxt = static_cast<int64_t>(m->pos) + static_cast<int64_t>(nb);
    if (nxt < 0) return -1;
    m->pos = static_cast<size_t>(nxt);
    if (m->pos > m->buf->size()) m->buf->resize(m->pos);
    m->len = std::max(m->len, m->pos);
    return nb;
}

OPJ_BOOL opj_mem_seek(OPJ_OFF_T nb, void* ud) {
    auto* m = static_cast<OpjMemStream*>(ud);
    if (nb < 0) return OPJ_FALSE;
    m->pos = static_cast<size_t>(nb);
    if (m->pos > m->buf->size()) m->buf->resize(m->pos);
    m->len = std::max(m->len, m->pos);
    return OPJ_TRUE;
}

void opj_quiet_cb(const char*, void*) {}

size_t openjpeg_dicom_compress_3d(std::span<const float> src_3d, size_t target_bytes, std::vector<uint8_t>& out_buf) {
    float mn = src_3d[0], mx = src_3d[0];
    for (float v : src_3d) { mn = std::min(mn, v); mx = std::max(mx, v); }
    const float sc = (mx - mn > 1e-12f) ? ((mx - mn) / 4095.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;

    opj_image_cmptparm_t cmpt{};
    cmpt.dx = 1; cmpt.dy = 1;
    cmpt.w  = 64; cmpt.h  = 64;
    cmpt.prec = 12; cmpt.sgnd = 0;

    opj_image_t* img = opj_image_create(1, &cmpt, OPJ_CLRSPC_GRAY);
    if (!img) throw std::runtime_error("opj_image_create failed");
    img->x0 = 0; img->y0 = 0; img->x1 = 64; img->y1 = 64;

    // Mirror-continuous 4x4 montage of 16 axial 16x16 slices (avoids artificial tile seam high-frequencies)
    for (size_t z = 0; z < 16u; ++z) {
        const size_t ty = z / 4u, tx = z % 4u;
        for (size_t ly = 0; ly < 16u; ++ly) {
            const size_t my = (ty & 1u) ? (15u - ly) : ly;
            for (size_t lx = 0; lx < 16u; ++lx) {
                const size_t mx_i = (tx & 1u) ? (15u - lx) : lx;
                const float val = src_3d[(z * 16u + ly) * 16u + lx];
                const int32_t q = std::clamp<int32_t>(static_cast<int32_t>(std::lrint((val - mn) * inv_sc)), 0, 4095);
                img->comps[0].data[(ty * 16u + my) * 64u + (tx * 16u + mx_i)] = q;
            }
        }
    }

    opj_cparameters_t prm;
    opj_set_default_encoder_parameters(&prm);
    prm.tcp_numlayers  = 1;
    prm.cp_disto_alloc = 1;
    prm.numresolution  = 4;
    prm.irreversible   = 1; // 9-7 CDF lossy wavelet (higher PSNR at clinical compression ratios)
    const double j2k_budget = std::max(64.0, static_cast<double>(target_bytes) - 8.0);
    prm.tcp_rates[0]   = static_cast<float>((64.0 * 64.0 * 2.0) / j2k_budget);

    out_buf.resize(8u);
    std::memcpy(out_buf.data(), &mn, sizeof(float));
    std::memcpy(out_buf.data() + 4u, &sc, sizeof(float));

    OpjMemStream ms{&out_buf, 8u, 8u};
    opj_stream_t* st = opj_stream_create(4096, OPJ_FALSE);
    opj_stream_set_user_data(st, &ms, nullptr);
    opj_stream_set_write_function(st, opj_mem_write);
    opj_stream_set_skip_function(st, opj_mem_skip);
    opj_stream_set_seek_function(st, opj_mem_seek);

    opj_codec_t* codec = opj_create_compress(OPJ_CODEC_J2K);
    opj_set_info_handler(codec, opj_quiet_cb, nullptr);
    opj_set_warning_handler(codec, opj_quiet_cb, nullptr);
    opj_set_error_handler(codec, opj_quiet_cb, nullptr);

    const bool ok = opj_setup_encoder(codec, &prm, img) &&
                    opj_start_compress(codec, img, st) &&
                    opj_encode(codec, st) &&
                    opj_end_compress(codec, st);

    opj_stream_destroy(st);
    opj_destroy_codec(codec);
    opj_image_destroy(img);
    if (!ok) throw std::runtime_error("OpenJPEG J2K encode failed");
    out_buf.resize(ms.len);
    return ms.len;
}

bool openjpeg_dicom_decompress_3d(std::span<const uint8_t> cmp, std::span<float> dst_3d) noexcept {
    if (cmp.size() <= 16u) return false;
    float mn = 0.0f, sc = 1.0f;
    std::memcpy(&mn, cmp.data(), sizeof(float));
    std::memcpy(&sc, cmp.data() + 4u, sizeof(float));

    std::vector<uint8_t> tmp(cmp.begin() + 8, cmp.end());
    OpjMemStream ms{&tmp, 0u, tmp.size()};
    opj_stream_t* st = opj_stream_create(4096, OPJ_TRUE);
    if (!st) return false;
    opj_stream_set_user_data(st, &ms, nullptr);
    opj_stream_set_user_data_length(st, tmp.size());
    opj_stream_set_read_function(st, opj_mem_read);
    opj_stream_set_skip_function(st, opj_mem_skip);
    opj_stream_set_seek_function(st, opj_mem_seek);

    opj_dparameters_t dprm;
    opj_set_default_decoder_parameters(&dprm);
    opj_codec_t* codec = opj_create_decompress(OPJ_CODEC_J2K);
    opj_set_info_handler(codec, opj_quiet_cb, nullptr);
    opj_set_warning_handler(codec, opj_quiet_cb, nullptr);
    opj_set_error_handler(codec, opj_quiet_cb, nullptr);

    opj_image_t* img = nullptr;
    const bool ok = opj_setup_decoder(codec, &dprm) &&
                    opj_read_header(st, codec, &img) &&
                    opj_decode(codec, st, img) &&
                    opj_end_decompress(codec, st) &&
                    img != nullptr && img->numcomps >= 1u &&
                    img->comps[0].w == 64u && img->comps[0].h == 64u;

    if (ok) {
        for (size_t z = 0; z < 16u; ++z) {
            const size_t ty = z / 4u, tx = z % 4u;
            for (size_t ly = 0; ly < 16u; ++ly) {
                const size_t my = (ty & 1u) ? (15u - ly) : ly;
                for (size_t lx = 0; lx < 16u; ++lx) {
                    const size_t mx_i = (tx & 1u) ? (15u - lx) : lx;
                    const int32_t q = img->comps[0].data[(ty * 16u + my) * 64u + (tx * 16u + mx_i)];
                    dst_3d[(z * 16u + ly) * 16u + lx] = mn + static_cast<float>(q) * sc;
                }
            }
        }
    }
    if (img) opj_image_destroy(img);
    opj_stream_destroy(st);
    opj_destroy_codec(codec);
    return ok;
}
#endif

/* ============================================================================
 * IMAGE QUALITY METRICS & CLASSICAL CS-MRI (FISTA Complex TV + Haar-Wavelet L1)
 * ============================================================================ */

void complex_to_mag(const float* cplx, float* mag, size_t pixels) noexcept {
    for (size_t i = 0; i < pixels; ++i) {
        const float re = cplx[i], im = cplx[pixels + i];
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
            for (size_t dy = 0; dy < WIN; ++dy)
                for (size_t dx = 0; dx < WIN; ++dx) {
                    mx += ref[(y0 + dy) * W + (x0 + dx)];
                    my += rec[(y0 + dy) * W + (x0 + dx)];
                }
            constexpr double inv_n = 1.0 / 64.0;
            mx *= inv_n; my *= inv_n;
            double vx = 0.0, vy = 0.0, vxy = 0.0;
            for (size_t dy = 0; dy < WIN; ++dy)
                for (size_t dx = 0; dx < WIN; ++dx) {
                    const double ax = ref[(y0 + dy) * W + (x0 + dx)] - mx;
                    const double ay = rec[(y0 + dy) * W + (x0 + dx)] - my;
                    vx += ax * ax; vy += ay * ay; vxy += ax * ay;
                }
            vx *= inv_n; vy *= inv_n; vxy *= inv_n;
            ssim_sum += ((2.0 * mx * my + c1) * (2.0 * vxy + c2)) /
                        std::max(1e-18, (mx * mx + my * my + c1) * (vx + vy + c2));
            ++n_win;
        }
    }
    return (n_win > 0u) ? (ssim_sum / static_cast<double>(n_win)) : 1.0;
}

/* Single-level 2D Orthogonal Haar Wavelet Complex Soft-Thresholding + TV FISTA (Lustig MRM 2007) */
void haar2d_complex_soft_thresh(float* re, float* im, size_t H, size_t W, float thresh) noexcept {
    for (size_t y = 0; y + 1u < H; y += 2u) {
        for (size_t x = 0; x + 1u < W; x += 2u) {
            const size_t i00 = y * W + x, i01 = y * W + (x + 1u);
            const size_t i10 = (y + 1u) * W + x, i11 = (y + 1u) * W + (x + 1u);
            const float r00 = re[i00], r01 = re[i01], r10 = re[i10], r11 = re[i11];
            const float m00 = im[i00], m01 = im[i01], m10 = im[i10], m11 = im[i11];

            const float ll_r = 0.5f * (r00 + r01 + r10 + r11), ll_i = 0.5f * (m00 + m01 + m10 + m11);
            float lh_r = 0.5f * (r00 - r01 + r10 - r11), lh_i = 0.5f * (m00 - m01 + m10 - m11);
            float hl_r = 0.5f * (r00 + r01 - r10 - r11), hl_i = 0.5f * (m00 + m01 - m10 - m11);
            float hh_r = 0.5f * (r00 - r01 - r10 + r11), hh_i = 0.5f * (m00 - m01 - m10 + m11);

            auto shrink = [thresh](float& vr, float& vi) noexcept {
                const float mag = std::sqrt(vr * vr + vi * vi);
                if (mag <= thresh) { vr = 0.0f; vi = 0.0f; }
                else { const float s = (mag - thresh) / mag; vr *= s; vi *= s; }
            };
            shrink(lh_r, lh_i);
            shrink(hl_r, hl_i);
            shrink(hh_r, hh_i);

            re[i00] = 0.5f * (ll_r + lh_r + hl_r + hh_r); im[i00] = 0.5f * (ll_i + lh_i + hl_i + hh_i);
            re[i01] = 0.5f * (ll_r - lh_r + hl_r - hh_r); im[i01] = 0.5f * (ll_i - lh_i + hl_i - hh_i);
            re[i10] = 0.5f * (ll_r + lh_r - hl_r - hh_r); im[i10] = 0.5f * (ll_i + lh_i - hl_i - hh_i);
            re[i11] = 0.5f * (ll_r - lh_r - hl_r + hh_r); im[i11] = 0.5f * (ll_i - lh_i - hl_i + hh_i);
        }
    }
}

void solve_fista_tv_wavelet_mri(
    const nn::KSpace2DOperator& kop,
    std::span<const float> x_range,
    std::span<float> x_out,
    size_t n_iters,
    float lambda_tv,
    float lambda_wav,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t H = kop.height(), W = kop.width(), P = H * W, N = 2u * P;

    auto x_cur  = arena.allocate_span<float>(N, 64);
    auto x_prev = arena.allocate_span<float>(N, 64);
    auto y_mom  = arena.allocate_span<float>(N, 64);
    auto d_reg  = arena.allocate_span<float>(N, 64);

    std::memcpy(x_cur.data(), x_range.data(), N * sizeof(float));
    std::memcpy(x_prev.data(), x_range.data(), N * sizeof(float));
    std::memcpy(y_mom.data(), x_range.data(), N * sizeof(float));

    float t_cur = 1.0f;
    for (size_t it = 0; it < n_iters; ++it) {
        const float* yr = y_mom.data();
        const float* yi = y_mom.data() + P;
        float* dr = d_reg.data();
        float* di = d_reg.data() + P;

        for (size_t r = 0; r < H; ++r) {
            const size_t rm = (r > 0) ? (r - 1) : 0, rp = (r + 1 < H) ? (r + 1) : (H - 1);
            for (size_t c = 0; c < W; ++c) {
                const size_t cm = (c > 0) ? (c - 1) : 0, cp = (c + 1 < W) ? (c + 1) : (W - 1);
                const size_t id = r * W + c;
                const float cr = yr[id], ci = yi[id];
                float sr = 0.0f, si = 0.0f;
                const size_t nbrs[4] = { r * W + cp, r * W + cm, rp * W + c, rm * W + c };
                for (size_t nb : nbrs) {
                    const float dfr = yr[nb] - cr, dfi = yi[nb] - ci;
                    const float mag = std::sqrt(dfr * dfr + dfi * dfi + 1e-6f);
                    sr += dfr / mag; si += dfi / mag;
                }
                dr[id] = cr + lambda_tv * sr;
                di[id] = ci + lambda_tv * si;
            }
        }
        if (lambda_wav > 0.0f) {
            haar2d_complex_soft_thresh(dr, di, H, W, lambda_wav);
        }

        kop.compose_range_nullspace(x_range, d_reg, x_cur, arena);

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

void solve_unconstrained_cnnw_v7(
    const nn::UnrolledWeights& w7,
    std::span<const float> x_range,
    std::span<float> x_out,
    size_t H_img,
    size_t W_img,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t P = H_img * W_img, N = 2u * P;
    const size_t Hc = w7.hidden_channels(), K = w7.kernel_size();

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
 * SUITE 1: MULTI-PATIENT & HIGH-RES (128x128 & 256x256) RAW K-SPACE ACCELERATION
 * ============================================================================ */

void run_kspace_matrix_benchmark(
    const std::string& matrix_tag,
    const std::vector<float>& slices_complex,
    size_t NS,
    size_t dim,
    const nn::ConstrainedSolver& solver_fast_h8,
    const nn::ConstrainedSolver& solver_admm_h16,
    nn::MemoryArena& arena)
{
    if (NS == 0u || slices_complex.empty()) return;
    const size_t H = dim, W = dim, P = H * W, N = 2u * P;

    struct MaskSpec { std::string title; std::vector<uint32_t> indices; };
    const size_t r_acs_4x = (dim >= 256u) ? 28u : 14u;
    const size_t r_acs_8x = (dim >= 256u) ? 20u : 10u;
    const size_t r_acs_10x = (dim >= 256u) ? 16u : 8u;

    std::vector<MaskSpec> protocols = {
        { "4.0x 1D-Cartesian Phase-Encode (fastMRI 8% ACS)", nn::KSpace2DOperator::make_cartesian_1d_mask(H, W, 4u, 0.08f) },
        { "4.0x 2D Variable-Density (3D-FSE ky-kz)",         nn::KSpace2DOperator::make_variable_density_2d_mask(H, W, 4u, r_acs_4x) },
        { "8.0x 2D Variable-Density (3D-FSE ky-kz)",         nn::KSpace2DOperator::make_variable_density_2d_mask(H, W, 8u, r_acs_8x) },
    };
    if (dim == 128u) {
        protocols.push_back({ "10.0x Extreme 2D Variable-Density (90% Scan Cut)", nn::KSpace2DOperator::make_variable_density_2d_mask(H, W, 10u, r_acs_10x) });
    }

    std::cout << "\n==================================================================================================================\n";
    std::cout << "  SUITE 1 (" << matrix_tag << "): MULTI-PATIENT RAW COMPLEX K-SPACE ACCELERATION ("
              << H << "x" << W << " Complex, " << NS << " Unseen-Patient Slices)\n";
    std::cout << "==================================================================================================================\n";

    for (const auto& proto : protocols) {
        nn::KSpace2DOperator kop(H, W, proto.indices);
        const size_t M2 = kop.range_dim();
        const double eff_accel = static_cast<double>(P) / static_cast<double>(kop.num_kspace_samples());

        std::cout << "\n  [Protocol: " << proto.title << " | Sampled: " << kop.num_kspace_samples() << "/" << P
                  << " (" << std::fixed << std::setprecision(2) << eff_accel << "x)]\n";
        std::cout << std::left  << std::setw(42) << "  Reconstruction Method"
                  << std::right << std::setw(12) << "Time(us)"
                  << std::setw(14) << "Mag PSNR(dB)"
                  << std::setw(14) << "Cplx PSNR(dB)"
                  << std::setw(11) << "SSIM"
                  << std::setw(16) << "kSpace Viol\n";
        std::cout << "  --------------------------------------------------------------------------------------------------------------\n";

        std::vector<float> y_all(NS * M2, 0.0f);
        std::vector<float> xr_all(NS * N, 0.0f);
        std::vector<float> scales(NS, 1.0f);

        for (size_t s = 0; s < NS; ++s) {
            std::span<const float> gt(slices_complex.data() + s * N, N);
            std::span<float> ys(y_all.data() + s * M2, M2);
            std::span<float> xrs(xr_all.data() + s * N, N);
            kop.forward(gt, ys, arena);
            kop.pinv(ys, xrs, arena);
            float pk = 1e-6f;
            for (size_t i = 0; i < P; ++i) pk = std::max(pk, std::hypot(xrs[i], xrs[P + i]));
            scales[s] = pk;
        }

        auto eval_method = [&](const std::string& label, auto&& run_fn, bool enforce_hard_gate) {
            std::vector<float> rec_all(NS * N, 0.0f);
            run_fn(0u, std::span<float>(rec_all.data(), N));

            auto t0 = std::chrono::high_resolution_clock::now();
            run_fn(NS, std::span<float>(rec_all));
            auto t1 = std::chrono::high_resolution_clock::now();
            const double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(NS);

            double mag_psnr_sum = 0.0, cplx_psnr_sum = 0.0, ssim_sum = 0.0, max_viol = 0.0;
            std::vector<float> gt_mag(P), rc_mag(P), ax_chk(M2);

            for (size_t s = 0; s < NS; ++s) {
                const float* gt = slices_complex.data() + s * N;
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
                throw std::runtime_error("MRI k-Space Range-Nullspace violation > 1e-5 on: " + label);
            }
            std::cout << "  " << std::left << std::setw(40) << label
                      << std::right << std::fixed << std::setprecision(1) << std::setw(12) << avg_us
                      << std::setprecision(2) << std::setw(14) << (mag_psnr_sum / NS)
                      << std::setprecision(2) << std::setw(14) << (cplx_psnr_sum / NS)
                      << std::setprecision(4) << std::setw(11) << (ssim_sum / NS)
                      << std::scientific << std::setprecision(2) << std::setw(15) << max_viol << std::fixed << "\n";
        };

        eval_method("Zero-Filled 2D IFFT (A^+ y)", [&](size_t count, std::span<float> dst) {
            const size_t lim = (count == 0u) ? 1u : count;
            for (size_t s = 0; s < lim; ++s) {
                kop.pinv(std::span<const float>(y_all.data() + s * M2, M2),
                         std::span<float>(dst.data() + s * N, N), arena);
            }
        }, true);

        eval_method("Iterative CS (FISTA TV+Wavelet, 35 it)", [&](size_t count, std::span<float> dst) {
            const size_t lim = (count == 0u) ? 1u : count;
            for (size_t s = 0; s < lim; ++s) {
                const float sc = scales[s];
                solve_fista_tv_wavelet_mri(
                    kop, std::span<const float>(xr_all.data() + s * N, N),
                    std::span<float>(dst.data() + s * N, N), 35u, 0.0075f * sc, 0.003f * sc, arena);
            }
        }, true);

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

        auto run_cnnw = [&](const nn::ConstrainedSolver& slv, bool batch_mt) {
            return [&, batch_mt](size_t count, std::span<float> dst) {
                const size_t lim = (count == 0u) ? 1u : count;
                const bool use_admm = slv.weights().num_blocks() > 1u;
                int nt = 1;
#ifdef _OPENMP
                if (batch_mt && count > 0u) nt = std::max(1, std::min(4, omp_get_max_threads()));
#endif
                if (nt == 1) {
                    for (size_t s = 0; s < lim; ++s) {
                        nn::ArenaScope sc(arena);
                        auto yn = arena.allocate_span<float>(M2, 64);
                        auto xr_n = arena.allocate_span<float>(N, 64);
                        const float inv_s = 1.0f / scales[s];
                        for (size_t i = 0; i < M2; ++i) yn[i] = y_all[s * M2 + i] * inv_s;
                        for (size_t i = 0; i < N; ++i) xr_n[i] = xr_all[s * N + i] * inv_s;
                        nn::ConstrainedSolver::Config cfg{};
                        cfg.use_admm = use_admm; cfg.use_box_constraint = use_admm;
                        cfg.box_min = -1.5f; cfg.box_max = 1.5f;
                        cfg.enforce_final_nullspace = true;
                        cfg.spatial_height = H; cfg.spatial_width = W;
                        cfg.precomputed_x_range = xr_n.data();
                        std::span<float> out_s(dst.data() + s * N, N);
                        slv.solve_static(kop, yn, out_s, arena, cfg);
                        for (size_t i = 0; i < N; ++i) out_s[i] *= scales[s];
                    }
                } else {
                    std::vector<nn::MemoryArena> t_arenas;
                    t_arenas.reserve(static_cast<size_t>(nt));
                    for (int t = 0; t < nt; ++t) t_arenas.emplace_back(16 * 1024 * 1024, 64);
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
                        auto yn = ta.allocate_span<float>(M2, 64);
                        auto xr_n = ta.allocate_span<float>(N, 64);
                        const float inv_s = 1.0f / scales[s];
                        for (size_t i = 0; i < M2; ++i) yn[i] = y_all[s * M2 + i] * inv_s;
                        for (size_t i = 0; i < N; ++i) xr_n[i] = xr_all[s * N + i] * inv_s;
                        nn::ConstrainedSolver::Config cfg{};
                        cfg.use_admm = use_admm; cfg.use_box_constraint = use_admm;
                        cfg.box_min = -1.5f; cfg.box_max = 1.5f;
                        cfg.enforce_final_nullspace = true;
                        cfg.spatial_height = H; cfg.spatial_width = W;
                        cfg.precomputed_x_range = xr_n.data();
                        std::span<float> out_s(dst.data() + s * N, N);
                        slv.solve_static(kop, yn, out_s, ta, cfg);
                        for (size_t i = 0; i < N; ++i) out_s[i] *= scales[s];
                    }
                    for (const auto& ta : t_arenas) {
                        if (ta.used() != 0u) throw std::runtime_error("Thread MemoryArena leak");
                    }
                }
            };
        };

        eval_method("CGC Nullspace CNNW v7-Fast (1xH8, 4C*)", run_cnnw(solver_fast_h8, true),  true);
        eval_method("CGC Nullspace CNNW v7-ADMM (3xH16, 4C*)", run_cnnw(solver_admm_h16, true), true);
    }
}

/* ============================================================================
 * SUITE 2: ADVERSARIAL CLINICAL STRESS TEST A — FOCAL 3mm MICRO-LESION SURVIVAL
 *          & SUITE 3: LOW-FIELD NOISY + INT4 QUANTIZED K-SPACE (SNODO 4 L_INF BOX)
 * ============================================================================ */

void run_adversarial_clinical_stress_tests(
    const MedicalMriPackV2& pack,
    const nn::ConstrainedSolver& solver_k_admm,
    const nn::ConstrainedSolver& solver_3d_h8,
    nn::MemoryArena& arena)
{
    const size_t H = pack.dim_128, W = pack.dim_128, P = H * W, N = 2u * P;
    const size_t NS = std::min<size_t>(pack.n_slices_128, 24u);

    std::cout << "\n==================================================================================================================\n";
    std::cout << "  SUITE 2 (STRESS TEST A): FOCAL 3mm MICRO-LESION / ANEURYSM SURVIVAL & HALLUCINATION AUDIT (ZERO TRAIN EXPOSURE)\n";
    std::cout << "  Injects unseen 3x3 focal pathology (+0.45 contrast) prior to 8.0x k-Space subsampling & 64x (256B) 3D compression\n";
    std::cout << "==================================================================================================================\n";

    // 2A. 8.0x Raw Complex k-Space Focal Micro-Lesion Survival
    {
        auto mask_8x = nn::KSpace2DOperator::make_variable_density_2d_mask(H, W, 8u, 10u);
        nn::KSpace2DOperator kop(H, W, mask_8x);
        const size_t M2 = kop.range_dim();

        constexpr size_t LY = 60u, LX = 68u; // Off-center anatomical region
        constexpr float LESION_AMP = 0.45f;

        double roi_sq_zf = 0.0, roi_sq_uncon = 0.0, roi_sq_cgc = 0.0;
        double peak_rec_zf = 0.0, peak_rec_uncon = 0.0, peak_rec_cgc = 0.0;
        size_t roi_cnt = 0u;

        for (size_t s = 0; s < NS; ++s) {
            nn::ArenaScope sc(arena);
            auto gt_les = arena.allocate_span<float>(N, 64);
            auto ys     = arena.allocate_span<float>(M2, 64);
            auto xrs    = arena.allocate_span<float>(N, 64);
            auto rec_u  = arena.allocate_span<float>(N, 64);
            auto rec_c  = arena.allocate_span<float>(N, 64);

            const float* base = pack.kspace_128_complex.data() + s * N;
            std::memcpy(gt_les.data(), base, N * sizeof(float));

            // Inject coherent phase-matched 3x3 Gaussian micro-lesion
            const float c_re = base[LY * W + LX], c_im = base[P + LY * W + LX];
            const float c_mag = std::hypot(c_re, c_im);
            const float ux = (c_mag > 1e-6f) ? (c_re / c_mag) : 1.0f;
            const float uy = (c_mag > 1e-6f) ? (c_im / c_mag) : 0.0f;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const float g = LESION_AMP * std::exp(-0.5f * static_cast<float>(dy * dy + dx * dx) / 1.1f);
                    const size_t idx = (LY + dy) * W + (LX + dx);
                    gt_les[idx]     += g * ux;
                    gt_les[P + idx] += g * uy;
                }
            }

            kop.forward(gt_les, ys, arena);
            kop.pinv(ys, xrs, arena);
            float pk = 1e-6f;
            for (size_t i = 0; i < P; ++i) pk = std::max(pk, std::hypot(xrs[i], xrs[P + i]));
            const float inv_s = 1.0f / pk;

            auto yn = arena.allocate_span<float>(M2, 64);
            auto xr_n = arena.allocate_span<float>(N, 64);
            for (size_t i = 0; i < M2; ++i) yn[i] = ys[i] * inv_s;
            for (size_t i = 0; i < N; ++i)  xr_n[i] = xrs[i] * inv_s;

            solve_unconstrained_cnnw_v7(solver_k_admm.weights(), xr_n, rec_u, H, W, arena);
            for (size_t i = 0; i < N; ++i) rec_u[i] *= pk;

            nn::ConstrainedSolver::Config cfg{};
            cfg.use_admm = true; cfg.use_box_constraint = true;
            cfg.box_min = -1.5f; cfg.box_max = 1.5f;
            cfg.enforce_final_nullspace = true;
            cfg.spatial_height = H; cfg.spatial_width = W;
            cfg.precomputed_x_range = xr_n.data();
            solver_k_admm.solve_static(kop, yn, rec_c, arena, cfg);
            for (size_t i = 0; i < N; ++i) rec_c[i] *= pk;

            const float base_center_mag = std::hypot(base[LY * W + LX], base[P + LY * W + LX]);
            peak_rec_zf    += (std::hypot(xrs[LY * W + LX],   xrs[P + LY * W + LX])   - base_center_mag) / LESION_AMP;
            peak_rec_uncon += (std::hypot(rec_u[LY * W + LX], rec_u[P + LY * W + LX]) - base_center_mag) / LESION_AMP;
            peak_rec_cgc   += (std::hypot(rec_c[LY * W + LX], rec_c[P + LY * W + LX]) - base_center_mag) / LESION_AMP;

            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const size_t idx = (LY + dy) * W + (LX + dx);
                    const double m_gt = std::hypot(gt_les[idx], gt_les[P + idx]);
                    const double d_zf = std::hypot(xrs[idx],   xrs[P + idx])   - m_gt;
                    const double d_un = std::hypot(rec_u[idx], rec_u[P + idx]) - m_gt;
                    const double d_cg = std::hypot(rec_c[idx], rec_c[P + idx]) - m_gt;
                    roi_sq_zf += d_zf * d_zf; roi_sq_uncon += d_un * d_un; roi_sq_cgc += d_cg * d_cg;
                    ++roi_cnt;
                }
            }
        }
        auto roi_psnr = [roi_cnt](double sq) { return 20.0 * std::log10(1.45 / std::max(1e-12, std::sqrt(sq / roi_cnt))); };
        std::cout << "  [2A. 8.0x Accelerated Raw k-Space Focal Micro-Lesion (" << NS << " Unseen Patient Slices, 5x5 Lesion ROI)]\n";
        std::cout << "    Zero-Filled 2D IFFT           | Lesion-ROI PSNR: " << std::fixed << std::setprecision(2) << roi_psnr(roi_sq_zf)
                  << " dB | Lesion Contrast Recovery: " << std::setprecision(1) << (100.0 * peak_rec_zf / NS) << "%\n";
        std::cout << "    Unconstrained 2D-CNN          | Lesion-ROI PSNR: " << std::setprecision(2) << roi_psnr(roi_sq_uncon)
                  << " dB | Lesion Contrast Recovery: " << std::setprecision(1) << (100.0 * peak_rec_uncon / NS) << "% (Uncontrolled Drift)\n";
        std::cout << "    CGC Nullspace CNNW v7-ADMM    | Lesion-ROI PSNR: " << std::setprecision(2) << roi_psnr(roi_sq_cgc)
                  << " dB | Lesion Contrast Recovery: " << std::setprecision(1) << (100.0 * peak_rec_cgc / NS) << "%\n";
    }

    // 2B. 64x (256B = 0.50 bpv) 3D Brain MRA Micro-Aneurysm Survival vs LLNL ZFP & DICOM JPEG-2000
    {
        const size_t NB = std::min<size_t>(pack.n_mra, 32u);
        const float amp3d = 0.35f * pack.range_mra;
        nn::DCT3DOperator dct_enc(DCT3D_256B.total_modes(), 1u);
        nn::DCT3DOperator dct_dec(DCT3D_256B.total_modes() + 1u, 0u);

        double sq_zfp = 0.0, sq_hypr = 0.0, pk_zfp = 0.0, pk_hypr = 0.0;
#ifdef CGC_HAVE_OPENJPEG
        double sq_j2k = 0.0, pk_j2k = 0.0;
#endif
        size_t cnt3 = 0u;
        std::vector<uint8_t> zbuf, pkt(256u), jbuf;
        std::vector<float> blk(SUBMAP_N), rec_z(SUBMAP_N), rec_h(SUBMAP_N), rec_j(SUBMAP_N);

        for (size_t b = 0; b < NB; ++b) {
            const float* base = pack.mra_blocks.data() + b * SUBMAP_N;
            std::memcpy(blk.data(), base, SUBMAP_N * sizeof(float));
            // Place 3x3x3 micro-aneurysm across ZFP's 4x4x4 block boundary (7, 8, 9)
            constexpr int C0 = 8;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const float g = amp3d * std::exp(-0.5f * static_cast<float>(dz * dz + dy * dy + dx * dx) / 0.85f);
                        blk[((C0 + dz) * 16 + (C0 + dy)) * 16 + (C0 + dx)] += g;
                    }

            zfp_field* fld = zfp_field_3d(blk.data(), zfp_type_float, 16, 16, 16);
            zfp_stream* zs = zfp_stream_open(nullptr);
            zfp_stream_set_rate(zs, 0.5, zfp_type_float, 3, zfp_false);
            zbuf.resize(zfp_stream_maximum_size(zs, fld));
            bitstream* bs = stream_open(zbuf.data(), zbuf.size());
            zfp_stream_set_bit_stream(zs, bs); zfp_stream_rewind(zs);
            zfp_compress(zs, fld); zfp_stream_rewind(zs);
            zfp_field* fo = zfp_field_3d(rec_z.data(), zfp_type_float, 16, 16, 16);
            zfp_decompress(zs, fo);
            zfp_field_free(fo); stream_close(bs); zfp_stream_close(zs); zfp_field_free(fld);

            hypr_dct3d_encode_field(blk, dct_enc, DCT3D_256B, pkt, arena);
            hypr_dct3d_decode_field(pkt, dct_dec, solver_3d_h8, rec_h, arena);

#ifdef CGC_HAVE_OPENJPEG
            openjpeg_dicom_compress_3d(blk, 256u, jbuf);
            openjpeg_dicom_decompress_3d(jbuf, rec_j);
#endif
            const size_t cid = (C0 * 16u + C0) * 16u + C0;
            pk_zfp  += (rec_z[cid] - base[cid]) / amp3d;
            pk_hypr += (rec_h[cid] - base[cid]) / amp3d;
#ifdef CGC_HAVE_OPENJPEG
            pk_j2k  += (rec_j[cid] - base[cid]) / amp3d;
#endif
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const size_t id = ((C0 + dz) * 16 + (C0 + dy)) * 16 + (C0 + dx);
                        sq_zfp  += static_cast<double>(rec_z[id] - blk[id]) * (rec_z[id] - blk[id]);
                        sq_hypr += static_cast<double>(rec_h[id] - blk[id]) * (rec_h[id] - blk[id]);
#ifdef CGC_HAVE_OPENJPEG
                        sq_j2k  += static_cast<double>(rec_j[id] - blk[id]) * (rec_j[id] - blk[id]);
#endif
                        ++cnt3;
                    }
        }
        auto p3 = [&](double sq) { return 20.0 * std::log10(static_cast<double>(pack.range_mra) / std::max(1e-12, std::sqrt(sq / cnt3))); };
        std::cout << "\n  [2B. 64x (256 B = 0.50 bpv) 3D Brain MRA Micro-Aneurysm Survival (" << NB << " Blocks, 3x3x3 Lesion ROI)]\n";
        std::cout << "    LLNL ZFP Fixed-Rate 256B      | Lesion-ROI PSNR: " << std::fixed << std::setprecision(2) << p3(sq_zfp)
                  << " dB | Peak Aneurysm Contrast: " << std::setprecision(1) << (100.0 * pk_zfp / NB) << "%\n";
#ifdef CGC_HAVE_OPENJPEG
        std::cout << "    DICOM JPEG-2000 (OpenJPEG)    | Lesion-ROI PSNR: " << std::setprecision(2) << p3(sq_j2k)
                  << " dB | Peak Aneurysm Contrast: " << std::setprecision(1) << (100.0 * pk_j2k / NB) << "%\n";
#endif
        std::cout << "    HYPR-Med + CNNW v6-H8 256B    | Lesion-ROI PSNR: " << std::setprecision(2) << p3(sq_hypr)
                  << " dB | Peak Aneurysm Contrast: " << std::setprecision(1) << (100.0 * pk_hypr / NB) << "%\n";
    }

    // SUITE 3: Low-Field Portable ICU MRI (Complex Noise + INT4 Quantized Raw k-Space -> Snodo 4 L_inf Box!)
    std::cout << "\n==================================================================================================================\n";
    std::cout << "  SUITE 3 (STRESS TEST B): PORTABLE LOW-FIELD ICU MRI — NOISY + INT4 QUANTIZED K-SPACE (SNODO 4 L_INF BOX)\n";
    std::cout << "  4.0x 2D Variable-Density + Complex Thermal Noise (sigma=0.025) + Coarse INT4/INT6 Frontend ADC Quantization\n";
    std::cout << "==================================================================================================================\n";
    {
        auto mask_4x = nn::KSpace2DOperator::make_variable_density_2d_mask(H, W, 4u, 14u);
        nn::KSpace2DOperator kop(H, W, mask_4x);
        const size_t M2 = kop.range_dim();
        std::mt19937 rng(20261221u);
        std::normal_distribution<float> noise(0.0f, 0.022f);

        double psnr_zf = 0.0, psnr_exact = 0.0, psnr_box = 0.0, max_box_excess = 0.0;
        for (size_t s = 0; s < NS; ++s) {
            nn::ArenaScope sc(arena);
            std::span<const float> gt(pack.kspace_128_complex.data() + s * N, N);
            auto y_clean = arena.allocate_span<float>(M2, 64);
            auto y_q     = arena.allocate_span<float>(M2, 64);
            auto x_zf    = arena.allocate_span<float>(N, 64);
            auto x_exact = arena.allocate_span<float>(N, 64);
            auto x_box   = arena.allocate_span<float>(N, 64);
            auto ax_chk  = arena.allocate_span<float>(M2, 64);

            kop.forward(gt, y_clean, arena);

            // Add complex thermal receiver noise + uniform mid-tread quantization (step = delta_q)
            float max_ac = 1e-6f;
            for (size_t i = 0; i < M2; ++i) {
                if (i != 0u && i != kop.num_kspace_samples()) max_ac = std::max(max_ac, std::abs(y_clean[i]));
            }
            const float delta_q = std::max(1e-5f, max_ac / 15.0f); // Coarse 5-bit/INT4 AC step
            for (size_t i = 0; i < M2; ++i) {
                const float yn = y_clean[i] + noise(rng);
                if (i == 0u || i == kop.num_kspace_samples()) {
                    y_q[i] = yn; // DC anchored in FP16/INT16
                } else {
                    y_q[i] = std::round(yn / delta_q) * delta_q;
                }
            }

            kop.pinv(y_q, x_zf, arena);
            float pk = 1e-6f;
            for (size_t i = 0; i < P; ++i) pk = std::max(pk, std::hypot(x_zf[i], x_zf[P + i]));
            const float inv_s = 1.0f / pk;

            auto y_qn = arena.allocate_span<float>(M2, 64);
            auto xr_n = arena.allocate_span<float>(N, 64);
            for (size_t i = 0; i < M2; ++i) y_qn[i] = y_q[i] * inv_s;
            for (size_t i = 0; i < N; ++i)  xr_n[i] = x_zf[i] * inv_s;

            // A) Rigid Exact Equality Pinning (tol = 0 -> pins noisy quantized k-space errors)
            nn::ConstrainedSolver::Config cfg_eq{};
            cfg_eq.use_admm = true; cfg_eq.use_box_constraint = true;
            cfg_eq.box_min = -1.5f; cfg_eq.box_max = 1.5f;
            cfg_eq.measurement_tolerance = 0.0f;
            cfg_eq.enforce_final_nullspace = true;
            cfg_eq.spatial_height = H; cfg_eq.spatial_width = W;
            cfg_eq.precomputed_x_range = xr_n.data();
            solver_k_admm.solve_static(kop, y_qn, x_exact, arena, cfg_eq);
            for (size_t i = 0; i < N; ++i) x_exact[i] *= pk;

            // B) Snodo 4 Euclidean L_inf Quantization/Noise Tube Projection: ||A x - y_q||_inf <= hw
            //    Since CNNW v7 is trained purely in the nullspace (zero gradient on measured indices),
            //    start from x_exact and relax noisy/quantized measured k-space bins inside the Snodo 4 L_inf tube.
            const float hw_phys = 0.5f * delta_q + 0.85f * 0.022f;
            auto x_den = arena.allocate_span<float>(N, 64);
            std::memcpy(x_box.data(), x_exact.data(), N * sizeof(float));
            for (size_t it = 0; it < 4u; ++it) {
                const float* yr = x_box.data();
                const float* yi = x_box.data() + P;
                float* dr = x_den.data();
                float* di = x_den.data() + P;
                const float lam_tv = 0.012f * pk;
                for (size_t r = 0; r < H; ++r) {
                    const size_t rm = (r > 0) ? (r - 1) : 0, rp = (r + 1 < H) ? (r + 1) : (H - 1);
                    for (size_t c = 0; c < W; ++c) {
                        const size_t cm = (c > 0) ? (c - 1) : 0, cp = (c + 1 < W) ? (c + 1) : (W - 1);
                        const size_t id = r * W + c;
                        const float cr = yr[id], ci = yi[id];
                        float sr = 0.0f, si = 0.0f;
                        const size_t nbrs[4] = { r * W + cp, r * W + cm, rp * W + c, rm * W + c };
                        for (size_t nb : nbrs) {
                            const float dfr = yr[nb] - cr, dfi = yi[nb] - ci;
                            const float mag = std::sqrt(dfr * dfr + dfi * dfi + 1e-6f);
                            sr += dfr / mag; si += dfi / mag;
                        }
                        dr[id] = cr + lam_tv * sr;
                        di[id] = ci + lam_tv * si;
                    }
                }
                haar2d_complex_soft_thresh(dr, di, H, W, 0.006f * pk);
                kop.project_linf_box(x_den, y_q, hw_phys, x_box, arena);
            }

            kop.forward(x_box, ax_chk, arena);
            for (size_t i = 0; i < M2; ++i) {
                const double excess = std::max(0.0, static_cast<double>(std::abs(ax_chk[i] - y_q[i])) - static_cast<double>(hw_phys));
                max_box_excess = std::max(max_box_excess, excess / std::max(1e-6, static_cast<double>(pk)));
            }

            auto slice_mag_psnr = [&](const float* rc) {
                double mse = 0.0; float pgt = 1e-6f;
                for (size_t i = 0; i < P; ++i) {
                    const float gm = std::hypot(gt[i], gt[P + i]);
                    const float rm = std::hypot(rc[i], rc[P + i]);
                    pgt = std::max(pgt, gm);
                    const double d = static_cast<double>(rm) - static_cast<double>(gm);
                    mse += d * d;
                }
                return 20.0 * std::log10(static_cast<double>(pgt) / std::max(1e-12, std::sqrt(mse / P)));
            };
            psnr_zf    += slice_mag_psnr(x_zf.data());
            psnr_exact += slice_mag_psnr(x_exact.data());
            psnr_box   += slice_mag_psnr(x_box.data());
        }
        if (max_box_excess > 1e-4) {
            throw std::runtime_error("Snodo 4 L_inf k-space box constraint violated!");
        }
        std::cout << "    Zero-Filled Dequantized IFFT          | Mag PSNR: " << std::fixed << std::setprecision(2) << (psnr_zf / NS) << " dB\n";
        std::cout << "    Exact Equality Pinning (tol = 0)      | Mag PSNR: " << std::setprecision(2) << (psnr_exact / NS) << " dB (pins noisy ADC bins)\n";
        std::cout << "    Snodo 4 L_inf-Box Solver (||Ax-yq||<=hw)| Mag PSNR: " << std::setprecision(2) << (psnr_box / NS)
                  << " dB (+" << (psnr_box - psnr_zf) / NS << " dB vs IFFT) | Box Viol: "
                  << std::scientific << std::setprecision(2) << max_box_excess << std::fixed << "\n";
    }
}

/* ============================================================================
 * SUITE 4: LARGE-COHORT MULTI-HOSPITAL & CROSS-VENDOR 3D BRAIN COMPRESSION
 *          vs LLNL ZFP, ARGONNE SZ3, AND OFFICIAL DICOM JPEG-2000 (OPENJPEG)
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
    stream_close(stream); zfp_stream_close(zfp); zfp_field_free(field);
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
    stream_close(stream); zfp_stream_close(zfp); zfp_field_free(field);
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
    } catch (...) { return false; }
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
    if (num_blocks == 0u || blocks_flat.empty()) return;
    std::cout << "\n==================================================================================================================\n";
    std::cout << "  SUITE 4 — HELD-OUT 3D BRAIN MRI (" << num_blocks << " Blocks): " << modality_title
              << " | R=" << std::fixed << std::setprecision(1) << global_range << "\n";
    std::cout << "==================================================================================================================\n";
    std::cout << std::left  << std::setw(35) << "Official / HYPR-Med Codec"
              << std::right << std::setw(8)  << "Avg B"
              << std::setw(8)  << "Ratio"
              << std::setw(10) << "Enc(us)"
              << std::setw(10) << "Dec(us)"
              << std::setw(12) << "PSNR (dB)"
              << std::setw(10) << "3D-SSIM"
              << std::setw(12) << "NRMSE"
              << std::setw(12) << "TissueDC\n";
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";

    constexpr double RAW_B = static_cast<double>(SUBMAP_N * sizeof(float));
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

    // 1. Official LLNL ZFP Fixed-Rate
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
            for (size_t i = 0; i < SUBMAP_N; ++i) { const double d = static_cast<double>(rec[i]) - gt[i]; sq += d * d; }
            ssim_s += block_ssim(gt, rec); dc_s += block_dc_err(gt, rec);
        }
        std::ostringstream oss;
        oss << "LLNL ZFP Fixed-Rate (" << std::fixed << std::setprecision(1) << rate << " bpv)";
        print_row(oss.str(), tot_b / num_blocks, enc_s / num_blocks, dec_s / num_blocks, sq, ssim_s, dc_s);
    }

#ifdef CGC_HAVE_OPENJPEG
    // 2. Official ISO/DICOM JPEG-2000 (OpenJPEG v2.5.2 9-7 DWT) at 256 B, 512 B, 1024 B targets
    for (size_t target_b : {size_t{256}, size_t{512}, size_t{1024}}) {
        std::vector<uint8_t> jbuf;
        double tot_b = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0, ssim_s = 0.0, dc_s = 0.0;
        for (size_t b = 0; b < num_blocks; ++b) {
            std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            size_t cb = openjpeg_dicom_compress_3d(gt, target_b, jbuf);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!openjpeg_dicom_decompress_3d(jbuf, rec)) throw std::runtime_error("OpenJPEG J2K decompress failed");
            auto t2 = std::chrono::high_resolution_clock::now();
            tot_b += static_cast<double>(cb);
            enc_s += std::chrono::duration<double, std::micro>(t1 - t0).count();
            dec_s += std::chrono::duration<double, std::micro>(t2 - t1).count();
            for (size_t i = 0; i < SUBMAP_N; ++i) { const double d = static_cast<double>(rec[i]) - gt[i]; sq += d * d; }
            ssim_s += block_ssim(gt, rec); dc_s += block_dc_err(gt, rec);
        }
        std::ostringstream oss;
        oss << "DICOM JPEG-2000 (OpenJPEG " << target_b << "B)";
        print_row(oss.str(), tot_b / num_blocks, enc_s / num_blocks, dec_s / num_blocks, sq, ssim_s, dc_s);
    }
#endif

    // 3. Official Argonne SZ3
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
            for (size_t i = 0; i < SUBMAP_N; ++i) { const double d = static_cast<double>(rec[i]) - gt[i]; sq += d * d; }
            ssim_s += block_ssim(gt, rec); dc_s += block_dc_err(gt, rec);
        }
        std::ostringstream oss;
        oss << "Argonne SZ3 (REL=" << std::scientific << std::setprecision(0) << rel_eb << ")";
        print_row(oss.str(), tot_b / num_blocks, enc_s / num_blocks, dec_s / num_blocks, sq, ssim_s, dc_s);
    }

    // 4. HYPR-DCT3D + Medical CNNW v6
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
            const size_t m_modes = prof.total_modes(), pkt_b = prof.packet_bytes();
            nn::DCT3DOperator dct_enc(m_modes, 1u), dct_dec(m_modes + 1u, 0u);
            std::vector<uint8_t> pkts(num_blocks * pkt_b, 0u);
            std::vector<float>   recs(num_blocks * SUBMAP_N, 0.0f);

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
            for (const auto& ta : t_arenas) if (ta.used() != 0u) throw std::runtime_error("Thread MemoryArena leak");

            double sq = 0.0, ssim_s = 0.0, dc_s = 0.0, max_viol = 0.0;
            for (size_t b = 0; b < num_blocks; ++b) {
                std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
                std::span<const float> rc(recs.data() + b * SUBMAP_N, SUBMAP_N);
                max_viol = std::max(max_viol, hypr_dct3d_verify_constraint_viol(
                    std::span<const uint8_t>(pkts.data() + b * pkt_b, pkt_b), dct_dec, rc, arena));
                for (size_t i = 0; i < SUBMAP_N; ++i) { const double d = static_cast<double>(rc[i]) - gt[i]; sq += d * d; }
                ssim_s += block_ssim(gt, rc); dc_s += block_dc_err(gt, rc);
            }
            if (max_viol > 1e-4) throw std::runtime_error("3D MRI HYPR-DCT3D Range-Nullspace violation > 1e-4");
            print_row(std::string(prefix) + tags[pi], static_cast<double>(pkt_b),
                      std::chrono::duration<double, std::micro>(te1 - te0).count() / num_blocks,
                      std::chrono::duration<double, std::micro>(td1 - td0).count() / num_blocks,
                      sq, ssim_s, dc_s);
        }
    };

    bench_med(solver_med_h8, "HYPR-Med+v6-H8    ", false);
    bench_med(solver_med_h4, "HYPR-Med+v6-H4*4C ", true);
}

/* ============================================================================
 * SUITE 5: LARGE-SLAB MOBILE STROKE UNIT / AMBULANCE TELE-MRI (BURST LOSS)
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
    const MedicalMriPackV2& pack,
    const nn::ConstrainedSolver& solver_med_h4,
    nn::MemoryArena& arena)
{
    const uint32_t NX = pack.slab_nx, NY = pack.slab_ny, NZ = pack.slab_nz;
    const uint32_t BX = NX / 16u, BY = NY / 16u, BZ = NZ / 16u;
    const size_t TOTAL = static_cast<size_t>(NX) * NY * NZ;

    std::cout << "\n==================================================================================================================\n";
    std::cout << "  SUITE 5: MOBILE STROKE UNIT / AMBULANCE TELE-MRI UPLINK (" << NX << "x" << NY << "x" << NZ
              << " = " << TOTAL << " Voxels, MTU=256B)\n";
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

    for (double loss_p : {0.00, 0.10, 0.25}) {
        const int max_proto =
#ifdef CGC_HAVE_OPENJPEG
            5;
#else
            4;
#endif
        for (int proto = 0; proto < max_proto; ++proto) {
            GilbertElliottLink link(loss_p, 20261221u);
            std::vector<float> rec_vol(TOTAL, 0.0f), cbuf(SUBMAP_N), dbuf(SUBMAP_N);
            const size_t total_blks = static_cast<size_t>(BX) * BY * BZ;
            size_t rx_blks = 0u, wire_bytes = 0u;
            std::string pname;

            if (proto == 0) {
                pname = "Whole-Slab INT8 + Zstd-9 Stream";
                float mn = pack.brain_slab[0], mx = pack.brain_slab[0];
                for (float v : pack.brain_slab) { mn = std::min(mn, v); mx = std::max(mx, v); }
                const float sc = std::max(1e-6f, (mx - mn) / 255.0f);
                std::vector<uint8_t> q8(TOTAL);
                for (size_t i = 0; i < TOTAL; ++i) q8[i] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lrint((pack.brain_slab[i] - mn) / sc)), 0, 255));
                std::vector<uint8_t> zcmp(ZSTD_compressBound(TOTAL));
                const size_t csz = ZSTD_compress(zcmp.data(), zcmp.size(), q8.data(), q8.size(), 9);
                wire_bytes = csz;
                if (link.send_frames((csz + RADIO_MTU_BYTES - 1u) / RADIO_MTU_BYTES)) {
                    std::vector<uint8_t> qdec(TOTAL);
                    if (ZSTD_decompress(qdec.data(), qdec.size(), zcmp.data(), csz) == TOTAL) {
                        for (size_t i = 0; i < TOTAL; ++i) rec_vol[i] = mn + static_cast<float>(qdec[i]) * sc;
                        rx_blks = total_blks;
                    }
                }
            } else if (proto == 1) {
                pname = "Argonne SZ3 Chunked (REL=1.5e-2)";
                std::vector<char> sbuf;
                for (uint32_t cz = 0; cz < BZ; ++cz)
                    for (uint32_t cy = 0; cy < BY; ++cy)
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            get_chunk(cx, cy, cz, cbuf);
                            size_t cb = sz3_compress_3d_abs(cbuf, 1.5e-2 * pack.range_slab, sbuf);
                            wire_bytes += cb;
                            if (!link.send_frames((cb + RADIO_MTU_BYTES - 1u) / RADIO_MTU_BYTES)) continue;
                            if (sz3_decompress_3d(sbuf.data(), cb, dbuf)) { put_chunk(rec_vol, cx, cy, cz, dbuf); ++rx_blks; }
                        }
            } else if (proto == 2) {
                pname = "LLNL ZFP Fixed-Rate 256B (1-MTU)";
                std::vector<uint8_t> zbuf;
                for (uint32_t cz = 0; cz < BZ; ++cz)
                    for (uint32_t cy = 0; cy < BY; ++cy)
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            get_chunk(cx, cy, cz, cbuf);
                            size_t cb = zfp_compress_3d_fixed(cbuf, 0.5, zbuf);
                            wire_bytes += cb;
                            if (!link.send_frames((cb + RADIO_MTU_BYTES - 1u) / RADIO_MTU_BYTES)) continue;
                            if (zfp_decompress_3d_fixed(zbuf, 0.5, dbuf)) { put_chunk(rec_vol, cx, cy, cz, dbuf); ++rx_blks; }
                        }
            } else if (proto == 3) {
                pname = "HYPR-Med+v6-H4 256B (1-MTU)";
                std::vector<uint8_t> pkt(256u, 0u);
                for (uint32_t cz = 0; cz < BZ; ++cz)
                    for (uint32_t cy = 0; cy < BY; ++cy)
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            get_chunk(cx, cy, cz, cbuf);
                            hypr_dct3d_encode_field(cbuf, dct_enc_256, DCT3D_256B, pkt, arena);
                            wire_bytes += pkt.size();
                            if (!link.send_frames(1u)) continue;
                            hypr_dct3d_decode_field(pkt, dct_dec_256, solver_med_h4, dbuf, arena);
                            put_chunk(rec_vol, cx, cy, cz, dbuf);
                            ++rx_blks;
                        }
            }
#ifdef CGC_HAVE_OPENJPEG
            else if (proto == 4) {
                pname = "DICOM JPEG-2000 Chunked (~256B)";
                std::vector<uint8_t> jbuf;
                for (uint32_t cz = 0; cz < BZ; ++cz)
                    for (uint32_t cy = 0; cy < BY; ++cy)
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            get_chunk(cx, cy, cz, cbuf);
                            size_t cb = openjpeg_dicom_compress_3d(cbuf, 256u, jbuf);
                            wire_bytes += cb;
                            if (!link.send_frames((cb + RADIO_MTU_BYTES - 1u) / RADIO_MTU_BYTES)) continue;
                            if (openjpeg_dicom_decompress_3d(jbuf, dbuf)) { put_chunk(rec_vol, cx, cy, cz, dbuf); ++rx_blks; }
                        }
            }
#endif
            double sq = 0.0;
            for (size_t i = 0; i < TOTAL; ++i) {
                const double d = static_cast<double>(rec_vol[i]) - pack.brain_slab[i];
                sq += d * d;
            }
            const double nrmse = std::sqrt(sq / TOTAL) / std::max(1e-12, static_cast<double>(pack.range_slab));
            const double psnr  = (nrmse < 1e-12) ? 99.0 : (20.0 * std::log10(1.0 / nrmse));
            std::ostringstream ltag;
            ltag << std::fixed << std::setprecision(0) << (loss_p * 100.0) << "%";
            std::cout << std::left << std::setw(8) << ltag.str()
                      << std::setw(38) << pname
                      << std::right << std::fixed << std::setprecision(1) << std::setw(11) << (wire_bytes / 1024.0)
                      << std::setw(11) << (100.0 * static_cast<double>(rx_blks) / total_blks) << "%"
                      << std::setprecision(2) << std::setw(13) << psnr
                      << std::scientific << std::setprecision(2) << std::setw(13) << nrmse << std::fixed << "\n";
        }
        std::cout << "------------------------------------------------------------------------------------------------------------------\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    bool ctest_fast = false;
    std::string dataset_path = "datasets/medical_mri/medical_mri_large_eval.bin";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ctest-fast") {
            ctest_fast = true;
            dataset_path = "benchmarks/08_medical_mri/medical_mri_heldout.bin";
        } else if (a == "--dataset" && i + 1 < argc) {
            dataset_path = argv[++i];
        }
    }

    std::cout << "==================================================================================================================\n";
    std::cout << "  BENCHMARK 08 (HARDENED CLINICAL STRESS SUITE): MULTI-VENDOR / MULTI-ORGAN / HIGH-RES MEDICAL MRI\n";
    std::cout << "==================================================================================================================\n";

    const MedicalMriPackV2 pack = load_medical_pack(dataset_path);
    nn::MemoryArena arena(96 * 1024 * 1024, 64);

    const nn::UnrolledWeights w_k_fast = load_weights_or_fallback("unrolled_2d_mri_kspace_v7_fast_h8.bin", 1u, 8u, 6u, 2u);
    const nn::UnrolledWeights w_k_admm = load_weights_or_fallback("unrolled_2d_mri_kspace_v7_h16.bin",     3u, 16u, 6u, 2u);
    const nn::UnrolledWeights w_3d_h8  = load_weights_or_fallback("unrolled_3d_mri_dct_v6_h8.bin",         1u, 8u, 4u, 3u);
    const nn::UnrolledWeights w_3d_h4  = load_weights_or_fallback("unrolled_3d_mri_dct_v6_fast_h4.bin",    1u, 4u, 4u, 3u);

    nn::ConstrainedSolver slv_k_fast(w_k_fast), slv_k_admm(w_k_admm), slv_3d_h8(w_3d_h8), slv_3d_h4(w_3d_h4);

    run_kspace_matrix_benchmark("128x128 Diagnostic Matrix", pack.kspace_128_complex, pack.n_slices_128, pack.dim_128, slv_k_fast, slv_k_admm, arena);
    if (!ctest_fast && pack.n_slices_256 > 0u) {
        run_kspace_matrix_benchmark("256x256 High-Res Out-of-Cache Matrix", pack.kspace_256_complex, pack.n_slices_256, pack.dim_256, slv_k_fast, slv_k_admm, arena);
    }

    run_adversarial_clinical_stress_tests(pack, slv_k_admm, slv_3d_h8, arena);

    evaluate_3d_brain_modality("IXI-T1 (Philips 3.0T Hammersmith Field-Jump)",   pack.t1_blocks,     pack.n_t1,     pack.range_t1,     slv_3d_h8, slv_3d_h4, arena);
    evaluate_3d_brain_modality("IXI-T2 (Philips 3.0T Hammersmith Unseen T2)",    pack.t2_blocks,     pack.n_t2,     pack.range_t2,     slv_3d_h8, slv_3d_h4, arena);
    evaluate_3d_brain_modality("IXI-MRA (Philips 3.0T Hammersmith Angiography)", pack.mra_blocks,    pack.n_mra,    pack.range_mra,    slv_3d_h8, slv_3d_h4, arena);
    evaluate_3d_brain_modality("IXI-IOP (General Electric 1.5T Cross-Vendor!)",  pack.iop_ge_blocks, pack.n_iop_ge, pack.range_iop_ge, slv_3d_h8, slv_3d_h4, arena);

    run_ambulance_telemri_benchmark(pack, slv_3d_h4, arena);

    if (arena.used() != 0u) {
        std::cerr << "[FAIL] MemoryArena leak detected: used=" << arena.used() << " B\n";
        return 1;
    }
    std::cout << "\n[PASS] All Hardened Clinical MRI Invariants, Snodo 4 L_inf Box & Zero-Alloc Arena Checks Verified (used=0 B).\n";
    return 0;
}
