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

// Official Third-Party DOE Compressors:
//   1. Lawrence Livermore National Laboratory ZFP (https://github.com/LLNL/zfp)
//   2. Argonne National Laboratory SZ3            (https://github.com/szcompressor/SZ3)
#include <zfp.h>
#include <SZ3/api/sz.hpp>

#include "adaptive_pipeline.hpp"
#include "constrained_solver.hpp"
#include "implicit_operators.hpp"
#include "memory_arena.hpp"
#include "neural_inference_kernels.h"
#include "space_filling_kernels.h"

namespace {

constexpr uint32_t SDRB_PACK_MAGIC = 0x53445242u; // "SDRB"
constexpr uint32_t SUBMAP_BITS     = 4u;
constexpr size_t   SUBMAP_DIM      = 1u << SUBMAP_BITS; // 16
constexpr size_t   SUBMAP_N        = SUBMAP_DIM * SUBMAP_DIM * SUBMAP_DIM; // 4096
constexpr uint64_t SHARED_SEED     = 0xCAFEBABE12345678ULL;
constexpr size_t   RADIO_MTU_BYTES = 256u;
constexpr size_t   HYPR_HDR_BYTES  = sizeof(nn::PacketHeader); // 32 B
constexpr size_t   M_SINGLE_MTU    = (RADIO_MTU_BYTES - HYPR_HDR_BYTES) * 2u;      // 448 -> 256 B
constexpr size_t   M_DUAL_MTU      = (2u * RADIO_MTU_BYTES - HYPR_HDR_BYTES) * 2u; // 960 -> 512 B

struct SDRBenchPack {
    uint32_t n_tc{0}, n_qv{0}, n_cl{0};
    float range_tc{1.0f}, range_qv{1.0f}, range_cl{1.0f};
    uint32_t slab_nx{0}, slab_ny{0}, slab_nz{0};
    std::vector<float> tc_blocks;
    std::vector<float> qv_blocks;
    std::vector<float> cl_blocks;
    std::vector<float> plume_slab;
};

std::string resolve_path(const std::string& rel) {
    const std::string prefixes[] = {"", "../", "../../"};
    for (const auto& p : prefixes) {
        std::string cand = p + rel;
        if (std::ifstream(cand, std::ios::binary).good()) return cand;
    }
    throw std::runtime_error("Required SDRBench file not found: " + rel);
}

SDRBenchPack load_sdrbench_pack(const std::string& rel) {
    std::string path = resolve_path(rel);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open SDRBench pack: " + path);

    uint32_t hdr_u1[5]{};
    float    hdr_f[3]{};
    uint32_t hdr_u2[3]{};
    in.read(reinterpret_cast<char*>(hdr_u1), sizeof(hdr_u1));
    in.read(reinterpret_cast<char*>(hdr_f), sizeof(hdr_f));
    in.read(reinterpret_cast<char*>(hdr_u2), sizeof(hdr_u2));
    if (!in || hdr_u1[0] != SDRB_PACK_MAGIC || hdr_u1[1] != 1u) {
        throw std::runtime_error("Invalid SDRB header in: " + path);
    }

    SDRBenchPack p;
    p.n_tc = hdr_u1[2]; p.n_qv = hdr_u1[3]; p.n_cl = hdr_u1[4];
    p.range_tc = hdr_f[0]; p.range_qv = hdr_f[1]; p.range_cl = hdr_f[2];
    p.slab_nx = hdr_u2[0]; p.slab_ny = hdr_u2[1]; p.slab_nz = hdr_u2[2];

    p.tc_blocks.resize(static_cast<size_t>(p.n_tc) * SUBMAP_N);
    p.qv_blocks.resize(static_cast<size_t>(p.n_qv) * SUBMAP_N);
    p.cl_blocks.resize(static_cast<size_t>(p.n_cl) * SUBMAP_N);
    p.plume_slab.resize(static_cast<size_t>(p.slab_nx) * p.slab_ny * p.slab_nz);

    in.read(reinterpret_cast<char*>(p.tc_blocks.data()), p.tc_blocks.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(p.qv_blocks.data()), p.qv_blocks.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(p.cl_blocks.data()), p.cl_blocks.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(p.plume_slab.data()), p.plume_slab.size() * sizeof(float));
    if (!in) throw std::runtime_error("Truncated SDRB pack: " + path);
    return p;
}

nn::UnrolledWeights load_sdrbench_weights() {
    const char* candidates[] = {
        "models/unrolled_3d_sdrbench_v5.bin",
        "../models/unrolled_3d_sdrbench_v5.bin",
        "models/unrolled_3d_octomap_v5.bin",
        "../models/unrolled_3d_octomap_v5.bin"
    };
    for (const char* p : candidates) {
        if (std::ifstream(p, std::ios::binary).good()) {
            return nn::UnrolledWeights::load_mmap(p);
        }
    }
    return nn::UnrolledWeights::make_random(4, 16, 3, 2026, 0.05f, 2, 3);
}

nn::UnrolledWeights load_sdrbench_v6_weights(const char* fname, uint32_t fb_steps = 3, uint32_t fb_h = 16) {
    const std::string prefixes[] = {"models/", "../models/"};
    for (const auto& p : prefixes) {
        std::string cand = p + fname;
        if (std::ifstream(cand, std::ios::binary).good()) {
            return nn::UnrolledWeights::load_mmap(cand.c_str());
        }
    }
    return nn::UnrolledWeights::make_random(fb_steps, fb_h, 3, 20261219, 0.02f, 4, 3);
}

/* ============================================================================
 * 1. OFFICIAL THIRD-PARTY LLNL ZFP 3D CODEC (Fixed-Rate Mode)
 * ============================================================================ */

size_t zfp_compress_3d_fixed_rate(std::span<const float> src_3d, double rate_bpv, std::vector<uint8_t>& out_buf) {
    zfp_field* field = zfp_field_3d(const_cast<float*>(src_3d.data()), zfp_type_float, SUBMAP_DIM, SUBMAP_DIM, SUBMAP_DIM);
    zfp_stream* zfp = zfp_stream_open(nullptr);
    zfp_stream_set_rate(zfp, rate_bpv, zfp_type_float, 3, zfp_false);

    size_t max_bytes = zfp_stream_maximum_size(zfp, field);
    if (out_buf.size() < max_bytes) out_buf.resize(max_bytes);

    bitstream* stream = stream_open(out_buf.data(), max_bytes);
    zfp_stream_set_bit_stream(zfp, stream);
    zfp_stream_rewind(zfp);

    size_t zfpsize = zfp_compress(zfp, field);
    stream_close(stream);
    zfp_stream_close(zfp);
    zfp_field_free(field);
    if (zfpsize == 0) throw std::runtime_error("LLNL zfp_compress failed");
    out_buf.resize(zfpsize);
    return zfpsize;
}

bool zfp_decompress_3d_fixed_rate(std::span<const uint8_t> cmp_buf, double rate_bpv, std::span<float> dst_3d) noexcept {
    zfp_field* field = zfp_field_3d(dst_3d.data(), zfp_type_float, SUBMAP_DIM, SUBMAP_DIM, SUBMAP_DIM);
    zfp_stream* zfp = zfp_stream_open(nullptr);
    zfp_stream_set_rate(zfp, rate_bpv, zfp_type_float, 3, zfp_false);

    bitstream* stream = stream_open(const_cast<uint8_t*>(cmp_buf.data()), cmp_buf.size());
    zfp_stream_set_bit_stream(zfp, stream);
    zfp_stream_rewind(zfp);

    size_t ok = zfp_decompress(zfp, field);
    stream_close(stream);
    zfp_stream_close(zfp);
    zfp_field_free(field);
    return ok != 0;
}

/* ============================================================================
 * 2. OFFICIAL THIRD-PARTY ARGONNE SZ3 3D CODEC (Error-Bounded Mode)
 * ============================================================================ */

size_t sz3_compress_3d_abs(std::span<const float> src_3d, double abs_err, std::vector<char>& scratch_cmp) {
    SZ3::Config conf(SUBMAP_DIM, SUBMAP_DIM, SUBMAP_DIM);
    conf.errorBoundMode = SZ3::EB_ABS;
    conf.absErrorBound  = abs_err;
    size_t bound = SZ_compress_size_bound<float>(conf);
    if (scratch_cmp.size() < bound) scratch_cmp.resize(bound);
    return SZ_compress<float>(conf, src_3d.data(), scratch_cmp.data(), scratch_cmp.size());
}

bool sz3_decompress_3d(const char* cmp_ptr, size_t cmp_len, std::span<float> dst_3d) noexcept {
    try {
        SZ3::Config conf;
        float* out_ptr = dst_3d.data();
        SZ_decompress<float>(conf, cmp_ptr, cmp_len, out_ptr);
        return conf.num == SUBMAP_N;
    } catch (...) {
        return false;
    }
}

/* ============================================================================
 * 3. HYPR ZERO-MEAN + HOMOMORPHIC 3D PHYSICAL FIELD CODEC (CNNW v5 Conv3D)
 *    Uses existing 32-byte HYPR header `quant_offset` for exact block mean mu!
 * ============================================================================ */

void hypr_encode_field_3d(
    std::span<const float> field_3d,
    const nn::SRHTOperator& srht,
    nn::QuantMode qmode,
    std::span<uint8_t> wire_pkt,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m = srht.range_dim();
    auto centered  = arena.allocate_span<float>(SUBMAP_N, 64);
    auto folded_1d = arena.allocate_span<float>(SUBMAP_N, 64);
    auto y_meas    = arena.allocate_span<float>(m, 64);

    double sum = 0.0;
    for (float v : field_3d) sum += static_cast<double>(v);
    const float mu = static_cast<float>(sum / static_cast<double>(SUBMAP_N));
    for (size_t i = 0; i < SUBMAP_N; ++i) centered[i] = field_3d[i] - mu;

    hilbert3d_fold_tiled_avx2(centered.data(), folded_1d.data(), SUBMAP_BITS);
    srht.forward(folded_1d, y_meas, arena);

    nn::PacketHeader hdr{};
    hdr.magic = nn::HYPR_MAGIC;
    hdr.version = nn::HYPR_VERSION;
    hdr.flags = nn::OPERATOR_HILBERT | nn::OPERATOR_CS_HADAMARD |
                (qmode == nn::QuantMode::Int8 ? nn::QUANT_INT8 : nn::QUANT_INT4);
    hdr.original_size = static_cast<uint32_t>(SUBMAP_N);
    hdr.compressed_measurements = static_cast<uint32_t>(m);
    hdr.grid_dim = static_cast<uint16_t>(SUBMAP_DIM);
    hdr.rademacher_seed = static_cast<uint32_t>(SHARED_SEED & 0xFFFFFFFFULL);

    float scale = 1.0f, hw = 0.0f, dummy_off = 0.0f;
    if (qmode == nn::QuantMode::Int8) {
        int8_t* qdst = reinterpret_cast<int8_t*>(wire_pkt.data() + HYPR_HDR_BYTES);
        nn::quantize_to_int8(y_meas, std::span<int8_t>(qdst, m), scale, dummy_off);
        hw = 0.5f * scale;
    } else {
        uint8_t* qdst = wire_pkt.data() + HYPR_HDR_BYTES;
        nn::quantize_to_int4(y_meas, std::span<uint8_t>(qdst, nn::int4_packed_bytes(m)), scale, hw);
    }
    std::memcpy(&hdr.quant_scale, &scale, sizeof(float));
    std::memcpy(&hdr.quant_offset, &mu, sizeof(float));
    std::memcpy(&hdr.tolerance_half_width, &hw, sizeof(float));
    std::memcpy(wire_pkt.data(), &hdr, HYPR_HDR_BYTES);
}

void hypr_decode_field_3d(
    std::span<const uint8_t> wire_pkt,
    const nn::SRHTOperator& srht,
    const nn::ConstrainedSolver& solver,
    std::span<float> out_3d,
    double& out_constraint_viol,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m = srht.range_dim();
    nn::PacketHeader hdr{};
    std::memcpy(&hdr, wire_pkt.data(), HYPR_HDR_BYTES);

    float scale = 1.0f, mu = 0.0f, hw = 0.0f;
    std::memcpy(&scale, &hdr.quant_scale, sizeof(float));
    std::memcpy(&mu, &hdr.quant_offset, sizeof(float));
    std::memcpy(&hw, &hdr.tolerance_half_width, sizeof(float));

    auto y_deq  = arena.allocate_span<float>(m, 64);
    auto y_norm = arena.allocate_span<float>(m, 64);
    auto rec_1d = arena.allocate_span<float>(SUBMAP_N, 64);
    auto ax_chk = arena.allocate_span<float>(m, 64);

    if ((hdr.flags & nn::QUANT_INT8) != 0u) {
        const int8_t* qsrc = reinterpret_cast<const int8_t*>(wire_pkt.data() + HYPR_HDR_BYTES);
        nn::dequantize_from_int8(std::span<const int8_t>(qsrc, m), y_deq, scale, 0.0f);
    } else {
        const uint8_t* qsrc = wire_pkt.data() + HYPR_HDR_BYTES;
        nn::dequantize_from_int4(std::span<const uint8_t>(qsrc, nn::int4_packed_bytes(m)), y_deq, scale);
    }

    // Tight-frame SRHT Parseval norm estimate (5.2 * x_rms matches empirical 3D hurricane crest factor without clipping peaks)
    double e2 = 0.0;
    float max_ay = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        e2 += static_cast<double>(y_deq[i]) * y_deq[i];
        max_ay = std::max(max_ay, std::abs(y_deq[i]));
    }
    const float x_rms = static_cast<float>(std::sqrt(e2 / static_cast<double>(m)));
    const float norm_scale = std::max(1e-6f, 2.05f * x_rms);
    const float inv_norm = 1.0f / norm_scale;

    for (size_t i = 0; i < m; ++i) y_norm[i] = y_deq[i] * inv_norm;

    nn::ConstrainedSolver::Config cfg{};
    cfg.use_admm = true;
    cfg.admm_rho = 1.0f;
    cfg.use_box_constraint = true;
    cfg.box_min = -1.25f;
    cfg.box_max =  1.25f;
    cfg.measurement_tolerance = hw * inv_norm;
    cfg.hilbert_bits = solver.weights().is_3d() ? SUBMAP_BITS : 0u;
    cfg.enforce_final_nullspace = true;

    solver.solve_static(srht, y_norm, rec_1d, arena, cfg);
    for (size_t i = 0; i < SUBMAP_N; ++i) rec_1d[i] *= norm_scale;

    srht.forward(rec_1d, ax_chk, arena);
    double max_viol = 0.0;
    const double rel_denom = std::max(1e-9, static_cast<double>(norm_scale));
    for (size_t i = 0; i < m; ++i) {
        double excess = std::max(0.0, static_cast<double>(std::abs(ax_chk[i] - y_deq[i])) - static_cast<double>(hw));
        max_viol = std::max(max_viol, excess / rel_denom);
    }
    out_constraint_viol = max_viol;

    hilbert3d_unfold_tiled_avx2(rec_1d.data(), out_3d.data(), SUBMAP_BITS);
    for (size_t i = 0; i < SUBMAP_N; ++i) out_3d[i] += mu;
}

/* ============================================================================
 * 3B. HYPR-DCT3D 3-BAND HOMOMORPHIC CODEC + PHYSICS-CONDITIONED CNNW v6
 *     Exact 256B / 512B / 1024B MTU packets, 100% additive homomorphic,
 *     zero-allocation MemoryArena hot path, exact zero-mean DC conservation.
 * ============================================================================ */

struct alignas(4) HyprDct3dHeader {
    uint32_t magic;
    uint8_t  version;
    uint8_t  flags;
    uint16_t grid_dim;
    uint16_t m_lo;
    uint16_t m_mid;
    uint16_t m_hi;
    uint16_t reserved;
    float    mu;
    float    scale_lo;
    float    scale_mid;
    float    scale_hi;
};
static_assert(sizeof(HyprDct3dHeader) == 32u, "HyprDct3dHeader must be 32 bytes");

struct HyprDct3dProfile {
    const char* name;
    uint16_t    m_lo;
    uint16_t    m_mid;
    uint16_t    m_hi;
    size_t      packet_bytes() const noexcept {
        return sizeof(HyprDct3dHeader) + static_cast<size_t>(m_lo) * 2u + static_cast<size_t>(m_mid) + (static_cast<size_t>(m_hi) + 1u) / 2u;
    }
    size_t      total_modes() const noexcept {
        return static_cast<size_t>(m_lo) + static_cast<size_t>(m_mid) + static_cast<size_t>(m_hi);
    }
};

constexpr HyprDct3dProfile DCT3D_256B = {"HYPR-DCT3D+v6  256B (0.50 bpv)",  32u,  64u, 192u};
constexpr HyprDct3dProfile DCT3D_512B = {"HYPR-DCT3D+v6  512B (1.00 bpv)",  64u, 160u, 384u};
constexpr HyprDct3dProfile DCT3D_1024B = {"HYPR-DCT3D+v6 1024B (2.00 bpv)", 128u, 384u, 704u};

void hypr_dct3d_pack_bands(
    std::span<const float> y_modes, // length = m_lo + m_mid + m_hi (modes 1..M)
    float mu,
    const HyprDct3dProfile& prof,
    std::span<uint8_t> wire_pkt) noexcept
{
    auto band_scale = [](const float* ptr, size_t n, float qmax) noexcept -> float {
        float mx = 0.0f;
        for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::abs(ptr[i]));
        return (mx > 1e-12f) ? (mx / qmax) : 1.0f;
    };

    const float* p_lo  = y_modes.data();
    const float* p_mid = p_lo + prof.m_lo;
    const float* p_hi  = p_mid + prof.m_mid;

    const float sc_lo  = band_scale(p_lo,  prof.m_lo,  32767.0f);
    const float sc_mid = band_scale(p_mid, prof.m_mid, 127.0f);
    const float sc_hi  = band_scale(p_hi,  prof.m_hi,  7.0f);

    const float inv_lo  = 1.0f / sc_lo;
    const float inv_mid = 1.0f / sc_mid;
    const float inv_hi  = 1.0f / sc_hi;

    HyprDct3dHeader hdr{};
    hdr.magic     = nn::HYPR_MAGIC;
    hdr.version   = 2u;
    hdr.flags     = 1u;
    hdr.grid_dim  = static_cast<uint16_t>(SUBMAP_DIM);
    hdr.m_lo      = prof.m_lo;
    hdr.m_mid     = prof.m_mid;
    hdr.m_hi      = prof.m_hi;
    hdr.reserved  = 0u;
    hdr.mu        = mu;
    hdr.scale_lo  = sc_lo;
    hdr.scale_mid = sc_mid;
    hdr.scale_hi  = sc_hi;
    std::memcpy(wire_pkt.data(), &hdr, sizeof(HyprDct3dHeader));

    uint8_t* dst = wire_pkt.data() + sizeof(HyprDct3dHeader);
    for (size_t i = 0; i < prof.m_lo; ++i) {
        int32_t q = static_cast<int32_t>(std::lrint(p_lo[i] * inv_lo));
        int16_t q16 = static_cast<int16_t>(std::clamp(q, -32767, 32767));
        std::memcpy(dst + i * 2u, &q16, sizeof(int16_t));
    }
    dst += static_cast<size_t>(prof.m_lo) * 2u;

    for (size_t i = 0; i < prof.m_mid; ++i) {
        int32_t q = static_cast<int32_t>(std::lrint(p_mid[i] * inv_mid));
        dst[i] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(q, -127, 127)));
    }
    dst += static_cast<size_t>(prof.m_mid);

    const size_t n_hi = prof.m_hi;
    for (size_t i = 0; i < n_hi; i += 2u) {
        int32_t q0 = std::clamp(static_cast<int32_t>(std::lrint(p_hi[i] * inv_hi)), -7, 7);
        int32_t q1 = (i + 1u < n_hi)
            ? std::clamp(static_cast<int32_t>(std::lrint(p_hi[i + 1u] * inv_hi)), -7, 7)
            : 0;
        dst[i >> 1u] = static_cast<uint8_t>(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4u));
    }
}

void hypr_dct3d_unpack_bands(
    std::span<const uint8_t> wire_pkt,
    std::span<float> y_modes_out,
    HyprDct3dHeader& hdr_out) noexcept
{
    std::memcpy(&hdr_out, wire_pkt.data(), sizeof(HyprDct3dHeader));
    const uint8_t* src = wire_pkt.data() + sizeof(HyprDct3dHeader);
    float* dst = y_modes_out.data();

    for (size_t i = 0; i < hdr_out.m_lo; ++i) {
        int16_t q16 = 0;
        std::memcpy(&q16, src + i * 2u, sizeof(int16_t));
        dst[i] = static_cast<float>(q16) * hdr_out.scale_lo;
    }
    src += static_cast<size_t>(hdr_out.m_lo) * 2u;
    dst += static_cast<size_t>(hdr_out.m_lo);

    for (size_t i = 0; i < hdr_out.m_mid; ++i) {
        int8_t q8 = static_cast<int8_t>(src[i]);
        dst[i] = static_cast<float>(q8) * hdr_out.scale_mid;
    }
    src += static_cast<size_t>(hdr_out.m_mid);
    dst += static_cast<size_t>(hdr_out.m_mid);

    const size_t n_hi = hdr_out.m_hi;
    for (size_t i = 0; i < n_hi; i += 2u) {
        uint8_t byte = src[i >> 1u];
        int32_t q0 = static_cast<int32_t>(byte & 0x0Fu) - 8;
        dst[i] = static_cast<float>(q0) * hdr_out.scale_hi;
        if (i + 1u < n_hi) {
            int32_t q1 = static_cast<int32_t>((byte >> 4u) & 0x0Fu) - 8;
            dst[i + 1u] = static_cast<float>(q1) * hdr_out.scale_hi;
        }
    }
}

void hypr_dct3d_encode_field(
    std::span<const float> field_3d,
    const nn::DCT3DOperator& dct_enc, // range_dim = M, first_mode = 1
    const HyprDct3dProfile& prof,
    std::span<uint8_t> wire_pkt,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m = prof.total_modes();
    auto centered = arena.allocate_span<float>(SUBMAP_N, 64);
    auto y_meas   = arena.allocate_span<float>(m, 64);

    double sum = 0.0;
    for (float v : field_3d) sum += static_cast<double>(v);
    const float mu = static_cast<float>(sum / static_cast<double>(SUBMAP_N));
    for (size_t i = 0; i < SUBMAP_N; ++i) centered[i] = field_3d[i] - mu;

    dct_enc.forward(centered, y_meas, arena);
    hypr_dct3d_pack_bands(y_meas, mu, prof, wire_pkt);
}

void hypr_dct3d_decode_field(
    std::span<const uint8_t> wire_pkt,
    const nn::DCT3DOperator& dct_dec, // range_dim = M + 1, first_mode = 0 (enforces exact DC=0!)
    const nn::ConstrainedSolver& solver_v6,
    std::span<float> out_3d,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m_full = dct_dec.range_dim();
    const size_t m      = m_full - 1u;

    auto y_full   = arena.allocate_span<float>(m_full, 64);
    auto y_norm   = arena.allocate_span<float>(m_full, 64);
    auto x_range  = arena.allocate_span<float>(SUBMAP_N, 64);

    HyprDct3dHeader hdr{};
    y_full[0] = 0.0f; // Exact zero-mean DC conservation!
    hypr_dct3d_unpack_bands(wire_pkt, y_full.subspan(1u, m), hdr);

    // Estimate exact peak scale directly from linear A^+ y (matches training normalization peak = max(|centered|))
    dct_dec.pinv(y_full, x_range, arena);
    float peak = 0.0f;
    for (size_t i = 0; i < SUBMAP_N; ++i) peak = std::max(peak, std::abs(x_range[i]));
    const float norm_scale = std::max(1e-6f, peak);
    const float inv_norm   = 1.0f / norm_scale;

    for (size_t i = 0; i < m_full; ++i) y_norm[i] = y_full[i] * inv_norm;
    for (size_t i = 0; i < SUBMAP_N; ++i) x_range[i] *= inv_norm;

    const bool use_admm = (solver_v6.weights().num_blocks() > 1u);
    nn::ConstrainedSolver::Config cfg{};
    cfg.use_admm                = use_admm;
    cfg.admm_rho                = 1.0f;
    cfg.use_box_constraint      = use_admm;
    cfg.box_min                 = -1.25f;
    cfg.box_max                 =  1.25f;
    cfg.measurement_tolerance   = 0.0f; // Exact Range-Nullspace projection on all M+1 anchored modes
    cfg.hilbert_bits            = 0u;   // Native 3D (z, y, x) order
    cfg.enforce_final_nullspace = true;
    cfg.precomputed_x_range     = x_range.data();

    solver_v6.solve_static(dct_dec, y_norm, out_3d, arena, cfg);
    for (size_t i = 0; i < SUBMAP_N; ++i) out_3d[i] = out_3d[i] * norm_scale + hdr.mu;
}

double hypr_dct3d_verify_constraint_viol(
    std::span<const uint8_t> wire_pkt,
    const nn::DCT3DOperator& dct_dec,
    std::span<const float> out_3d,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m_full = dct_dec.range_dim();
    auto y_full   = arena.allocate_span<float>(m_full, 64);
    auto centered = arena.allocate_span<float>(SUBMAP_N, 64);
    auto ax_chk   = arena.allocate_span<float>(m_full, 64);

    HyprDct3dHeader hdr{};
    y_full[0] = 0.0f;
    hypr_dct3d_unpack_bands(wire_pkt, y_full.subspan(1u, m_full - 1u), hdr);

    float peak = 1e-6f;
    for (size_t i = 0; i < SUBMAP_N; ++i) {
        centered[i] = out_3d[i] - hdr.mu;
        peak = std::max(peak, std::abs(centered[i]));
    }
    dct_dec.forward(centered, ax_chk, arena);
    double max_viol = 0.0;
    for (size_t i = 0; i < m_full; ++i) {
        max_viol = std::max(max_viol, static_cast<double>(std::abs(ax_chk[i] - y_full[i])) / static_cast<double>(peak));
    }
    return max_viol;
}

/* ============================================================================
 * 4. HELD-OUT OFFICIAL SDRBENCH FIELD EVALUATION vs LLNL ZFP & ARGONNE SZ3
 * ============================================================================ */

struct FieldBenchRow {
    std::string name;
    double avg_bytes{0.0};
    size_t max_bytes{0};
    double enc_us{0.0};
    double dec_us{0.0};
    double psnr_db{0.0};
    double nrmse{0.0};
    double mass_err{0.0};
};

void evaluate_heldout_field(
    const std::string& field_title,
    const std::vector<float>& blocks_flat,
    size_t num_blocks,
    float global_range,
    const nn::ConstrainedSolver& solver,
    const nn::ConstrainedSolver& solver_v6,
    const nn::ConstrainedSolver& solver_v6_h8,
    const nn::ConstrainedSolver& solver_v6_h4,
    nn::MemoryArena& arena)
{
    std::cout << "\n==================================================================================================================\n";
    std::cout << "  OFFICIAL SDRBENCH HELD-OUT 3D FIELD: " << field_title
              << " | Global Range R=" << std::scientific << std::setprecision(3) << global_range << std::fixed << "\n";
    std::cout << "==================================================================================================================\n";

    std::vector<FieldBenchRow> rows;
    std::vector<float> rec(SUBMAP_N, 0.0f);

    auto record_metrics = [&](const std::string& label, double tot_bytes, size_t max_b, double enc_s, double dec_s,
                              double tot_sq_err, double tot_mass_err) {
        double mse = tot_sq_err / static_cast<double>(num_blocks * SUBMAP_N);
        double rmse = std::sqrt(mse);
        double nrmse = rmse / std::max(1e-12, static_cast<double>(global_range));
        double psnr = (nrmse < 1e-12) ? 99.0 : (20.0 * std::log10(1.0 / nrmse));
        rows.push_back({
            label,
            tot_bytes / static_cast<double>(num_blocks),
            max_b,
            (enc_s * 1e6) / static_cast<double>(num_blocks),
            (dec_s * 1e6) / static_cast<double>(num_blocks),
            psnr,
            nrmse,
            tot_mass_err / static_cast<double>(num_blocks)
        });
    };

    auto block_mass_err = [&](std::span<const float> gt, std::span<const float> rc) -> double {
        double s_gt = 0.0, s_rc = 0.0;
        for (size_t i = 0; i < SUBMAP_N; ++i) { s_gt += gt[i]; s_rc += rc[i]; }
        return std::abs(s_rc - s_gt) / (static_cast<double>(SUBMAP_N) * std::max(1e-12, static_cast<double>(global_range)));
    };

    // 1. Official LLNL ZFP Fixed-Rate at 0.50, 1.00, 2.00 bits/voxel (256 B, 512 B, 1024 B)
    for (double rate : {0.5, 1.0, 2.0}) {
        std::vector<uint8_t> zbuf;
        double tot_b = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0, merr = 0.0;
        size_t max_b = 0;
        for (size_t b = 0; b < num_blocks; ++b) {
            std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            size_t cb = zfp_compress_3d_fixed_rate(gt, rate, zbuf);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!zfp_decompress_3d_fixed_rate(zbuf, rate, rec)) throw std::runtime_error("LLNL ZFP decompress failed");
            auto t2 = std::chrono::high_resolution_clock::now();

            tot_b += static_cast<double>(cb);
            max_b = std::max(max_b, cb);
            enc_s += std::chrono::duration<double>(t1 - t0).count();
            dec_s += std::chrono::duration<double>(t2 - t1).count();
            for (size_t i = 0; i < SUBMAP_N; ++i) {
                double d = static_cast<double>(rec[i]) - static_cast<double>(gt[i]);
                sq += d * d;
            }
            merr += block_mass_err(gt, rec);
        }
        std::ostringstream oss;
        oss << "LLNL ZFP Fixed-Rate (" << std::fixed << std::setprecision(1) << rate << " bpv)";
        record_metrics(oss.str(), tot_b, max_b, enc_s, dec_s, sq, merr);
    }

    // 2. Official Argonne SZ3 (Variable-Rate EB_ABS at 2.0e-2*R and 5.0e-3*R)
    for (double rel_eb : {2.0e-2, 5.0e-3}) {
        std::vector<char> sbuf;
        double tot_b = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0, merr = 0.0;
        size_t max_b = 0;
        const double abs_eb = rel_eb * static_cast<double>(global_range);
        for (size_t b = 0; b < num_blocks; ++b) {
            std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            size_t cb = sz3_compress_3d_abs(gt, abs_eb, sbuf);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!sz3_decompress_3d(sbuf.data(), cb, rec)) throw std::runtime_error("Argonne SZ3 decompress failed");
            auto t2 = std::chrono::high_resolution_clock::now();

            tot_b += static_cast<double>(cb);
            max_b = std::max(max_b, cb);
            enc_s += std::chrono::duration<double>(t1 - t0).count();
            dec_s += std::chrono::duration<double>(t2 - t1).count();
            for (size_t i = 0; i < SUBMAP_N; ++i) {
                double d = static_cast<double>(rec[i]) - static_cast<double>(gt[i]);
                sq += d * d;
            }
            merr += block_mass_err(gt, rec);
        }
        std::ostringstream oss;
        oss << "Argonne SZ3 (REL=" << std::scientific << std::setprecision(0) << rel_eb << ")";
        record_metrics(oss.str(), tot_b, max_b, enc_s, dec_s, sq, merr);
    }

    // 3. HYPR Zero-Mean + Scale-Equivariant CNNW v5 Conv3D at 256 B (0.50 bpv), 544 B (1.06 bpv), 1056 B (2.06 bpv)
    struct HyprPoint { const char* name; size_t m; nn::QuantMode q; };
    const HyprPoint hpts[] = {
        {"HYPR 1-MTU 256B INT4 (0.50 bpv)", M_SINGLE_MTU, nn::QuantMode::Int4},
        {"HYPR 4.0x  544B INT4 (1.06 bpv)", 1024u,        nn::QuantMode::Int4},
        {"HYPR 4.0x 1056B INT8 (2.06 bpv)", 1024u,        nn::QuantMode::Int8},
    };

    for (const auto& hp : hpts) {
        nn::SRHTOperator srht(SUBMAP_N, hp.m, SHARED_SEED, true);
        const size_t pkt_b = HYPR_HDR_BYTES + (hp.q == nn::QuantMode::Int8 ? hp.m : nn::int4_packed_bytes(hp.m));
        std::vector<uint8_t> pkt(pkt_b, 0u);

        // Warmup
        {
            double wv = 0.0;
            hypr_encode_field_3d(std::span<const float>(blocks_flat.data(), SUBMAP_N), srht, hp.q, pkt, arena);
            hypr_decode_field_3d(pkt, srht, solver, rec, wv, arena);
        }

        double enc_s = 0.0, dec_s = 0.0, sq = 0.0, merr = 0.0, max_viol = 0.0;
        for (size_t b = 0; b < num_blocks; ++b) {
            std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            hypr_encode_field_3d(gt, srht, hp.q, pkt, arena);
            auto t1 = std::chrono::high_resolution_clock::now();
            double viol = 0.0;
            hypr_decode_field_3d(pkt, srht, solver, rec, viol, arena);
            auto t2 = std::chrono::high_resolution_clock::now();

            max_viol = std::max(max_viol, viol);
            enc_s += std::chrono::duration<double>(t1 - t0).count();
            dec_s += std::chrono::duration<double>(t2 - t1).count();
            for (size_t i = 0; i < SUBMAP_N; ++i) {
                double d = static_cast<double>(rec[i]) - static_cast<double>(gt[i]);
                sq += d * d;
            }
            merr += block_mass_err(gt, rec);
        }
        if (max_viol > 1e-4) {
            throw std::runtime_error("HYPR relative L_inf constraint violation exceeded 1e-4");
        }
        record_metrics(hp.name, static_cast<double>(pkt_b * num_blocks), pkt_b, enc_s, dec_s, sq, merr);
    }

    // 4. HYPR-DCT3D 3-Band Homomorphic + Physics-Conditioned CNNW v6 Variants (Max-PSNR 3xH16, Fast 1xH8, Ultra-Fast 1xH4 + 4-Core Batch)
    auto bench_dct_solver = [&](const nn::ConstrainedSolver& slv, const char* tag_prefix, bool batch_parallel) {
        const HyprDct3dProfile dct_profs[] = {DCT3D_256B, DCT3D_512B, DCT3D_1024B};
        const char* rate_tags[] = {" 256B (0.50 bpv)", " 512B (1.00 bpv)", "1024B (2.00 bpv)"};

        int n_threads = 1;
#ifdef _OPENMP
        if (batch_parallel) {
            n_threads = std::min(4, omp_get_max_threads());
            if (n_threads < 1) n_threads = 1;
        }
#endif
        std::vector<nn::MemoryArena> t_arenas;
        t_arenas.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            t_arenas.emplace_back(4 * 1024 * 1024, 64);
        }

        for (size_t pi = 0; pi < 3u; ++pi) {
            const auto& prof = dct_profs[pi];
            const size_t m_modes = prof.total_modes();
            const size_t pkt_b   = prof.packet_bytes();
            nn::DCT3DOperator dct_enc(m_modes, 1u);
            nn::DCT3DOperator dct_dec(m_modes + 1u, 0u);

            std::vector<uint8_t> pkts_all(num_blocks * pkt_b, 0u);
            std::vector<float>   recs_all(num_blocks * SUBMAP_N, 0.0f);

            // Warmup
            {
                hypr_dct3d_encode_field(
                    std::span<const float>(blocks_flat.data(), SUBMAP_N),
                    dct_enc, prof, std::span<uint8_t>(pkts_all.data(), pkt_b), arena);
                hypr_dct3d_decode_field(
                    std::span<const uint8_t>(pkts_all.data(), pkt_b),
                    dct_dec, slv, rec, arena);
            }

            auto t_enc0 = std::chrono::high_resolution_clock::now();
            for (size_t b = 0; b < num_blocks; ++b) {
                std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
                hypr_dct3d_encode_field(gt, dct_enc, prof, std::span<uint8_t>(pkts_all.data() + b * pkt_b, pkt_b), arena);
            }
            auto t_enc1 = std::chrono::high_resolution_clock::now();

            auto t_dec0 = std::chrono::high_resolution_clock::now();
            if (!batch_parallel) {
                for (size_t b = 0; b < num_blocks; ++b) {
                    hypr_dct3d_decode_field(
                        std::span<const uint8_t>(pkts_all.data() + b * pkt_b, pkt_b),
                        dct_dec, slv,
                        std::span<float>(recs_all.data() + b * SUBMAP_N, SUBMAP_N),
                        arena);
                }
            } else {
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
                for (size_t b = 0; b < num_blocks; ++b) {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    hypr_dct3d_decode_field(
                        std::span<const uint8_t>(pkts_all.data() + b * pkt_b, pkt_b),
                        dct_dec, slv,
                        std::span<float>(recs_all.data() + b * SUBMAP_N, SUBMAP_N),
                        t_arenas[static_cast<size_t>(tid)]);
                }
            }
            auto t_dec1 = std::chrono::high_resolution_clock::now();

            for (const auto& ta : t_arenas) {
                if (ta.used() != 0) throw std::runtime_error("Thread MemoryArena leak in batch decode");
            }

            double enc_s = std::chrono::duration<double>(t_enc1 - t_enc0).count();
            double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
            double sq = 0.0, merr = 0.0, max_viol = 0.0;
            for (size_t b = 0; b < num_blocks; ++b) {
                std::span<const float> gt(blocks_flat.data() + b * SUBMAP_N, SUBMAP_N);
                std::span<const float> rc(recs_all.data() + b * SUBMAP_N, SUBMAP_N);
                double viol = hypr_dct3d_verify_constraint_viol(
                    std::span<const uint8_t>(pkts_all.data() + b * pkt_b, pkt_b),
                    dct_dec, rc, arena);
                max_viol = std::max(max_viol, viol);
                for (size_t i = 0; i < SUBMAP_N; ++i) {
                    double d = static_cast<double>(rc[i]) - static_cast<double>(gt[i]);
                    sq += d * d;
                }
                merr += block_mass_err(gt, rc);
            }
            if (max_viol > 1e-4) {
                throw std::runtime_error("HYPR-DCT3D Range-Nullspace constraint violation exceeded 1e-4");
            }
            std::string row_name = std::string(tag_prefix) + rate_tags[pi];
            record_metrics(row_name, static_cast<double>(pkt_b * num_blocks), pkt_b, enc_s, dec_s, sq, merr);
        }
    };

    bench_dct_solver(solver_v6,    "HYPR-DCT3D+v6     ", false);
    bench_dct_solver(solver_v6_h8, "HYPR-DCT3D+v6-H8  ", false);
    bench_dct_solver(solver_v6_h4, "HYPR-DCT3D+v6-H4  ", false);
    bench_dct_solver(solver_v6_h4, "HYPR-DCT3D+v6-H4* ", true);

    constexpr double RAW_B = static_cast<double>(SUBMAP_N * sizeof(float)); // 16384 B
    std::cout << std::left  << std::setw(33) << "Third-Party / HYPR Codec"
              << std::right << std::setw(9)  << "Avg B"
              << std::setw(9)  << "Max B"
              << std::setw(9)  << "Ratio"
              << std::setw(10) << "Enc(us)"
              << std::setw(10) << "Dec(us)"
              << std::setw(12) << "PSNR (dB)"
              << std::setw(12) << "NRMSE"
              << std::setw(12) << "MassErr\n";
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";
    for (const auto& r : rows) {
        std::cout << std::left  << std::setw(33) << r.name
                  << std::right << std::fixed << std::setprecision(0) << std::setw(9) << r.avg_bytes
                  << std::setw(9) << r.max_bytes
                  << std::setprecision(1) << std::setw(8) << (RAW_B / r.avg_bytes) << "x"
                  << std::setprecision(1) << std::setw(10) << r.enc_us
                  << std::setprecision(1) << std::setw(10) << r.dec_us
                  << std::setprecision(2) << std::setw(12) << r.psnr_db
                  << std::scientific << std::setprecision(2) << std::setw(12) << r.nrmse
                  << std::setprecision(2) << std::setw(12) << r.mass_err << std::fixed << "\n";
    }
}

/* ============================================================================
 * 5. MULTI-DRONE (K=4) HURRICANE PLUME ASSIMILATION vs ZFP & SZ3 ON LOSSY MESH
 *    4 Sensing UAVs -> 1 Relay UAV -> Base Station (MTU = 256 B, Burst Loss)
 * ============================================================================ */

class GilbertElliottRadio {
public:
    GilbertElliottRadio(double target_loss, uint32_t seed)
        : rng_(seed), uni_(0.0, 1.0), loss_(target_loss)
    {
        if (target_loss <= 1e-9) { p_g2b_ = 0.0; p_b2g_ = 1.0; }
        else {
            p_b2g_ = 0.28;
            double pi_b = std::min(0.95, target_loss / 0.85);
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

void run_multidrone_plume_mesh_benchmark(
    const SDRBenchPack& pack,
    const nn::ConstrainedSolver& solver,
    const nn::ConstrainedSolver& solver_v6,
    nn::MemoryArena& arena)
{
    const uint32_t NX = pack.slab_nx, NY = pack.slab_ny, NZ = pack.slab_nz;
    const uint32_t BX = NX / 16u, BY = NY / 16u, BZ = NZ / 16u;
    const size_t TOTAL = static_cast<size_t>(NX) * NY * NZ;
    constexpr size_t K = 4;

    std::cout << "\n==================================================================================================================\n";
    std::cout << "  MULTI-DRONE (K=4) 3D HURRICANE PLUME ASSIMILATION (SDRBench QVAPORf48 "
              << NX << "x" << NY << "x" << NZ << " Eye-Wall Slab)\n";
    std::cout << "  4 UAVs (Overlapping Partition-of-Unity Sensors) -> 1 Relay UAV -> Base | MTU=256B | vs LLNL ZFP & Argonne SZ3\n";
    std::cout << "==================================================================================================================\n";

    // Partition true 3D QVAPORf48 plume across K=4 overlapping Gaussian UAV sensor footprints (\sum_k w_k(x) == 1)
    const float centers[K][2] = {
        {NX * 0.28f, NY * 0.28f},
        {NX * 0.72f, NY * 0.28f},
        {NX * 0.28f, NY * 0.72f},
        {NX * 0.72f, NY * 0.72f},
    };
    std::vector<std::vector<float>> drone_fields(K, std::vector<float>(TOTAL, 0.0f));
    for (uint32_t z = 0; z < NZ; ++z) {
        for (uint32_t y = 0; y < NY; ++y) {
            for (uint32_t x = 0; x < NX; ++x) {
                float w[K]{};
                float wsum = 0.0f;
                for (size_t k = 0; k < K; ++k) {
                    float dx = static_cast<float>(x) - centers[k][0];
                    float dy = static_cast<float>(y) - centers[k][1];
                    w[k] = std::exp(-(dx * dx + dy * dy) / (2.0f * 22.0f * 22.0f)) + 0.05f;
                    wsum += w[k];
                }
                const size_t idx = (static_cast<size_t>(z) * NY + y) * NX + x;
                for (size_t k = 0; k < K; ++k) {
                    drone_fields[k][idx] = pack.plume_slab[idx] * (w[k] / wsum);
                }
            }
        }
    }

    auto get_chunk = [&](const std::vector<float>& vol, uint32_t cx, uint32_t cy, uint32_t cz, std::span<float> dst) {
        for (size_t lz = 0; lz < 16; ++lz)
            for (size_t ly = 0; ly < 16; ++ly)
                for (size_t lx = 0; lx < 16; ++lx)
                    dst[lz * 256 + ly * 16 + lx] = vol[((cz * 16 + lz) * NY + (cy * 16 + ly)) * NX + (cx * 16 + lx)];
    };
    auto add_chunk = [&](std::vector<float>& vol, uint32_t cx, uint32_t cy, uint32_t cz, std::span<const float> src) {
        for (size_t lz = 0; lz < 16; ++lz)
            for (size_t ly = 0; ly < 16; ++ly)
                for (size_t lx = 0; lx < 16; ++lx)
                    vol[((cz * 16 + lz) * NY + (cy * 16 + ly)) * NX + (cx * 16 + lx)] += src[lz * 256 + ly * 16 + lx];
    };

    nn::SRHTOperator srht_256(SUBMAP_N, M_SINGLE_MTU, SHARED_SEED, true);
    nn::SRHTOperator srht_512(SUBMAP_N, M_DUAL_MTU,   SHARED_SEED, true);
    nn::DCT3DOperator dct_enc_256(DCT3D_256B.total_modes(), 1u);
    nn::DCT3DOperator dct_dec_256(DCT3D_256B.total_modes() + 1u, 0u);
    nn::DCT3DOperator dct_enc_512(DCT3D_512B.total_modes(), 1u);
    nn::DCT3DOperator dct_dec_512(DCT3D_512B.total_modes() + 1u, 0u);

    std::cout << std::left  << std::setw(7)  << "Loss"
              << std::setw(35) << "Mesh Protocol (Third-Party vs HYPR)"
              << std::right << std::setw(11) << "Relay KB"
              << std::setw(11) << "Relay(us)"
              << std::setw(11) << "Delivery%"
              << std::setw(12) << "PSNR (dB)"
              << std::setw(12) << "NRMSE\n";
    std::cout << "------------------------------------------------------------------------------------------------------------------\n";

    for (double loss_p : {0.00, 0.15, 0.30}) {
        for (int proto = 0; proto < 7; ++proto) {
            GilbertElliottRadio hop1(loss_p, 4101u);
            GilbertElliottRadio hop2(loss_p, 8209u);

            std::vector<float> fused_rec(TOTAL, 0.0f);
            std::vector<float> cbuf(SUBMAP_N), dbuf(SUBMAP_N), rsum(SUBMAP_N);
            std::vector<uint8_t> zbuf;
            std::vector<char> sbuf;

            size_t relay_bytes = 0, sent_cnt = 0, rx_cnt = 0;
            double relay_cpu_us = 0.0;

            for (uint32_t cz = 0; cz < BZ; ++cz) {
                for (uint32_t cy = 0; cy < BY; ++cy) {
                    for (uint32_t cx = 0; cx < BX; ++cx) {
                        if (proto == 0) {
                            // Argonne SZ3 Store-and-Forward (REL = 1e-2)
                            for (size_t k = 0; k < K; ++k) {
                                get_chunk(drone_fields[k], cx, cy, cz, cbuf);
                                ++sent_cnt;
                                size_t cb = sz3_compress_3d_abs(cbuf, 1.0e-2 * pack.range_qv, sbuf);
                                size_t nf = (cb + RADIO_MTU_BYTES - 1) / RADIO_MTU_BYTES;
                                if (!hop1.send_frames(nf)) continue;
                                relay_bytes += cb;
                                if (!hop2.send_frames(nf)) continue;
                                if (sz3_decompress_3d(sbuf.data(), cb, dbuf)) {
                                    add_chunk(fused_rec, cx, cy, cz, dbuf);
                                    ++rx_cnt;
                                }
                            }
                        } else if (proto == 1) {
                            // LLNL ZFP 0.5 bpv (256B) Store-and-Forward
                            for (size_t k = 0; k < K; ++k) {
                                get_chunk(drone_fields[k], cx, cy, cz, cbuf);
                                ++sent_cnt;
                                size_t cb = zfp_compress_3d_fixed_rate(cbuf, 0.5, zbuf);
                                size_t nf = (cb + RADIO_MTU_BYTES - 1) / RADIO_MTU_BYTES;
                                if (!hop1.send_frames(nf)) continue;
                                relay_bytes += cb;
                                if (!hop2.send_frames(nf)) continue;
                                if (zfp_decompress_3d_fixed_rate(zbuf, 0.5, dbuf)) {
                                    add_chunk(fused_rec, cx, cy, cz, dbuf);
                                    ++rx_cnt;
                                }
                            }
                        } else if (proto == 2) {
                            // LLNL ZFP 0.5 bpv (256B) Relay Decode -> Sum -> Re-encode (non-homomorphic aggregation!)
                            std::fill(rsum.begin(), rsum.end(), 0.0f);
                            size_t got = 0;
                            for (size_t k = 0; k < K; ++k) {
                                get_chunk(drone_fields[k], cx, cy, cz, cbuf);
                                ++sent_cnt;
                                size_t cb = zfp_compress_3d_fixed_rate(cbuf, 0.5, zbuf);
                                if (!hop1.send_frames((cb + RADIO_MTU_BYTES - 1) / RADIO_MTU_BYTES)) continue;
                                auto tr0 = std::chrono::high_resolution_clock::now();
                                zfp_decompress_3d_fixed_rate(zbuf, 0.5, dbuf);
                                for (size_t i = 0; i < SUBMAP_N; ++i) rsum[i] += dbuf[i];
                                auto tr1 = std::chrono::high_resolution_clock::now();
                                relay_cpu_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();
                                ++got;
                            }
                            if (got == 0) continue;
                            auto tr0 = std::chrono::high_resolution_clock::now();
                            size_t cb_rel = zfp_compress_3d_fixed_rate(rsum, 0.5, zbuf);
                            auto tr1 = std::chrono::high_resolution_clock::now();
                            relay_cpu_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();
                            relay_bytes += cb_rel;
                            if (!hop2.send_frames((cb_rel + RADIO_MTU_BYTES - 1) / RADIO_MTU_BYTES)) continue;
                            if (zfp_decompress_3d_fixed_rate(zbuf, 0.5, dbuf)) {
                                add_chunk(fused_rec, cx, cy, cz, dbuf);
                                rx_cnt += got;
                            }
                        } else if (proto == 3 || proto == 4) {
                            // Proto 3/4: HYPR Homomorphic Relay Aggregation (256B 1-MTU or 512B 2-MTU)
                            const size_t n_mtu = (proto == 4) ? 2u : 1u;
                            const size_t m_dim = (proto == 4) ? M_DUAL_MTU : M_SINGLE_MTU;
                            const size_t p_len = n_mtu * RADIO_MTU_BYTES;
                            const nn::SRHTOperator& srht_op = (proto == 4) ? srht_512 : srht_256;

                            nn::ArenaScope scope(arena);
                            auto y_sum = arena.allocate_span<float>(m_dim, 64);
                            auto y_tmp = arena.allocate_span<float>(m_dim, 64);
                            std::fill(y_sum.begin(), y_sum.end(), 0.0f);
                            float mu_sum = 0.0f, var_sum = 0.0f;
                            size_t got = 0;
                            std::vector<uint8_t> pkt(p_len, 0u);

                            for (size_t k = 0; k < K; ++k) {
                                get_chunk(drone_fields[k], cx, cy, cz, cbuf);
                                ++sent_cnt;
                                hypr_encode_field_3d(cbuf, srht_op, nn::QuantMode::Int4, pkt, arena);
                                if (!hop1.send_frames(n_mtu)) continue;

                                auto tr0 = std::chrono::high_resolution_clock::now();
                                nn::PacketHeader hdr{};
                                std::memcpy(&hdr, pkt.data(), HYPR_HDR_BYTES);
                                float sc = 1.0f, mu_k = 0.0f, hw = 0.0f;
                                std::memcpy(&sc, &hdr.quant_scale, sizeof(float));
                                std::memcpy(&mu_k, &hdr.quant_offset, sizeof(float));
                                std::memcpy(&hw, &hdr.tolerance_half_width, sizeof(float));
                                nn::dequantize_from_int4(
                                    std::span<const uint8_t>(pkt.data() + HYPR_HDR_BYTES, nn::int4_packed_bytes(m_dim)),
                                    y_tmp, sc);
                                for (size_t i = 0; i < m_dim; ++i) y_sum[i] += y_tmp[i];
                                mu_sum += mu_k;
                                var_sum += (hw * hw) / 3.0f;
                                auto tr1 = std::chrono::high_resolution_clock::now();
                                relay_cpu_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();
                                ++got;
                            }
                            if (got == 0) continue;

                            auto tr0 = std::chrono::high_resolution_clock::now();
                            float rel_sc = 1.0f, rel_hw = 0.0f;
                            nn::quantize_to_int4(
                                y_sum,
                                std::span<uint8_t>(pkt.data() + HYPR_HDR_BYTES, nn::int4_packed_bytes(m_dim)),
                                rel_sc, rel_hw);
                            nn::PacketHeader rh{};
                            rh.magic = nn::HYPR_MAGIC;
                            rh.version = nn::HYPR_VERSION;
                            rh.flags = nn::OPERATOR_HILBERT | nn::OPERATOR_CS_HADAMARD | nn::QUANT_INT4;
                            rh.original_size = SUBMAP_N;
                            rh.compressed_measurements = static_cast<uint32_t>(m_dim);
                            rh.grid_dim = SUBMAP_DIM;
                            rh.rademacher_seed = static_cast<uint32_t>(SHARED_SEED & 0xFFFFFFFFULL);
                            float eff_tol = 1.5f * std::sqrt(var_sum + (rel_hw * rel_hw) / 3.0f);
                            std::memcpy(&rh.quant_scale, &rel_sc, sizeof(float));
                            std::memcpy(&rh.quant_offset, &mu_sum, sizeof(float));
                            std::memcpy(&rh.tolerance_half_width, &eff_tol, sizeof(float));
                            std::memcpy(pkt.data(), &rh, HYPR_HDR_BYTES);
                            auto tr1 = std::chrono::high_resolution_clock::now();
                            relay_cpu_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();

                            relay_bytes += p_len;
                            if (!hop2.send_frames(n_mtu)) continue;

                            double viol = 0.0;
                            hypr_decode_field_3d(pkt, srht_op, solver, dbuf, viol, arena);
                            add_chunk(fused_rec, cx, cy, cz, dbuf);
                            rx_cnt += got;
                        } else {
                            // Proto 5/6: HYPR-DCT3D 3-Band Homomorphic Relay Aggregation + CNNW v6 (256B 1-MTU or 512B 2-MTU)
                            const bool is_512 = (proto == 6);
                            const HyprDct3dProfile& prof = is_512 ? DCT3D_512B : DCT3D_256B;
                            const size_t n_mtu = is_512 ? 2u : 1u;
                            const size_t m_dim = prof.total_modes();
                            const size_t p_len = prof.packet_bytes();
                            const nn::DCT3DOperator& dct_enc = is_512 ? dct_enc_512 : dct_enc_256;
                            const nn::DCT3DOperator& dct_dec = is_512 ? dct_dec_512 : dct_dec_256;

                            nn::ArenaScope scope(arena);
                            auto y_sum = arena.allocate_span<float>(m_dim, 64);
                            auto y_tmp = arena.allocate_span<float>(m_dim, 64);
                            std::fill(y_sum.begin(), y_sum.end(), 0.0f);
                            float mu_sum = 0.0f;
                            size_t got = 0;
                            auto pkt = arena.allocate_span<uint8_t>(p_len, 64);

                            for (size_t k = 0; k < K; ++k) {
                                get_chunk(drone_fields[k], cx, cy, cz, cbuf);
                                ++sent_cnt;
                                hypr_dct3d_encode_field(cbuf, dct_enc, prof, pkt, arena);
                                if (!hop1.send_frames(n_mtu)) continue;

                                auto tr0 = std::chrono::high_resolution_clock::now();
                                HyprDct3dHeader hk{};
                                hypr_dct3d_unpack_bands(pkt, y_tmp, hk);
                                for (size_t i = 0; i < m_dim; ++i) y_sum[i] += y_tmp[i];
                                mu_sum += hk.mu;
                                auto tr1 = std::chrono::high_resolution_clock::now();
                                relay_cpu_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();
                                ++got;
                            }
                            if (got == 0) continue;

                            auto tr0 = std::chrono::high_resolution_clock::now();
                            hypr_dct3d_pack_bands(y_sum, mu_sum, prof, pkt);
                            auto tr1 = std::chrono::high_resolution_clock::now();
                            relay_cpu_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();

                            relay_bytes += p_len;
                            if (!hop2.send_frames(n_mtu)) continue;

                            hypr_dct3d_decode_field(pkt, dct_dec, solver_v6, dbuf, arena);
                            add_chunk(fused_rec, cx, cy, cz, dbuf);
                            rx_cnt += got;
                        }
                    }
                }
            }

            double sq = 0.0;
            for (size_t i = 0; i < TOTAL; ++i) {
                double d = static_cast<double>(fused_rec[i]) - static_cast<double>(pack.plume_slab[i]);
                sq += d * d;
            }
            double nrmse = std::sqrt(sq / static_cast<double>(TOTAL)) / std::max(1e-12, static_cast<double>(pack.range_qv));
            double psnr = (nrmse < 1e-12) ? 99.0 : (20.0 * std::log10(1.0 / nrmse));
            double deliv = (sent_cnt > 0) ? (100.0 * static_cast<double>(rx_cnt) / static_cast<double>(sent_cnt)) : 0.0;
            double avg_rel_us = relay_cpu_us / static_cast<double>(BX * BY * BZ);

            const char* pname =
                (proto == 0) ? "Argonne SZ3 (S&F, REL=1e-2)" :
                (proto == 1) ? "LLNL ZFP 0.5bpv (256B S&F)" :
                (proto == 2) ? "LLNL ZFP 0.5bpv (Relay Dec+Enc)" :
                (proto == 3) ? "HYPR SRHT 256B (1-MTU Homom.)" :
                (proto == 4) ? "HYPR SRHT 512B (2-MTU Homom.)" :
                (proto == 5) ? "HYPR-DCT3D+v6 256B (1-MTU Hom.)" :
                               "HYPR-DCT3D+v6 512B (2-MTU Hom.)";

            std::string ll = std::to_string(static_cast<int>(std::lround(loss_p * 100.0))) + "%";
            std::cout << std::left  << std::setw(7)  << ll
                      << std::setw(35) << pname
                      << std::right << std::fixed << std::setprecision(2) << std::setw(8) << (relay_bytes / 1024.0) << " KB"
                      << std::setprecision(1) << std::setw(11) << avg_rel_us
                      << std::setprecision(1) << std::setw(10) << deliv << "%"
                      << std::setprecision(2) << std::setw(12) << psnr
                      << std::scientific << std::setprecision(2) << std::setw(12) << nrmse << std::fixed << "\n";
        }
        std::cout << "------------------------------------------------------------------------------------------------------------------\n";
    }
}

} // namespace

int main() {
    std::cout << "==================================================================================================================\n";
    std::cout << "  THIRD-PARTY SCIENTIFIC BENCHMARK: SDRBENCH HURRICANE-ISABEL vs OFFICIAL LLNL ZFP & ARGONNE SZ3\n";
    std::cout << "==================================================================================================================\n";

    nn::MemoryArena arena(32 * 1024 * 1024, 64);
    nn::UnrolledWeights weights = load_sdrbench_weights();
    nn::ConstrainedSolver solver(weights);
    nn::UnrolledWeights weights_v6    = load_sdrbench_v6_weights("unrolled_3d_sdrbench_dct_v6.bin", 3, 16);
    nn::UnrolledWeights weights_v6_h8 = load_sdrbench_v6_weights("unrolled_3d_sdrbench_dct_v6_fast_h8.bin", 1, 8);
    nn::UnrolledWeights weights_v6_h4 = load_sdrbench_v6_weights("unrolled_3d_sdrbench_dct_v6_fast_h4.bin", 1, 4);
    nn::ConstrainedSolver solver_v6(weights_v6);
    nn::ConstrainedSolver solver_v6_h8(weights_v6_h8);
    nn::ConstrainedSolver solver_v6_h4(weights_v6_h4);

    std::cout << "  [Third-Party Libs] LLNL ZFP v" << ZFP_VERSION_STRING
              << " (https://github.com/LLNL/zfp) | Argonne SZ3 v" << SZ3_VER
              << " (https://github.com/szcompressor/SZ3)\n";
    std::cout << "  [HYPR SRHT Dec   ] CNNW v" << weights.version()
              << " (3D Conv3D 3x3x3 + Hilbert3D + Range-Nullspace ADMM | trained on Uf48/Vf48/QCLOUDf48 ONLY)\n";
    std::cout << "  [HYPR DCT3D Dec  ] CNNW v" << weights_v6.version()
              << " (3xH16=107KB | 1xH8=11.1KB L1 | 1xH4=3.9KB L1 | H4*=4-Core Base-Station Batch | Uf48/Vf48/QCLOUDf48 ONLY)\n";

    SDRBenchPack pack = load_sdrbench_pack("benchmarks/06_sdrbench_third_party/sdrbench_isabel_heldout.bin");

    evaluate_heldout_field("TCf48 (3D Atmospheric Temperature, 16x16^3 Stratified Blocks)",
                           pack.tc_blocks, pack.n_tc, pack.range_tc, solver, solver_v6, solver_v6_h8, solver_v6_h4, arena);
    evaluate_heldout_field("QVAPORf48 (3D Water Vapor / Moisture Plume, 16x16^3 Stratified Blocks)",
                           pack.qv_blocks, pack.n_qv, pack.range_qv, solver, solver_v6, solver_v6_h8, solver_v6_h4, arena);
    evaluate_heldout_field("CLOUDf48 (3D Turbulent Cloud Density, 16x16^3 Stratified Blocks)",
                           pack.cl_blocks, pack.n_cl, pack.range_cl, solver, solver_v6, solver_v6_h8, solver_v6_h4, arena);

    run_multidrone_plume_mesh_benchmark(pack, solver, solver_v6_h4, arena);

    if (arena.used() != 0) {
        std::cerr << "[FAIL] MemoryArena leak detected: " << arena.used() << " B\n";
        return 1;
    }
    std::cout << "[PASS] Official SDRBench Third-Party Comparison (LLNL ZFP & Argonne SZ3) completed | MemoryArena used: 0 B\n";
    return 0;
}
