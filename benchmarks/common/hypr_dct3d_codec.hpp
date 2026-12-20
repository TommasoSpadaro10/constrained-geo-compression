#ifndef HYPR_DCT3D_CODEC_HPP
#define HYPR_DCT3D_CODEC_HPP
// Shared HYPR-DCT3D homomorphic wire codec (3-band INT16/INT8/INT4) + CNNW v6 decoder driver.
// Used by bench_sdrbench and bench_decode_variant. Header-only, zero heap allocation in the hot path.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>

#include "constrained_solver.hpp"
#include "implicit_operators.hpp"
#include "memory_arena.hpp"
#include "analytical_router.hpp"

namespace hypr_dct3d {

constexpr size_t DCT_SUBMAP_DIM = 16u;
constexpr size_t DCT_SUBMAP_N   = DCT_SUBMAP_DIM * DCT_SUBMAP_DIM * DCT_SUBMAP_DIM; // 4096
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

inline constexpr HyprDct3dProfile DCT3D_256B = {"HYPR-DCT3D+v6  256B (0.50 bpv)",  32u,  64u, 192u};
inline constexpr HyprDct3dProfile DCT3D_512B = {"HYPR-DCT3D+v6  512B (1.00 bpv)",  64u, 160u, 384u};
inline constexpr HyprDct3dProfile DCT3D_1024B = {"HYPR-DCT3D+v6 1024B (2.00 bpv)", 128u, 384u, 704u};

inline void hypr_dct3d_pack_bands(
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
    hdr.grid_dim  = static_cast<uint16_t>(DCT_SUBMAP_DIM);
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

inline void hypr_dct3d_unpack_bands(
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

inline void hypr_dct3d_encode_field(
    std::span<const float> field_3d,
    const nn::DCT3DOperator& dct_enc, // range_dim = M, first_mode = 1
    const HyprDct3dProfile& prof,
    std::span<uint8_t> wire_pkt,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m = prof.total_modes();
    auto centered = arena.allocate_span<float>(DCT_SUBMAP_N, 64);
    auto y_meas   = arena.allocate_span<float>(m, 64);

    double sum = 0.0;
    for (float v : field_3d) sum += static_cast<double>(v);
    const float mu = static_cast<float>(sum / static_cast<double>(DCT_SUBMAP_N));
    for (size_t i = 0; i < DCT_SUBMAP_N; ++i) centered[i] = field_3d[i] - mu;

    dct_enc.forward(centered, y_meas, arena);
    hypr_dct3d_pack_bands(y_meas, mu, prof, wire_pkt);
}

inline void hypr_dct3d_decode_field(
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
    auto x_range  = arena.allocate_span<float>(DCT_SUBMAP_N, 64);

    HyprDct3dHeader hdr{};
    y_full[0] = 0.0f; // Exact zero-mean DC conservation!
    hypr_dct3d_unpack_bands(wire_pkt, y_full.subspan(1u, m), hdr);

    // Estimate exact peak scale directly from linear A^+ y (matches training normalization peak = max(|centered|))
    dct_dec.pinv(y_full, x_range, arena);
    float peak = 0.0f;
    for (size_t i = 0; i < DCT_SUBMAP_N; ++i) peak = std::max(peak, std::abs(x_range[i]));
    const float norm_scale = std::max(1e-6f, peak);
    const float inv_norm   = 1.0f / norm_scale;

    for (size_t i = 0; i < m_full; ++i) y_norm[i] = y_full[i] * inv_norm;
    for (size_t i = 0; i < DCT_SUBMAP_N; ++i) x_range[i] *= inv_norm;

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
    for (size_t i = 0; i < DCT_SUBMAP_N; ++i) out_3d[i] = out_3d[i] * norm_scale + hdr.mu;
}

inline double hypr_dct3d_verify_constraint_viol(
    std::span<const uint8_t> wire_pkt,
    const nn::DCT3DOperator& dct_dec,
    std::span<const float> out_3d,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m_full = dct_dec.range_dim();
    auto y_full   = arena.allocate_span<float>(m_full, 64);
    auto centered = arena.allocate_span<float>(DCT_SUBMAP_N, 64);
    auto ax_chk   = arena.allocate_span<float>(m_full, 64);

    HyprDct3dHeader hdr{};
    y_full[0] = 0.0f;
    hypr_dct3d_unpack_bands(wire_pkt, y_full.subspan(1u, m_full - 1u), hdr);

    float peak = 1e-6f;
    for (size_t i = 0; i < DCT_SUBMAP_N; ++i) {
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


} // namespace hypr_dct3d

#endif // HYPR_DCT3D_CODEC_HPP
