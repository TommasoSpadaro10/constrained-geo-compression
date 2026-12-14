#pragma once

#include <span>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "memory_arena.hpp"
#include "implicit_operators.hpp"
#include "analytical_router.hpp"
#include "constrained_solver.hpp"
#include "router_kernels.h"
#include "space_filling_kernels.h"

namespace nn {

using PacketHeader = ::CompressedPacketHeader;

enum class QuantMode : uint8_t {
    None = 0,
    Int8 = 1,
    Int4 = 2,
    OneBit = 3
};

/// Quantizzazione int8 simmetrica (protetta da subnormal/zero overflow)
inline void quantize_to_int8(std::span<const float> in, std::span<int8_t> out, float& out_scale, float& out_offset) {
    if (out.size() < in.size()) {
        throw std::invalid_argument("quantize_to_int8: output span smaller than input.");
    }
    float max_abs = 0.0f;
    for (float v : in) {
        max_abs = std::max(max_abs, std::abs(v));
    }

    out_scale = (max_abs > 1e-30f && std::isfinite(max_abs)) ? (max_abs / 127.0f) : 1.0f;
    out_offset = 0.0f;
    const float inv_scale = 1.0f / out_scale;

    for (size_t i = 0; i < in.size(); ++i) {
        int32_t q = static_cast<int32_t>(std::lrintf(in[i] * inv_scale));
        q = std::max(-127, std::min(127, q));
        out[i] = static_cast<int8_t>(q);
    }
}

/// Dequantizzazione int8 simmetrica (AVX2 fast path + scalar tail)
inline void dequantize_from_int8(std::span<const int8_t> in, std::span<float> out, float scale, float offset) {
    const size_t n = std::min(in.size(), out.size());
    size_t i = 0;
#ifdef __AVX2__
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 voffset = _mm256_set1_ps(offset);
    for (; i + 8 <= n; i += 8) {
        int64_t raw8 = 0;
        std::memcpy(&raw8, in.data() + i, sizeof(int64_t));
        __m128i q8 = _mm_cvtsi64_si128(raw8);
        __m256i q32 = _mm256_cvtepi8_epi32(q8);
        __m256 qf = _mm256_cvtepi32_ps(q32);
        _mm256_storeu_ps(out.data() + i, _mm256_fmadd_ps(qf, vscale, voffset));
    }
#endif
    for (; i < n; ++i) {
        out[i] = static_cast<float>(in[i]) * scale + offset;
    }
}

/// Snodo 4: Quantizzazione simmetrica packed int4 (2 valori/byte, range [-7, +7])
/// Garantisce |y_i - dequant(q_i)| <= Delta / 2 dove Delta = out_scale.
inline size_t int4_packed_bytes(size_t count) noexcept {
    return (count + 1u) / 2u;
}

inline void quantize_to_int4(
    std::span<const float> in,
    std::span<uint8_t> out_packed,
    float& out_scale,
    float& out_half_width)
{
    const size_t n = in.size();
    const size_t bytes = int4_packed_bytes(n);
    if (out_packed.size() < bytes) {
        throw std::invalid_argument("quantize_to_int4: output buffer smaller than packed byte count.");
    }

    float max_abs = 0.0f;
    for (float v : in) {
        max_abs = std::max(max_abs, std::abs(v));
    }

    out_scale = (max_abs > 1e-30f && std::isfinite(max_abs)) ? (max_abs / 7.0f) : 1e-6f;
    out_half_width = 0.5f * out_scale;
    const float inv_scale = 1.0f / out_scale;

    std::fill(out_packed.begin(), out_packed.begin() + bytes, uint8_t{0});

    for (size_t i = 0; i < n; ++i) {
        int32_t q = static_cast<int32_t>(std::lrintf(in[i] * inv_scale));
        q = std::max(-7, std::min(7, q));
        uint8_t nibble = static_cast<uint8_t>(q & 0x0F);
        if ((i & 1u) == 0u) {
            out_packed[i >> 1] |= nibble;
        } else {
            out_packed[i >> 1] |= static_cast<uint8_t>(nibble << 4);
        }
    }
}

inline void dequantize_from_int4(
    std::span<const uint8_t> in_packed,
    std::span<float> out,
    float scale)
{
    const size_t n = out.size();
    if (in_packed.size() < int4_packed_bytes(n)) {
        throw std::runtime_error("dequantize_from_int4: truncated packed INT4 buffer.");
    }

    size_t i = 0;
#ifdef __AVX2__
    const __m128i vmask_nibble = _mm_set1_epi8(0x0F);
    const __m128i vbias_sign   = _mm_set1_epi8(0x08);
    const __m256  vscale       = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        uint32_t raw4 = 0;
        std::memcpy(&raw4, in_packed.data() + (i >> 1), sizeof(uint32_t));
        __m128i packed4 = _mm_cvtsi32_si128(static_cast<int>(raw4));
        __m128i lo = _mm_and_si128(packed4, vmask_nibble);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(packed4, 4), vmask_nibble);
        __m128i nibbles = _mm_unpacklo_epi8(lo, hi);
        __m128i signed8 = _mm_sub_epi8(_mm_xor_si128(nibbles, vbias_sign), vbias_sign);
        __m256i q32 = _mm256_cvtepi8_epi32(signed8);
        __m256 qf = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vscale);
        _mm256_storeu_ps(out.data() + i, qf);
    }
#endif
    for (; i < n; ++i) {
        uint8_t byte = in_packed[i >> 1];
        uint8_t nibble = ((i & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
        int8_t signed_q = (nibble & 0x08u) ? static_cast<int8_t>(nibble | 0xF0u) : static_cast<int8_t>(nibble);
        out[i] = static_cast<float>(signed_q) * scale;
    }
}

/// Snodo 4: Quantizzazione 1-Bit Compressive Sensing (8 segni/byte)
/// Bit = 1 se y_i >= 0 (+1), 0 se y_i < 0 (-1). out_scale = media |y_i| per preservare energia.
inline size_t onebit_packed_bytes(size_t count) noexcept {
    return (count + 7u) / 8u;
}

inline void quantize_to_1bit(
    std::span<const float> in,
    std::span<uint8_t> out_packed,
    float& out_scale,
    float& out_margin)
{
    const size_t n = in.size();
    const size_t bytes = onebit_packed_bytes(n);
    if (out_packed.size() < bytes) {
        throw std::invalid_argument("quantize_to_1bit: output buffer smaller than packed byte count.");
    }
    std::fill(out_packed.begin(), out_packed.begin() + bytes, uint8_t{0});

    double sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_abs += std::abs(static_cast<double>(in[i]));
        if (in[i] >= 0.0f) {
            out_packed[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
        }
    }
    if (n == 0 || !(sum_abs > 1e-30) || !std::isfinite(sum_abs)) {
        out_scale = 0.0f;
        out_margin = 0.0f;
    } else {
        out_scale = static_cast<float>(sum_abs / static_cast<double>(n));
        out_margin = 0.05f * out_scale;
    }
}

inline void dequantize_from_1bit(
    std::span<const uint8_t> in_packed,
    std::span<float> out,
    float scale)
{
    const size_t n = out.size();
    if (in_packed.size() < onebit_packed_bytes(n)) {
        throw std::runtime_error("dequantize_from_1bit: truncated packed 1-bit buffer.");
    }
    if (scale == 0.0f) {
        std::fill(out.begin(), out.end(), 0.0f);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        bool pos = ((in_packed[i >> 3] >> (i & 7u)) & 1u) != 0u;
        out[i] = pos ? scale : -scale;
    }
}

/// Helper POCS (Projections Onto Convex Sets) per vincolo di uguaglianza Ax = y
inline void apply_pocs(
    const LinearOperator& op,
    std::span<const float> y,
    std::span<float> x,
    MemoryArena& arena,
    float min_val,
    float max_val,
    size_t max_iters = 5)
{
    ArenaScope scope(arena);
    const size_t n = op.domain_dim();
    auto x_range = arena.allocate_span<float>(n, 64);
    auto x_proj  = arena.allocate_span<float>(n, 64);

    op.pinv(y, x_range, arena);

    for (size_t iter = 0; iter < max_iters; ++iter) {
        op.compose_range_nullspace(x_range, x, x_proj, arena);
        std::copy(x_proj.begin(), x_proj.end(), x.begin());
        constraints::apply_box(x, min_val, max_val);
    }
}

/// Snodo 3: Helper Scaled ADMM (Alternating Direction Method of Multipliers)
/// Risolve min_x I_{Ax=y}(x) + I_{[min,max]}(z) s.t. x = z tramite duale scalato u = lambda / rho.
inline void apply_admm(
    const LinearOperator& op,
    std::span<const float> y,
    std::span<float> x,
    MemoryArena& arena,
    float min_val,
    float max_val,
    size_t max_iters = 5,
    float rho = 1.0f)
{
    if (!(rho > 0.0f && std::isfinite(rho))) {
        throw std::invalid_argument("apply_admm: rho must be finite and > 0.");
    }
    ArenaScope scope(arena);
    const size_t n = op.domain_dim();
    auto x_range = arena.allocate_span<float>(n, 64);
    auto z       = arena.allocate_span<float>(n, 64);
    auto u       = arena.allocate_span<float>(n, 64);
    auto v       = arena.allocate_span<float>(n, 64);

    op.pinv(y, x_range, arena);
    std::copy(x.begin(), x.end(), z.begin());
    constraints::apply_box(z, min_val, max_val);
    std::fill(u.begin(), u.end(), 0.0f);

    for (size_t iter = 0; iter < max_iters; ++iter) {
        // x-update: proiezione nel sottospazio affine Ax = y di (z - u)
        detail::vec_sub_avx2(z.data(), u.data(), v.data(), n);
        op.compose_range_nullspace(x_range, v, x, arena);

        // z-update & scaled dual Lagrange multiplier u-update (u <- u + (x - z))
        detail::admm_z_u_update_avx2(x.data(), z.data(), u.data(), n, min_val, max_val);
    }
}

/// Snodo 4: Helper POCS con scatola di tolleranza L_inf ||Ax - y||_inf <= half_width
inline void apply_pocs_linf_box(
    const LinearOperator& op,
    std::span<const float> y_center,
    float half_width,
    std::span<float> x,
    MemoryArena& arena,
    float min_val,
    float max_val,
    size_t max_iters = 8)
{
    ArenaScope scope(arena);
    const size_t n = op.domain_dim();
    auto x_proj = arena.allocate_span<float>(n, 64);

    for (size_t iter = 0; iter < max_iters; ++iter) {
        op.project_linf_box(x, y_center, half_width, x_proj, arena);
        std::copy(x_proj.begin(), x_proj.end(), x.begin());
        constraints::apply_box(x, min_val, max_val);
    }
    // Proiezione finale sulla scatola di tolleranza per garantire ||Ax - y||_inf <= Delta/2
    op.project_linf_box(x, y_center, half_width, x_proj, arena);
    std::copy(x_proj.begin(), x_proj.end(), x.begin());
}

/// Snodo 4: Helper POCS per 1-Bit CS (sign consistency + box)
inline void apply_pocs_1bit(
    const LinearOperator& op,
    std::span<const float> y_signs,
    float margin,
    std::span<float> x,
    MemoryArena& arena,
    float min_val,
    float max_val,
    size_t max_iters = 10)
{
    ArenaScope scope(arena);
    const size_t n = op.domain_dim();
    auto x_proj = arena.allocate_span<float>(n, 64);

    for (size_t iter = 0; iter < max_iters; ++iter) {
        op.project_1bit_sign(x, y_signs, margin, x_proj, arena);
        std::copy(x_proj.begin(), x_proj.end(), x.begin());
        constraints::apply_box(x, min_val, max_val);
    }
    op.project_1bit_sign(x, y_signs, margin, x_proj, arena);
    std::copy(x_proj.begin(), x_proj.end(), x.begin());
}

inline QuantMode extract_quant_mode(uint8_t flags) noexcept {
    if (flags & QUANT_1BIT) return QuantMode::OneBit;
    if (flags & QUANT_INT4) return QuantMode::Int4;
    if (flags & QUANT_INT8) return QuantMode::Int8;
    return QuantMode::None;
}

/// Safe 3D and 2D Hilbert space-filling curve fold/unfold (eliminates 3D buffer overrun on 2D/1D blocks)
inline void fold_hilbert_nd(std::span<const float> in, std::span<float> out, uint16_t grid_dim) {
    const size_t n = in.size();
    if (out.size() < n) {
        throw std::invalid_argument("fold_hilbert_nd: output span smaller than input.");
    }
    if (n == 0) return;

    auto is_pow2 = [](size_t v) noexcept -> bool {
        return v >= 2u && (v & (v - 1u)) == 0u;
    };
    auto log2_exact = [](size_t v) noexcept -> uint32_t {
        uint32_t b = 0;
        while ((size_t{1} << b) < v) ++b;
        return b;
    };

    if (is_pow2(grid_dim)) {
        const uint32_t bits = log2_exact(grid_dim);
        const size_t g = static_cast<size_t>(grid_dim);
        if (bits <= 10u && n == g * g * g) {
            if (bits >= 2u) {
                hilbert3d_fold_tiled_avx2(in.data(), out.data(), bits);
            } else {
                hilbert3d_fold_scalar(in.data(), out.data(), bits);
            }
            return;
        }
        if (bits <= 16u && n == g * g) {
            for (uint32_t y = 0; y < grid_dim; ++y) {
                for (uint32_t x = 0; x < grid_dim; ++x) {
                    uint32_t d = hilbert2d_xy2d_lut(bits, x, y);
                    out[d] = in[static_cast<size_t>(y) * g + x];
                }
            }
            return;
        }
    }

    if ((n & (n - 1u)) == 0u) {
        const uint32_t total_bits = log2_exact(n);
        if (total_bits >= 3u && (total_bits % 3u == 0u) && (total_bits / 3u) <= 10u) {
            const uint32_t b3 = total_bits / 3u;
            if (b3 >= 2u) {
                hilbert3d_fold_tiled_avx2(in.data(), out.data(), b3);
            } else {
                hilbert3d_fold_scalar(in.data(), out.data(), b3);
            }
            return;
        }
        if (total_bits >= 2u && (total_bits % 2u == 0u) && (total_bits / 2u) <= 16u) {
            const uint32_t b2 = total_bits / 2u;
            const uint32_t side = 1u << b2;
            for (uint32_t y = 0; y < side; ++y) {
                for (uint32_t x = 0; x < side; ++x) {
                    uint32_t d = hilbert2d_xy2d_lut(b2, x, y);
                    out[d] = in[static_cast<size_t>(y) * side + x];
                }
            }
            return;
        }
    }

    if (in.data() != out.data()) {
        std::memcpy(out.data(), in.data(), n * sizeof(float));
    }
}

inline void unfold_hilbert_nd(std::span<const float> in, std::span<float> out, uint16_t grid_dim) {
    const size_t n = in.size();
    if (out.size() < n) {
        throw std::invalid_argument("unfold_hilbert_nd: output span smaller than input.");
    }
    if (n == 0) return;

    auto is_pow2 = [](size_t v) noexcept -> bool {
        return v >= 2u && (v & (v - 1u)) == 0u;
    };
    auto log2_exact = [](size_t v) noexcept -> uint32_t {
        uint32_t b = 0;
        while ((size_t{1} << b) < v) ++b;
        return b;
    };

    if (is_pow2(grid_dim)) {
        const uint32_t bits = log2_exact(grid_dim);
        const size_t g = static_cast<size_t>(grid_dim);
        if (bits <= 10u && n == g * g * g) {
            if (bits >= 2u) {
                hilbert3d_unfold_tiled_avx2(in.data(), out.data(), bits);
            } else {
                hilbert3d_unfold_scalar(in.data(), out.data(), bits);
            }
            return;
        }
        if (bits <= 16u && n == g * g) {
            for (uint32_t y = 0; y < grid_dim; ++y) {
                for (uint32_t x = 0; x < grid_dim; ++x) {
                    uint32_t d = hilbert2d_xy2d_lut(bits, x, y);
                    out[static_cast<size_t>(y) * g + x] = in[d];
                }
            }
            return;
        }
    }

    if ((n & (n - 1u)) == 0u) {
        const uint32_t total_bits = log2_exact(n);
        if (total_bits >= 3u && (total_bits % 3u == 0u) && (total_bits / 3u) <= 10u) {
            const uint32_t b3 = total_bits / 3u;
            if (b3 >= 2u) {
                hilbert3d_unfold_tiled_avx2(in.data(), out.data(), b3);
            } else {
                hilbert3d_unfold_scalar(in.data(), out.data(), b3);
            }
            return;
        }
        if (total_bits >= 2u && (total_bits % 2u == 0u) && (total_bits / 2u) <= 16u) {
            const uint32_t b2 = total_bits / 2u;
            const uint32_t side = 1u << b2;
            for (uint32_t y = 0; y < side; ++y) {
                for (uint32_t x = 0; x < side; ++x) {
                    uint32_t d = hilbert2d_xy2d_lut(b2, x, y);
                    out[static_cast<size_t>(y) * side + x] = in[d];
                }
            }
            return;
        }
    }

    if (in.data() != out.data()) {
        std::memcpy(out.data(), in.data(), n * sizeof(float));
    }
}

/// Codificatore di compressione adattiva
struct AdaptiveCompressionEncoder {
    static void encode(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena);

private:
    static void pack_measurements(std::span<const float> y_float, QuantMode qmode, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena);

    template <typename OpType, bool HasHilbert>
    static void encode_pipeline(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena);
};

/// Decodificatore di compressione adattiva
struct AdaptiveCompressionDecoder {
    static void decode(
        const ::CompressedPacketHeader& header,
        std::span<const uint8_t> payload,
        std::span<float> out_reconstructed,
        MemoryArena& arena,
        float box_min = 0.0f,
        float box_max = 1.0f,
        const ConstrainedSolver* neural_solver = nullptr);

private:
    static void unpack_measurements(const ::CompressedPacketHeader& header, std::span<const uint8_t> payload, std::span<float> y_float, QuantMode qmode, float& out_tol);

    template <typename OpType, bool HasHilbert, bool HasPocs>
    static void decode_pipeline(
        const ::CompressedPacketHeader& header,
        std::span<const uint8_t> payload,
        std::span<float> out_reconstructed,
        MemoryArena& arena,
        float box_min = 0.0f,
        float box_max = 1.0f,
        const ConstrainedSolver* neural_solver = nullptr);
};

inline void AdaptiveCompressionEncoder::pack_measurements(
    std::span<const float> y_float,
    QuantMode qmode,
    ::CompressedPacketHeader& header,
    std::vector<uint8_t>& out_payload,
    MemoryArena& arena)
{
    ArenaScope scope(arena);
    const size_t m = y_float.size();
    float scale = 1.0f, offset = 0.0f, half_width = 0.0f;

    if (qmode == QuantMode::Int8) {
        auto y_int8 = arena.allocate_span<int8_t>(m, 64);
        quantize_to_int8(y_float, y_int8, scale, offset);
        half_width = 0.5f * scale;
        if (m > 0) {
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(y_int8.data());
            out_payload.insert(out_payload.end(), bytes, bytes + m);
        }
    } else if (qmode == QuantMode::Int4) {
        const size_t nbytes = int4_packed_bytes(m);
        auto y_packed = arena.allocate_span<uint8_t>(nbytes, 64);
        quantize_to_int4(y_float, y_packed, scale, half_width);
        out_payload.insert(out_payload.end(), y_packed.begin(), y_packed.end());
    } else if (qmode == QuantMode::OneBit) {
        const size_t nbytes = onebit_packed_bytes(m);
        auto y_packed = arena.allocate_span<uint8_t>(nbytes, 64);
        quantize_to_1bit(y_float, y_packed, scale, half_width);
        out_payload.insert(out_payload.end(), y_packed.begin(), y_packed.end());
    } else {
        if (m > 0) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(y_float.data());
            out_payload.insert(out_payload.end(), ptr, ptr + (m * sizeof(float)));
        }
    }

    std::memcpy(&header.quant_scale, &scale, sizeof(float));
    std::memcpy(&header.quant_offset, &offset, sizeof(float));
    std::memcpy(&header.tolerance_half_width, &half_width, sizeof(float));
}

inline void AdaptiveCompressionDecoder::unpack_measurements(
    const ::CompressedPacketHeader& header,
    std::span<const uint8_t> payload,
    std::span<float> y_float,
    QuantMode qmode,
    float& out_tol)
{
    float scale = 1.0f, offset = 0.0f;
    std::memcpy(&scale, &header.quant_scale, sizeof(float));
    std::memcpy(&offset, &header.quant_offset, sizeof(float));
    std::memcpy(&out_tol, &header.tolerance_half_width, sizeof(float));
    if (!std::isfinite(scale) || !std::isfinite(offset) || !std::isfinite(out_tol) ||
        scale < 0.0f || out_tol < 0.0f) {
        throw std::runtime_error("AdaptiveCompressionDecoder: invalid quantization metadata in HYPR header.");
    }

    const size_t m = y_float.size();
    if (qmode == QuantMode::Int8) {
        if (payload.size() < m) {
            throw std::runtime_error("AdaptiveCompressionDecoder: truncated INT8 payload.");
        }
        const int8_t* q_ptr = reinterpret_cast<const int8_t*>(payload.data());
        dequantize_from_int8(std::span<const int8_t>(q_ptr, m), y_float, scale, offset);
    } else if (qmode == QuantMode::Int4) {
        if (payload.size() < int4_packed_bytes(m)) {
            throw std::runtime_error("AdaptiveCompressionDecoder: truncated INT4 payload.");
        }
        dequantize_from_int4(payload, y_float, scale);
    } else if (qmode == QuantMode::OneBit) {
        if (payload.size() < onebit_packed_bytes(m)) {
            throw std::runtime_error("AdaptiveCompressionDecoder: truncated 1-bit payload.");
        }
        dequantize_from_1bit(payload, y_float, scale);
    } else {
        if (m > SIZE_MAX / sizeof(float) || payload.size() < m * sizeof(float)) {
            throw std::runtime_error("AdaptiveCompressionDecoder: truncated FP32 payload.");
        }
        if (m > 0) {
            std::memcpy(y_float.data(), payload.data(), m * sizeof(float));
        }
    }
}

inline void AdaptiveCompressionEncoder::encode(
    std::span<const float> input,
    ::CompressedPacketHeader& header,
    std::vector<uint8_t>& out_payload,
    MemoryArena& arena)
{
    if (header.flags & OPERATOR_RADON) {
        encode_pipeline<RadonOperator, false>(input, header, out_payload, arena);
    } else if (header.flags & (OPERATOR_CS_HADAMARD | OPERATOR_HILBERT)) {
        if (header.flags & OPERATOR_HILBERT) {
            encode_pipeline<SRHTOperator, true>(input, header, out_payload, arena);
        } else {
            encode_pipeline<SRHTOperator, false>(input, header, out_payload, arena);
        }
    } else {
        header.original_size = static_cast<uint32_t>(input.size());
        header.compressed_measurements = static_cast<uint32_t>(input.size());
        pack_measurements(input, extract_quant_mode(header.flags), header, out_payload, arena);
    }
}

template <typename OpType, bool HasHilbert>
inline void AdaptiveCompressionEncoder::encode_pipeline(
    std::span<const float> input,
    ::CompressedPacketHeader& header,
    std::vector<uint8_t>& out_payload,
    MemoryArena& arena)
{
    ArenaScope scope(arena);
    const QuantMode qmode = extract_quant_mode(header.flags);
    std::span<const float> x_in = input;

    if constexpr (HasHilbert) {
        auto hilbert_buf = arena.allocate_span<float>(input.size(), 64);
        fold_hilbert_nd(input, hilbert_buf, header.grid_dim);
        x_in = hilbert_buf;
    }

    if constexpr (std::is_same_v<OpType, SRHTOperator>) {
        const size_t n = input.size();
        const size_t m = (header.compressed_measurements > 0)
            ? static_cast<size_t>(header.compressed_measurements)
            : n;
        const uint64_t seed = header.rademacher_seed
            ? static_cast<uint64_t>(header.rademacher_seed)
            : 0xCAFEBABE12345678ULL;
        SRHTOperator op(n, m, seed, true);
        header.original_size = static_cast<uint32_t>(n);
        header.compressed_measurements = static_cast<uint32_t>(m);

        auto y_float = arena.allocate_span<float>(m, 64);
        op.forward(x_in, y_float, arena);
        pack_measurements(y_float, qmode, header, out_payload, arena);
    } else if constexpr (std::is_same_v<OpType, RadonOperator>) {
        const size_t img_dim = header.grid_dim;
        if (img_dim == 0) {
            throw std::invalid_argument("AdaptiveCompressionEncoder: Radon requires grid_dim > 0.");
        }
        const size_t slice_elems = img_dim * img_dim;
        if (input.size() < slice_elems || (input.size() % slice_elems) != 0) {
            throw std::invalid_argument("AdaptiveCompressionEncoder: input size must be a positive multiple of grid_dim^2 for Radon.");
        }
        const size_t num_slices = input.size() / slice_elems;
        const size_t num_angles = 8;
        const size_t target_per_slice = (header.compressed_measurements > 0)
            ? (static_cast<size_t>(header.compressed_measurements) / num_slices)
            : (num_angles * img_dim);
        const size_t num_rays = std::max<size_t>(1, target_per_slice / num_angles);

        RadonOperator op(img_dim, num_angles, num_rays, 64, arena);
        const size_t total_m = num_slices * op.range_dim();
        header.original_size = static_cast<uint32_t>(input.size());
        header.compressed_measurements = static_cast<uint32_t>(total_m);

        auto y_all = arena.allocate_span<float>(total_m, 64);
        for (size_t s = 0; s < num_slices; ++s) {
            op.forward(
                x_in.subspan(s * slice_elems, slice_elems),
                y_all.subspan(s * op.range_dim(), op.range_dim()),
                arena);
        }
        pack_measurements(y_all, qmode, header, out_payload, arena);
    }
}

inline void AdaptiveCompressionDecoder::decode(
    const ::CompressedPacketHeader& header,
    std::span<const uint8_t> payload,
    std::span<float> out_reconstructed,
    MemoryArena& arena,
    float box_min,
    float box_max,
    const ConstrainedSolver* neural_solver)
{
    const bool has_pocs = (header.flags & CONSTRAINT_POCS) != 0;
    const bool has_hilbert = (header.flags & OPERATOR_HILBERT) != 0;

    if (header.flags & OPERATOR_RADON) {
        if (has_pocs) decode_pipeline<RadonOperator, false, true>(header, payload, out_reconstructed, arena, box_min, box_max, neural_solver);
        else          decode_pipeline<RadonOperator, false, false>(header, payload, out_reconstructed, arena, box_min, box_max, neural_solver);
    } else if (header.flags & (OPERATOR_CS_HADAMARD | OPERATOR_HILBERT)) {
        if (has_hilbert) {
            if (has_pocs) decode_pipeline<SRHTOperator, true, true>(header, payload, out_reconstructed, arena, box_min, box_max, neural_solver);
            else          decode_pipeline<SRHTOperator, true, false>(header, payload, out_reconstructed, arena, box_min, box_max, neural_solver);
        } else {
            if (has_pocs) decode_pipeline<SRHTOperator, false, true>(header, payload, out_reconstructed, arena, box_min, box_max, neural_solver);
            else          decode_pipeline<SRHTOperator, false, false>(header, payload, out_reconstructed, arena, box_min, box_max, neural_solver);
        }
    } else {
        const size_t n = header.original_size ? static_cast<size_t>(header.original_size) : out_reconstructed.size();
        if (out_reconstructed.size() < n) {
            throw std::invalid_argument("AdaptiveCompressionDecoder: output buffer smaller than original_size.");
        }
        auto out_sub = out_reconstructed.subspan(0, n);
        float tol = 0.0f;
        unpack_measurements(header, payload, out_sub, extract_quant_mode(header.flags), tol);
        if (has_pocs) {
            constraints::apply_box(out_sub, box_min, box_max);
        }
    }
}

template <typename OpType, bool HasHilbert, bool HasPocs>
inline void AdaptiveCompressionDecoder::decode_pipeline(
    const ::CompressedPacketHeader& header,
    std::span<const uint8_t> payload,
    std::span<float> out_reconstructed,
    MemoryArena& arena,
    float box_min,
    float box_max,
    const ConstrainedSolver* neural_solver)
{
    ArenaScope scope(arena);
    const QuantMode qmode = extract_quant_mode(header.flags);
    const size_t n = header.original_size ? static_cast<size_t>(header.original_size) : out_reconstructed.size();
    if (out_reconstructed.size() < n) {
        throw std::invalid_argument("AdaptiveCompressionDecoder: out_reconstructed smaller than original_size.");
    }
    const size_t m = header.compressed_measurements ? static_cast<size_t>(header.compressed_measurements) : n;
    auto y_float = arena.allocate_span<float>(m, 64);
    float tol_half_width = 0.0f;
    unpack_measurements(header, payload, y_float, qmode, tol_half_width);

    auto apply_measurement_refinement = [&](const LinearOperator& op, std::span<const float> y_m, std::span<float> x_rec) {
        if (qmode == QuantMode::Int4 && tol_half_width > 0.0f) {
            if constexpr (HasPocs) {
                apply_pocs_linf_box(op, y_m, tol_half_width, x_rec, arena, box_min, box_max);
            } else {
                auto tmp = arena.allocate_span<float>(op.domain_dim(), 64);
                op.project_linf_box(x_rec, y_m, tol_half_width, tmp, arena);
                std::copy(tmp.begin(), tmp.end(), x_rec.begin());
            }
        } else if (qmode == QuantMode::OneBit) {
            if constexpr (HasPocs) {
                apply_pocs_1bit(op, y_m, tol_half_width, x_rec, arena, box_min, box_max);
            } else {
                auto tmp = arena.allocate_span<float>(op.domain_dim(), 64);
                op.project_1bit_sign(x_rec, y_m, tol_half_width, tmp, arena);
                std::copy(tmp.begin(), tmp.end(), x_rec.begin());
            }
        } else {
            if constexpr (HasPocs) {
                apply_pocs(op, y_m, x_rec, arena, box_min, box_max);
            }
        }
    };

    auto try_solve_neural = [&](const OpType& op, std::span<const float> y_m, std::span<float> x_rec) -> bool {
        if (!neural_solver || neural_solver->weights().empty()) {
            return false;
        }
        const size_t dom_n = op.domain_dim();
        size_t side = 0;
        if (neural_solver->weights().is_2d()) {
            side = static_cast<size_t>(std::llround(std::sqrt(static_cast<double>(dom_n))));
            if (side == 0 || side * side != dom_n) {
                return false;
            }
        }

        ConstrainedSolver::Config cfg{};
        cfg.use_box_constraint = HasPocs;
        cfg.box_min = box_min;
        cfg.box_max = box_max;
        cfg.enforce_final_nullspace = true;
        cfg.one_bit_mode = (qmode == QuantMode::OneBit);
        cfg.measurement_tolerance = (qmode == QuantMode::Int4 || qmode == QuantMode::OneBit) ? tol_half_width : 0.0f;
        cfg.use_admm = (HasPocs && neural_solver->weights().in_channels() == 2u);
        if (neural_solver->weights().is_2d()) {
            cfg.spatial_height = side;
            cfg.spatial_width = side;
        }
        neural_solver->solve_static(op, y_m, x_rec, arena, cfg);
        return true;
    };

    if constexpr (std::is_same_v<OpType, SRHTOperator>) {
        const uint64_t seed = header.rademacher_seed
            ? static_cast<uint64_t>(header.rademacher_seed)
            : 0xCAFEBABE12345678ULL;
        SRHTOperator op(n, m, seed, true);
        auto x_rec = arena.allocate_span<float>(n, 64);

        if (!try_solve_neural(op, y_float, x_rec)) {
            op.pinv(y_float, x_rec, arena);
            apply_measurement_refinement(op, y_float, x_rec);
        }

        if constexpr (HasHilbert) {
            unfold_hilbert_nd(x_rec, out_reconstructed.subspan(0, n), header.grid_dim);
        } else {
            std::copy(x_rec.begin(), x_rec.end(), out_reconstructed.begin());
        }
    } else if constexpr (std::is_same_v<OpType, RadonOperator>) {
        const size_t img_dim = header.grid_dim;
        if (img_dim == 0) {
            throw std::invalid_argument("AdaptiveCompressionDecoder: Radon requires grid_dim > 0.");
        }
        const size_t slice_elems = img_dim * img_dim;
        if (n < slice_elems || (n % slice_elems) != 0) {
            throw std::invalid_argument("AdaptiveCompressionDecoder: original_size must be a positive multiple of grid_dim^2 for Radon.");
        }
        const size_t num_slices = n / slice_elems;
        if (m == 0 || (m % num_slices) != 0) {
            throw std::invalid_argument("AdaptiveCompressionDecoder: compressed_measurements mismatch for Radon slices.");
        }
        const size_t num_angles = 8;
        const size_t m_per_slice = m / num_slices;
        if (m_per_slice == 0 || (m_per_slice % num_angles) != 0) {
            throw std::invalid_argument("AdaptiveCompressionDecoder: Radon slice measurements not divisible by num_angles.");
        }
        const size_t num_rays = m_per_slice / num_angles;

        RadonOperator op(img_dim, num_angles, num_rays, 64, arena);
        auto x_slice = arena.allocate_span<float>(op.domain_dim(), 64);

        for (size_t s = 0; s < num_slices; ++s) {
            auto y_slice = y_float.subspan(s * op.range_dim(), op.range_dim());
            if (!try_solve_neural(op, y_slice, x_slice)) {
                if ((header.flags & RECON_CG) != 0 || num_rays != img_dim) {
                    op.pinv(y_slice, x_slice, arena);
                } else {
                    op.fbp(y_slice, x_slice, arena);
                }
                apply_measurement_refinement(op, y_slice, x_slice);
            }
            std::copy(x_slice.begin(), x_slice.end(), out_reconstructed.begin() + s * slice_elems);
        }
    }
}

} // namespace nn
