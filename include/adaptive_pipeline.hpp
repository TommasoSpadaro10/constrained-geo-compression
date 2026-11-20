#pragma once

#include <span>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <type_traits>

#include "memory_arena.hpp"
#include "implicit_operators.hpp"
#include "analytical_router.hpp"
#include "router_kernels.h"
#include "space_filling_kernels.h"

namespace nn {

using PacketHeader = ::CompressedPacketHeader;

/// Quantizzazione scalare int8 simmetrica
inline void quantize_to_int8(std::span<const float> in, std::span<int8_t> out, float& out_scale, float& out_offset) {
    float max_abs = 0.0f;
    for (float v : in) {
        max_abs = std::max(max_abs, std::abs(v));
    }
    
    out_scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
    out_offset = 0.0f;
    
    for (size_t i = 0; i < in.size(); ++i) {
        float quantized = in[i] / out_scale;
        int32_t clamped = static_cast<int32_t>(quantized);
        clamped = std::max(-128, std::min(127, clamped));
        out[i] = static_cast<int8_t>(clamped);
    }
}

/// Dequantizzazione scalare int8 simmetrica
inline void dequantize_from_int8(std::span<const int8_t> in, std::span<float> out, float scale, float offset) {
    for (size_t i = 0; i < in.size(); ++i) {
        out[i] = static_cast<float>(in[i]) * scale + offset;
    }
}

/// Helper POCS (Projections Onto Convex Sets)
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
    
    // Inizializza x_range = A^+ * y
    op.pinv(y, x_range, arena);

    for (size_t iter = 0; iter < max_iters; ++iter) {
        // a) Proiezione Range-NullSpace: x = x_range + (I - A^+ A) x
        op.compose_range_nullspace(x_range, x, x_proj, arena);
        std::copy(x_proj.begin(), x_proj.end(), x.begin());
        // b) Vincolo fisico Box
        constraints::apply_box(x, min_val, max_val);
    }
}

/// Codificatore di compressione adattiva
struct AdaptiveCompressionEncoder {
    static void encode(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena);
    
private:
    template <typename OpType, bool HasHilbert, bool HasQuant>
    static void encode_pipeline(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena);
};

/// Decodificatore di compressione adattiva
struct AdaptiveCompressionDecoder {
    static void decode(const ::CompressedPacketHeader& header, std::span<const uint8_t> payload, std::span<float> out_reconstructed, MemoryArena& arena, float box_min = 0.0f, float box_max = 1.0f);

private:
    template <typename OpType, bool HasHilbert, bool HasPocs, bool HasQuant>
    static void decode_pipeline(const ::CompressedPacketHeader& header, std::span<const uint8_t> payload, std::span<float> out_reconstructed, MemoryArena& arena, float box_min = 0.0f, float box_max = 1.0f);
};

// Implementazione inline dei metodi di AdaptiveCompressionEncoder
inline void AdaptiveCompressionEncoder::encode(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena) {
    if (header.flags & OPERATOR_RADON) {
        if (header.flags & QUANT_INT8) {
            encode_pipeline<RadonOperator, false, true>(input, header, out_payload, arena);
        } else {
            encode_pipeline<RadonOperator, false, false>(input, header, out_payload, arena);
        }
    } else if (header.flags & OPERATOR_HILBERT) {
        if (header.flags & QUANT_INT8) {
            encode_pipeline<SRHTOperator, true, true>(input, header, out_payload, arena);
        } else {
            encode_pipeline<SRHTOperator, true, false>(input, header, out_payload, arena);
        }
    } else if (header.flags & OPERATOR_CS_HADAMARD) {
        if (header.flags & QUANT_INT8) {
            encode_pipeline<SRHTOperator, false, true>(input, header, out_payload, arena);
        } else {
            encode_pipeline<SRHTOperator, false, false>(input, header, out_payload, arena);
        }
    } else {
        if (header.flags & QUANT_INT8) {
            std::vector<int8_t> quantized(input.size());
            float scale = 1.0f, offset = 0.0f;
            quantize_to_int8(input, quantized, scale, offset);
            std::memcpy(&header.quant_scale, &scale, sizeof(float));
            std::memcpy(&header.quant_offset, &offset, sizeof(float));
            out_payload.insert(out_payload.end(), quantized.begin(), quantized.end());
        } else {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(input.data());
            out_payload.insert(out_payload.end(), ptr, ptr + (input.size() * sizeof(float)));
        }
    }
}

template <typename OpType, bool HasHilbert, bool HasQuant>
inline void AdaptiveCompressionEncoder::encode_pipeline(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena) {
    ArenaScope scope(arena);
    std::span<const float> x_in = input;
    if constexpr (HasHilbert) {
        uint32_t bits = 0;
        while ((1u << bits) < header.grid_dim) ++bits;
        auto hilbert_buf = arena.allocate_span<float>(input.size(), 64);
        hilbert3d_fold_scalar(input.data(), hilbert_buf.data(), bits);
        x_in = hilbert_buf;
    }

    if constexpr (std::is_same_v<OpType, SRHTOperator>) {
        const size_t n = input.size();
        const size_t m = header.compressed_measurements;
        const uint64_t seed = header.rademacher_seed ? header.rademacher_seed : 0xCAFEBABE12345678ULL;
        SRHTOperator op(n, m, seed, true);
        auto y_float = arena.allocate_span<float>(m, 64);
        op.forward(x_in, y_float, arena);

        if constexpr (HasQuant) {
            std::vector<int8_t> y_int8(m);
            float scale = 1.0f, offset = 0.0f;
            quantize_to_int8(y_float, y_int8, scale, offset);
            std::memcpy(&header.quant_scale, &scale, sizeof(float));
            std::memcpy(&header.quant_offset, &offset, sizeof(float));
            out_payload.insert(out_payload.end(), y_int8.begin(), y_int8.end());
        } else {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(y_float.data());
            out_payload.insert(out_payload.end(), ptr, ptr + (m * sizeof(float)));
        }
    } else if constexpr (std::is_same_v<OpType, RadonOperator>) {
        const size_t img_dim = header.grid_dim;
        const size_t num_angles = 8;
        const size_t num_rays = (header.compressed_measurements > 0) ? (header.compressed_measurements / num_angles) : img_dim;
        RadonOperator op(img_dim, num_angles, num_rays, 64);
        auto y_float = arena.allocate_span<float>(op.range_dim(), 64);
        op.forward(x_in, y_float, arena);

        if constexpr (HasQuant) {
            std::vector<int8_t> y_int8(op.range_dim());
            float scale = 1.0f, offset = 0.0f;
            quantize_to_int8(y_float, y_int8, scale, offset);
            std::memcpy(&header.quant_scale, &scale, sizeof(float));
            std::memcpy(&header.quant_offset, &offset, sizeof(float));
            out_payload.insert(out_payload.end(), y_int8.begin(), y_int8.end());
        } else {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(y_float.data());
            out_payload.insert(out_payload.end(), ptr, ptr + (op.range_dim() * sizeof(float)));
        }
    }
}

// Implementazione inline dei metodi di AdaptiveCompressionDecoder
inline void AdaptiveCompressionDecoder::decode(
    const ::CompressedPacketHeader& header,
    std::span<const uint8_t> payload,
    std::span<float> out_reconstructed,
    MemoryArena& arena,
    float box_min,
    float box_max)
{
    const bool has_pocs = (header.flags & CONSTRAINT_POCS) != 0;
    const bool has_quant = (header.flags & QUANT_INT8) != 0;
    const bool has_hilbert = (header.flags & OPERATOR_HILBERT) != 0;

    if (header.flags & OPERATOR_RADON) {
        if (has_pocs) {
            if (has_quant) decode_pipeline<RadonOperator, false, true, true>(header, payload, out_reconstructed, arena, box_min, box_max);
            else decode_pipeline<RadonOperator, false, true, false>(header, payload, out_reconstructed, arena, box_min, box_max);
        } else {
            if (has_quant) decode_pipeline<RadonOperator, false, false, true>(header, payload, out_reconstructed, arena, box_min, box_max);
            else decode_pipeline<RadonOperator, false, false, false>(header, payload, out_reconstructed, arena, box_min, box_max);
        }
    } else if (header.flags & OPERATOR_CS_HADAMARD) {
        if (has_hilbert) {
            if (has_pocs) {
                if (has_quant) decode_pipeline<SRHTOperator, true, true, true>(header, payload, out_reconstructed, arena, box_min, box_max);
                else decode_pipeline<SRHTOperator, true, true, false>(header, payload, out_reconstructed, arena, box_min, box_max);
            } else {
                if (has_quant) decode_pipeline<SRHTOperator, true, false, true>(header, payload, out_reconstructed, arena, box_min, box_max);
                else decode_pipeline<SRHTOperator, true, false, false>(header, payload, out_reconstructed, arena, box_min, box_max);
            }
        } else {
            if (has_pocs) {
                if (has_quant) decode_pipeline<SRHTOperator, false, true, true>(header, payload, out_reconstructed, arena, box_min, box_max);
                else decode_pipeline<SRHTOperator, false, true, false>(header, payload, out_reconstructed, arena, box_min, box_max);
            } else {
                if (has_quant) decode_pipeline<SRHTOperator, false, false, true>(header, payload, out_reconstructed, arena, box_min, box_max);
                else decode_pipeline<SRHTOperator, false, false, false>(header, payload, out_reconstructed, arena, box_min, box_max);
            }
        }
    } else {
        if (has_quant) {
            float scale = 1.0f, offset = 0.0f;
            std::memcpy(&scale, &header.quant_scale, sizeof(float));
            std::memcpy(&offset, &header.quant_offset, sizeof(float));
            const int8_t* q_ptr = reinterpret_cast<const int8_t*>(payload.data());
            const size_t count = std::min(payload.size(), out_reconstructed.size());
            dequantize_from_int8(std::span<const int8_t>(q_ptr, count), out_reconstructed.subspan(0, count), scale, offset);
        } else {
            const float* f_ptr = reinterpret_cast<const float*>(payload.data());
            const size_t count = std::min(payload.size() / sizeof(float), out_reconstructed.size());
            std::copy(f_ptr, f_ptr + count, out_reconstructed.begin());
        }
        if (has_pocs) {
            constraints::apply_box(out_reconstructed, box_min, box_max);
        }
    }
}

template <typename OpType, bool HasHilbert, bool HasPocs, bool HasQuant>
inline void AdaptiveCompressionDecoder::decode_pipeline(
    const ::CompressedPacketHeader& header,
    std::span<const uint8_t> payload,
    std::span<float> out_reconstructed,
    MemoryArena& arena,
    float box_min,
    float box_max)
{
    ArenaScope scope(arena);
    const size_t m = header.compressed_measurements;
    auto y_float = arena.allocate_span<float>(m, 64);

    if constexpr (HasQuant) {
        float scale = 1.0f, offset = 0.0f;
        std::memcpy(&scale, &header.quant_scale, sizeof(float));
        std::memcpy(&offset, &header.quant_offset, sizeof(float));
        const int8_t* q_ptr = reinterpret_cast<const int8_t*>(payload.data());
        dequantize_from_int8(std::span<const int8_t>(q_ptr, m), y_float, scale, offset);
    } else {
        const float* f_ptr = reinterpret_cast<const float*>(payload.data());
        std::copy(f_ptr, f_ptr + m, y_float.begin());
    }

    if constexpr (std::is_same_v<OpType, SRHTOperator>) {
        const size_t n = header.original_size ? header.original_size : out_reconstructed.size();
        const uint64_t seed = header.rademacher_seed ? header.rademacher_seed : 0xCAFEBABE12345678ULL;
        SRHTOperator op(n, m, seed, true);
        auto x_rec = arena.allocate_span<float>(n, 64);
        op.pinv(y_float, x_rec, arena);

        if constexpr (HasPocs) {
            apply_pocs(op, y_float, x_rec, arena, box_min, box_max);
        }

        if constexpr (HasHilbert) {
            uint32_t bits = 0;
            while ((1u << bits) < header.grid_dim) ++bits;
            hilbert3d_unfold_scalar(x_rec.data(), out_reconstructed.data(), bits);
        } else {
            std::copy(x_rec.begin(), x_rec.end(), out_reconstructed.begin());
        }
    } else if constexpr (std::is_same_v<OpType, RadonOperator>) {
        const size_t img_dim = header.grid_dim;
        const size_t num_angles = 8;
        const size_t num_rays = (header.compressed_measurements > 0) ? (header.compressed_measurements / num_angles) : img_dim;
        RadonOperator op(img_dim, num_angles, num_rays, 64);
        auto x_rec = arena.allocate_span<float>(op.domain_dim(), 64);
        op.pinv(y_float, x_rec, arena);

        if constexpr (HasPocs) {
            apply_pocs(op, y_float, x_rec, arena, box_min, box_max);
        }

        std::copy(x_rec.begin(), x_rec.end(), out_reconstructed.begin());
    }
}

} // namespace nn
