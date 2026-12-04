#pragma once

#include <cstdint>
#include <cmath>
#include <span>
#include <vector>
#include "router_kernels.h"

namespace nn {
using ::CompressedPacketHeader;

// Magic number and version
constexpr uint32_t HYPR_MAGIC = 0x48595052; // ASCII 'HYPR'
constexpr uint8_t HYPR_VERSION = 1;

// Flags for CompressedPacketHeader.flags
constexpr uint8_t OPERATOR_HILBERT = 0x01;
constexpr uint8_t OPERATOR_CS_HADAMARD = 0x02;
constexpr uint8_t OPERATOR_RADON = 0x04;
constexpr uint8_t RECON_CG = 0x08; // If disabled: RECON_DIRECT
constexpr uint8_t CONSTRAINT_POCS = 0x10;
constexpr uint8_t QUANT_INT8 = 0x20;
constexpr uint8_t QUANT_INT4 = 0x40; // Packed 4-bit symmetric + L_inf box ||Ax - y||_inf <= Delta/2
constexpr uint8_t QUANT_1BIT = 0x80; // Packed 1-bit CS (sign(y)) + half-space sign consistency

struct AnalyticalRouter {
    // Inspect with explicit spatial dimensions (2D or 3D)
    static inline BlockAnalyticsMetrics inspect(std::span<const float> data, size_t dim_x, size_t dim_y, size_t dim_z) {
        BlockAnalyticsMetrics metrics{};
        kernel_autocorrelation_hurst_decision(data.data(), data.size(), &metrics);
        kernel_spectral_gini_decision(data.data(), data.size(), &metrics);
        kernel_structure_tensor_anisotropy_decision(data.data(), dim_x, dim_y, dim_z, &metrics);
        return metrics;
    }

    // Convenience overload: infer cubic 3D or square 2D grid from data.size()
    static inline BlockAnalyticsMetrics inspect(std::span<const float> data) {
        size_t n = data.size();
        size_t cbrt_n = static_cast<size_t>(std::llround(std::cbrt(static_cast<double>(n))));
        if (cbrt_n >= 3 && cbrt_n * cbrt_n * cbrt_n == n) {
            return inspect(data, cbrt_n, cbrt_n, cbrt_n);
        }
        size_t sqrt_n = static_cast<size_t>(std::llround(std::sqrt(static_cast<double>(n))));
        if (sqrt_n >= 3 && sqrt_n * sqrt_n == n) {
            return inspect(data, sqrt_n, sqrt_n, 1);
        }
        return inspect(data, n, 1, 1);
    }

    // Route block based on analytical metrics
    static inline CompressedPacketHeader route(std::span<const float> block, uint32_t grid_dim, float compression_ratio) {
        CompressedPacketHeader header{};
        header.magic = HYPR_MAGIC;
        header.version = HYPR_VERSION;
        header.flags = 0;
        header.grid_dim = static_cast<uint16_t>(grid_dim);
        header.original_size = static_cast<uint32_t>(block.size());
        header.compressed_measurements = static_cast<uint32_t>(block.size() * compression_ratio);
        header.rademacher_seed = 0;
        header.quant_scale = 0;
        header.quant_offset = 0;
        header.tolerance_half_width = 0;

        size_t dim_x = block.size(), dim_y = 1, dim_z = 1;
        if (grid_dim >= 3 && block.size() == static_cast<size_t>(grid_dim) * grid_dim * grid_dim) {
            dim_x = grid_dim; dim_y = grid_dim; dim_z = grid_dim;
        } else if (grid_dim >= 3 && block.size() == static_cast<size_t>(grid_dim) * grid_dim) {
            dim_x = grid_dim; dim_y = grid_dim; dim_z = 1;
        }
        BlockAnalyticsMetrics metrics = inspect(block, dim_x, dim_y, dim_z);

        // Mutually exclusive primary operator selection:
        // High directional anisotropy -> Radon (+ CG reconstruction)
        // Otherwise -> Compressive Sensing (Hadamard) + optional Hilbert folding for correlated fields
        if (metrics.structure_tensor_anisotropy > 0.65 && metrics.hurst_exponent < 0.75) {
            header.flags |= OPERATOR_RADON;
            header.flags |= RECON_CG;
        } else {
            if (metrics.spectral_gini > 0.45) {
                header.flags |= OPERATOR_CS_HADAMARD;
            }
            if (metrics.autocorrelation > 0.4 || metrics.hurst_exponent > 0.6) {
                header.flags |= OPERATOR_HILBERT;
                header.flags |= OPERATOR_CS_HADAMARD;
            }
            if (header.flags == 0) {
                header.flags |= OPERATOR_CS_HADAMARD;
            }
        }

        return header;
    }

    static inline void serialize_packet(const CompressedPacketHeader& header, std::span<const float> payload, std::vector<uint8_t>& out_bytes) {
        const uint8_t* header_bytes = reinterpret_cast<const uint8_t*>(&header);
        out_bytes.insert(out_bytes.end(), header_bytes, header_bytes + sizeof(CompressedPacketHeader));

        const uint8_t* payload_bytes = reinterpret_cast<const uint8_t*>(payload.data());
        out_bytes.insert(out_bytes.end(), payload_bytes, payload_bytes + (payload.size() * sizeof(float)));
    }

    static inline bool deserialize_header(std::span<const uint8_t> in_bytes, CompressedPacketHeader& out_header, size_t& payload_offset) {
        if (in_bytes.size() < sizeof(CompressedPacketHeader)) {
            return false;
        }
        std::copy(in_bytes.begin(), in_bytes.begin() + sizeof(CompressedPacketHeader), reinterpret_cast<uint8_t*>(&out_header));
        if (out_header.magic != HYPR_MAGIC) {
            return false;
        }
        payload_offset = sizeof(CompressedPacketHeader);
        return true;
    }
};

} // namespace nn
