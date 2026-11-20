#pragma once

#include <cstdint>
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

// AnalyticalRouter class
struct AnalyticalRouter {
    // Static method to inspect block and compute analytics metrics
    static inline BlockAnalyticsMetrics inspect(std::span<const float> data) {
        BlockAnalyticsMetrics metrics;
        kernel_autocorrelation_hurst_decision(data.data(), data.size(), &metrics);
        kernel_spectral_gini_decision(data.data(), data.size(), &metrics);
        kernel_structure_tensor_anisotropy_decision(data.data(), 1, 1, 1, &metrics);
        return metrics;
    }
    
    // Static method to route the block based on analytics
    static inline CompressedPacketHeader route(std::span<const float> block_3d, uint32_t grid_dim, float compression_ratio) {
        CompressedPacketHeader header;
        header.magic = HYPR_MAGIC;
        header.version = HYPR_VERSION;
        header.flags = 0;
        header.grid_dim = grid_dim;
        header.original_size = static_cast<uint32_t>(block_3d.size());
        header.compressed_measurements = static_cast<uint32_t>(block_3d.size() * compression_ratio);
        header.rademacher_seed = 0;
        header.quant_scale = 0;
        header.quant_offset = 0;
        header.tolerance_half_width = 0;
        
        // Compute analytics metrics
        BlockAnalyticsMetrics metrics = inspect(block_3d);
        
        // Apply routing rules
        if (metrics.structure_tensor_anisotropy > 0.65) {
            header.flags |= OPERATOR_RADON;
            header.flags |= RECON_CG;
        } else if (metrics.spectral_gini > 0.45) {
            header.flags |= OPERATOR_CS_HADAMARD;
        }
        
        if (metrics.autocorrelation > 0.4 || metrics.hurst_exponent > 0.6) {
            header.flags |= OPERATOR_HILBERT;
            header.flags |= OPERATOR_CS_HADAMARD;
        }
        
        return header;
    }
    
    // Utility methods for serialization/deserialization
    static inline void serialize_packet(const CompressedPacketHeader& header, std::span<const float> payload, std::vector<uint8_t>& out_bytes) {
        // Serialize header
        const uint8_t* header_bytes = reinterpret_cast<const uint8_t*>(&header);
        out_bytes.insert(out_bytes.end(), header_bytes, header_bytes + sizeof(CompressedPacketHeader));
        
        // Serialize payload
        const uint8_t* payload_bytes = reinterpret_cast<const uint8_t*>(payload.data());
        out_bytes.insert(out_bytes.end(), payload_bytes, payload_bytes + (payload.size() * sizeof(float)));
    }
    
    static inline bool deserialize_header(std::span<const uint8_t> in_bytes, CompressedPacketHeader& out_header, size_t& payload_offset) {
        if (in_bytes.size() < sizeof(CompressedPacketHeader)) {
            return false;
        }
        
        // Copy header from input bytes
        std::copy(in_bytes.begin(), in_bytes.begin() + sizeof(CompressedPacketHeader), reinterpret_cast<uint8_t*>(&out_header));
        
        // Validate magic number
        if (out_header.magic != HYPR_MAGIC) {
            return false;
        }
        
        payload_offset = sizeof(CompressedPacketHeader);
        return true;
    }
};

} // namespace nn