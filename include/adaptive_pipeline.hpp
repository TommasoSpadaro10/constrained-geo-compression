#pragma once

#include <span>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cstring>

#include "memory_arena.hpp"
#include "implicit_operators.hpp"
#include "analytical_router.hpp"
#include "router_kernels.h"
#include "space_filling_kernels.h"

namespace nn {

using PacketHeader = ::CompressedPacketHeader;

/// Quantizzazione scalare int8 simmetrica
inline void quantize_to_int8(std::span<const float> in, std::span<int8_t> out, float& out_scale, float& out_offset) {
    // Calcola il massimo valore assoluto
    float max_abs = 0.0f;
    for (float v : in) {
        max_abs = std::max(max_abs, std::abs(v));
    }
    
    // Calcola scale e offset per quantizzazione simmetrica
    out_scale = max_abs / 127.0f;
    out_offset = 0.0f;
    
    // Quantizza i valori
    for (size_t i = 0; i < in.size(); ++i) {
        float quantized = in[i] / out_scale;
        // Clamp tra -128 e 127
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

/// Codificatore di compressione adattiva
struct AdaptiveCompressionEncoder {
    /// Metodo di codifica principale
    static void encode(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena);
    
private:
    /// Template per l'esecuzione della pipeline di compressione
    template <typename OpType, bool HasHilbert, bool HasQuant>
    static void encode_pipeline(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena);
};

// Implementazione inline dei metodi
inline void AdaptiveCompressionEncoder::encode(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena) {
    if (header.flags & OPERATOR_RADON) {
        if (header.flags & QUANT_INT8) {
            encode_pipeline<RadonOperator, false, true>(input, header, out_payload, arena);
        } else {
            encode_pipeline<RadonOperator, false, false>(input, header, out_payload, arena);
        }
    } else if (header.flags & OPERATOR_CS_HADAMARD) {
        if (header.flags & QUANT_INT8) {
            encode_pipeline<SRHTOperator, false, true>(input, header, out_payload, arena);
        } else {
            encode_pipeline<SRHTOperator, false, false>(input, header, out_payload, arena);
        }
    } else if (header.flags & OPERATOR_HILBERT) {
        if (header.flags & QUANT_INT8) {
            encode_pipeline<SRHTOperator, true, true>(input, header, out_payload, arena);
        } else {
            encode_pipeline<SRHTOperator, true, false>(input, header, out_payload, arena);
        }
    } else {
        // Nessun operatore specificato, codifica diretta
        if (header.flags & QUANT_INT8) {
            std::vector<int8_t> quantized;
            quantized.resize(input.size());
            float scale, offset;
            quantize_to_int8(input, quantized, scale, offset);
            header.quant_scale = scale;
            header.quant_offset = offset;
            out_payload.insert(out_payload.end(), quantized.begin(), quantized.end());
        } else {
            out_payload.insert(out_payload.end(), 
                reinterpret_cast<uint8_t*>(input.data()), 
                reinterpret_cast<uint8_t*>(input.data()) + (input.size() * sizeof(float)));
        }
    }
}

// Implementazione inline del template
template <typename OpType, bool HasHilbert, bool HasQuant>
inline void AdaptiveCompressionEncoder::encode_pipeline(std::span<const float> input, ::CompressedPacketHeader& header, std::vector<uint8_t>& out_payload, MemoryArena& arena) {
    // Se richiesto, riordina i dati usando la curva di Hilbert
    std::span<const float> x_in = input;
    std::vector<float> hilbert_buffer;
    if (HasHilbert) {
        hilbert_buffer.resize(header.grid_dim.x * header.grid_dim.y * header.grid_dim.z);
        hilbert_3d_curve_forward(input.data(), hilbert_buffer.data(), header.grid_dim.x, header.grid_dim.y, header.grid_dim.z);
        x_in = std::span<const float>(hilbert_buffer);
    }
    
    // Istanzia l'operatore
    OpType op;
    
    // Imposta le dimensioni dell'operatore
    if constexpr (std::is_same_v<OpType, SRHTOperator>) {
        op.domain_dim = input.size();
        op.range_dim = header.compressed_measurements;
        op.seed = header.seed;
    } else if constexpr (std::is_same_v<OpType, RadonOperator>) {
        op.domain_dim = header.grid_dim.x * header.grid_dim.y;
        // op.range_dim viene impostato dall'operatore
    }
    
    // Esegue l'operazione forward
    std::vector<float> y_float;
    y_float.resize(op.range_dim);
    op.forward(x_in.data(), y_float.data(), arena);
    
    // Se richiesto, quantizza i risultati
    if (HasQuant) {
        std::vector<int8_t> y_int8;
        y_int8.resize(y_float.size());
        float scale, offset;
        quantize_to_int8(y_float, y_int8, scale, offset);
        header.quant_scale = scale;
        header.quant_offset = offset;
        out_payload.insert(out_payload.end(), y_int8.begin(), y_int8.end());
    } else {
        // Copia direttamente i float come byte
        out_payload.insert(out_payload.end(), 
            reinterpret_cast<uint8_t*>(y_float.data()), 
            reinterpret_cast<uint8_t*>(y_float.data()) + (y_float.size() * sizeof(float)));
    }
}

} // namespace nn
