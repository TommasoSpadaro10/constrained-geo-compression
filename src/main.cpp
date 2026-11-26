#include <iostream>
#include <vector>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <string>
#include <span>
#include "neuron.hpp"
#include "memory_arena.hpp"
#include "space_filling_kernels.h"
#include "implicit_operators_kernels.h"
#include "implicit_operators.hpp"
#include "router_kernels.h"
#include "analytical_router.hpp"
#include "adaptive_pipeline.hpp"
#include "constrained_solver.hpp"

static void generate_block_a(float* data, uint32_t dim) {
    for (uint32_t z = 0; z < dim; ++z) {
        for (uint32_t y = 0; y < dim; ++y) {
            for (uint32_t x = 0; x < dim; ++x) {
                float dx = (float)x - 7.5f;
                float dy = (float)y - 7.5f;
                float dz = (float)z - 7.5f;
                data[z * dim * dim + y * dim + x] = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz + 10.0f);
            }
        }
    }
}

static void generate_block_b(float* data, uint32_t dim) {
    for (uint32_t z = 0; z < dim; ++z) {
        for (uint32_t y = 0; y < dim; ++y) {
            for (uint32_t x = 0; x < dim; ++x) {
                data[z * dim * dim + y * dim + x] = std::sin(0.392699f * (float)x) + std::cos(0.785398f * (float)y) + std::sin(1.178097f * (float)z);
            }
        }
    }
}

static void generate_block_c(float* data, uint32_t dim) {
    for (uint32_t z = 0; z < dim; ++z) {
        for (uint32_t y = 0; y < dim; ++y) {
            for (uint32_t x = 0; x < dim; ++x) {
                data[z * dim * dim + y * dim + x] = std::cos(1.5f * ((float)x + 2.0f * (float)y + 0.5f * (float)z));
            }
        }
    }
}

static std::string format_flags(uint16_t flags) {
    std::string s;
    if (flags & nn::OPERATOR_HILBERT) s += "HILBERT | ";
    if (flags & nn::OPERATOR_CS_HADAMARD) s += "CS_HADAMARD | ";
    if (flags & nn::OPERATOR_RADON) s += "RADON | ";
    if (flags & nn::QUANT_INT8) s += "INT8 | ";
    if (flags & nn::CONSTRAINT_POCS) s += "POCS | ";
    if (flags & nn::RECON_CG) s += "CG | ";
    if (!s.empty()) {
        s.pop_back(); s.pop_back();
    } else {
        s = "DEFAULT";
    }
    return s;
}

struct BenchmarkRow {
    std::string name;
    std::string flags_str;
    size_t orig_bytes;
    size_t comp_bytes;
    float ratio;
    long long latency_us;
    float rmse;
    float psnr_db;
};

int main() {
    std::cout << "================================================================================\n";
    std::cout << "Avvio Hyperuranion Scientific & Generative Neural Engine (Milestone 3 Demo)\n";
    std::cout << "================================================================================\n\n";

    const uint32_t bits3d = 4;
    const uint32_t dim3d  = 1u << bits3d; // 16x16x16
    const size_t   n      = static_cast<size_t>(dim3d) * dim3d * dim3d; // 4096 float
    const size_t   m      = n / 4; // 1024

    nn::MemoryArena arena(32 * 1024 * 1024, 64);
    size_t initial_arena_used = arena.used();

    std::vector<float> block_a(n);
    std::vector<float> block_b(n);
    std::vector<float> block_c(n);

    generate_block_a(block_a.data(), dim3d);
    generate_block_b(block_b.data(), dim3d);
    generate_block_c(block_c.data(), dim3d);

    struct BlockInfo { const char* name; const float* data; };
    BlockInfo blocks[3] = {
        {"Blocco A (Continuo / Gravitazionale)", block_a.data()},
        {"Blocco B (Oscillatorio armonico sparso)", block_b.data()},
        {"Blocco C (Fascio d'onda direzionale planare)", block_c.data()}
    };

    std::vector<BenchmarkRow> results;

    for (int i = 0; i < 3; ++i) {
        std::cout << blocks[i].name << "\n";
        std::cout << "--------------------------------------------------------------------------------\n";

        // 1. Ispezione metrica e Routing analitico
        auto inspect = nn::AnalyticalRouter::inspect(std::span<const float>(blocks[i].data, n));
        auto header = nn::AnalyticalRouter::route(std::span<const float>(blocks[i].data, n), dim3d, 0.25f);
        header.original_size = static_cast<uint32_t>(n);
        header.compressed_measurements = static_cast<uint32_t>(m);
        header.grid_dim = static_cast<uint16_t>(dim3d);

        std::cout << "  [Router Metrics] Hurst: " << std::fixed << std::setprecision(3) << inspect.hurst_exponent
                  << " | Gini: " << inspect.spectral_gini
                  << " | Anisotropia: " << inspect.structure_tensor_anisotropy << "\n";
        std::cout << "  [Pipeline Decision] Flags: " << format_flags(header.flags) << "\n";

        // 2. Compressione Adattiva
        std::vector<uint8_t> payload;
        {
            nn::ArenaScope scope(arena);
            nn::AdaptiveCompressionEncoder::encode(std::span<const float>(blocks[i].data, n), header, payload, arena);
        }

        const size_t orig_bytes = n * sizeof(float);
        const size_t comp_bytes = sizeof(CompressedPacketHeader) + payload.size();
        const float ratio = static_cast<float>(orig_bytes) / static_cast<float>(comp_bytes);

        // 3. Ricostruzione e Benchmark Latenza
        std::vector<float> reconstructed(n, 0.0f);
        long long latency_us = 0;
        {
            nn::ArenaScope scope(arena);
            auto t_start = std::chrono::high_resolution_clock::now();
            if (header.flags & nn::CONSTRAINT_POCS) {
                // Implementazione placeholder per decoding con POCS
                // nn::ConstrainedSolver solver(header);
                // std::vector<float> dummy_weights(1024, 1.0f);
                // solver.load_weights(dummy_weights.data(), dummy_weights.size());
                nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena);
            } else {
                nn::AdaptiveCompressionDecoder::decode(header, payload, reconstructed, arena);
            }
            auto t_end = std::chrono::high_resolution_clock::now();
            latency_us = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
        }

        // 4. Metriche di fedelta (RMSE e PSNR)
        float mse = 0.0f;
        float max_val = 0.0f;
        for (size_t k = 0; k < n; ++k) {
            float diff = reconstructed[k] - blocks[i].data[k];
            mse += diff * diff;
            if (std::abs(blocks[i].data[k]) > max_val) max_val = std::abs(blocks[i].data[k]);
        }
        mse /= static_cast<float>(n);
        float rmse = std::sqrt(mse);
        float psnr_db = (mse > 1e-12f && max_val > 0.0f) ? 20.0f * std::log10(max_val / rmse) : 99.0f;

        std::cout << "  [Compressione] " << orig_bytes << " B -> " << comp_bytes << " B (Ratio: "
                  << std::setprecision(2) << ratio << "x)\n";
        std::cout << "  [Decodifica]   Latenza: " << latency_us << " us | RMSE: " << std::scientific
                  << std::setprecision(3) << rmse << " | PSNR: " << std::fixed << std::setprecision(1) << psnr_db << " dB\n\n";

        results.push_back({
            blocks[i].name,
            format_flags(header.flags),
            orig_bytes,
            comp_bytes,
            ratio,
            latency_us,
            rmse,
            psnr_db
        });
    }

    // 5. Tabella Comparativa Finale
    std::cout << "=========================================================================================================\n";
    std::cout << "                              TABELLA COMPARATIVA PIPELINE ADATTIVA MILESTONE 3                          \n";
    std::cout << "=========================================================================================================\n";
    std::cout << std::left << std::setw(32) << "Blocco Input"
              << std::setw(25) << "Operatori Attivati"
              << std::setw(12) << "Orig (B)"
              << std::setw(12) << "Comp (B)"
              << std::setw(10) << "Ratio"
              << std::setw(14) << "Latenza (us)"
              << std::setw(12) << "RMSE"
              << "PSNR (dB)\n";
    std::cout << "---------------------------------------------------------------------------------------------------------\n";

    for (const auto& r : results) {
        std::cout << std::left << std::setw(32) << r.name.substr(0, 30)
                  << std::setw(25) << r.flags_str.substr(0, 23)
                  << std::setw(12) << r.orig_bytes
                  << std::setw(12) << r.comp_bytes
                  << std::fixed << std::setprecision(2) << std::setw(10) << r.ratio
                  << std::setw(14) << r.latency_us
                  << std::scientific << std::setprecision(2) << std::setw(12) << r.rmse
                  << std::fixed << std::setprecision(1) << r.psnr_db << "\n";
    }
    std::cout << "=========================================================================================================\n";

    // 6. Verifica Assenza Memory Leak nell'Arena
    if (arena.used() == initial_arena_used) {
        std::cout << "MemoryArena Invariant Check: Nessun memory leak rilevato (used: " << arena.used() << " B).\n";
    } else {
        std::cerr << "MemoryArena Invariant Violation: rilevato memory leak!\n";
        return 1;
    }

    std::cout << "Dimostrazione Completa Milestone 3 conclusa con successo!\n";
    return 0;
}
