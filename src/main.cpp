#include <iostream>
#include <vector>
#include <iomanip>
#include <chrono>
#include <cmath>
#include "neuron.hpp"
#include "memory_arena.hpp"
#include "space_filling_kernels.h"
#include "implicit_operators_kernels.h"
#include "implicit_operators.hpp"
#include "router_kernels.h"
#include "analytical_router.hpp"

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
                data[z * dim * dim + y * dim + x] = std::sin(0.392699f * x) + std::cos(0.785398f * y) + std::sin(1.178097f * z);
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

static const char* operator_name(uint8_t op) {
    switch (op) {
        case nn::OPERATOR_HILBERT: return "OPERATOR_HILBERT";
        case nn::OPERATOR_CS_HADAMARD: return "OPERATOR_CS_HADAMARD";
        case nn::OPERATOR_RADON: return "OPERATOR_RADON";
        default: return "UNKNOWN";
    }
}

int main() {
    std::cout << "🚀 Avvio Hyperuranion Scientific & Generative Neural Engine (C++20 + C11 AVX2/BMI2 Kernels)...\n\n";

    const uint32_t bits3d = 4;
    const uint32_t dim3d  = 1u << bits3d;
    const size_t   n      = static_cast<size_t>(dim3d) * dim3d * dim3d;
    const size_t   m      = n / 4;

    nn::MemoryArena arena(16 * 1024 * 1024, 64);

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

    for (int i = 0; i < 3; ++i) {
        std::cout << "\n" << blocks[i].name << "\n";
        std::cout << "────────────────────────────────────────────────────────────────────────────────\n";

        // Route the block
        auto decision = nn::AnalyticalRouter::route(std::span<const float>(blocks[i].data, n), 16, 0.25f);
        auto inspect = nn::AnalyticalRouter::inspect(std::span<const float>(blocks[i].data, n));

        std::cout << "Routing decision: " << operator_name(decision.flags) << "\n";
        std::cout << "Autocorrelazione (Hurst): " << std::scientific << std::setprecision(3) << inspect.hurst_exponent << "\n";
        std::cout << "Gini spettrale: " << std::scientific << std::setprecision(3) << inspect.spectral_gini << "\n";
        std::cout << "Anisotropia tensore struttura: " << std::scientific << std::setprecision(3) << inspect.structure_tensor_anisotropy << "\n";
    }

    std::cout << "\n✅ Test del router analitico completato con successo!\n";

    return 0;
}
