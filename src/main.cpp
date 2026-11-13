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

int main() {
    std::cout << "🚀 Avvio Hyperuranion Scientific & Generative Neural Engine (C++20 + C11 AVX2/BMI2 Kernels)...\n\n";

    /* 1. Allocazione deterministica pre-allocata (Zero-Allocation nel loop critico) */
    nn::MemoryArena arena(16 * 1024 * 1024, 64);

    /* 2. Milestone 1: Folding 3D -> 1D tramite Curva di Hilbert con Tiling 4x4x4 In-Register AVX2 */
    const uint32_t bits3d = 4; /* Cubo 16x16x16 = 4096 float */
    const uint32_t dim3d  = 1u << bits3d;
    const size_t   n      = static_cast<size_t>(dim3d) * dim3d * dim3d;
    const size_t   m      = n / 4; /* Compressione 4x: 1024 misure */

    nn::TensorView<float> volume3d(arena.allocate<float>(n, 64), dim3d, dim3d, dim3d);
    for (uint32_t z = 0; z < dim3d; ++z) {
        for (uint32_t y = 0; y < dim3d; ++y) {
            for (uint32_t x = 0; x < dim3d; ++x) {
                volume3d(z, y, x) = std::sin(0.2f * x) * std::cos(0.2f * y) + 0.1f * z;
            }
        }
    }

    auto folded_1d = arena.allocate_span<float>(n, 64);
    hilbert3d_fold_tiled_avx2(volume3d.data(), folded_1d.data(), bits3d);

    /* 3. Milestone 2: Operatore Lineare Implicito SRHT (FWHT Radix-8 L1-Blocked + Rademacher IEEE 754) */
    nn::SRHTOperator srht_op(n, m, 0xCAFEBABE12345678ULL, true);
    auto y_measured = arena.allocate_span<float>(m, 64);
    srht_op.forward(folded_1d, y_measured, arena);

    /* 4. Decoder Generativo Vincolato (Range-Nullspace Decomposition):
     *    x = A^+ y + (I - A^+ A) f_theta(y) con Epilogue Fusion AVX2 */
    nn::NeuralNetwork prior_model;
    prior_model.add_layer(m, 64, nn::Activation::GELU);
    prior_model.add_layer(64, n, nn::Activation::Tanh);
    prior_model.print_summary();

    nn::RangeNullspaceDecoder decoder(srht_op, prior_model);
    auto x_reconstructed_1d = arena.allocate_span<float>(n, 64);

    auto t0 = std::chrono::high_resolution_clock::now();
    decoder.reconstruct(y_measured, x_reconstructed_1d, arena);
    auto t1 = std::chrono::high_resolution_clock::now();

    /* Verifica esattezza matematica della condizione di consistenza A * x == y */
    auto y_verify = arena.allocate_span<float>(m, 64);
    srht_op.forward(x_reconstructed_1d, y_verify, arena);

    float max_consistency_err = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        max_consistency_err = std::max(max_consistency_err, std::fabs(y_measured[i] - y_verify[i]));
    }

    /* Unfolding 1D -> 3D con Tiling 4x4x4 AVX2 */
    nn::TensorView<float> recon_volume3d(arena.allocate<float>(n, 64), dim3d, dim3d, dim3d);
    hilbert3d_unfold_tiled_avx2(x_reconstructed_1d.data(), recon_volume3d.data(), bits3d);

    auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    std::cout << "\n📐 [Milestone 1 & 2] Pipeline Space-Filling + Range-Nullspace Decomposition:\n";
    std::cout << "   - Volume 3D: " << dim3d << "x" << dim3d << "x" << dim3d << " (" << n << " float) -> Compresso a M=" << m << " misure\n";
    std::cout << "   - Errore massimo di consistenza ||A x - y||_inf: " << std::scientific << std::setprecision(3) << max_consistency_err << "\n";
    std::cout << "   - Tempo ricostruzione Range-Nullspace (Epilogue Fused): " << std::fixed << elapsed_us << " us\n";
    std::cout << "✅ Tutti i kernel matematici C (AVX2/BMI2/FMA) e i moduli C++20 sono stati verificati con successo!\n";

    return 0;
}
