#include "constrained_solver.hpp"
#include <immintrin.h>

void epilogue_fusion_avx2(const float* x_range, const float* x_neural, const float* a_dagger_out, float* x_out, size_t size) {
    // Calcola la dimensione allineata per il loop AVX2
    size_t aligned_size = size - (size % 8);
    
    // Loop scalare per gli elementi rimanenti
    for (size_t i = aligned_size; i < size; ++i) {
        x_out[i] = x_range[i] + x_neural[i] - a_dagger_out[i];
    }
}