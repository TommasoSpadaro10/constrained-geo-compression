#include "constrained_solver.hpp"
#include <immintrin.h>

void epilogue_fusion_avx2(const float* x_range, const float* x_neural, const float* a_dagger_out, float* x_out, size_t size) {
    // Calcola la dimensione allineata per il loop AVX2
    size_t aligned_size = size - (size % 8);
    
    // Loop vettoriale AVX2 per gli elementi allineati
    for (size_t i = 0; i < aligned_size; i += 8) {
        __m256 x_range_vec = _mm256_loadu_ps(x_range + i);
        __m256 x_neural_vec = _mm256_loadu_ps(x_neural + i);
        __m256 a_dagger_vec = _mm256_loadu_ps(a_dagger_out + i);
        
        __m256 sum_vec = _mm256_add_ps(x_range_vec, x_neural_vec);
        __m256 result_vec = _mm256_sub_ps(sum_vec, a_dagger_vec);
        
        _mm256_storeu_ps(x_out + i, result_vec);
    }
    
    // Loop scalare per gli elementi rimanenti
    for (size_t i = aligned_size; i < size; ++i) {
        x_out[i] = x_range[i] + x_neural[i] - a_dagger_out[i];
    }
}