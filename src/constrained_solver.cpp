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
        
        // Applica il vincolo di disuguaglianza POCS (positività)
        __m256 pocs_vec = _mm256_max_ps(result_vec, _mm256_setzero_ps());
        
        // Usiamo _mm256_stream_ps per l'ultimo ciclo per bypassare la cache
        if (i + 8 >= aligned_size) {
            _mm256_stream_ps(x_out + i, pocs_vec);
        } else {
            _mm256_storeu_ps(x_out + i, pocs_vec);
        }
    }
    
    // Loop scalare per gli elementi rimanenti
    for (size_t i = aligned_size; i < size; ++i) {
        float result = x_range[i] + x_neural[i] - a_dagger_out[i];
        // Applica il vincolo di disuguaglianza POCS (positività)
        x_out[i] = (result > 0.0f) ? result : 0.0f;
    }
}