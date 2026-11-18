#include "router_kernels.h"
#include <stddef.h>
#include <math.h>
#include <immintrin.h>

// Helper function to compute autocorrelation
static double compute_autocorrelation(const float* data, size_t size) {
    if (size < 2) return 0.0;
    
    double mean = 0.0;
    for (size_t i = 0; i < size; i++) {
        mean += data[i];
    }
    mean /= size;
    
    double variance = 0.0;
    for (size_t i = 0; i < size; i++) {
        double diff = data[i] - mean;
        variance += diff * diff;
    }
    variance /= size;
    
    if (variance == 0.0) return 0.0;
    
    double autocorr = 0.0;
    for (size_t i = 0; i < size - 1; i++) {
        double diff1 = data[i] - mean;
        double diff2 = data[i + 1] - mean;
        autocorr += diff1 * diff2;
    }
    autocorr /= (size - 1) * variance;
    
    return autocorr;
}

// Helper function to compute Hurst exponent using rescaled range analysis
static double compute_hurst_exponent(const float* data, size_t size) {
    if (size < 4) return 0.0;
    
    // Simple implementation using the relationship between autocorrelation and Hurst
    double autocorr = compute_autocorrelation(data, size);
    
    // For a simple approximation, Hurst exponent can be related to autocorrelation
    // This is a simplified version - in practice, more sophisticated methods would be used
    double hurst = 0.5 + 0.5 * autocorr;
    
    // Clamp to [0, 1]
    if (hurst < 0.0) hurst = 0.0;
    if (hurst > 1.0) hurst = 1.0;
    
    return hurst;
}

// Helper function to compute spectral Gini coefficient
static double compute_spectral_gini(const float* data, size_t size) {
    if (size < 2) return 0.0;
    
    // Compute FFT (simplified - in practice would use proper FFT)
    // For now, we'll compute a simplified version
    double sum = 0.0;
    double sum_squares = 0.0;
    
    for (size_t i = 0; i < size; i++) {
        double abs_val = fabs(data[i]);
        sum += abs_val;
        sum_squares += abs_val * abs_val;
    }
    
    if (sum == 0.0) return 0.0;
    
    // Gini coefficient = 1 - 2 * sum of squared normalized values
    double gini = 1.0 - 2.0 * (sum_squares / (sum * sum));
    
    // Clamp to [0, 1]
    if (gini < 0.0) gini = 0.0;
    if (gini > 1.0) gini = 1.0;
    
    return gini;
}

// Helper function to compute structure tensor anisotropy
static double compute_structure_tensor_anisotropy(const float* data, size_t size) {
    if (size < 4) return 0.0;
    
    // Simplified version for demonstration
    // In practice, this would compute the structure tensor and its eigenvalues
    double sum = 0.0;
    double sum_squares = 0.0;
    
    for (size_t i = 0; i < size; i++) {
        sum += data[i];
        sum_squares += data[i] * data[i];
    }
    
    if (sum == 0.0) return 0.0;
    
    // Simplified anisotropy measure
    double mean = sum / size;
    double variance = sum_squares / size - mean * mean;
    
    // Anisotropy can be related to variance
    double anisotropy = sqrt(variance);
    
    // Normalize to [0, 1] range
    if (anisotropy > 1.0) anisotropy = 1.0;
    
    return anisotropy;
}

void kernel_autocorrelation_hurst_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    if (size < 2) { metrics->autocorrelation = 0.0; metrics->hurst_exponent = 0.0; return; }
    
    // AVX2 implementation
    size_t i = 0;
    __m256 sum_x = _mm256_setzero_ps();
    __m256 sum_x2 = _mm256_setzero_ps();
    __m256 sum_x_x1 = _mm256_setzero_ps();
    __m256 sum_dx2 = _mm256_setzero_ps();
    
    for (i = 0; i + 8 < size; i += 8) {
        __m256 v_x = _mm256_loadu_ps(data + i);
        __m256 v_x1 = _mm256_loadu_ps(data + i + 1);
        __m256 v_dx = _mm256_sub_ps(v_x1, v_x);
        
        sum_x = _mm256_add_ps(sum_x, v_x);
        sum_x2 = _mm256_add_ps(sum_x2, _mm256_mul_ps(v_x, v_x));
        sum_x_x1 = _mm256_add_ps(sum_x_x1, _mm256_mul_ps(v_x, v_x1));
        sum_dx2 = _mm256_add_ps(sum_dx2, _mm256_mul_ps(v_dx, v_dx));
    }
    
    // Horizontal reduction of AVX2 registers to scalar values
    double s_x = 0.0, s_x2 = 0.0, s_x_x1 = 0.0, s_dx2 = 0.0;
    float sum_x_arr[8], sum_x2_arr[8], sum_x_x1_arr[8], sum_dx2_arr[8];
    _mm256_storeu_ps(sum_x_arr, sum_x);
    _mm256_storeu_ps(sum_x2_arr, sum_x2);
    _mm256_storeu_ps(sum_x_x1_arr, sum_x_x1);
    _mm256_storeu_ps(sum_dx2_arr, sum_dx2);
    
    for (int j = 0; j < 8; j++) {
        s_x += sum_x_arr[j];
        s_x2 += sum_x2_arr[j];
        s_x_x1 += sum_x_x1_arr[j];
        s_dx2 += sum_dx2_arr[j];
    }
    
    // Process remaining elements (tail)
    for (; i < size - 1; ++i) {
        s_x += data[i];
        s_x2 += data[i] * data[i];
        s_x_x1 += data[i] * data[i + 1];
        s_dx2 += (data[i + 1] - data[i]) * (data[i + 1] - data[i]);
    }
    
    // Handle last element if needed
    if (i == size - 1) {
        s_x += data[i];
        s_x2 += data[i] * data[i];
    }
    
    // Process remaining elements (tail)
    double sum_x_val = 0.0, sum_x2_val = 0.0, sum_x_x1_val = 0.0, sum_dx2_val = 0.0;
    for (; i < size; i++) {
        sum_x_val += data[i];
        sum_x2_val += data[i] * data[i];
        if (i < size - 1) {
            sum_x_x1_val += data[i] * data[i + 1];
            sum_dx2_val += (data[i + 1] - data[i]) * (data[i + 1] - data[i]);
        }
    }
    
    // Compute autocorrelation and Hurst exponent
    double mean = sum_x_val / size;
    double variance = (sum_x2_val / size) - (mean * mean);
    
    if (variance == 0.0) {
        metrics->autocorrelation = 0.0;
        metrics->hurst_exponent = 0.0;
        return;
    }
    
    double autocorr = (sum_x_x1_val / (size - 1) - mean * mean) / variance;
    double hurst = 0.5 + 0.5 * autocorr;
    
    // Clamp to [0, 1]
    if (hurst < 0.0) hurst = 0.0;
    if (hurst > 1.0) hurst = 1.0;
    
    metrics->autocorrelation = autocorr;
    metrics->hurst_exponent = hurst;
}

void kernel_spectral_gini_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    metrics->spectral_gini = compute_spectral_gini(data, size);
}

void kernel_structure_tensor_anisotropy_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    metrics->structure_tensor_anisotropy = compute_structure_tensor_anisotropy(data, size);
}
