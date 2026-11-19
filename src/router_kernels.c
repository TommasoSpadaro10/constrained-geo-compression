#include "router_kernels.h"
#include <stddef.h>
#include <math.h>
#include <immintrin.h>
#include <stdlib.h>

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

// Fast Walsh-Hadamard Transform (FWT) implementation
// 8-stage radix-2 with simple nested loops
static void fwt(float* data, size_t size) {
    // For a 256-element block, we need 8 stages
    // Each stage processes pairs of elements
    for (int stage = 0; stage < 8; stage++) {
        int step = 1 << (stage + 1);
        int half_step = 1 << stage;
        
        for (int i = 0; i < size; i += step) {
            for (int j = 0; j < half_step; j++) {
                float a = data[i + j];
                float b = data[i + j + half_step];
                data[i + j] = a + b;
                data[i + j + half_step] = a - b;
            }
        }
    }
}

// Comparison function for qsort
static int compare_floats(const void* a, const void* b) {
    const float* fa = (const float*)a;
    const float* fb = (const float*)b;
    if (*fa < *fb) return -1;
    if (*fa > *fb) return 1;
    return 0;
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
    for (; i < size - 1; ++i) {
        s_x += data[i];
        s_x2 += data[i] * data[i];
        s_x_x1 += data[i] * data[i + 1];
        s_dx2 += (data[i + 1] - data[i]) * (data[i + 1] - data[i]);
    }
    
    double N = (double)(size - 1);
    double mean = s_x / N;
    double var = (s_x2 / N) - (mean * mean);
    double cov = (s_x_x1 / N) - (mean * mean);
    double mean_dx2 = s_dx2 / N;

    metrics->autocorrelation = (var > 1e-9) ? (cov / var) : 0.0;
    metrics->hurst_exponent = 0.5 * log2((2.0 * var) / (mean_dx2 + 1e-9));
}

void kernel_spectral_gini_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    if (size < 256) {
        metrics->spectral_gini = 0.0;
        return;
    }
    
    // Process data in blocks of 256 elements
    size_t num_blocks = size / 256;
    double total_gini = 0.0;
    
    for (size_t block = 0; block < num_blocks; block++) {
        // Copy data to local buffer
        float buf[256];
        for (int i = 0; i < 256; i++) {
            buf[i] = data[block * 256 + i];
        }
        
        // Apply FWT in-place
        fwt(buf, 256);
        
        // Compute absolute values
        for (int i = 0; i < 256; i++) {
            buf[i] = fabsf(buf[i]);
        }
        
        // Sort in ascending order
        qsort(buf, 256, sizeof(float), compare_floats);
        
        // Calculate Gini coefficient
        double sum = 0.0;
        for (int i = 0; i < 256; i++) {
            sum += buf[i];
        }
        
        if (sum == 0.0) {
            total_gini += 0.0;
            continue;
        }
        
        double gini_sum = 0.0;
        for (int i = 0; i < 256; i++) {
            gini_sum += (256 - i + 0.5) * buf[i];
        }
        
        double gini = 1.0 - 2.0 * gini_sum / (256 * sum);
        total_gini += gini;
    }
    
    // Calculate average Gini coefficient
    metrics->spectral_gini = total_gini / num_blocks;
}

void kernel_structure_tensor_anisotropy_decision(const float* data, size_t dim_x, size_t dim_y, size_t dim_z, BlockAnalyticsMetrics* metrics) {
    // Initialize the 6 components of the structure tensor to 0.0
    double Jxx = 0.0;
    double Jyy = 0.0;
    double Jzz = 0.0;
    double Jxy = 0.0;
    double Jxz = 0.0;
    double Jyz = 0.0;
    
    // Loop over all interior points (1 to dim-2 in each dimension)
    for (size_t z = 1; z < dim_z - 1; z++) {
        for (size_t y = 1; y < dim_y - 1; y++) {
            size_t base_idx = z * dim_x * dim_y + y * dim_x;
            
            // Process x in blocks of 8 using AVX2
            size_t x = 1;
            
            // AVX2 registers for accumulating the 6 components
            __m256 v_Jxx = _mm256_setzero_ps();
            __m256 v_Jyy = _mm256_setzero_ps();
            __m256 v_Jzz = _mm256_setzero_ps();
            __m256 v_Jxy = _mm256_setzero_ps();
            __m256 v_Jxz = _mm256_setzero_ps();
            __m256 v_Jyz = _mm256_setzero_ps();
            
            // Process 8 elements at a time
            for (; x + 8 <= dim_x - 1; x += 8) {
                size_t idx = base_idx + x;
                
                // Load data for x-1, x+1, y-offset, y+offset, z-offset, z+offset
                __m256 v_x_minus_1 = _mm256_loadu_ps(data + idx - 1);
                __m256 v_x_plus_1 = _mm256_loadu_ps(data + idx + 1);
                __m256 v_y_minus = _mm256_loadu_ps(data + idx - dim_x);
                __m256 v_y_plus = _mm256_loadu_ps(data + idx + dim_x);
                __m256 v_z_minus = _mm256_loadu_ps(data + idx - dim_x * dim_y);
                __m256 v_z_plus = _mm256_loadu_ps(data + idx + dim_x * dim_y);
                
                // Calculate gradients
                __m256 v_gx = _mm256_mul_ps(_mm256_sub_ps(v_x_plus_1, v_x_minus_1), _mm256_set1_ps(0.5f));
                __m256 v_gy = _mm256_mul_ps(_mm256_sub_ps(v_y_plus, v_y_minus), _mm256_set1_ps(0.5f));
                __m256 v_gz = _mm256_mul_ps(_mm256_sub_ps(v_z_plus, v_z_minus), _mm256_set1_ps(0.5f));
                
                // Accumulate products for structure tensor components
                v_Jxx = _mm256_fmadd_ps(v_gx, v_gx, v_Jxx);
                v_Jyy = _mm256_fmadd_ps(v_gy, v_gy, v_Jyy);
                v_Jzz = _mm256_fmadd_ps(v_gz, v_gz, v_Jzz);
                v_Jxy = _mm256_fmadd_ps(v_gx, v_gy, v_Jxy);
                v_Jxz = _mm256_fmadd_ps(v_gx, v_gz, v_Jxz);
                v_Jyz = _mm256_fmadd_ps(v_gy, v_gz, v_Jyz);
            }
            
            // Horizontal reduction of AVX2 registers to scalar values
            float Jxx_arr[8], Jyy_arr[8], Jzz_arr[8], Jxy_arr[8], Jxz_arr[8], Jyz_arr[8];
            _mm256_storeu_ps(Jxx_arr, v_Jxx);
            _mm256_storeu_ps(Jyy_arr, v_Jyy);
            _mm256_storeu_ps(Jzz_arr, v_Jzz);
            _mm256_storeu_ps(Jxy_arr, v_Jxy);
            _mm256_storeu_ps(Jxz_arr, v_Jxz);
            _mm256_storeu_ps(Jyz_arr, v_Jyz);
            
            for (int i = 0; i < 8; i++) {
                Jxx += Jxx_arr[i];
                Jyy += Jyy_arr[i];
                Jzz += Jzz_arr[i];
                Jxy += Jxy_arr[i];
                Jxz += Jxz_arr[i];
                Jyz += Jyz_arr[i];
            }
            
            // Process remaining elements (tail)
            for (; x < dim_x - 1; x++) {
                size_t idx = base_idx + x;
                
                // Calculate central differences for gradients
                double gx = (data[idx + 1] - data[idx - 1]) / 2.0;
                double gy = (data[idx + dim_x] - data[idx - dim_x]) / 2.0;
                double gz = (data[idx + dim_x * dim_y] - data[idx - dim_x * dim_y]) / 2.0;
                
                // Accumulate products for structure tensor components
                Jxx += gx * gx;
                Jyy += gy * gy;
                Jzz += gz * gz;
                Jxy += gx * gy;
                Jxz += gx * gz;
                Jyz += gy * gz;
            }
        }
    }
    
    // Calculate trace and Frobenius norm squared
    double T = Jxx + Jyy + Jzz;
    double F2 = Jxx * Jxx + Jyy * Jyy + Jzz * Jzz + 2.0 * (Jxy * Jxy + Jxz * Jxz + Jyz * Jyz);
    
    // Calculate anisotropy
    double anisotropy = sqrt(fmaxf(0.0f, 1.5f * (F2 - T*T/3.0f) / (F2 + 1e-9f)));
    
    // Store result in metrics
    metrics->structure_tensor_anisotropy = anisotropy;
}

void router_evaluate_block(const float* data, size_t dim_x, size_t dim_y, size_t dim_z, RouterConfig* config, BlockAnalyticsMetrics* metrics) {
    size_t size = dim_x * dim_y * dim_z;
    
    // Call the three analytical kernels
    kernel_autocorrelation_hurst_decision(data, size, metrics);
    kernel_spectral_gini_decision(data, size, metrics);
    kernel_structure_tensor_anisotropy_decision(data, dim_x, dim_y, dim_z, metrics);
    
    // Apply rules to populate config
    config->use_hilbert = (metrics->autocorrelation > 0.7 || metrics->hurst_exponent > 0.6) ? 1 : 0;
    config->use_hadamard_cs = (metrics->spectral_gini > 0.5) ? 1 : 0;
    config->use_radon = (metrics->structure_tensor_anisotropy > 0.4) ? 1 : 0;
    config->quantization_mode = ROUTER_QUANT_FLOAT16;
}
