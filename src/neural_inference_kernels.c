#include "neural_inference_kernels.h"
#include <immintrin.h>

void linear_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_features, size_t out_features) {
    for (size_t i = 0; i < out_features; ++i) {
        __m256 sum = _mm256_setzero_ps();
        size_t j = 0;
        
        // Process 8 elements at a time
        for (; j <= in_features - 8; j += 8) {
            __m256 w = _mm256_loadu_ps(&weights[i * in_features + j]);
            __m256 x = _mm256_loadu_ps(&input[j]);
            sum = _mm256_fmadd_ps(w, x, sum);
        }
        
        // Horizontal reduction
        __m128 sum_low = _mm256_extractf128_ps(sum, 0);
        __m128 sum_high = _mm256_extractf128_ps(sum, 1);
        __m128 sum_128 = _mm_add_ps(sum_low, sum_high);
        
        // Reduce to single float
        __m128 sum_128_2 = _mm_hadd_ps(sum_128, sum_128);
        __m128 sum_128_3 = _mm_hadd_ps(sum_128_2, sum_128_2);
        float result = _mm_cvtss_f32(sum_128_3);
        
        // Handle tail
        for (; j < in_features; ++j) {
            result += weights[i * in_features + j] * input[j];
        }
        
        output[i] = result + bias[i];
    }
}

void relu_epilogue_avx2(float* data, size_t length) {
    size_t i = 0;
    
    // Process 8 elements at a time
    for (; i <= length - 8; i += 8) {
        __m256 x = _mm256_loadu_ps(&data[i]);
        __m256 zero = _mm256_setzero_ps();
        __m256 result = _mm256_max_ps(x, zero);
        _mm256_storeu_ps(&data[i], result);
    }
    
    // Handle tail
    for (; i < length; ++i) {
        data[i] = (data[i] > 0.0f) ? data[i] : 0.0f;
    }
}

void conv1d_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_size, size_t length) {
    // Simple scalar implementation for now
    for (size_t oc = 0; oc < out_channels; ++oc) {
        for (size_t i = 0; i < length; ++i) {
            float sum = 0.0f;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                for (size_t k = 0; k < kernel_size; ++k) {
                    if (i + k < length) {
                        sum += input[ic * length + (i + k)] * weights[oc * in_channels * kernel_size + ic * kernel_size + k];
                    }
                }
            }
            output[oc * length + i] = sum + bias[oc];
        }
    }
}

void conv2d_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_height, size_t kernel_width, size_t height, size_t width) {
    // Simple scalar implementation for now
    for (size_t oc = 0; oc < out_channels; ++oc) {
        for (size_t h = 0; h < height; ++h) {
            for (size_t w = 0; w < width; ++w) {
                float sum = 0.0f;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    for (size_t kh = 0; kh < kernel_height; ++kh) {
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            if (h + kh < height && w + kw < width) {
                                sum += input[ic * height * width + (h + kh) * width + (w + kw)] * weights[oc * in_channels * kernel_height * kernel_width + ic * kernel_height * kernel_width + kh * kernel_width + kw];
                            }
                        }
                    }
                }
                output[oc * height * width + h * width + w] = sum + bias[oc];
            }
        }
    }
}
