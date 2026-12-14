#ifndef NEURAL_INFERENCE_KERNELS_H
#define NEURAL_INFERENCE_KERNELS_H

/*
 * Binary weight format specification (flat .bin — CNNW v1..v4):
 * Header:
 *   - Magic Number (4 bytes): "CNNW"
 *   - Version (4 bytes): uint32_t (1..4)
 *   - Architecture metadata & Layer Records (Linear, Conv1D, Conv2D, Depthwise/Unrolled blocks)
 *   - Contiguous float32 weights & bias arrays (zero-copy mmap compatible)
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Scalar Reference Kernels */
void linear_forward_scalar(const float* input, const float* weights, const float* bias, float* output, size_t in_features, size_t out_features);
void conv1d_forward_scalar(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_size, size_t length);
void conv2d_forward_scalar(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_height, size_t kernel_width, size_t height, size_t width);
void relu_epilogue_scalar(float* data, size_t length);

/* Hardware-Optimized AVX2 + FMA Kernels (with automatic Scalar fallback) */
void linear_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_features, size_t out_features);
void conv1d_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_size, size_t length);
void conv2d_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_height, size_t kernel_width, size_t height, size_t width);
void relu_epilogue_avx2(float* data, size_t length);

#ifdef __cplusplus
}
#endif

#endif /* NEURAL_INFERENCE_KERNELS_H */
