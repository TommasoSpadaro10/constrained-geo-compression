#ifndef NEURAL_INFERENCE_KERNELS_H
#define NEURAL_INFERENCE_KERNELS_H

/*
 * Binary weight format specification (flat .bin):
 * Header (16 bytes):
 *   - Magic Number (4 bytes): "NNBW"
 *   - Version (4 bytes): uint32_t
 *   - Num Layers (4 bytes): uint32_t
 *   - Reserved (4 bytes): 0
 *
 * Layer Records (variable size):
 *   - Type (4 bytes): uint32_t (0=Linear, 1=Conv1D, 2=Conv2D)
 *   - In Channels (4 bytes): uint32_t
 *   - Out Channels (4 bytes): uint32_t
 *   - Kernel Size (4 bytes): uint32_t (0 for Linear)
 *   - Weights Size (4 bytes): uint32_t (in bytes)
 *   - Bias Size (4 bytes): uint32_t (in bytes)
 *   - Weights data (variable size): float32_t array
 *   - Bias data (variable size): float32_t array
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void linear_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_features, size_t out_features);
void conv1d_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_size, size_t length);
void conv2d_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_height, size_t kernel_width, size_t height, size_t width);
void relu_epilogue_avx2(float* data, size_t length);

#ifdef __cplusplus
}
#endif

#endif /* NEURAL_INFERENCE_KERNELS_H */
