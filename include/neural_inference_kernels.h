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

typedef enum NNActivationKind {
    NN_ACT_NONE       = 0,
    NN_ACT_RELU       = 1,
    NN_ACT_LEAKY_RELU = 2
} NNActivationKind;

/* Runtime-tunable hardware schedule parameters (calibrated by python/autotune_hardware.py) */
typedef struct NNHwConfig {
    int    omp_threads_gemm;     /* <= 0 means OpenMP runtime default */
    int    omp_threads_conv1d;   /* <= 0 means OpenMP runtime default */
    int    omp_threads_conv2d;   /* <= 0 means OpenMP runtime default */
    size_t omp_min_work_gemm;    /* min MACs (B*IN*OUT) to enable OpenMP in linear_batch_forward_fused_avx2 */
    size_t omp_min_work_conv1d;  /* min MACs to enable OpenMP in conv1d_forward_avx2 */
    size_t omp_min_work_conv2d;  /* min MACs to enable OpenMP in conv2d_forward_avx2 */
} NNHwConfig;

void nn_set_hw_config(const NNHwConfig* cfg);
void nn_get_hw_config(NNHwConfig* cfg);

/* Scalar Reference Kernels */
void linear_forward_scalar(const float* input, const float* weights, const float* bias, float* output, size_t in_features, size_t out_features);
void linear_batch_forward_fused_scalar(const float* input, const float* weights, const float* bias, float* output, size_t batch, size_t in_features, size_t out_features, NNActivationKind act, float alpha);
void conv1d_forward_scalar(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_size, size_t length);
void conv2d_forward_scalar(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_height, size_t kernel_width, size_t height, size_t width);
void relu_epilogue_scalar(float* data, size_t length);

/* Hardware-Optimized AVX2 + FMA (+ OpenMP) Kernels (with automatic Scalar fallback) */
void linear_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_features, size_t out_features);
void linear_batch_forward_fused_avx2(const float* input, const float* weights, const float* bias, float* output, size_t batch, size_t in_features, size_t out_features, NNActivationKind act, float alpha);
void conv1d_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_size, size_t length);
void conv1d_forward_fused_relu_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_size, size_t length);
void conv2d_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_height, size_t kernel_width, size_t height, size_t width);
void conv2d_forward_fused_relu_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_channels, size_t out_channels, size_t kernel_height, size_t kernel_width, size_t height, size_t width);
void relu_epilogue_avx2(float* data, size_t length);

#ifdef __cplusplus
}
#endif

#endif /* NEURAL_INFERENCE_KERNELS_H */
