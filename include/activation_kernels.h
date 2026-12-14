#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Single-value activation kernels in C */
float sigmoid_kernel(float x);
float relu_kernel(float x);
float leaky_relu_kernel(float x, float alpha);
float tanh_kernel(float x);
float gelu_kernel(float x);

/* Scalar reference array & vector kernels in C */
void sigmoid_array_scalar(const float* in, float* out, size_t n);
void relu_array_scalar(const float* in, float* out, size_t n);
void leaky_relu_array_scalar(const float* in, float* out, size_t n, float alpha);
void gelu_array_scalar(const float* in, float* out, size_t n);
float dot_product_scalar(const float* a, const float* b, size_t n);

/* Vectorized array activation kernels in C */
void sigmoid_array_kernel(const float* in, float* out, size_t n);
void relu_array_kernel(const float* in, float* out, size_t n);
void leaky_relu_array_kernel(const float* in, float* out, size_t n, float alpha);
void tanh_array_kernel(const float* in, float* out, size_t n);
void gelu_array_kernel(const float* in, float* out, size_t n);
void softmax_array_kernel(const float* in, float* out, size_t n);

/* Core matrix/vector math kernels in C */
float dot_product_kernel(const float* a, const float* b, size_t n);
void matvec_mul_kernel(const float* mat, const float* vec, float* out, size_t rows, size_t cols);

#ifdef __cplusplus
}
#endif
