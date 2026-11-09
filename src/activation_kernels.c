#include "activation_kernels.h"
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

float sigmoid_kernel(float x) {
    if (x >= 45.0f) return 1.0f;
    if (x <= -45.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

float relu_kernel(float x) {
    return x > 0.0f ? x : 0.0f;
}

float leaky_relu_kernel(float x, float alpha) {
    return x > 0.0f ? x : (alpha * x);
}

float tanh_kernel(float x) {
    return tanhf(x);
}

float gelu_kernel(float x) {
    /* GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
    const float kSqrt2OverPi = 0.7978845608f;
    float x_cubed = x * x * x;
    float inner = kSqrt2OverPi * (x + 0.044715f * x_cubed);
    return 0.5f * x * (1.0f + tanhf(inner));
}

void sigmoid_array_kernel(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = sigmoid_kernel(in[i]);
    }
}

void relu_array_kernel(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = relu_kernel(in[i]);
    }
}

void leaky_relu_array_kernel(const float* in, float* out, size_t n, float alpha) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = leaky_relu_kernel(in[i], alpha);
    }
}

void tanh_array_kernel(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = tanh_kernel(in[i]);
    }
}

void gelu_array_kernel(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = gelu_kernel(in[i]);
    }
}

void softmax_array_kernel(const float* in, float* out, size_t n) {
    if (n == 0) return;
    float max_val = in[0];
    for (size_t i = 1; i < n; ++i) {
        if (in[i] > max_val) max_val = in[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        out[i] = expf(in[i] - max_val);
        sum += out[i];
    }
    float inv_sum = 1.0f / (sum > 0.0f ? sum : 1.0f);
    for (size_t i = 0; i < n; ++i) {
        out[i] *= inv_sum;
    }
}

float dot_product_kernel(const float* a, const float* b, size_t n) {
    float sum = 0.0f;
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        sum += a[i]     * b[i]
             + a[i + 1] * b[i + 1]
             + a[i + 2] * b[i + 2]
             + a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void matvec_mul_kernel(const float* mat, const float* vec, float* out, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        out[r] = dot_product_kernel(&mat[r * cols], vec, cols);
    }
}
