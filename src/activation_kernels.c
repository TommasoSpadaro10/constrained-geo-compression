#include "activation_kernels.h"
#include <math.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

float sigmoid_kernel(float x) {
    if (isnan(x)) return x;
    if (x <= -88.0f) return 0.0f;
    if (x >=  88.0f) return 1.0f;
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
    /* Clamp extreme domains to prevent x^3 overflow and -Inf * 0.0f = NaN */
    if (isnan(x)) return x;
    if (x <= -10.0f) return 0.0f;
    if (x >=  10.0f) return x;
    /* GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
    const float kSqrt2OverPi = 0.7978845608f;
    float x_cubed = x * x * x;
    float inner = kSqrt2OverPi * (x + 0.044715f * x_cubed);
    return 0.5f * x * (1.0f + tanhf(inner));
}

/* ==========================================================================
 * SCALAR REFERENCE ARRAY & VECTOR KERNELS
 * ========================================================================== */

void sigmoid_array_scalar(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = sigmoid_kernel(in[i]);
    }
}

void relu_array_scalar(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = relu_kernel(in[i]);
    }
}

void leaky_relu_array_scalar(const float* in, float* out, size_t n, float alpha) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = leaky_relu_kernel(in[i], alpha);
    }
}

void gelu_array_scalar(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = gelu_kernel(in[i]);
    }
}

float dot_product_scalar(const float* a, const float* b, size_t n) {
    float sum = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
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

/* ==========================================================================
 * HARDWARE-OPTIMIZED ARRAY & VECTOR KERNELS (AVX2 + FMA)
 * ========================================================================== */

#ifdef __AVX2__
/* High-accuracy (< 2e-7 rel err) vectorized expf(x) using Cody-Waite range reduction
 * and degree-6 Horner polynomial on [-ln(2)/2, +ln(2)/2]. Handles underflow cleanly. */
static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 vmax      = _mm256_set1_ps(88.37626266f);
    const __m256 vmin      = _mm256_set1_ps(-87.33654475f);
    const __m256 vlog2e    = _mm256_set1_ps(1.44269504088896341f);
    const __m256 vln2_hi   = _mm256_set1_ps(0.693359375f);
    const __m256 vln2_lo   = _mm256_set1_ps(-2.12194440e-4f);

    const __m256 vc6 = _mm256_set1_ps(1.388888889e-3f);
    const __m256 vc5 = _mm256_set1_ps(8.333333333e-3f);
    const __m256 vc4 = _mm256_set1_ps(4.166666667e-2f);
    const __m256 vc3 = _mm256_set1_ps(1.666666667e-1f);
    const __m256 vc2 = _mm256_set1_ps(5.000000000e-1f);
    const __m256 v1  = _mm256_set1_ps(1.0f);

    __m256 underflow_mask = _mm256_cmp_ps(x, vmin, _CMP_GT_OQ);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, vmin), vmax);

    __m256 n = _mm256_round_ps(_mm256_mul_ps(xc, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, vln2_hi, xc);
    r        = _mm256_fnmadd_ps(n, vln2_lo, r);

    __m256 p = _mm256_fmadd_ps(vc6, r, vc5);
    p        = _mm256_fmadd_ps(p,   r, vc4);
    p        = _mm256_fmadd_ps(p,   r, vc3);
    p        = _mm256_fmadd_ps(p,   r, vc2);
    p        = _mm256_fmadd_ps(p,   r, v1);
    p        = _mm256_fmadd_ps(p,   r, v1);

    __m256i ni    = _mm256_cvtps_epi32(n);
    __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    __m256  res   = _mm256_mul_ps(p, _mm256_castsi256_ps(pow2n));
    return _mm256_and_ps(res, underflow_mask);
}

static inline float hsum256_act_ps(__m256 v) {
    __m128 low  = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    __m128 s128 = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(s128);
    __m128 sums = _mm_add_ps(s128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

void sigmoid_array_kernel(const float* in, float* out, size_t n) {
#ifdef __AVX2__
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(in + i);
        __m256 nan_mask = _mm256_cmp_ps(vx, vx, _CMP_UNORD_Q);
        __m256 vneg = _mm256_sub_ps(vzero, vx);
        __m256 vexp = fast_exp_avx2(vneg);
        __m256 vsig = _mm256_div_ps(vone, _mm256_add_ps(vone, vexp));
        vsig = _mm256_blendv_ps(vsig, vx, nan_mask);
        _mm256_storeu_ps(out + i, vsig);
    }
    for (; i < n; ++i) {
        out[i] = sigmoid_kernel(in[i]);
    }
#else
    sigmoid_array_scalar(in, out, n);
#endif
}

void relu_array_kernel(const float* in, float* out, size_t n) {
#ifdef __AVX2__
    const __m256 vzero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(in + i);
        _mm256_storeu_ps(out + i, _mm256_max_ps(vx, vzero));
    }
    for (; i < n; ++i) {
        out[i] = relu_kernel(in[i]);
    }
#else
    relu_array_scalar(in, out, n);
#endif
}

void leaky_relu_array_kernel(const float* in, float* out, size_t n, float alpha) {
#ifdef __AVX2__
    const __m256 vzero  = _mm256_setzero_ps();
    const __m256 valpha = _mm256_set1_ps(alpha);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx      = _mm256_loadu_ps(in + i);
        __m256 vscaled = _mm256_mul_ps(vx, valpha);
        __m256 vmask   = _mm256_cmp_ps(vx, vzero, _CMP_GT_OQ);
        _mm256_storeu_ps(out + i, _mm256_blendv_ps(vscaled, vx, vmask));
    }
    for (; i < n; ++i) {
        out[i] = leaky_relu_kernel(in[i], alpha);
    }
#else
    leaky_relu_array_scalar(in, out, n, alpha);
#endif
}

void tanh_array_kernel(const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = tanh_kernel(in[i]);
    }
}

void gelu_array_kernel(const float* in, float* out, size_t n) {
    gelu_array_scalar(in, out, n);
}

void softmax_array_kernel(const float* in, float* out, size_t n) {
    if (n == 0) return;

    float max_val = -INFINITY;
    size_t pos_inf_count = 0;
    size_t pos_inf_idx   = 0;

    for (size_t i = 0; i < n; ++i) {
        float v = in[i];
        if (isnan(v)) {
            for (size_t j = 0; j < n; ++j) {
                out[j] = NAN;
            }
            return;
        }
        if (isinf(v) && v > 0.0f) {
            ++pos_inf_count;
            pos_inf_idx = i;
        }
        if (v > max_val) {
            max_val = v;
        }
    }

    if (pos_inf_count > 1) {
        for (size_t j = 0; j < n; ++j) {
            out[j] = NAN;
        }
        return;
    }

    if (pos_inf_count == 1) {
        for (size_t j = 0; j < n; ++j) {
            out[j] = (j == pos_inf_idx) ? 1.0f : 0.0f;
        }
        return;
    }

    if (!isfinite(max_val)) {
        const float uniform = 1.0f / (float)n;
        for (size_t j = 0; j < n; ++j) {
            out[j] = uniform;
        }
        return;
    }

    double sum = 0.0;
#ifdef __AVX2__
    const __m256 vmax = _mm256_set1_ps(max_val);
    __m256 vsum = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_sub_ps(_mm256_loadu_ps(in + i), vmax);
        __m256 ve = fast_exp_avx2(vx);
        _mm256_storeu_ps(out + i, ve);
        vsum = _mm256_add_ps(vsum, ve);
    }
    sum = (double)hsum256_act_ps(vsum);
    for (; i < n; ++i) {
        float e = expf(in[i] - max_val);
        out[i] = e;
        sum += (double)e;
    }

    const float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : (1.0f / (float)n);
    const __m256 vinv = _mm256_set1_ps(inv_sum);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), vinv));
    }
    for (; i < n; ++i) {
        out[i] *= inv_sum;
    }
#else
    for (size_t i = 0; i < n; ++i) {
        float e = expf(in[i] - max_val);
        out[i] = e;
        sum += (double)e;
    }

    const float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : (1.0f / (float)n);
    for (size_t i = 0; i < n; ++i) {
        out[i] *= inv_sum;
    }
#endif
}

float dot_product_kernel(const float* a, const float* b, size_t n) {
#ifdef __AVX2__
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 32 <= n; i += 32) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), sum3);
    }

    __m256 sum = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    for (; i + 8 <= n; i += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
    }

    __m128 low  = _mm256_castps256_ps128(sum);
    __m128 high = _mm256_extractf128_ps(sum, 1);
    __m128 s128 = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(s128);
    __m128 sums = _mm_add_ps(s128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float result = _mm_cvtss_f32(sums);

    for (; i < n; ++i) {
        result += a[i] * b[i];
    }
    return result;
#else
    return dot_product_scalar(a, b, n);
#endif
}

void matvec_mul_kernel(const float* mat, const float* vec, float* out, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        out[r] = dot_product_kernel(&mat[r * cols], vec, cols);
    }
}
