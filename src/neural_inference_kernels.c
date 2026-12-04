#include "neural_inference_kernels.h"
#include <immintrin.h>

static inline float hsum256_ps(__m256 v) {
 __m128 low = _mm256_castps256_ps128(v);
 __m128 high = _mm256_extractf128_ps(v, 1);
 __m128 sum = _mm_add_ps(low, high);
 __m128 shuf = _mm_movehdup_ps(sum);
 __m128 sums = _mm_add_ps(sum, shuf);
 shuf = _mm_movehl_ps(shuf, sums);
 sums = _mm_add_ss(sums, shuf);
 return _mm_cvtss_f32(sums);
}

void linear_forward_avx2(const float* input, const float* weights, const float* bias, float* output, size_t in_features, size_t out_features) {
 for (size_t i = 0; i < out_features; ++i) {
 const float* w_row = &weights[i * in_features];
 __m256 sum = _mm256_setzero_ps();
 size_t j = 0;

 for (; j + 8 <= in_features; j += 8) {
 __m256 w = _mm256_loadu_ps(w_row + j);
 __m256 x = _mm256_loadu_ps(input + j);
 sum = _mm256_fmadd_ps(w, x, sum);
 }

 float result = hsum256_ps(sum);
 for (; j < in_features; ++j) {
 result += w_row[j] * input[j];
 }

 output[i] = result + (bias ? bias[i] : 0.0f);
 }
}

void relu_epilogue_avx2(float* data, size_t length) {
 const __m256 zero = _mm256_setzero_ps();
 size_t i = 0;

 for (; i + 8 <= length; i += 8) {
 __m256 x = _mm256_loadu_ps(&data[i]);
 _mm256_storeu_ps(&data[i], _mm256_max_ps(x, zero));
 }

 for (; i < length; ++i) {
 data[i] = (data[i] > 0.0f) ? data[i] : 0.0f;
 }
}

/* Conv1D with centered zero-padding (pad = kernel_size / 2), matching PyTorch nn.Conv1d(..., padding=k//2) */
void conv1d_forward_avx2(
 const float* input,
 const float* weights,
 const float* bias,
 float* output,
 size_t in_channels,
 size_t out_channels,
 size_t kernel_size,
 size_t length)
{
 if (length == 0 || out_channels == 0 || in_channels == 0 || kernel_size == 0) return;

 const ptrdiff_t pad = (ptrdiff_t)(kernel_size / 2);
 const ptrdiff_t len_s = (ptrdiff_t)length;

 for (size_t oc = 0; oc < out_channels; ++oc) {
 float* out_ch = output + oc * length;
 const float b_val = bias ? bias[oc] : 0.0f;
 const __m256 vb = _mm256_set1_ps(b_val);

 size_t i = 0;
 for (; i + 8 <= length; i += 8) {
 _mm256_storeu_ps(out_ch + i, vb);
 }
 for (; i < length; ++i) {
 out_ch[i] = b_val;
 }

 for (size_t ic = 0; ic < in_channels; ++ic) {
 const float* in_ch = input + ic * length;
 const float* w_ker = weights + (oc * in_channels + ic) * kernel_size;

 for (size_t k = 0; k < kernel_size; ++k) {
 const float w_val = w_ker[k];
 const __m256 vw = _mm256_set1_ps(w_val);
 const ptrdiff_t shift = (ptrdiff_t)k - pad;

 // Valid output index range [i_start, i_end) where 0 <= i + shift < length
 ptrdiff_t i_start = (shift < 0) ? -shift : 0;
 ptrdiff_t i_end = (shift > 0) ? (len_s - shift) : len_s;
 if (i_start >= i_end) continue;

 ptrdiff_t pos = i_start;
 for (; pos + 8 <= i_end; pos += 8) {
 __m256 vx = _mm256_loadu_ps(in_ch + pos + shift);
 __m256 vy = _mm256_loadu_ps(out_ch + pos);
 vy = _mm256_fmadd_ps(vw, vx, vy);
 _mm256_storeu_ps(out_ch + pos, vy);
 }
 for (; pos < i_end; ++pos) {
 out_ch[pos] += w_val * in_ch[pos + shift];
 }
 }
 }
 }
}

/* Conv2D with centered zero-padding (pad_h = kh/2, pad_w = kw/2), AVX2-vectorized along width */
void conv2d_forward_avx2(
 const float* input,
 const float* weights,
 const float* bias,
 float* output,
 size_t in_channels,
 size_t out_channels,
 size_t kernel_height,
 size_t kernel_width,
 size_t height,
 size_t width)
{
 if (height == 0 || width == 0 || out_channels == 0 || in_channels == 0) return;

 const size_t plane = height * width;
 const ptrdiff_t pad_h = (ptrdiff_t)(kernel_height / 2);
 const ptrdiff_t pad_w = (ptrdiff_t)(kernel_width / 2);
 const ptrdiff_t h_s = (ptrdiff_t)height;
 const ptrdiff_t w_s = (ptrdiff_t)width;

 for (size_t oc = 0; oc < out_channels; ++oc) {
 float* out_ch = output + oc * plane;
 const float b_val = bias ? bias[oc] : 0.0f;
 const __m256 vb = _mm256_set1_ps(b_val);

 size_t idx = 0;
 for (; idx + 8 <= plane; idx += 8) {
 _mm256_storeu_ps(out_ch + idx, vb);
 }
 for (; idx < plane; ++idx) {
 out_ch[idx] = b_val;
 }

 for (size_t ic = 0; ic < in_channels; ++ic) {
 const float* in_ch = input + ic * plane;
 const float* w_ker = weights + (oc * in_channels + ic) * kernel_height * kernel_width;

 for (size_t kh = 0; kh < kernel_height; ++kh) {
 const ptrdiff_t dh = (ptrdiff_t)kh - pad_h;
 const ptrdiff_t y_start = (dh < 0) ? -dh : 0;
 const ptrdiff_t y_end = (dh > 0) ? (h_s - dh) : h_s;

 for (size_t kw = 0; kw < kernel_width; ++kw) {
 const float w_val = w_ker[kh * kernel_width + kw];
 const __m256 vw = _mm256_set1_ps(w_val);
 const ptrdiff_t dw = (ptrdiff_t)kw - pad_w;
 const ptrdiff_t x_start = (dw < 0) ? -dw : 0;
 const ptrdiff_t x_end = (dw > 0) ? (w_s - dw) : w_s;
 if (x_start >= x_end) continue;

 for (ptrdiff_t y = y_start; y < y_end; ++y) {
 const float* in_row = in_ch + (size_t)(y + dh) * width;
 float* out_row = out_ch + (size_t)y * width;
 ptrdiff_t x = x_start;
 for (; x + 8 <= x_end; x += 8) {
 __m256 vx = _mm256_loadu_ps(in_row + x + dw);
 __m256 vy = _mm256_loadu_ps(out_row + x);
 vy = _mm256_fmadd_ps(vw, vx, vy);
 _mm256_storeu_ps(out_row + x, vy);
 }
 for (; x < x_end; ++x) {
 out_row[x] += w_val * in_row[x + dw];
 }
 }
 }
 }
 }
 }
}
