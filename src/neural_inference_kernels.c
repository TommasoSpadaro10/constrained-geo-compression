#include "neural_inference_kernels.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif

/* ==========================================================================
 * 1. SCALAR REFERENCE IMPLEMENTATIONS (Ground Truth)
 * ========================================================================== */

void linear_forward_scalar(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_features,
    size_t out_features)
{
    for (size_t i = 0; i < out_features; ++i) {
        const float* restrict w_row = weights + i * in_features;
        float acc = 0.0f;
        for (size_t j = 0; j < in_features; ++j) {
            acc += w_row[j] * input[j];
        }
        output[i] = acc + (bias ? bias[i] : 0.0f);
    }
}

void relu_epilogue_scalar(float* data, size_t length) {
    for (size_t i = 0; i < length; ++i) {
        data[i] = (data[i] > 0.0f) ? data[i] : 0.0f;
    }
}

void conv1d_forward_scalar(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t length)
{
    if (length == 0 || out_channels == 0 || in_channels == 0 || kernel_size == 0) return;

    const ptrdiff_t pad   = (ptrdiff_t)(kernel_size / 2);
    const ptrdiff_t len_s = (ptrdiff_t)length;

    for (size_t oc = 0; oc < out_channels; ++oc) {
        float* restrict out_ch = output + oc * length;
        const float b_val = bias ? bias[oc] : 0.0f;

        for (ptrdiff_t pos = 0; pos < len_s; ++pos) {
            float acc = b_val;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict w_ker = weights + (oc * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const ptrdiff_t in_pos = pos + (ptrdiff_t)k - pad;
                    if (in_pos >= 0 && in_pos < len_s) {
                        acc += w_ker[k] * in_ch[in_pos];
                    }
                }
            }
            out_ch[pos] = acc;
        }
    }
}

void conv2d_forward_scalar(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_height,
    size_t kernel_width,
    size_t height,
    size_t width)
{
    if (height == 0 || width == 0 || out_channels == 0 || in_channels == 0 ||
        kernel_height == 0 || kernel_width == 0) {
        return;
    }

    const size_t plane    = height * width;
    const ptrdiff_t pad_h = (ptrdiff_t)(kernel_height / 2);
    const ptrdiff_t pad_w = (ptrdiff_t)(kernel_width / 2);
    const ptrdiff_t h_s   = (ptrdiff_t)height;
    const ptrdiff_t w_s   = (ptrdiff_t)width;

    for (size_t oc = 0; oc < out_channels; ++oc) {
        float* restrict out_ch = output + oc * plane;
        const float b_val = bias ? bias[oc] : 0.0f;

        for (ptrdiff_t y = 0; y < h_s; ++y) {
            float* restrict out_row = out_ch + (size_t)y * width;
            for (ptrdiff_t x = 0; x < w_s; ++x) {
                float acc = b_val;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict w_ker = weights + (oc * in_channels + ic) * kernel_height * kernel_width;
                    for (size_t kh = 0; kh < kernel_height; ++kh) {
                        const ptrdiff_t iy = y + (ptrdiff_t)kh - pad_h;
                        if (iy < 0 || iy >= h_s) continue;
                        const float* restrict in_row = in_ch + (size_t)iy * width;
                        const float* restrict w_row  = w_ker + kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const ptrdiff_t ix = x + (ptrdiff_t)kw - pad_w;
                            if (ix >= 0 && ix < w_s) {
                                acc += w_row[kw] * in_row[ix];
                            }
                        }
                    }
                }
                out_row[x] = acc;
            }
        }
    }
}

/* ==========================================================================
 * 2. HARDWARE-OPTIMIZED AVX2 + FMA IMPLEMENTATIONS
 * ========================================================================== */

#ifdef __AVX2__
static inline float hsum256_ps(__m256 v) {
    __m128 low  = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    __m128 sum  = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(sum);
    __m128 sums = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

void linear_forward_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_features,
    size_t out_features)
{
#ifdef __AVX2__
    for (size_t i = 0; i < out_features; ++i) {
        const float* restrict w_row = weights + i * in_features;
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        __m256 sum2 = _mm256_setzero_ps();
        __m256 sum3 = _mm256_setzero_ps();
        size_t j = 0;

        /* 4-way independent FMA accumulators (32 floats/iter) to hide FMA pipeline latency */
        for (; j + 32 <= in_features; j += 32) {
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + j +  0), _mm256_loadu_ps(input + j +  0), sum0);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + j +  8), _mm256_loadu_ps(input + j +  8), sum1);
            sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + j + 16), _mm256_loadu_ps(input + j + 16), sum2);
            sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + j + 24), _mm256_loadu_ps(input + j + 24), sum3);
        }

        __m256 sum = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
        for (; j + 8 <= in_features; j += 8) {
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + j), _mm256_loadu_ps(input + j), sum);
        }

        float result = hsum256_ps(sum);
        for (; j < in_features; ++j) {
            result += w_row[j] * input[j];
        }

        output[i] = result + (bias ? bias[i] : 0.0f);
    }
#else
    linear_forward_scalar(input, weights, bias, output, in_features, out_features);
#endif
}

void relu_epilogue_avx2(float* data, size_t length) {
#ifdef __AVX2__
    const __m256 zero = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 8 <= length; i += 8) {
        __m256 x = _mm256_loadu_ps(data + i);
        _mm256_storeu_ps(data + i, _mm256_max_ps(x, zero));
    }

    for (; i < length; ++i) {
        data[i] = (data[i] > 0.0f) ? data[i] : 0.0f;
    }
#else
    relu_epilogue_scalar(data, length);
#endif
}

/* Conv1D with centered zero-padding (pad = kernel_size / 2) and 4-OC x 2-YMM (8-accumulator) register tiling */
void conv1d_forward_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t length)
{
#ifdef __AVX2__
    if (length == 0 || out_channels == 0 || in_channels == 0 || kernel_size == 0) return;

    const ptrdiff_t pad       = (ptrdiff_t)(kernel_size / 2);
    const ptrdiff_t right_pad = (ptrdiff_t)kernel_size - 1 - pad;
    const ptrdiff_t len_s     = (ptrdiff_t)length;

    const ptrdiff_t left_end    = (pad < len_s) ? pad : len_s;
    const ptrdiff_t right_cand  = len_s - right_pad;
    const ptrdiff_t right_start = (right_cand > left_end) ? right_cand : left_end;

    size_t oc = 0;
    for (; oc + 4 <= out_channels; oc += 4) {
        float* restrict out0 = output + (oc + 0) * length;
        float* restrict out1 = output + (oc + 1) * length;
        float* restrict out2 = output + (oc + 2) * length;
        float* restrict out3 = output + (oc + 3) * length;

        const float b0 = bias ? bias[oc + 0] : 0.0f;
        const float b1 = bias ? bias[oc + 1] : 0.0f;
        const float b2 = bias ? bias[oc + 2] : 0.0f;
        const float b3 = bias ? bias[oc + 3] : 0.0f;

        const __m256 vb0 = _mm256_set1_ps(b0);
        const __m256 vb1 = _mm256_set1_ps(b1);
        const __m256 vb2 = _mm256_set1_ps(b2);
        const __m256 vb3 = _mm256_set1_ps(b3);

        for (ptrdiff_t pos = 0; pos < left_end; ++pos) {
            float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * kernel_size;
                const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * kernel_size;
                const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * kernel_size;
                const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const ptrdiff_t in_pos = pos + (ptrdiff_t)k - pad;
                    if (in_pos >= 0 && in_pos < len_s) {
                        const float v = in_ch[in_pos];
                        a0 += wk0[k] * v; a1 += wk1[k] * v; a2 += wk2[k] * v; a3 += wk3[k] * v;
                    }
                }
            }
            out0[pos] = a0; out1[pos] = a1; out2[pos] = a2; out3[pos] = a3;
        }

        ptrdiff_t pos = left_end;
        for (; pos + 16 <= right_start; pos += 16) {
            __m256 c00 = vb0, c01 = vb0;
            __m256 c10 = vb1, c11 = vb1;
            __m256 c20 = vb2, c21 = vb2;
            __m256 c30 = vb3, c31 = vb3;

            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * kernel_size;
                const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * kernel_size;
                const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * kernel_size;
                const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const float* restrict src = in_ch + (pos + (ptrdiff_t)k - pad);
                    const __m256 vin0 = _mm256_loadu_ps(src + 0);
                    const __m256 vin1 = _mm256_loadu_ps(src + 8);
                    const __m256 vw0 = _mm256_set1_ps(wk0[k]);
                    const __m256 vw1 = _mm256_set1_ps(wk1[k]);
                    const __m256 vw2 = _mm256_set1_ps(wk2[k]);
                    const __m256 vw3 = _mm256_set1_ps(wk3[k]);
                    c00 = _mm256_fmadd_ps(vw0, vin0, c00); c01 = _mm256_fmadd_ps(vw0, vin1, c01);
                    c10 = _mm256_fmadd_ps(vw1, vin0, c10); c11 = _mm256_fmadd_ps(vw1, vin1, c11);
                    c20 = _mm256_fmadd_ps(vw2, vin0, c20); c21 = _mm256_fmadd_ps(vw2, vin1, c21);
                    c30 = _mm256_fmadd_ps(vw3, vin0, c30); c31 = _mm256_fmadd_ps(vw3, vin1, c31);
                }
            }
            _mm256_storeu_ps(out0 + pos + 0, c00); _mm256_storeu_ps(out0 + pos + 8, c01);
            _mm256_storeu_ps(out1 + pos + 0, c10); _mm256_storeu_ps(out1 + pos + 8, c11);
            _mm256_storeu_ps(out2 + pos + 0, c20); _mm256_storeu_ps(out2 + pos + 8, c21);
            _mm256_storeu_ps(out3 + pos + 0, c30); _mm256_storeu_ps(out3 + pos + 8, c31);
        }

        for (; pos + 8 <= right_start; pos += 8) {
            __m256 c0 = vb0, c1 = vb1, c2 = vb2, c3 = vb3;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * kernel_size;
                const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * kernel_size;
                const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * kernel_size;
                const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const __m256 vin = _mm256_loadu_ps(in_ch + (pos + (ptrdiff_t)k - pad));
                    c0 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k]), vin, c0);
                    c1 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k]), vin, c1);
                    c2 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k]), vin, c2);
                    c3 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k]), vin, c3);
                }
            }
            _mm256_storeu_ps(out0 + pos, c0);
            _mm256_storeu_ps(out1 + pos, c1);
            _mm256_storeu_ps(out2 + pos, c2);
            _mm256_storeu_ps(out3 + pos, c3);
        }

        if (pos < right_start && (right_start - left_end) >= 8) {
            const ptrdiff_t tpos = right_start - 8;
            __m256 c0 = vb0, c1 = vb1, c2 = vb2, c3 = vb3;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * kernel_size;
                const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * kernel_size;
                const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * kernel_size;
                const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const __m256 vin = _mm256_loadu_ps(in_ch + (tpos + (ptrdiff_t)k - pad));
                    c0 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k]), vin, c0);
                    c1 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k]), vin, c1);
                    c2 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k]), vin, c2);
                    c3 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k]), vin, c3);
                }
            }
            _mm256_storeu_ps(out0 + tpos, c0);
            _mm256_storeu_ps(out1 + tpos, c1);
            _mm256_storeu_ps(out2 + tpos, c2);
            _mm256_storeu_ps(out3 + tpos, c3);
            pos = right_start;
        }

        for (; pos < right_start; ++pos) {
            float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * kernel_size;
                const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * kernel_size;
                const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * kernel_size;
                const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const float v = in_ch[pos + (ptrdiff_t)k - pad];
                    a0 += wk0[k] * v; a1 += wk1[k] * v; a2 += wk2[k] * v; a3 += wk3[k] * v;
                }
            }
            out0[pos] = a0; out1[pos] = a1; out2[pos] = a2; out3[pos] = a3;
        }

        for (ptrdiff_t rpos = right_start; rpos < len_s; ++rpos) {
            float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * kernel_size;
                const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * kernel_size;
                const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * kernel_size;
                const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const ptrdiff_t in_pos = rpos + (ptrdiff_t)k - pad;
                    if (in_pos >= 0 && in_pos < len_s) {
                        const float v = in_ch[in_pos];
                        a0 += wk0[k] * v; a1 += wk1[k] * v; a2 += wk2[k] * v; a3 += wk3[k] * v;
                    }
                }
            }
            out0[rpos] = a0; out1[rpos] = a1; out2[rpos] = a2; out3[rpos] = a3;
        }
    }

    for (; oc < out_channels; ++oc) {
        float* restrict out_ch = output + oc * length;
        const float b_val = bias ? bias[oc] : 0.0f;
        const __m256 vb = _mm256_set1_ps(b_val);

        for (ptrdiff_t pos = 0; pos < left_end; ++pos) {
            float acc = b_val;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict w_ker = weights + (oc * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const ptrdiff_t in_pos = pos + (ptrdiff_t)k - pad;
                    if (in_pos >= 0 && in_pos < len_s) {
                        acc += w_ker[k] * in_ch[in_pos];
                    }
                }
            }
            out_ch[pos] = acc;
        }

        ptrdiff_t pos = left_end;
        for (; pos + 32 <= right_start; pos += 32) {
            __m256 v0 = vb, v1 = vb, v2 = vb, v3 = vb;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict w_ker = weights + (oc * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const __m256 vw = _mm256_set1_ps(w_ker[k]);
                    const float* restrict src = in_ch + (pos + (ptrdiff_t)k - pad);
                    v0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src +  0), v0);
                    v1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src +  8), v1);
                    v2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + 16), v2);
                    v3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + 24), v3);
                }
            }
            _mm256_storeu_ps(out_ch + pos +  0, v0);
            _mm256_storeu_ps(out_ch + pos +  8, v1);
            _mm256_storeu_ps(out_ch + pos + 16, v2);
            _mm256_storeu_ps(out_ch + pos + 24, v3);
        }

        for (; pos + 8 <= right_start; pos += 8) {
            __m256 v0 = vb;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict w_ker = weights + (oc * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const __m256 vw = _mm256_set1_ps(w_ker[k]);
                    v0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(in_ch + (pos + (ptrdiff_t)k - pad)), v0);
                }
            }
            _mm256_storeu_ps(out_ch + pos, v0);
        }

        if (pos < right_start && (right_start - left_end) >= 8) {
            const ptrdiff_t tpos = right_start - 8;
            __m256 v0 = vb;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict w_ker = weights + (oc * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const __m256 vw = _mm256_set1_ps(w_ker[k]);
                    v0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(in_ch + (tpos + (ptrdiff_t)k - pad)), v0);
                }
            }
            _mm256_storeu_ps(out_ch + tpos, v0);
            pos = right_start;
        }

        for (; pos < right_start; ++pos) {
            float acc = b_val;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict w_ker = weights + (oc * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    acc += w_ker[k] * in_ch[pos + (ptrdiff_t)k - pad];
                }
            }
            out_ch[pos] = acc;
        }

        for (ptrdiff_t rpos = right_start; rpos < len_s; ++rpos) {
            float acc = b_val;
            for (size_t ic = 0; ic < in_channels; ++ic) {
                const float* restrict in_ch = input + ic * length;
                const float* restrict w_ker = weights + (oc * in_channels + ic) * kernel_size;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const ptrdiff_t in_pos = rpos + (ptrdiff_t)k - pad;
                    if (in_pos >= 0 && in_pos < len_s) {
                        acc += w_ker[k] * in_ch[in_pos];
                    }
                }
            }
            out_ch[rpos] = acc;
        }
    }
#else
    conv1d_forward_scalar(input, weights, bias, output, in_channels, out_channels, kernel_size, length);
#endif
}

/* Conv2D with centered zero-padding (pad_h = kh/2, pad_w = kw/2) and 4-OC x 2-YMM (8-accumulator) register tiling */
void conv2d_forward_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_height,
    size_t kernel_width,
    size_t height,
    size_t width)
{
#ifdef __AVX2__
    if (height == 0 || width == 0 || out_channels == 0 || in_channels == 0 ||
        kernel_height == 0 || kernel_width == 0) {
        return;
    }

    const size_t plane        = height * width;
    const size_t k_plane      = kernel_height * kernel_width;
    const ptrdiff_t pad_h     = (ptrdiff_t)(kernel_height / 2);
    const ptrdiff_t pad_w     = (ptrdiff_t)(kernel_width / 2);
    const ptrdiff_t right_pw  = (ptrdiff_t)kernel_width - 1 - pad_w;
    const ptrdiff_t h_s       = (ptrdiff_t)height;
    const ptrdiff_t w_s       = (ptrdiff_t)width;

    const ptrdiff_t left_end_w    = (pad_w < w_s) ? pad_w : w_s;
    const ptrdiff_t right_cand_w  = w_s - right_pw;
    const ptrdiff_t right_start_w = (right_cand_w > left_end_w) ? right_cand_w : left_end_w;

    size_t oc = 0;
    for (; oc + 4 <= out_channels; oc += 4) {
        float* restrict out_ch0 = output + (oc + 0) * plane;
        float* restrict out_ch1 = output + (oc + 1) * plane;
        float* restrict out_ch2 = output + (oc + 2) * plane;
        float* restrict out_ch3 = output + (oc + 3) * plane;

        const float b0 = bias ? bias[oc + 0] : 0.0f;
        const float b1 = bias ? bias[oc + 1] : 0.0f;
        const float b2 = bias ? bias[oc + 2] : 0.0f;
        const float b3 = bias ? bias[oc + 3] : 0.0f;

        const __m256 vb0 = _mm256_set1_ps(b0);
        const __m256 vb1 = _mm256_set1_ps(b1);
        const __m256 vb2 = _mm256_set1_ps(b2);
        const __m256 vb3 = _mm256_set1_ps(b3);

        for (ptrdiff_t y = 0; y < h_s; ++y) {
            float* restrict out_r0 = out_ch0 + (size_t)y * width;
            float* restrict out_r1 = out_ch1 + (size_t)y * width;
            float* restrict out_r2 = out_ch2 + (size_t)y * width;
            float* restrict out_r3 = out_ch3 + (size_t)y * width;

            const size_t kh_start = (y < pad_h) ? (size_t)(pad_h - y) : 0u;
            const ptrdiff_t max_kh = h_s + pad_h - y;
            const size_t kh_end = ((ptrdiff_t)kernel_height < max_kh) ? kernel_height : (size_t)max_kh;

            for (ptrdiff_t x = 0; x < left_end_w; ++x) {
                float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * k_plane;
                    const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * k_plane;
                    const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * k_plane;
                    const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const size_t k_off = kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const ptrdiff_t ix = x + (ptrdiff_t)kw - pad_w;
                            if (ix >= 0 && ix < w_s) {
                                const float v = in_row[ix];
                                a0 += wk0[k_off + kw] * v;
                                a1 += wk1[k_off + kw] * v;
                                a2 += wk2[k_off + kw] * v;
                                a3 += wk3[k_off + kw] * v;
                            }
                        }
                    }
                }
                out_r0[x] = a0; out_r1[x] = a1; out_r2[x] = a2; out_r3[x] = a3;
            }

            ptrdiff_t x = left_end_w;
            for (; x + 16 <= right_start_w; x += 16) {
                __m256 c00 = vb0, c01 = vb0;
                __m256 c10 = vb1, c11 = vb1;
                __m256 c20 = vb2, c21 = vb2;
                __m256 c30 = vb3, c31 = vb3;

                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * k_plane;
                    const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * k_plane;
                    const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * k_plane;
                    const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const size_t k_off = kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const float* restrict src = in_row + (x + (ptrdiff_t)kw - pad_w);
                            const __m256 vin0 = _mm256_loadu_ps(src + 0);
                            const __m256 vin1 = _mm256_loadu_ps(src + 8);
                            const __m256 vw0 = _mm256_set1_ps(wk0[k_off + kw]);
                            const __m256 vw1 = _mm256_set1_ps(wk1[k_off + kw]);
                            const __m256 vw2 = _mm256_set1_ps(wk2[k_off + kw]);
                            const __m256 vw3 = _mm256_set1_ps(wk3[k_off + kw]);
                            c00 = _mm256_fmadd_ps(vw0, vin0, c00); c01 = _mm256_fmadd_ps(vw0, vin1, c01);
                            c10 = _mm256_fmadd_ps(vw1, vin0, c10); c11 = _mm256_fmadd_ps(vw1, vin1, c11);
                            c20 = _mm256_fmadd_ps(vw2, vin0, c20); c21 = _mm256_fmadd_ps(vw2, vin1, c21);
                            c30 = _mm256_fmadd_ps(vw3, vin0, c30); c31 = _mm256_fmadd_ps(vw3, vin1, c31);
                        }
                    }
                }
                _mm256_storeu_ps(out_r0 + x + 0, c00); _mm256_storeu_ps(out_r0 + x + 8, c01);
                _mm256_storeu_ps(out_r1 + x + 0, c10); _mm256_storeu_ps(out_r1 + x + 8, c11);
                _mm256_storeu_ps(out_r2 + x + 0, c20); _mm256_storeu_ps(out_r2 + x + 8, c21);
                _mm256_storeu_ps(out_r3 + x + 0, c30); _mm256_storeu_ps(out_r3 + x + 8, c31);
            }

            for (; x + 8 <= right_start_w; x += 8) {
                __m256 c0 = vb0, c1 = vb1, c2 = vb2, c3 = vb3;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * k_plane;
                    const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * k_plane;
                    const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * k_plane;
                    const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const size_t k_off = kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const __m256 vin = _mm256_loadu_ps(in_row + (x + (ptrdiff_t)kw - pad_w));
                            c0 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k_off + kw]), vin, c0);
                            c1 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k_off + kw]), vin, c1);
                            c2 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k_off + kw]), vin, c2);
                            c3 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k_off + kw]), vin, c3);
                        }
                    }
                }
                _mm256_storeu_ps(out_r0 + x, c0);
                _mm256_storeu_ps(out_r1 + x, c1);
                _mm256_storeu_ps(out_r2 + x, c2);
                _mm256_storeu_ps(out_r3 + x, c3);
            }

            /* Overlapping 8-wide tail eliminates scalar interior cleanup for any row >= 8 interior cols */
            if (x < right_start_w && (right_start_w - left_end_w) >= 8) {
                const ptrdiff_t tx = right_start_w - 8;
                __m256 c0 = vb0, c1 = vb1, c2 = vb2, c3 = vb3;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * k_plane;
                    const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * k_plane;
                    const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * k_plane;
                    const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const size_t k_off = kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const __m256 vin = _mm256_loadu_ps(in_row + (tx + (ptrdiff_t)kw - pad_w));
                            c0 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k_off + kw]), vin, c0);
                            c1 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k_off + kw]), vin, c1);
                            c2 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k_off + kw]), vin, c2);
                            c3 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k_off + kw]), vin, c3);
                        }
                    }
                }
                _mm256_storeu_ps(out_r0 + tx, c0);
                _mm256_storeu_ps(out_r1 + tx, c1);
                _mm256_storeu_ps(out_r2 + tx, c2);
                _mm256_storeu_ps(out_r3 + tx, c3);
                x = right_start_w;
            }

            for (; x < right_start_w; ++x) {
                float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * k_plane;
                    const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * k_plane;
                    const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * k_plane;
                    const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const size_t k_off = kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const float v = in_row[x + (ptrdiff_t)kw - pad_w];
                            a0 += wk0[k_off + kw] * v;
                            a1 += wk1[k_off + kw] * v;
                            a2 += wk2[k_off + kw] * v;
                            a3 += wk3[k_off + kw] * v;
                        }
                    }
                }
                out_r0[x] = a0; out_r1[x] = a1; out_r2[x] = a2; out_r3[x] = a3;
            }

            for (ptrdiff_t rx = right_start_w; rx < w_s; ++rx) {
                float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * k_plane;
                    const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * k_plane;
                    const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * k_plane;
                    const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const size_t k_off = kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const ptrdiff_t ix = rx + (ptrdiff_t)kw - pad_w;
                            if (ix >= 0 && ix < w_s) {
                                const float v = in_row[ix];
                                a0 += wk0[k_off + kw] * v;
                                a1 += wk1[k_off + kw] * v;
                                a2 += wk2[k_off + kw] * v;
                                a3 += wk3[k_off + kw] * v;
                            }
                        }
                    }
                }
                out_r0[rx] = a0; out_r1[rx] = a1; out_r2[rx] = a2; out_r3[rx] = a3;
            }
        }
    }

    for (; oc < out_channels; ++oc) {
        float* restrict out_ch = output + oc * plane;
        const float b_val = bias ? bias[oc] : 0.0f;
        const __m256 vb = _mm256_set1_ps(b_val);

        for (ptrdiff_t y = 0; y < h_s; ++y) {
            float* restrict out_row = out_ch + (size_t)y * width;
            const size_t kh_start = (y < pad_h) ? (size_t)(pad_h - y) : 0u;
            const ptrdiff_t max_kh = h_s + pad_h - y;
            const size_t kh_end = ((ptrdiff_t)kernel_height < max_kh) ? kernel_height : (size_t)max_kh;

            for (ptrdiff_t x = 0; x < left_end_w; ++x) {
                float acc = b_val;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict w_ker = weights + (oc * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const float* restrict w_row  = w_ker + kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const ptrdiff_t ix = x + (ptrdiff_t)kw - pad_w;
                            if (ix >= 0 && ix < w_s) {
                                acc += w_row[kw] * in_row[ix];
                            }
                        }
                    }
                }
                out_row[x] = acc;
            }

            ptrdiff_t x = left_end_w;
            for (; x + 32 <= right_start_w; x += 32) {
                __m256 v0 = vb, v1 = vb, v2 = vb, v3 = vb;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict w_ker = weights + (oc * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const float* restrict w_row  = w_ker + kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const __m256 vw = _mm256_set1_ps(w_row[kw]);
                            const float* restrict src = in_row + (x + (ptrdiff_t)kw - pad_w);
                            v0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src +  0), v0);
                            v1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src +  8), v1);
                            v2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + 16), v2);
                            v3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + 24), v3);
                        }
                    }
                }
                _mm256_storeu_ps(out_row + x +  0, v0);
                _mm256_storeu_ps(out_row + x +  8, v1);
                _mm256_storeu_ps(out_row + x + 16, v2);
                _mm256_storeu_ps(out_row + x + 24, v3);
            }

            for (; x + 8 <= right_start_w; x += 8) {
                __m256 v0 = vb;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict w_ker = weights + (oc * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const float* restrict w_row  = w_ker + kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const __m256 vw = _mm256_set1_ps(w_row[kw]);
                            v0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(in_row + (x + (ptrdiff_t)kw - pad_w)), v0);
                        }
                    }
                }
                _mm256_storeu_ps(out_row + x, v0);
            }

            if (x < right_start_w && (right_start_w - left_end_w) >= 8) {
                const ptrdiff_t tx = right_start_w - 8;
                __m256 v0 = vb;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict w_ker = weights + (oc * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const float* restrict w_row  = w_ker + kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const __m256 vw = _mm256_set1_ps(w_row[kw]);
                            v0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(in_row + (tx + (ptrdiff_t)kw - pad_w)), v0);
                        }
                    }
                }
                _mm256_storeu_ps(out_row + tx, v0);
                x = right_start_w;
            }

            for (; x < right_start_w; ++x) {
                float acc = b_val;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict w_ker = weights + (oc * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const float* restrict w_row  = w_ker + kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            acc += w_row[kw] * in_row[x + (ptrdiff_t)kw - pad_w];
                        }
                    }
                }
                out_row[x] = acc;
            }

            for (ptrdiff_t rx = right_start_w; rx < w_s; ++rx) {
                float acc = b_val;
                for (size_t ic = 0; ic < in_channels; ++ic) {
                    const float* restrict in_ch = input + ic * plane;
                    const float* restrict w_ker = weights + (oc * in_channels + ic) * k_plane;
                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                        const float* restrict in_row = in_ch + (size_t)(y + (ptrdiff_t)kh - pad_h) * width;
                        const float* restrict w_row  = w_ker + kh * kernel_width;
                        for (size_t kw = 0; kw < kernel_width; ++kw) {
                            const ptrdiff_t ix = rx + (ptrdiff_t)kw - pad_w;
                            if (ix >= 0 && ix < w_s) {
                                acc += w_row[kw] * in_row[ix];
                            }
                        }
                    }
                }
                out_row[rx] = acc;
            }
        }
    }
#else
    conv2d_forward_scalar(
        input, weights, bias, output,
        in_channels, out_channels, kernel_height, kernel_width, height, width);
#endif
}
