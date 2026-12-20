#include "neural_inference_kernels.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

static NNHwConfig g_hw_cfg = {
    0,       /* omp_threads_gemm (0 = OpenMP default) */
    0,       /* omp_threads_conv1d */
    0,       /* omp_threads_conv2d */
    262144u, /* omp_min_work_gemm */
    262144u, /* omp_min_work_conv1d */
    262144u  /* omp_min_work_conv2d */
};

static char g_hw_profile_path[512] = "";

void nn_set_hw_config(const NNHwConfig* cfg) {
    if (!cfg) return;
    g_hw_cfg = *cfg;
}

void nn_get_hw_config(NNHwConfig* cfg) {
    if (!cfg) return;
    *cfg = g_hw_cfg;
}

const char* nn_get_loaded_hw_profile_path(void) {
    return g_hw_profile_path;
}

static int parse_json_ll_field(const char* json, const char* quoted_key, long long* out_val) {
    const char* pos = strstr(json, quoted_key);
    if (!pos) return -1;
    pos += strlen(quoted_key);
    while (*pos == ' ' || *pos == '\t' || *pos == '\r' || *pos == '\n') ++pos;
    if (*pos != ':') return -1;
    ++pos;
    while (*pos == ' ' || *pos == '\t' || *pos == '\r' || *pos == '\n') ++pos;
    if (*pos != '-' && !isdigit((unsigned char)*pos)) return -1;

    char* endptr = NULL;
    long long v = strtoll(pos, &endptr, 10);
    if (endptr == pos) return -1;
    /* Ensure token terminates at JSON delimiter/whitespace (reject floats like 12.34 or trailing junk) */
    if (*endptr != ',' && *endptr != '}' && *endptr != ' ' && *endptr != '\t' &&
        *endptr != '\r' && *endptr != '\n' && *endptr != '\0') {
        return -1;
    }
    *out_val = v;
    return 0;
}

int nn_load_hw_config_json(const char* filepath) {
    if (!filepath || filepath[0] == '\0') return -1;
    FILE* f = fopen(filepath, "rb");
    if (!f) return -1;

    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    int hit_eof = (n < sizeof(buf) - 1) || (fgetc(f) == EOF);
    fclose(f);
    if (n == 0 || !hit_eof) return -1;
    buf[n] = '\0';

    long long t_gemm = 0, t_c1d = 0, t_c2d = 0;
    long long mw_gemm = 0, mw_c1d = 0, mw_c2d = 0;

    if (parse_json_ll_field(buf, "\"omp_threads_gemm\"", &t_gemm) != 0) return -1;
    if (parse_json_ll_field(buf, "\"omp_threads_conv1d\"", &t_c1d) != 0) return -1;
    if (parse_json_ll_field(buf, "\"omp_threads_conv2d\"", &t_c2d) != 0) return -1;
    if (parse_json_ll_field(buf, "\"omp_min_work_gemm\"", &mw_gemm) != 0) return -1;
    if (parse_json_ll_field(buf, "\"omp_min_work_conv1d\"", &mw_c1d) != 0) return -1;
    if (parse_json_ll_field(buf, "\"omp_min_work_conv2d\"", &mw_c2d) != 0) return -1;

    if (t_gemm < 0 || t_gemm > 256 || t_c1d < 0 || t_c1d > 256 || t_c2d < 0 || t_c2d > 256) {
        return -1;
    }
    const long long max_work = (long long)(1ULL << 40);
    if (mw_gemm < 0 || mw_gemm > max_work ||
        mw_c1d  < 0 || mw_c1d  > max_work ||
        mw_c2d  < 0 || mw_c2d  > max_work) {
        return -1;
    }

    NNHwConfig next_cfg;
    next_cfg.omp_threads_gemm    = (int)t_gemm;
    next_cfg.omp_threads_conv1d  = (int)t_c1d;
    next_cfg.omp_threads_conv2d  = (int)t_c2d;
    next_cfg.omp_min_work_gemm   = (size_t)mw_gemm;
    next_cfg.omp_min_work_conv1d = (size_t)mw_c1d;
    next_cfg.omp_min_work_conv2d = (size_t)mw_c2d;

    g_hw_cfg = next_cfg;
    snprintf(g_hw_profile_path, sizeof(g_hw_profile_path), "%s", filepath);
    return 0;
}

int nn_autoload_hw_config(void) {
    const char* env_path = getenv("NN_HW_PROFILE");
    if (env_path && env_path[0] != '\0') {
        return nn_load_hw_config_json(env_path);
    }

    const char* candidates[] = {
        "models/hw_profile.json",
        "../models/hw_profile.json",
        "../../models/hw_profile.json",
#ifdef NN_DEFAULT_HW_PROFILE_PATH
        NN_DEFAULT_HW_PROFILE_PATH,
#endif
        NULL
    };

    for (size_t i = 0; candidates[i] != NULL; ++i) {
        if (nn_load_hw_config_json(candidates[i]) == 0) {
            return 0;
        }
    }
    return -1;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor))
static void nn_init_hw_config_autoload(void) {
    const char* disable = getenv("NN_DISABLE_HW_AUTOLOAD");
    if (disable && disable[0] == '1') return;
    (void)nn_autoload_hw_config();
}
#endif

static inline float apply_fused_act_scalar(float v, NNActivationKind act, float alpha) {
    if (act == NN_ACT_RELU) return (v > 0.0f) ? v : 0.0f;
    if (act == NN_ACT_LEAKY_RELU) return (v > 0.0f) ? v : (alpha * v);
    return v;
}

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

void linear_batch_forward_fused_scalar(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t batch,
    size_t in_features,
    size_t out_features,
    NNActivationKind act,
    float alpha)
{
    for (size_t b = 0; b < batch; ++b) {
        const float* restrict x_row = input + b * in_features;
        float* restrict y_row = output + b * out_features;
        for (size_t oc = 0; oc < out_features; ++oc) {
            const float* restrict w_row = weights + oc * in_features;
            float acc = bias ? bias[oc] : 0.0f;
            for (size_t k = 0; k < in_features; ++k) {
                acc += w_row[k] * x_row[k];
            }
            y_row[oc] = apply_fused_act_scalar(acc, act, alpha);
        }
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

/* 4-way parallel horizontal sum: reduces 4 __m256 vectors into [sum(v0), sum(v1), sum(v2), sum(v3)] in 4 instructions */
static inline __m128 hsum4_256_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m256 h01 = _mm256_hadd_ps(v0, v1);
    __m256 h23 = _mm256_hadd_ps(v2, v3);
    __m256 s   = _mm256_hadd_ps(h01, h23);
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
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

/* Batch-Blocked 4x2 Register-Tiled GEMM + Fused Bias/ReLU/LeakyReLU Epilogue (AVX2/FMA + OpenMP) */
void linear_batch_forward_fused_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t batch,
    size_t in_features,
    size_t out_features,
    NNActivationKind act,
    float alpha)
{
#ifdef __AVX2__
    if (batch == 0 || out_features == 0) return;

    const size_t b_blocks = batch / 4;
    const size_t total_macs = batch * in_features * out_features;
#ifdef _OPENMP
    const int nt = (g_hw_cfg.omp_threads_gemm > 0) ? g_hw_cfg.omp_threads_gemm : omp_get_max_threads();
#else
    const int nt = 1;
    (void)nt;
#endif

    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && b_blocks >= 4 && total_macs >= g_hw_cfg.omp_min_work_gemm)
    for (size_t b_blk = 0; b_blk < b_blocks; ++b_blk) {
        const size_t b = b_blk * 4;
        const float* restrict x0 = input + (b + 0) * in_features;
        const float* restrict x1 = input + (b + 1) * in_features;
        const float* restrict x2 = input + (b + 2) * in_features;
        const float* restrict x3 = input + (b + 3) * in_features;

        float* restrict y0 = output + (b + 0) * out_features;
        float* restrict y1 = output + (b + 1) * out_features;
        float* restrict y2 = output + (b + 2) * out_features;
        float* restrict y3 = output + (b + 3) * out_features;

        size_t oc = 0;
        for (; oc + 2 <= out_features; oc += 2) {
            const float* restrict w0 = weights + (oc + 0) * in_features;
            const float* restrict w1 = weights + (oc + 1) * in_features;

            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();

            size_t k = 0;
            for (; k + 8 <= in_features; k += 8) {
                const __m256 vw0 = _mm256_loadu_ps(w0 + k);
                const __m256 vw1 = _mm256_loadu_ps(w1 + k);

                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                a00 = _mm256_fmadd_ps(vw0, vx0, a00);
                a01 = _mm256_fmadd_ps(vw1, vx0, a01);

                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                a10 = _mm256_fmadd_ps(vw0, vx1, a10);
                a11 = _mm256_fmadd_ps(vw1, vx1, a11);

                const __m256 vx2 = _mm256_loadu_ps(x2 + k);
                a20 = _mm256_fmadd_ps(vw0, vx2, a20);
                a21 = _mm256_fmadd_ps(vw1, vx2, a21);

                const __m256 vx3 = _mm256_loadu_ps(x3 + k);
                a30 = _mm256_fmadd_ps(vw0, vx3, a30);
                a31 = _mm256_fmadd_ps(vw1, vx3, a31);
            }

            float c0[4], c1[4];
            _mm_storeu_ps(c0, hsum4_256_ps(a00, a10, a20, a30));
            _mm_storeu_ps(c1, hsum4_256_ps(a01, a11, a21, a31));

            float s00 = c0[0], s10 = c0[1], s20 = c0[2], s30 = c0[3];
            float s01 = c1[0], s11 = c1[1], s21 = c1[2], s31 = c1[3];

            for (; k < in_features; ++k) {
                const float fw0 = w0[k], fw1 = w1[k];
                const float fx0 = x0[k], fx1 = x1[k], fx2 = x2[k], fx3 = x3[k];
                s00 += fw0 * fx0; s01 += fw1 * fx0;
                s10 += fw0 * fx1; s11 += fw1 * fx1;
                s20 += fw0 * fx2; s21 += fw1 * fx2;
                s30 += fw0 * fx3; s31 += fw1 * fx3;
            }

            const float fb0 = bias ? bias[oc + 0] : 0.0f;
            const float fb1 = bias ? bias[oc + 1] : 0.0f;

            y0[oc + 0] = apply_fused_act_scalar(s00 + fb0, act, alpha);
            y0[oc + 1] = apply_fused_act_scalar(s01 + fb1, act, alpha);
            y1[oc + 0] = apply_fused_act_scalar(s10 + fb0, act, alpha);
            y1[oc + 1] = apply_fused_act_scalar(s11 + fb1, act, alpha);
            y2[oc + 0] = apply_fused_act_scalar(s20 + fb0, act, alpha);
            y2[oc + 1] = apply_fused_act_scalar(s21 + fb1, act, alpha);
            y3[oc + 0] = apply_fused_act_scalar(s30 + fb0, act, alpha);
            y3[oc + 1] = apply_fused_act_scalar(s31 + fb1, act, alpha);
        }

        for (; oc < out_features; ++oc) {
            const float* restrict w0 = weights + oc * in_features;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

            size_t k = 0;
            for (; k + 8 <= in_features; k += 8) {
                const __m256 vw = _mm256_loadu_ps(w0 + k);
                a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + k), a0);
                a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + k), a1);
                a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + k), a2);
                a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + k), a3);
            }

            float c0[4];
            _mm_storeu_ps(c0, hsum4_256_ps(a0, a1, a2, a3));
            float s0 = c0[0], s1 = c0[1], s2 = c0[2], s3 = c0[3];
            for (; k < in_features; ++k) {
                const float fw = w0[k];
                s0 += fw * x0[k]; s1 += fw * x1[k];
                s2 += fw * x2[k]; s3 += fw * x3[k];
            }

            const float fb = bias ? bias[oc] : 0.0f;
            y0[oc] = apply_fused_act_scalar(s0 + fb, act, alpha);
            y1[oc] = apply_fused_act_scalar(s1 + fb, act, alpha);
            y2[oc] = apply_fused_act_scalar(s2 + fb, act, alpha);
            y3[oc] = apply_fused_act_scalar(s3 + fb, act, alpha);
        }
    }

    for (size_t b = b_blocks * 4; b < batch; ++b) {
        const float* restrict x_row = input + b * in_features;
        float* restrict y_row = output + b * out_features;
        for (size_t oc = 0; oc < out_features; ++oc) {
            const float* restrict w_row = weights + oc * in_features;
            __m256 sum0 = _mm256_setzero_ps();
            __m256 sum1 = _mm256_setzero_ps();
            size_t k = 0;
            for (; k + 16 <= in_features; k += 16) {
                sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + k + 0), _mm256_loadu_ps(x_row + k + 0), sum0);
                sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + k + 8), _mm256_loadu_ps(x_row + k + 8), sum1);
            }
            __m256 sum = _mm256_add_ps(sum0, sum1);
            for (; k + 8 <= in_features; k += 8) {
                sum = _mm256_fmadd_ps(_mm256_loadu_ps(w_row + k), _mm256_loadu_ps(x_row + k), sum);
            }
            float acc = hsum256_ps(sum);
            for (; k < in_features; ++k) {
                acc += w_row[k] * x_row[k];
            }
            y_row[oc] = apply_fused_act_scalar(acc + (bias ? bias[oc] : 0.0f), act, alpha);
        }
    }
#else
    linear_batch_forward_fused_scalar(input, weights, bias, output, batch, in_features, out_features, act, alpha);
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

/* Conv1D with centered zero-padding (pad = kernel_size / 2), 4-OC x 2-YMM register tiling, optional fused ReLU & OpenMP */
static void conv1d_forward_impl_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t length,
    int fuse_relu)
{
#ifdef __AVX2__
    if (length == 0 || out_channels == 0 || in_channels == 0 || kernel_size == 0) return;

    const ptrdiff_t pad       = (ptrdiff_t)(kernel_size / 2);
    const ptrdiff_t right_pad = (ptrdiff_t)kernel_size - 1 - pad;
    const ptrdiff_t len_s     = (ptrdiff_t)length;

    const ptrdiff_t left_end    = (pad < len_s) ? pad : len_s;
    const ptrdiff_t right_cand  = len_s - right_pad;
    const ptrdiff_t right_start = (right_cand > left_end) ? right_cand : left_end;

    const size_t oc_blocks  = out_channels / 4;
    const size_t total_work = out_channels * in_channels * kernel_size * length;
    const __m256 vzero      = _mm256_setzero_ps();
#ifdef _OPENMP
    const int nt = (g_hw_cfg.omp_threads_conv1d > 0) ? g_hw_cfg.omp_threads_conv1d : omp_get_max_threads();
#else
    const int nt = 1;
    (void)nt;
#endif

    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && oc_blocks >= 2 && total_work >= g_hw_cfg.omp_min_work_conv1d)
    for (size_t oc_b = 0; oc_b < oc_blocks; ++oc_b) {
        const size_t oc = oc_b * 4;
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
            if (fuse_relu) {
                a0 = (a0 > 0.0f) ? a0 : 0.0f; a1 = (a1 > 0.0f) ? a1 : 0.0f;
                a2 = (a2 > 0.0f) ? a2 : 0.0f; a3 = (a3 > 0.0f) ? a3 : 0.0f;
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
            if (fuse_relu) {
                c00 = _mm256_max_ps(c00, vzero); c01 = _mm256_max_ps(c01, vzero);
                c10 = _mm256_max_ps(c10, vzero); c11 = _mm256_max_ps(c11, vzero);
                c20 = _mm256_max_ps(c20, vzero); c21 = _mm256_max_ps(c21, vzero);
                c30 = _mm256_max_ps(c30, vzero); c31 = _mm256_max_ps(c31, vzero);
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
            if (fuse_relu) {
                c0 = _mm256_max_ps(c0, vzero); c1 = _mm256_max_ps(c1, vzero);
                c2 = _mm256_max_ps(c2, vzero); c3 = _mm256_max_ps(c3, vzero);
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
            if (fuse_relu) {
                c0 = _mm256_max_ps(c0, vzero); c1 = _mm256_max_ps(c1, vzero);
                c2 = _mm256_max_ps(c2, vzero); c3 = _mm256_max_ps(c3, vzero);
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
            if (fuse_relu) {
                a0 = (a0 > 0.0f) ? a0 : 0.0f; a1 = (a1 > 0.0f) ? a1 : 0.0f;
                a2 = (a2 > 0.0f) ? a2 : 0.0f; a3 = (a3 > 0.0f) ? a3 : 0.0f;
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
            if (fuse_relu) {
                a0 = (a0 > 0.0f) ? a0 : 0.0f; a1 = (a1 > 0.0f) ? a1 : 0.0f;
                a2 = (a2 > 0.0f) ? a2 : 0.0f; a3 = (a3 > 0.0f) ? a3 : 0.0f;
            }
            out0[rpos] = a0; out1[rpos] = a1; out2[rpos] = a2; out3[rpos] = a3;
        }
    }

    for (size_t oc = oc_blocks * 4; oc < out_channels; ++oc) {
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
            out_ch[pos] = (fuse_relu && acc < 0.0f) ? 0.0f : acc;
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
            if (fuse_relu) {
                v0 = _mm256_max_ps(v0, vzero); v1 = _mm256_max_ps(v1, vzero);
                v2 = _mm256_max_ps(v2, vzero); v3 = _mm256_max_ps(v3, vzero);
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
            if (fuse_relu) v0 = _mm256_max_ps(v0, vzero);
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
            if (fuse_relu) v0 = _mm256_max_ps(v0, vzero);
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
            out_ch[pos] = (fuse_relu && acc < 0.0f) ? 0.0f : acc;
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
            out_ch[rpos] = (fuse_relu && acc < 0.0f) ? 0.0f : acc;
        }
    }
#else
    conv1d_forward_scalar(input, weights, bias, output, in_channels, out_channels, kernel_size, length);
    if (fuse_relu) relu_epilogue_scalar(output, out_channels * length);
#endif
}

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
    conv1d_forward_impl_avx2(input, weights, bias, output, in_channels, out_channels, kernel_size, length, 0);
}

void conv1d_forward_fused_relu_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t length)
{
    conv1d_forward_impl_avx2(input, weights, bias, output, in_channels, out_channels, kernel_size, length, 1);
}

/* Conv2D with centered zero-padding (pad_h = kh/2, pad_w = kw/2), 4-OC x 2-YMM register tiling,
 * specialized 3x3 unrolled inner loop, optional fused ReLU epilogue & OpenMP collapse(2) multi-threading */
static void conv2d_forward_impl_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_height,
    size_t kernel_width,
    size_t height,
    size_t width,
    int fuse_relu)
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

    const size_t oc_blocks  = out_channels / 4;
    const size_t total_work = out_channels * in_channels * k_plane * plane;
    const int is_3x3        = (kernel_height == 3 && kernel_width == 3);
    const __m256 vzero      = _mm256_setzero_ps();
#ifdef _OPENMP
    const int nt = (g_hw_cfg.omp_threads_conv2d > 0) ? g_hw_cfg.omp_threads_conv2d : omp_get_max_threads();
#else
    const int nt = 1;
    (void)nt;
#endif

    #pragma omp parallel for collapse(2) schedule(static) num_threads(nt) if(nt > 1 && total_work >= g_hw_cfg.omp_min_work_conv2d && (oc_blocks * height) >= 8)
    for (size_t oc_b = 0; oc_b < oc_blocks; ++oc_b) {
        for (ptrdiff_t y = 0; y < h_s; ++y) {
            const size_t oc = oc_b * 4;
            float* restrict out_r0 = output + (oc + 0) * plane + (size_t)y * width;
            float* restrict out_r1 = output + (oc + 1) * plane + (size_t)y * width;
            float* restrict out_r2 = output + (oc + 2) * plane + (size_t)y * width;
            float* restrict out_r3 = output + (oc + 3) * plane + (size_t)y * width;

            const float b0 = bias ? bias[oc + 0] : 0.0f;
            const float b1 = bias ? bias[oc + 1] : 0.0f;
            const float b2 = bias ? bias[oc + 2] : 0.0f;
            const float b3 = bias ? bias[oc + 3] : 0.0f;

            const __m256 vb0 = _mm256_set1_ps(b0);
            const __m256 vb1 = _mm256_set1_ps(b1);
            const __m256 vb2 = _mm256_set1_ps(b2);
            const __m256 vb3 = _mm256_set1_ps(b3);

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
                if (fuse_relu) {
                    a0 = (a0 > 0.0f) ? a0 : 0.0f; a1 = (a1 > 0.0f) ? a1 : 0.0f;
                    a2 = (a2 > 0.0f) ? a2 : 0.0f; a3 = (a3 > 0.0f) ? a3 : 0.0f;
                }
                out_r0[x] = a0; out_r1[x] = a1; out_r2[x] = a2; out_r3[x] = a3;
            }

            ptrdiff_t x = left_end_w;
            if (is_3x3) {
                for (; x + 16 <= right_start_w; x += 16) {
                    __m256 c00 = vb0, c01 = vb0;
                    __m256 c10 = vb1, c11 = vb1;
                    __m256 c20 = vb2, c21 = vb2;
                    __m256 c30 = vb3, c31 = vb3;

                    for (size_t ic = 0; ic < in_channels; ++ic) {
                        const float* restrict in_ch = input + ic * plane;
                        const float* restrict wk0 = weights + ((oc + 0) * in_channels + ic) * 9u;
                        const float* restrict wk1 = weights + ((oc + 1) * in_channels + ic) * 9u;
                        const float* restrict wk2 = weights + ((oc + 2) * in_channels + ic) * 9u;
                        const float* restrict wk3 = weights + ((oc + 3) * in_channels + ic) * 9u;
                        for (size_t kh = kh_start; kh < kh_end; ++kh) {
                            const float* restrict src = in_ch + (size_t)(y + (ptrdiff_t)kh - 1) * width + (x - 1);
                            const size_t k_off = kh * 3u;

                            const __m256 v0a = _mm256_loadu_ps(src + 0);
                            const __m256 v0b = _mm256_loadu_ps(src + 8);
                            c00 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k_off + 0]), v0a, c00);
                            c01 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k_off + 0]), v0b, c01);
                            c10 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k_off + 0]), v0a, c10);
                            c11 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k_off + 0]), v0b, c11);
                            c20 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k_off + 0]), v0a, c20);
                            c21 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k_off + 0]), v0b, c21);
                            c30 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k_off + 0]), v0a, c30);
                            c31 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k_off + 0]), v0b, c31);

                            const __m256 v1a = _mm256_loadu_ps(src + 1);
                            const __m256 v1b = _mm256_loadu_ps(src + 9);
                            c00 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k_off + 1]), v1a, c00);
                            c01 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k_off + 1]), v1b, c01);
                            c10 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k_off + 1]), v1a, c10);
                            c11 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k_off + 1]), v1b, c11);
                            c20 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k_off + 1]), v1a, c20);
                            c21 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k_off + 1]), v1b, c21);
                            c30 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k_off + 1]), v1a, c30);
                            c31 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k_off + 1]), v1b, c31);

                            const __m256 v2a = _mm256_loadu_ps(src + 2);
                            const __m256 v2b = _mm256_loadu_ps(src + 10);
                            c00 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k_off + 2]), v2a, c00);
                            c01 = _mm256_fmadd_ps(_mm256_set1_ps(wk0[k_off + 2]), v2b, c01);
                            c10 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k_off + 2]), v2a, c10);
                            c11 = _mm256_fmadd_ps(_mm256_set1_ps(wk1[k_off + 2]), v2b, c11);
                            c20 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k_off + 2]), v2a, c20);
                            c21 = _mm256_fmadd_ps(_mm256_set1_ps(wk2[k_off + 2]), v2b, c21);
                            c30 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k_off + 2]), v2a, c30);
                            c31 = _mm256_fmadd_ps(_mm256_set1_ps(wk3[k_off + 2]), v2b, c31);
                        }
                    }
                    if (fuse_relu) {
                        c00 = _mm256_max_ps(c00, vzero); c01 = _mm256_max_ps(c01, vzero);
                        c10 = _mm256_max_ps(c10, vzero); c11 = _mm256_max_ps(c11, vzero);
                        c20 = _mm256_max_ps(c20, vzero); c21 = _mm256_max_ps(c21, vzero);
                        c30 = _mm256_max_ps(c30, vzero); c31 = _mm256_max_ps(c31, vzero);
                    }
                    _mm256_storeu_ps(out_r0 + x + 0, c00); _mm256_storeu_ps(out_r0 + x + 8, c01);
                    _mm256_storeu_ps(out_r1 + x + 0, c10); _mm256_storeu_ps(out_r1 + x + 8, c11);
                    _mm256_storeu_ps(out_r2 + x + 0, c20); _mm256_storeu_ps(out_r2 + x + 8, c21);
                    _mm256_storeu_ps(out_r3 + x + 0, c30); _mm256_storeu_ps(out_r3 + x + 8, c31);
                }
            } else {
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
                    if (fuse_relu) {
                        c00 = _mm256_max_ps(c00, vzero); c01 = _mm256_max_ps(c01, vzero);
                        c10 = _mm256_max_ps(c10, vzero); c11 = _mm256_max_ps(c11, vzero);
                        c20 = _mm256_max_ps(c20, vzero); c21 = _mm256_max_ps(c21, vzero);
                        c30 = _mm256_max_ps(c30, vzero); c31 = _mm256_max_ps(c31, vzero);
                    }
                    _mm256_storeu_ps(out_r0 + x + 0, c00); _mm256_storeu_ps(out_r0 + x + 8, c01);
                    _mm256_storeu_ps(out_r1 + x + 0, c10); _mm256_storeu_ps(out_r1 + x + 8, c11);
                    _mm256_storeu_ps(out_r2 + x + 0, c20); _mm256_storeu_ps(out_r2 + x + 8, c21);
                    _mm256_storeu_ps(out_r3 + x + 0, c30); _mm256_storeu_ps(out_r3 + x + 8, c31);
                }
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
                if (fuse_relu) {
                    c0 = _mm256_max_ps(c0, vzero); c1 = _mm256_max_ps(c1, vzero);
                    c2 = _mm256_max_ps(c2, vzero); c3 = _mm256_max_ps(c3, vzero);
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
                if (fuse_relu) {
                    c0 = _mm256_max_ps(c0, vzero); c1 = _mm256_max_ps(c1, vzero);
                    c2 = _mm256_max_ps(c2, vzero); c3 = _mm256_max_ps(c3, vzero);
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
                if (fuse_relu) {
                    a0 = (a0 > 0.0f) ? a0 : 0.0f; a1 = (a1 > 0.0f) ? a1 : 0.0f;
                    a2 = (a2 > 0.0f) ? a2 : 0.0f; a3 = (a3 > 0.0f) ? a3 : 0.0f;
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
                if (fuse_relu) {
                    a0 = (a0 > 0.0f) ? a0 : 0.0f; a1 = (a1 > 0.0f) ? a1 : 0.0f;
                    a2 = (a2 > 0.0f) ? a2 : 0.0f; a3 = (a3 > 0.0f) ? a3 : 0.0f;
                }
                out_r0[rx] = a0; out_r1[rx] = a1; out_r2[rx] = a2; out_r3[rx] = a3;
            }
        }
    }

    for (size_t oc = oc_blocks * 4; oc < out_channels; ++oc) {
        float* restrict out_ch = output + oc * plane;
        const float b_val = bias ? bias[oc] : 0.0f;
        const __m256 vb = _mm256_set1_ps(b_val);

        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && total_work >= g_hw_cfg.omp_min_work_conv2d && height >= 16)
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
                out_row[x] = (fuse_relu && acc < 0.0f) ? 0.0f : acc;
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
                if (fuse_relu) {
                    v0 = _mm256_max_ps(v0, vzero); v1 = _mm256_max_ps(v1, vzero);
                    v2 = _mm256_max_ps(v2, vzero); v3 = _mm256_max_ps(v3, vzero);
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
                if (fuse_relu) v0 = _mm256_max_ps(v0, vzero);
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
                if (fuse_relu) v0 = _mm256_max_ps(v0, vzero);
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
                out_row[x] = (fuse_relu && acc < 0.0f) ? 0.0f : acc;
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
                out_row[rx] = (fuse_relu && acc < 0.0f) ? 0.0f : acc;
            }
        }
    }
#else
    conv2d_forward_scalar(
        input, weights, bias, output,
        in_channels, out_channels, kernel_height, kernel_width, height, width);
    if (fuse_relu) relu_epilogue_scalar(output, out_channels * height * width);
#endif
}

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
    conv2d_forward_impl_avx2(
        input, weights, bias, output,
        in_channels, out_channels, kernel_height, kernel_width, height, width, 0);
}

void conv2d_forward_fused_relu_avx2(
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
    conv2d_forward_impl_avx2(
        input, weights, bias, output,
        in_channels, out_channels, kernel_height, kernel_width, height, width, 1);
}

/* ==========================================================================
 * 3D SPATIAL CONVOLUTION KERNELS (CNNW v5: Dual Scalar Reference + AVX2/FMA)
 * ========================================================================== */

void conv3d_forward_scalar(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t depth,
    size_t height,
    size_t width)
{
    if (in_channels == 0 || out_channels == 0 || kernel_size == 0 ||
        depth == 0 || height == 0 || width == 0) {
        return;
    }
    const ptrdiff_t pad = (ptrdiff_t)(kernel_size / 2);
    const ptrdiff_t d_s = (ptrdiff_t)depth;
    const ptrdiff_t h_s = (ptrdiff_t)height;
    const ptrdiff_t w_s = (ptrdiff_t)width;
    const size_t vol_stride = depth * height * width;
    const size_t k_vol      = kernel_size * kernel_size * kernel_size;

    for (size_t oc = 0; oc < out_channels; ++oc) {
        const float b_val = bias ? bias[oc] : 0.0f;
        float* restrict out_ch = output + oc * vol_stride;
        for (ptrdiff_t z = 0; z < d_s; ++z) {
            for (ptrdiff_t y = 0; y < h_s; ++y) {
                float* restrict out_row = out_ch + ((size_t)z * height + (size_t)y) * width;
                for (ptrdiff_t x = 0; x < w_s; ++x) {
                    float acc = b_val;
                    for (size_t ic = 0; ic < in_channels; ++ic) {
                        const float* restrict in_ch = input + ic * vol_stride;
                        const float* restrict w_ker = weights + (oc * in_channels + ic) * k_vol;
                        for (size_t kd = 0; kd < kernel_size; ++kd) {
                            const ptrdiff_t iz = z + (ptrdiff_t)kd - pad;
                            if (iz < 0 || iz >= d_s) continue;
                            for (size_t kh = 0; kh < kernel_size; ++kh) {
                                const ptrdiff_t iy = y + (ptrdiff_t)kh - pad;
                                if (iy < 0 || iy >= h_s) continue;
                                const float* restrict in_row = in_ch + ((size_t)iz * height + (size_t)iy) * width;
                                const float* restrict w_row  = w_ker + (kd * kernel_size + kh) * kernel_size;
                                for (size_t kw = 0; kw < kernel_size; ++kw) {
                                    const ptrdiff_t ix = x + (ptrdiff_t)kw - pad;
                                    if (ix >= 0 && ix < w_s) {
                                        acc += w_row[kw] * in_row[ix];
                                    }
                                }
                            }
                        }
                    }
                    out_row[x] = acc;
                }
            }
        }
    }
}

static void conv3d_forward_impl_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t depth,
    size_t height,
    size_t width,
    int fuse_relu)
{
    if (in_channels == 0 || out_channels == 0 || kernel_size == 0 ||
        depth == 0 || height == 0 || width == 0) {
        return;
    }
#ifdef __AVX2__
    if (kernel_size != 3 || width > 256) {
        conv3d_forward_scalar(
            input, weights, bias, output,
            in_channels, out_channels, kernel_size, depth, height, width);
        if (fuse_relu) relu_epilogue_avx2(output, out_channels * depth * height * width);
        return;
    }

    const size_t vol_stride = depth * height * width;
    const size_t oc_blocks  = out_channels / 4;
    const __m256 v_zero     = _mm256_setzero_ps();
    const __m256i idx_rshift1 = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
    const __m256i idx_lshift1 = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);

#ifdef _OPENMP
    const int nt_raw = (g_hw_cfg.omp_threads_conv2d > 0) ? g_hw_cfg.omp_threads_conv2d : omp_get_max_threads();
    const int nt = (vol_stride <= 4096u && nt_raw > 4) ? 4 : nt_raw;
    const size_t total_work = out_channels * in_channels * 27u * vol_stride;
    const size_t min_work = (vol_stride <= 4096u && g_hw_cfg.omp_min_work_conv2d < 1048576u)
        ? 1048576u
        : g_hw_cfg.omp_min_work_conv2d;
    const int use_omp = (!omp_in_parallel() && nt > 1 && total_work >= min_work);
#endif

    /* 1. 4-OC Register-Tiled 3x3x3 Fast Path (zero register spill & zero store-forwarding stalls for W=16!) */
    if (oc_blocks > 0) {
#ifdef _OPENMP
        #pragma omp parallel for collapse(2) schedule(static) num_threads(nt) \
            if(use_omp && (oc_blocks * depth) >= 4)
#endif
        for (size_t ocb = 0; ocb < oc_blocks; ++ocb) {
            for (size_t z = 0; z < depth; ++z) {
                const size_t oc0 = ocb * 4;
                const size_t kd_start = (z == 0) ? 1u : 0u;
                const size_t kd_end   = (z + 1 == depth) ? 2u : 3u;
                const float b0 = bias ? bias[oc0 + 0] : 0.0f;
                const float b1 = bias ? bias[oc0 + 1] : 0.0f;
                const float b2 = bias ? bias[oc0 + 2] : 0.0f;
                const float b3 = bias ? bias[oc0 + 3] : 0.0f;

                float pad_row[260];
                pad_row[0] = 0.0f;
                pad_row[width + 1] = 0.0f;

                for (size_t y = 0; y < height; ++y) {
                    const size_t kh_start = (y == 0) ? 1u : 0u;
                    const size_t kh_end   = (y + 1 == height) ? 2u : 3u;
                    const size_t row_off  = (z * height + y) * width;
                    float* restrict out0  = output + (oc0 + 0) * vol_stride + row_off;
                    float* restrict out1  = output + (oc0 + 1) * vol_stride + row_off;
                    float* restrict out2  = output + (oc0 + 2) * vol_stride + row_off;
                    float* restrict out3  = output + (oc0 + 3) * vol_stride + row_off;

                    if (width == 16) {
                        __m256 c0_lo = _mm256_set1_ps(b0), c0_hi = c0_lo;
                        __m256 c1_lo = _mm256_set1_ps(b1), c1_hi = c1_lo;
                        __m256 c2_lo = _mm256_set1_ps(b2), c2_hi = c2_lo;
                        __m256 c3_lo = _mm256_set1_ps(b3), c3_hi = c3_lo;

                        for (size_t ic = 0; ic < in_channels; ++ic) {
                            const float* restrict in_ch = input + ic * vol_stride;
                            const float* restrict w0_ic = weights + ((oc0 + 0) * in_channels + ic) * 27u;
                            const float* restrict w1_ic = weights + ((oc0 + 1) * in_channels + ic) * 27u;
                            const float* restrict w2_ic = weights + ((oc0 + 2) * in_channels + ic) * 27u;
                            const float* restrict w3_ic = weights + ((oc0 + 3) * in_channels + ic) * 27u;

                            for (size_t kd = kd_start; kd < kd_end; ++kd) {
                                const size_t iz = z + kd - 1u;
                                for (size_t kh = kh_start; kh < kh_end; ++kh) {
                                    const size_t iy = y + kh - 1u;
                                    const float* restrict src_row = in_ch + (iz * height + iy) * 16u;

                                    const __m256 v1_lo = _mm256_loadu_ps(src_row);
                                    const __m256 v1_hi = _mm256_loadu_ps(src_row + 8);
                                    const __m256 v2_lo = _mm256_loadu_ps(src_row + 1);
                                    const __m256 v0_hi = _mm256_loadu_ps(src_row + 7);
                                    const __m256 v0_lo = _mm256_blend_ps(_mm256_permutevar8x32_ps(v1_lo, idx_rshift1), v_zero, 0x01);
                                    const __m256 v2_hi = _mm256_blend_ps(_mm256_permutevar8x32_ps(v1_hi, idx_lshift1), v_zero, 0x80);

                                    const size_t koff = (kd * 3u + kh) * 3u;
                                    __m256 wk;
                                    wk = _mm256_set1_ps(w0_ic[koff + 0]); c0_lo = _mm256_fmadd_ps(wk, v0_lo, c0_lo); c0_hi = _mm256_fmadd_ps(wk, v0_hi, c0_hi);
                                    wk = _mm256_set1_ps(w0_ic[koff + 1]); c0_lo = _mm256_fmadd_ps(wk, v1_lo, c0_lo); c0_hi = _mm256_fmadd_ps(wk, v1_hi, c0_hi);
                                    wk = _mm256_set1_ps(w0_ic[koff + 2]); c0_lo = _mm256_fmadd_ps(wk, v2_lo, c0_lo); c0_hi = _mm256_fmadd_ps(wk, v2_hi, c0_hi);

                                    wk = _mm256_set1_ps(w1_ic[koff + 0]); c1_lo = _mm256_fmadd_ps(wk, v0_lo, c1_lo); c1_hi = _mm256_fmadd_ps(wk, v0_hi, c1_hi);
                                    wk = _mm256_set1_ps(w1_ic[koff + 1]); c1_lo = _mm256_fmadd_ps(wk, v1_lo, c1_lo); c1_hi = _mm256_fmadd_ps(wk, v1_hi, c1_hi);
                                    wk = _mm256_set1_ps(w1_ic[koff + 2]); c1_lo = _mm256_fmadd_ps(wk, v2_lo, c1_lo); c1_hi = _mm256_fmadd_ps(wk, v2_hi, c1_hi);

                                    wk = _mm256_set1_ps(w2_ic[koff + 0]); c2_lo = _mm256_fmadd_ps(wk, v0_lo, c2_lo); c2_hi = _mm256_fmadd_ps(wk, v0_hi, c2_hi);
                                    wk = _mm256_set1_ps(w2_ic[koff + 1]); c2_lo = _mm256_fmadd_ps(wk, v1_lo, c2_lo); c2_hi = _mm256_fmadd_ps(wk, v1_hi, c2_hi);
                                    wk = _mm256_set1_ps(w2_ic[koff + 2]); c2_lo = _mm256_fmadd_ps(wk, v2_lo, c2_lo); c2_hi = _mm256_fmadd_ps(wk, v2_hi, c2_hi);

                                    wk = _mm256_set1_ps(w3_ic[koff + 0]); c3_lo = _mm256_fmadd_ps(wk, v0_lo, c3_lo); c3_hi = _mm256_fmadd_ps(wk, v0_hi, c3_hi);
                                    wk = _mm256_set1_ps(w3_ic[koff + 1]); c3_lo = _mm256_fmadd_ps(wk, v1_lo, c3_lo); c3_hi = _mm256_fmadd_ps(wk, v1_hi, c3_hi);
                                    wk = _mm256_set1_ps(w3_ic[koff + 2]); c3_lo = _mm256_fmadd_ps(wk, v2_lo, c3_lo); c3_hi = _mm256_fmadd_ps(wk, v2_hi, c3_hi);
                                }
                            }
                        }

                        if (fuse_relu) {
                            c0_lo = _mm256_max_ps(c0_lo, v_zero); c0_hi = _mm256_max_ps(c0_hi, v_zero);
                            c1_lo = _mm256_max_ps(c1_lo, v_zero); c1_hi = _mm256_max_ps(c1_hi, v_zero);
                            c2_lo = _mm256_max_ps(c2_lo, v_zero); c2_hi = _mm256_max_ps(c2_hi, v_zero);
                            c3_lo = _mm256_max_ps(c3_lo, v_zero); c3_hi = _mm256_max_ps(c3_hi, v_zero);
                        }
                        _mm256_storeu_ps(out0, c0_lo); _mm256_storeu_ps(out0 + 8, c0_hi);
                        _mm256_storeu_ps(out1, c1_lo); _mm256_storeu_ps(out1 + 8, c1_hi);
                        _mm256_storeu_ps(out2, c2_lo); _mm256_storeu_ps(out2 + 8, c2_hi);
                        _mm256_storeu_ps(out3, c3_lo); _mm256_storeu_ps(out3 + 8, c3_hi);
                    } else {
                        size_t x = 0;
                        for (; x + 8 <= width; x += 8) {
                            __m256 c0 = _mm256_set1_ps(b0);
                            __m256 c1 = _mm256_set1_ps(b1);
                            __m256 c2 = _mm256_set1_ps(b2);
                            __m256 c3 = _mm256_set1_ps(b3);
                            for (size_t ic = 0; ic < in_channels; ++ic) {
                                const float* restrict in_ch = input + ic * vol_stride;
                                const float* restrict w0_ic = weights + ((oc0 + 0) * in_channels + ic) * 27u;
                                const float* restrict w1_ic = weights + ((oc0 + 1) * in_channels + ic) * 27u;
                                const float* restrict w2_ic = weights + ((oc0 + 2) * in_channels + ic) * 27u;
                                const float* restrict w3_ic = weights + ((oc0 + 3) * in_channels + ic) * 27u;
                                for (size_t kd = kd_start; kd < kd_end; ++kd) {
                                    const size_t iz = z + kd - 1u;
                                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                                        const size_t iy = y + kh - 1u;
                                        memcpy(pad_row + 1, in_ch + (iz * height + iy) * width, width * sizeof(float));
                                        const __m256 v0 = _mm256_loadu_ps(pad_row + x + 0);
                                        const __m256 v1 = _mm256_loadu_ps(pad_row + x + 1);
                                        const __m256 v2 = _mm256_loadu_ps(pad_row + x + 2);
                                        const size_t koff = (kd * 3u + kh) * 3u;
                                        c0 = _mm256_fmadd_ps(_mm256_set1_ps(w0_ic[koff + 0]), v0, c0);
                                        c0 = _mm256_fmadd_ps(_mm256_set1_ps(w0_ic[koff + 1]), v1, c0);
                                        c0 = _mm256_fmadd_ps(_mm256_set1_ps(w0_ic[koff + 2]), v2, c0);
                                        c1 = _mm256_fmadd_ps(_mm256_set1_ps(w1_ic[koff + 0]), v0, c1);
                                        c1 = _mm256_fmadd_ps(_mm256_set1_ps(w1_ic[koff + 1]), v1, c1);
                                        c1 = _mm256_fmadd_ps(_mm256_set1_ps(w1_ic[koff + 2]), v2, c1);
                                        c2 = _mm256_fmadd_ps(_mm256_set1_ps(w2_ic[koff + 0]), v0, c2);
                                        c2 = _mm256_fmadd_ps(_mm256_set1_ps(w2_ic[koff + 1]), v1, c2);
                                        c2 = _mm256_fmadd_ps(_mm256_set1_ps(w2_ic[koff + 2]), v2, c2);
                                        c3 = _mm256_fmadd_ps(_mm256_set1_ps(w3_ic[koff + 0]), v0, c3);
                                        c3 = _mm256_fmadd_ps(_mm256_set1_ps(w3_ic[koff + 1]), v1, c3);
                                        c3 = _mm256_fmadd_ps(_mm256_set1_ps(w3_ic[koff + 2]), v2, c3);
                                    }
                                }
                            }
                            if (fuse_relu) {
                                c0 = _mm256_max_ps(c0, v_zero);
                                c1 = _mm256_max_ps(c1, v_zero);
                                c2 = _mm256_max_ps(c2, v_zero);
                                c3 = _mm256_max_ps(c3, v_zero);
                            }
                            _mm256_storeu_ps(out0 + x, c0);
                            _mm256_storeu_ps(out1 + x, c1);
                            _mm256_storeu_ps(out2 + x, c2);
                            _mm256_storeu_ps(out3 + x, c3);
                        }
                        for (; x < width; ++x) {
                            float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                            for (size_t ic = 0; ic < in_channels; ++ic) {
                                const float* restrict in_ch = input + ic * vol_stride;
                                const float* restrict w0_ic = weights + ((oc0 + 0) * in_channels + ic) * 27u;
                                const float* restrict w1_ic = weights + ((oc0 + 1) * in_channels + ic) * 27u;
                                const float* restrict w2_ic = weights + ((oc0 + 2) * in_channels + ic) * 27u;
                                const float* restrict w3_ic = weights + ((oc0 + 3) * in_channels + ic) * 27u;
                                for (size_t kd = kd_start; kd < kd_end; ++kd) {
                                    const size_t iz = z + kd - 1u;
                                    for (size_t kh = kh_start; kh < kh_end; ++kh) {
                                        const size_t iy = y + kh - 1u;
                                        const float* restrict src_row = in_ch + (iz * height + iy) * width;
                                        const size_t koff = (kd * 3u + kh) * 3u;
                                        for (size_t kw = 0; kw < 3u; ++kw) {
                                            const ptrdiff_t ix = (ptrdiff_t)x + (ptrdiff_t)kw - 1;
                                            if (ix >= 0 && ix < (ptrdiff_t)width) {
                                                const float sv = src_row[ix];
                                                a0 += w0_ic[koff + kw] * sv;
                                                a1 += w1_ic[koff + kw] * sv;
                                                a2 += w2_ic[koff + kw] * sv;
                                                a3 += w3_ic[koff + kw] * sv;
                                            }
                                        }
                                    }
                                }
                            }
                            out0[x] = (fuse_relu && a0 < 0.0f) ? 0.0f : a0;
                            out1[x] = (fuse_relu && a1 < 0.0f) ? 0.0f : a1;
                            out2[x] = (fuse_relu && a2 < 0.0f) ? 0.0f : a2;
                            out3[x] = (fuse_relu && a3 < 0.0f) ? 0.0f : a3;
                        }
                    }
                }
            }
        }
    }

    /* 2. Remainder Output Channels (e.g. final projection layer out_channels = 1) */
    for (size_t oc = oc_blocks * 4; oc < out_channels; ++oc) {
        const float b_val = bias ? bias[oc] : 0.0f;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt) \
            if(!omp_in_parallel() && nt > 1 && (in_channels * 27u * vol_stride) >= min_work && depth >= 4)
#endif
        for (size_t z = 0; z < depth; ++z) {
            const size_t kd_start = (z == 0) ? 1u : 0u;
            const size_t kd_end   = (z + 1 == depth) ? 2u : 3u;
            float pad_row[260];
            pad_row[0] = 0.0f;
            pad_row[width + 1] = 0.0f;

            for (size_t y = 0; y < height; ++y) {
                const size_t kh_start = (y == 0) ? 1u : 0u;
                const size_t kh_end   = (y + 1 == height) ? 2u : 3u;
                float* restrict out_row = output + oc * vol_stride + (z * height + y) * width;

                if (width == 16) {
                    __m256 acc_lo = _mm256_set1_ps(b_val);
                    __m256 acc_hi = acc_lo;
                    for (size_t ic = 0; ic < in_channels; ++ic) {
                        const float* restrict in_ch = input + ic * vol_stride;
                        const float* restrict w_ic  = weights + (oc * in_channels + ic) * 27u;
                        for (size_t kd = kd_start; kd < kd_end; ++kd) {
                            const size_t iz = z + kd - 1u;
                            for (size_t kh = kh_start; kh < kh_end; ++kh) {
                                const size_t iy = y + kh - 1u;
                                const float* restrict src_row = in_ch + (iz * height + iy) * 16u;
                                const __m256 v1_lo = _mm256_loadu_ps(src_row);
                                const __m256 v1_hi = _mm256_loadu_ps(src_row + 8);
                                const __m256 v2_lo = _mm256_loadu_ps(src_row + 1);
                                const __m256 v0_hi = _mm256_loadu_ps(src_row + 7);
                                const __m256 v0_lo = _mm256_blend_ps(_mm256_permutevar8x32_ps(v1_lo, idx_rshift1), v_zero, 0x01);
                                const __m256 v2_hi = _mm256_blend_ps(_mm256_permutevar8x32_ps(v1_hi, idx_lshift1), v_zero, 0x80);
                                const size_t koff = (kd * 3u + kh) * 3u;
                                __m256 wk;
                                wk = _mm256_set1_ps(w_ic[koff + 0]); acc_lo = _mm256_fmadd_ps(wk, v0_lo, acc_lo); acc_hi = _mm256_fmadd_ps(wk, v0_hi, acc_hi);
                                wk = _mm256_set1_ps(w_ic[koff + 1]); acc_lo = _mm256_fmadd_ps(wk, v1_lo, acc_lo); acc_hi = _mm256_fmadd_ps(wk, v1_hi, acc_hi);
                                wk = _mm256_set1_ps(w_ic[koff + 2]); acc_lo = _mm256_fmadd_ps(wk, v2_lo, acc_lo); acc_hi = _mm256_fmadd_ps(wk, v2_hi, acc_hi);
                            }
                        }
                    }
                    if (fuse_relu) {
                        acc_lo = _mm256_max_ps(acc_lo, v_zero);
                        acc_hi = _mm256_max_ps(acc_hi, v_zero);
                    }
                    _mm256_storeu_ps(out_row, acc_lo);
                    _mm256_storeu_ps(out_row + 8, acc_hi);
                    continue;
                }

                size_t x = 0;
                for (; x + 8 <= width; x += 8) {
                    __m256 acc = _mm256_set1_ps(b_val);
                    for (size_t ic = 0; ic < in_channels; ++ic) {
                        const float* restrict in_ch = input + ic * vol_stride;
                        const float* restrict w_ic  = weights + (oc * in_channels + ic) * 27u;
                        for (size_t kd = kd_start; kd < kd_end; ++kd) {
                            const size_t iz = z + kd - 1u;
                            for (size_t kh = kh_start; kh < kh_end; ++kh) {
                                const size_t iy = y + kh - 1u;
                                memcpy(pad_row + 1, in_ch + (iz * height + iy) * width, width * sizeof(float));
                                const size_t koff = (kd * 3u + kh) * 3u;
                                acc = _mm256_fmadd_ps(_mm256_set1_ps(w_ic[koff + 0]), _mm256_loadu_ps(pad_row + x + 0), acc);
                                acc = _mm256_fmadd_ps(_mm256_set1_ps(w_ic[koff + 1]), _mm256_loadu_ps(pad_row + x + 1), acc);
                                acc = _mm256_fmadd_ps(_mm256_set1_ps(w_ic[koff + 2]), _mm256_loadu_ps(pad_row + x + 2), acc);
                            }
                        }
                    }
                    if (fuse_relu) acc = _mm256_max_ps(acc, v_zero);
                    _mm256_storeu_ps(out_row + x, acc);
                }
                for (; x < width; ++x) {
                    float acc = b_val;
                    for (size_t ic = 0; ic < in_channels; ++ic) {
                        const float* restrict in_ch = input + ic * vol_stride;
                        const float* restrict w_ic  = weights + (oc * in_channels + ic) * 27u;
                        for (size_t kd = kd_start; kd < kd_end; ++kd) {
                            const size_t iz = z + kd - 1u;
                            for (size_t kh = kh_start; kh < kh_end; ++kh) {
                                const size_t iy = y + kh - 1u;
                                const float* restrict src_row = in_ch + (iz * height + iy) * width;
                                const size_t koff = (kd * 3u + kh) * 3u;
                                for (size_t kw = 0; kw < 3u; ++kw) {
                                    const ptrdiff_t ix = (ptrdiff_t)x + (ptrdiff_t)kw - 1;
                                    if (ix >= 0 && ix < (ptrdiff_t)width) {
                                        acc += w_ic[koff + kw] * src_row[ix];
                                    }
                                }
                            }
                        }
                    }
                    out_row[x] = (fuse_relu && acc < 0.0f) ? 0.0f : acc;
                }
            }
        }
    }
#else
    conv3d_forward_scalar(
        input, weights, bias, output,
        in_channels, out_channels, kernel_size, depth, height, width);
    if (fuse_relu) relu_epilogue_scalar(output, out_channels * depth * height * width);
#endif
}

void conv3d_forward_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t depth,
    size_t height,
    size_t width)
{
    conv3d_forward_impl_avx2(
        input, weights, bias, output,
        in_channels, out_channels, kernel_size, depth, height, width, 0);
}

void conv3d_forward_fused_relu_avx2(
    const float* restrict input,
    const float* restrict weights,
    const float* restrict bias,
    float* restrict output,
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t depth,
    size_t height,
    size_t width)
{
    conv3d_forward_impl_avx2(
        input, weights, bias, output,
        in_channels, out_channels, kernel_size, depth, height, width, 1);
}
