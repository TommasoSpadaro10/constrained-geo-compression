#include "router_kernels.h"
#include <stddef.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

_Static_assert(sizeof(CompressedPacketHeader) == 32, "CompressedPacketHeader must be exactly 32 bytes");

/* NaN-safe strict weak ordering comparator for qsort (places NaNs consistently at the end) */
static int compare_floats(const void* a, const void* b) {
    const float fa = *(const float*)a;
    const float fb = *(const float*)b;
    const int na = isnan(fa) ? 1 : 0;
    const int nb = isnan(fb) ? 1 : 0;
    if (na != nb) return na - nb;
    return (fa > fb) - (fa < fb);
}

/* Scalar Fast Walsh-Hadamard Transform for 256-element block (8 stages) */
static void fwt_256_scalar(float* data) {
    for (int half_step = 1; half_step < 256; half_step <<= 1) {
        int step = half_step << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = 0; j < half_step; ++j) {
                float u = data[i + j];
                float v = data[i + half_step + j];
                data[i + j]             = u + v;
                data[i + half_step + j] = u - v;
            }
        }
    }
}

#ifdef __AVX2__
/* AVX2 Fast Walsh-Hadamard Transform for 32-byte aligned 256-element block:
 * Stages 1, 2, 4 executed in-register via Radix-8 YMM permutations + FMA,
 * followed by aligned vector butterflies for stages 8, 16, 32, 64, 128. */
static void fwt_256_avx2(float* buf) {
    const __m256 sign_s1 = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
    const __m256 sign_s2 = _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f);
    const __m256 sign_s3 = _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f);

    const int aligned32 = (((uintptr_t)buf & 31u) == 0u);

    for (int i = 0; i < 256; i += 8) {
        __m256 x = aligned32 ? _mm256_load_ps(buf + i) : _mm256_loadu_ps(buf + i);

        __m256 p1 = _mm256_permute_ps(x, _MM_SHUFFLE(2, 3, 0, 1));
        x = _mm256_fmadd_ps(x, sign_s1, p1);

        __m256 p2 = _mm256_permute_ps(x, _MM_SHUFFLE(1, 0, 3, 2));
        x = _mm256_fmadd_ps(x, sign_s2, p2);

        __m256 p3 = _mm256_permute2f128_ps(x, x, 0x01);
        x = _mm256_fmadd_ps(x, sign_s3, p3);

        if (aligned32) {
            _mm256_store_ps(buf + i, x);
        } else {
            _mm256_storeu_ps(buf + i, x);
        }
    }

    for (int half_step = 8; half_step < 256; half_step <<= 1) {
        int step = half_step << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = 0; j < half_step; j += 8) {
                __m256 u = aligned32 ? _mm256_load_ps(buf + i + j)             : _mm256_loadu_ps(buf + i + j);
                __m256 v = aligned32 ? _mm256_load_ps(buf + i + half_step + j) : _mm256_loadu_ps(buf + i + half_step + j);
                __m256 sum  = _mm256_add_ps(u, v);
                __m256 diff = _mm256_sub_ps(u, v);
                if (aligned32) {
                    _mm256_store_ps(buf + i + j,             sum);
                    _mm256_store_ps(buf + i + half_step + j, diff);
                } else {
                    _mm256_storeu_ps(buf + i + j,             sum);
                    _mm256_storeu_ps(buf + i + half_step + j, diff);
                }
            }
        }
    }
}
#endif

static inline void finalize_autocorrelation_hurst(
    double s_var2,
    double s_cov,
    double s_diff2,
    size_t n_pairs,
    BlockAnalyticsMetrics* metrics)
{
    const double inv_n    = 1.0 / (double)n_pairs;
    const double var      = 0.5 * s_var2 * inv_n;
    const double cov      = s_cov * inv_n;
    const double mean_dx2 = s_diff2 * inv_n;

    if (!(var > 1e-12) || !isfinite(var)) {
        metrics->autocorrelation = 0.0;
        metrics->hurst_exponent  = 0.0;
        return;
    }

    double autocorr = cov / var;
    if (autocorr >  1.0) autocorr =  1.0;
    if (autocorr < -1.0) autocorr = -1.0;

    double ratio = mean_dx2 / (2.0 * var);
    double hurst = 1.0 - 0.5 * ratio;
    if (hurst < 0.0) hurst = 0.0;
    if (hurst > 1.0) hurst = 1.0;

    metrics->autocorrelation = autocorr;
    metrics->hurst_exponent  = hurst;
}

/* ==========================================================================
 * 1. AUTOCORRELATION & HURST EXPONENT (Two-Pass Centered Algorithm)
 * ========================================================================== */

void kernel_autocorrelation_hurst_scalar(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    if (!data || !metrics || size < 2) {
        if (metrics) {
            metrics->autocorrelation = 0.0;
            metrics->hurst_exponent  = 0.0;
        }
        return;
    }

    /* Pass 1: accurate fp64 mean to prevent catastrophic cancellation on DC offsets */
    double sum_x = 0.0;
    for (size_t i = 0; i < size; ++i) {
        sum_x += (double)data[i];
    }
    const double mean   = sum_x / (double)size;
    const float  mean_f = (float)mean;

    /* Pass 2: centered variance, lag-1 covariance, and first-difference variogram */
    const size_t n_pairs = size - 1u;
    double s_var2  = 0.0;
    double s_cov   = 0.0;
    double s_diff2 = 0.0;

    for (size_t i = 0; i < n_pairs; ++i) {
        float dx   = data[i]     - mean_f;
        float dx1  = data[i + 1] - mean_f;
        float diff = data[i + 1] - data[i];
        s_var2  += (double)(dx * dx) + (double)(dx1 * dx1);
        s_cov   += (double)(dx * dx1);
        s_diff2 += (double)(diff * diff);
    }

    finalize_autocorrelation_hurst(s_var2, s_cov, s_diff2, n_pairs, metrics);
}

void kernel_autocorrelation_hurst_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
#ifdef __AVX2__
    if (!data || !metrics || size < 2) {
        if (metrics) {
            metrics->autocorrelation = 0.0;
            metrics->hurst_exponent  = 0.0;
        }
        return;
    }

    /* Pass 1: accumulate exact fp64 mean using __m256d */
    __m256d vsum0 = _mm256_setzero_pd();
    __m256d vsum1 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 vx = _mm256_loadu_ps(data + i);
        vsum0 = _mm256_add_pd(vsum0, _mm256_cvtps_pd(_mm256_castps256_ps128(vx)));
        vsum1 = _mm256_add_pd(vsum1, _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1)));
    }
    __m256d vsum = _mm256_add_pd(vsum0, vsum1);
    double sum_arr[4];
    _mm256_storeu_pd(sum_arr, vsum);
    double sum_x = (sum_arr[0] + sum_arr[1]) + (sum_arr[2] + sum_arr[3]);
    for (; i < size; ++i) {
        sum_x += (double)data[i];
    }

    const double mean   = sum_x / (double)size;
    const float  mean_f = (float)mean;

    /* Pass 2: centered AVX2 FMA accumulation flushed in chunks into fp64 */
    const size_t n_pairs = size - 1u;
    const __m256 vmean   = _mm256_set1_ps(mean_f);
    double s_var2  = 0.0;
    double s_cov   = 0.0;
    double s_diff2 = 0.0;

    size_t k = 0;
    while (k + 8 <= n_pairs) {
        size_t chunk_end = k + 2048u;
        if (chunk_end > n_pairs) chunk_end = n_pairs;

        __m256 v_var2  = _mm256_setzero_ps();
        __m256 v_cov   = _mm256_setzero_ps();
        __m256 v_diff2 = _mm256_setzero_ps();

        for (; k + 8 <= chunk_end; k += 8) {
            __m256 vx    = _mm256_loadu_ps(data + k);
            __m256 vx1   = _mm256_loadu_ps(data + k + 1);
            __m256 vdx   = _mm256_sub_ps(vx, vmean);
            __m256 vdx1  = _mm256_sub_ps(vx1, vmean);
            __m256 vdiff = _mm256_sub_ps(vx1, vx);

            v_var2  = _mm256_fmadd_ps(vdx,   vdx,   v_var2);
            v_var2  = _mm256_fmadd_ps(vdx1,  vdx1,  v_var2);
            v_cov   = _mm256_fmadd_ps(vdx,   vdx1,  v_cov);
            v_diff2 = _mm256_fmadd_ps(vdiff, vdiff, v_diff2);
        }

        float arr_var2[8], arr_cov[8], arr_diff2[8];
        _mm256_storeu_ps(arr_var2,  v_var2);
        _mm256_storeu_ps(arr_cov,   v_cov);
        _mm256_storeu_ps(arr_diff2, v_diff2);
        for (int lane = 0; lane < 8; ++lane) {
            s_var2  += (double)arr_var2[lane];
            s_cov   += (double)arr_cov[lane];
            s_diff2 += (double)arr_diff2[lane];
        }
    }

    for (; k < n_pairs; ++k) {
        float dx   = data[k]     - mean_f;
        float dx1  = data[k + 1] - mean_f;
        float diff = data[k + 1] - data[k];
        s_var2  += (double)(dx * dx) + (double)(dx1 * dx1);
        s_cov   += (double)(dx * dx1);
        s_diff2 += (double)(diff * diff);
    }

    finalize_autocorrelation_hurst(s_var2, s_cov, s_diff2, n_pairs, metrics);
#else
    kernel_autocorrelation_hurst_scalar(data, size, metrics);
#endif
}

/* ==========================================================================
 * 2. SPECTRAL GINI INDEX (256-Point FWHT + Active-Block Sparsity Tracking)
 * ========================================================================== */

static inline int compute_gini_from_sorted_abs_256(const float* buf, double* out_gini) {
    double sum = 0.0;
    for (int i = 0; i < 256; ++i) {
        sum += (double)buf[i];
    }
    if (!(sum > 1e-12) || !isfinite(sum)) {
        return 0;
    }

    double gini_sum = 0.0;
    for (int i = 0; i < 256; ++i) {
        gini_sum += (256.0 - (double)i - 0.5) * (double)buf[i];
    }

    double gini = 1.0 - 2.0 * gini_sum / (256.0 * sum);
    if (gini < 0.0) gini = 0.0;
    if (gini > 1.0) gini = 1.0;
    *out_gini = gini;
    return 1;
}

void kernel_spectral_gini_scalar(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    if (!data || !metrics || size == 0) {
        if (metrics) metrics->spectral_gini = 0.0;
        return;
    }

    float buf[256];
    if (size < 256) {
        memcpy(buf, data, size * sizeof(float));
        memset(buf + size, 0, (256u - size) * sizeof(float));
        fwt_256_scalar(buf);
        for (int i = 0; i < 256; ++i) {
            buf[i] = fabsf(buf[i]);
        }
        qsort(buf, 256, sizeof(float), compare_floats);
        double gini = 0.0;
        metrics->spectral_gini = compute_gini_from_sorted_abs_256(buf, &gini) ? gini : 0.0;
        return;
    }

    const size_t num_blocks = size / 256u;
    size_t active_blocks = 0;
    double total_gini = 0.0;

    for (size_t block = 0; block < num_blocks; ++block) {
        memcpy(buf, data + block * 256u, 256u * sizeof(float));
        fwt_256_scalar(buf);
        for (int i = 0; i < 256; ++i) {
            buf[i] = fabsf(buf[i]);
        }
        qsort(buf, 256, sizeof(float), compare_floats);

        double gini = 0.0;
        if (compute_gini_from_sorted_abs_256(buf, &gini)) {
            total_gini += gini;
            ++active_blocks;
        }
    }

    metrics->spectral_gini = (active_blocks > 0) ? (total_gini / (double)active_blocks) : 0.0;
}

void kernel_spectral_gini_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
#ifdef __AVX2__
    if (!data || !metrics || size == 0) {
        if (metrics) metrics->spectral_gini = 0.0;
        return;
    }

    float __attribute__((aligned(32))) buf[256];
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    if (size < 256) {
        memcpy(buf, data, size * sizeof(float));
        memset(buf + size, 0, (256u - size) * sizeof(float));
        fwt_256_avx2(buf);
        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_loadu_ps(buf + i);
            _mm256_storeu_ps(buf + i, _mm256_and_ps(v, abs_mask));
        }
        qsort(buf, 256, sizeof(float), compare_floats);
        double gini = 0.0;
        metrics->spectral_gini = compute_gini_from_sorted_abs_256(buf, &gini) ? gini : 0.0;
        return;
    }

    const size_t num_blocks = size / 256u;
    size_t active_blocks = 0;
    double total_gini = 0.0;

    for (size_t block = 0; block < num_blocks; ++block) {
        const float* src = data + block * 256u;
        for (int i = 0; i < 256; i += 8) {
            _mm256_storeu_ps(buf + i, _mm256_loadu_ps(src + i));
        }

        fwt_256_avx2(buf);

        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_loadu_ps(buf + i);
            _mm256_storeu_ps(buf + i, _mm256_and_ps(v, abs_mask));
        }

        qsort(buf, 256, sizeof(float), compare_floats);

        double gini = 0.0;
        if (compute_gini_from_sorted_abs_256(buf, &gini)) {
            total_gini += gini;
            ++active_blocks;
        }
    }

    metrics->spectral_gini = (active_blocks > 0) ? (total_gini / (double)active_blocks) : 0.0;
#else
    kernel_spectral_gini_scalar(data, size, metrics);
#endif
}

/* ==========================================================================
 * 3. STRUCTURE TENSOR ANISOTROPY (2D Coherency & 3D Fractional Anisotropy)
 * ========================================================================== */

void kernel_structure_tensor_anisotropy_scalar(
    const float* data,
    size_t dim_x,
    size_t dim_y,
    size_t dim_z,
    BlockAnalyticsMetrics* metrics)
{
    if (!data || !metrics || dim_x < 3 || dim_y < 3 || dim_z == 0) {
        if (metrics) metrics->structure_tensor_anisotropy = 0.0;
        return;
    }

    double Jxx = 0.0, Jyy = 0.0, Jzz = 0.0;
    double Jxy = 0.0, Jxz = 0.0, Jyz = 0.0;

    if (dim_z < 3) {
        for (size_t z = 0; z < dim_z; ++z) {
            for (size_t y = 1; y + 1 < dim_y; ++y) {
                size_t base_idx = z * dim_x * dim_y + y * dim_x;
                for (size_t x = 1; x + 1 < dim_x; ++x) {
                    size_t idx = base_idx + x;
                    double gx = 0.5 * ((double)data[idx + 1]     - (double)data[idx - 1]);
                    double gy = 0.5 * ((double)data[idx + dim_x] - (double)data[idx - dim_x]);
                    Jxx += gx * gx;
                    Jyy += gy * gy;
                    Jxy += gx * gy;
                }
            }
        }
        double trace = Jxx + Jyy;
        double diff  = Jxx - Jyy;
        double disc  = sqrt(diff * diff + 4.0 * Jxy * Jxy);
        double aniso = (trace > 1e-12) ? (disc / trace) : 0.0;
        if (aniso > 1.0) aniso = 1.0;
        metrics->structure_tensor_anisotropy = aniso;
        return;
    }

    const size_t stride_z = dim_x * dim_y;
    for (size_t z = 1; z + 1 < dim_z; ++z) {
        for (size_t y = 1; y + 1 < dim_y; ++y) {
            size_t base_idx = z * stride_z + y * dim_x;
            for (size_t x = 1; x + 1 < dim_x; ++x) {
                size_t idx = base_idx + x;
                double gx = 0.5 * ((double)data[idx + 1]        - (double)data[idx - 1]);
                double gy = 0.5 * ((double)data[idx + dim_x]    - (double)data[idx - dim_x]);
                double gz = 0.5 * ((double)data[idx + stride_z] - (double)data[idx - stride_z]);
                Jxx += gx * gx;
                Jyy += gy * gy;
                Jzz += gz * gz;
                Jxy += gx * gy;
                Jxz += gx * gz;
                Jyz += gy * gz;
            }
        }
    }

    double T   = Jxx + Jyy + Jzz;
    double F2  = Jxx * Jxx + Jyy * Jyy + Jzz * Jzz + 2.0 * (Jxy * Jxy + Jxz * Jxz + Jyz * Jyz);
    double num = 1.5 * (F2 - (T * T) / 3.0);
    double anisotropy = (F2 > 1e-12 && num > 0.0) ? sqrt(num / F2) : 0.0;
    if (anisotropy > 1.0) anisotropy = 1.0;
    metrics->structure_tensor_anisotropy = anisotropy;
}

void kernel_structure_tensor_anisotropy_decision(
    const float* data,
    size_t dim_x,
    size_t dim_y,
    size_t dim_z,
    BlockAnalyticsMetrics* metrics)
{
#ifdef __AVX2__
    if (!data || !metrics || dim_x < 3 || dim_y < 3 || dim_z == 0) {
        if (metrics) metrics->structure_tensor_anisotropy = 0.0;
        return;
    }

    double Jxx = 0.0, Jyy = 0.0, Jzz = 0.0;
    double Jxy = 0.0, Jxz = 0.0, Jyz = 0.0;
    const __m256 v_half = _mm256_set1_ps(0.5f);

    if (dim_z < 3) {
        for (size_t z = 0; z < dim_z; ++z) {
            for (size_t y = 1; y + 1 < dim_y; ++y) {
                size_t base_idx = z * dim_x * dim_y + y * dim_x;
                size_t x = 1;
                __m256 v_Jxx = _mm256_setzero_ps();
                __m256 v_Jyy = _mm256_setzero_ps();
                __m256 v_Jxy = _mm256_setzero_ps();

                for (; x + 9 <= dim_x; x += 8) {
                    size_t idx = base_idx + x;
                    __m256 v_gx = _mm256_mul_ps(
                        _mm256_sub_ps(_mm256_loadu_ps(data + idx + 1), _mm256_loadu_ps(data + idx - 1)), v_half);
                    __m256 v_gy = _mm256_mul_ps(
                        _mm256_sub_ps(_mm256_loadu_ps(data + idx + dim_x), _mm256_loadu_ps(data + idx - dim_x)), v_half);
                    v_Jxx = _mm256_fmadd_ps(v_gx, v_gx, v_Jxx);
                    v_Jyy = _mm256_fmadd_ps(v_gy, v_gy, v_Jyy);
                    v_Jxy = _mm256_fmadd_ps(v_gx, v_gy, v_Jxy);
                }

                float a_xx[8], a_yy[8], a_xy[8];
                _mm256_storeu_ps(a_xx, v_Jxx);
                _mm256_storeu_ps(a_yy, v_Jyy);
                _mm256_storeu_ps(a_xy, v_Jxy);
                for (int k = 0; k < 8; ++k) {
                    Jxx += (double)a_xx[k];
                    Jyy += (double)a_yy[k];
                    Jxy += (double)a_xy[k];
                }

                for (; x + 1 < dim_x; ++x) {
                    size_t idx = base_idx + x;
                    double gx = 0.5 * ((double)data[idx + 1]     - (double)data[idx - 1]);
                    double gy = 0.5 * ((double)data[idx + dim_x] - (double)data[idx - dim_x]);
                    Jxx += gx * gx;
                    Jyy += gy * gy;
                    Jxy += gx * gy;
                }
            }
        }
        double trace = Jxx + Jyy;
        double diff  = Jxx - Jyy;
        double disc  = sqrt(diff * diff + 4.0 * Jxy * Jxy);
        double aniso = (trace > 1e-12) ? (disc / trace) : 0.0;
        if (aniso > 1.0) aniso = 1.0;
        metrics->structure_tensor_anisotropy = aniso;
        return;
    }

    const size_t stride_z = dim_x * dim_y;
    for (size_t z = 1; z + 1 < dim_z; ++z) {
        for (size_t y = 1; y + 1 < dim_y; ++y) {
            size_t base_idx = z * stride_z + y * dim_x;
            size_t x = 1;

            __m256 v_Jxx = _mm256_setzero_ps();
            __m256 v_Jyy = _mm256_setzero_ps();
            __m256 v_Jzz = _mm256_setzero_ps();
            __m256 v_Jxy = _mm256_setzero_ps();
            __m256 v_Jxz = _mm256_setzero_ps();
            __m256 v_Jyz = _mm256_setzero_ps();

            for (; x + 9 <= dim_x; x += 8) {
                size_t idx = base_idx + x;
                __m256 v_gx = _mm256_mul_ps(
                    _mm256_sub_ps(_mm256_loadu_ps(data + idx + 1), _mm256_loadu_ps(data + idx - 1)), v_half);
                __m256 v_gy = _mm256_mul_ps(
                    _mm256_sub_ps(_mm256_loadu_ps(data + idx + dim_x), _mm256_loadu_ps(data + idx - dim_x)), v_half);
                __m256 v_gz = _mm256_mul_ps(
                    _mm256_sub_ps(_mm256_loadu_ps(data + idx + stride_z), _mm256_loadu_ps(data + idx - stride_z)), v_half);

                v_Jxx = _mm256_fmadd_ps(v_gx, v_gx, v_Jxx);
                v_Jyy = _mm256_fmadd_ps(v_gy, v_gy, v_Jyy);
                v_Jzz = _mm256_fmadd_ps(v_gz, v_gz, v_Jzz);
                v_Jxy = _mm256_fmadd_ps(v_gx, v_gy, v_Jxy);
                v_Jxz = _mm256_fmadd_ps(v_gx, v_gz, v_Jxz);
                v_Jyz = _mm256_fmadd_ps(v_gy, v_gz, v_Jyz);
            }

            float Jxx_arr[8], Jyy_arr[8], Jzz_arr[8], Jxy_arr[8], Jxz_arr[8], Jyz_arr[8];
            _mm256_storeu_ps(Jxx_arr, v_Jxx);
            _mm256_storeu_ps(Jyy_arr, v_Jyy);
            _mm256_storeu_ps(Jzz_arr, v_Jzz);
            _mm256_storeu_ps(Jxy_arr, v_Jxy);
            _mm256_storeu_ps(Jxz_arr, v_Jxz);
            _mm256_storeu_ps(Jyz_arr, v_Jyz);

            for (int k = 0; k < 8; ++k) {
                Jxx += (double)Jxx_arr[k];
                Jyy += (double)Jyy_arr[k];
                Jzz += (double)Jzz_arr[k];
                Jxy += (double)Jxy_arr[k];
                Jxz += (double)Jxz_arr[k];
                Jyz += (double)Jyz_arr[k];
            }

            for (; x + 1 < dim_x; ++x) {
                size_t idx = base_idx + x;
                double gx = 0.5 * ((double)data[idx + 1]        - (double)data[idx - 1]);
                double gy = 0.5 * ((double)data[idx + dim_x]    - (double)data[idx - dim_x]);
                double gz = 0.5 * ((double)data[idx + stride_z] - (double)data[idx - stride_z]);

                Jxx += gx * gx;
                Jyy += gy * gy;
                Jzz += gz * gz;
                Jxy += gx * gy;
                Jxz += gx * gz;
                Jyz += gy * gz;
            }
        }
    }

    double T   = Jxx + Jyy + Jzz;
    double F2  = Jxx * Jxx + Jyy * Jyy + Jzz * Jzz + 2.0 * (Jxy * Jxy + Jxz * Jxz + Jyz * Jyz);
    double num = 1.5 * (F2 - (T * T) / 3.0);
    double anisotropy = (F2 > 1e-12 && num > 0.0) ? sqrt(num / F2) : 0.0;
    if (anisotropy > 1.0) anisotropy = 1.0;

    metrics->structure_tensor_anisotropy = anisotropy;
#else
    kernel_structure_tensor_anisotropy_scalar(data, dim_x, dim_y, dim_z, metrics);
#endif
}

void router_evaluate_block(
    const float* data,
    size_t dim_x,
    size_t dim_y,
    size_t dim_z,
    RouterConfig* config,
    BlockAnalyticsMetrics* metrics)
{
    if (!data || !config || !metrics) return;
    if (dim_x == 0 || dim_y == 0 || dim_z == 0 ||
        dim_y > SIZE_MAX / dim_x || dim_z > SIZE_MAX / (dim_x * dim_y)) {
        return;
    }

    size_t size = dim_x * dim_y * dim_z;

    kernel_autocorrelation_hurst_decision(data, size, metrics);
    kernel_spectral_gini_decision(data, size, metrics);
    kernel_structure_tensor_anisotropy_decision(data, dim_x, dim_y, dim_z, metrics);

    config->use_hilbert       = (metrics->autocorrelation > 0.7 || metrics->hurst_exponent > 0.6) ? 1 : 0;
    config->use_hadamard_cs   = (metrics->spectral_gini > 0.5) ? 1 : 0;
    config->use_radon         = (metrics->structure_tensor_anisotropy > 0.4) ? 1 : 0;
    config->quantization_mode = ROUTER_QUANT_FLOAT16;
}
