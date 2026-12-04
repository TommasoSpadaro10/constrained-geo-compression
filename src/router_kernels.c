#include "router_kernels.h"
#include <stddef.h>
#include <math.h>
#include <immintrin.h>
#include <stdlib.h>

// Fast Walsh-Hadamard Transform (FWT) for 256-element block (8 stages)
static void fwt_256(float* data) {
 for (int stage = 0; stage < 8; stage++) {
 int step = 1 << (stage + 1);
 int half_step = 1 << stage;

 for (int i = 0; i < 256; i += step) {
 for (int j = 0; j < half_step; j++) {
 float a = data[i + j];
 float b = data[i + j + half_step];
 data[i + j] = a + b;
 data[i + j + half_step] = a - b;
 }
 }
 }
}

static int compare_floats(const void* a, const void* b) {
 const float fa = *(const float*)a;
 const float fb = *(const float*)b;
 return (fa > fb) - (fa < fb);
}

void kernel_autocorrelation_hurst_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
 if (!data || !metrics || size < 2) {
 if (metrics) {
 metrics->autocorrelation = 0.0;
 metrics->hurst_exponent = 0.0;
 }
 return;
 }

 size_t i = 0;
 __m256 sum_x = _mm256_setzero_ps();
 __m256 sum_x2 = _mm256_setzero_ps();
 __m256 sum_x_x1 = _mm256_setzero_ps();
 __m256 sum_dx2 = _mm256_setzero_ps();

 for (i = 0; i + 8 < size; i += 8) {
 __m256 v_x = _mm256_loadu_ps(data + i);
 __m256 v_x1 = _mm256_loadu_ps(data + i + 1);
 __m256 v_dx = _mm256_sub_ps(v_x1, v_x);

 sum_x = _mm256_add_ps(sum_x, v_x);
 sum_x2 = _mm256_fmadd_ps(v_x, v_x, sum_x2);
 sum_x_x1 = _mm256_fmadd_ps(v_x, v_x1, sum_x_x1);
 sum_dx2 = _mm256_fmadd_ps(v_dx, v_dx, sum_dx2);
 }

 double s_x = 0.0, s_x2 = 0.0, s_x_x1 = 0.0, s_dx2 = 0.0;
 float sum_x_arr[8], sum_x2_arr[8], sum_x_x1_arr[8], sum_dx2_arr[8];
 _mm256_storeu_ps(sum_x_arr, sum_x);
 _mm256_storeu_ps(sum_x2_arr, sum_x2);
 _mm256_storeu_ps(sum_x_x1_arr, sum_x_x1);
 _mm256_storeu_ps(sum_dx2_arr, sum_dx2);

 for (int j = 0; j < 8; j++) {
 s_x += sum_x_arr[j];
 s_x2 += sum_x2_arr[j];
 s_x_x1 += sum_x_x1_arr[j];
 s_dx2 += sum_dx2_arr[j];
 }

 // Tail for pairs (i, i+1) with i in [0, size-2]
 for (; i < size - 1; ++i) {
 double x = (double)data[i];
 double x1 = (double)data[i + 1];
 double dx = x1 - x;
 s_x += x;
 s_x2 += x * x;
 s_x_x1 += x * x1;
 s_dx2 += dx * dx;
 }

 // All 4 accumulators cover exactly N = size - 1 pairs
 double N = (double)(size - 1);
 double mean = s_x / N;
 double var = (s_x2 / N) - (mean * mean);
 double cov = (s_x_x1 / N) - (mean * mean);
 double mean_dx2 = s_dx2 / N;

 double autocorr = (var > 1e-12) ? (cov / var) : 0.0;
 if (autocorr > 1.0) autocorr = 1.0;
 if (autocorr < -1.0) autocorr = -1.0;

 // Variogram-based Hurst estimate mapped and clamped to [0, 1]
 double hurst = 0.5;
 if (var > 1e-12) {
 // For lag-1 autocorrelation rho: H = 0.5 + 0.5 * rho is well-behaved in [0, 1],
 // and consistent with 2*var - mean_dx2 ~= 2*cov -> rho = 1 - mean_dx2 / (2*var).
 double ratio = mean_dx2 / (2.0 * var + 1e-12);
 hurst = 1.0 - 0.5 * ratio;
 if (hurst < 0.0) hurst = 0.0;
 if (hurst > 1.0) hurst = 1.0;
 } else {
 hurst = 0.0;
 }

 metrics->autocorrelation = autocorr;
 metrics->hurst_exponent = hurst;
}

void kernel_spectral_gini_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
 if (!data || !metrics || size < 256) {
 if (metrics) metrics->spectral_gini = 0.0;
 return;
 }

 size_t num_blocks = size / 256;
 double total_gini = 0.0;

 for (size_t block = 0; block < num_blocks; block++) {
 float buf[256];
 for (int i = 0; i < 256; i++) {
 buf[i] = data[block * 256 + i];
 }

 fwt_256(buf);

 for (int i = 0; i < 256; i++) {
 buf[i] = fabsf(buf[i]);
 }

 qsort(buf, 256, sizeof(float), compare_floats);

 double sum = 0.0;
 for (int i = 0; i < 256; i++) {
 sum += buf[i];
 }

 if (sum <= 1e-12) {
 continue;
 }

 double gini_sum = 0.0;
 for (int i = 0; i < 256; i++) {
 gini_sum += (256.0 - (double)i - 0.5) * (double)buf[i];
 }

 double gini = 1.0 - 2.0 * gini_sum / (256.0 * sum);
 if (gini < 0.0) gini = 0.0;
 if (gini > 1.0) gini = 1.0;
 total_gini += gini;
 }

 metrics->spectral_gini = total_gini / (double)num_blocks;
}

void kernel_structure_tensor_anisotropy_decision(const float* data, size_t dim_x, size_t dim_y, size_t dim_z, BlockAnalyticsMetrics* metrics) {
 if (!data || !metrics || dim_x < 3 || dim_y < 3 || dim_z == 0) {
 if (metrics) metrics->structure_tensor_anisotropy = 0.0;
 return;
 }

 double Jxx = 0.0, Jyy = 0.0, Jzz = 0.0;
 double Jxy = 0.0, Jxz = 0.0, Jyz = 0.0;

 if (dim_z < 3) {
 // 2D structure tensor over all slices z in [0, dim_z)
 const __m256 v_half = _mm256_set1_ps(0.5f);
 for (size_t z = 0; z < dim_z; z++) {
 for (size_t y = 1; y + 1 < dim_y; y++) {
 size_t base_idx = z * dim_x * dim_y + y * dim_x;
 size_t x = 1;
 __m256 v_Jxx = _mm256_setzero_ps();
 __m256 v_Jyy = _mm256_setzero_ps();
 __m256 v_Jxy = _mm256_setzero_ps();

 for (; x + 8 < dim_x; x += 8) {
 size_t idx = base_idx + x;
 __m256 v_gx = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(data + idx + 1), _mm256_loadu_ps(data + idx - 1)), v_half);
 __m256 v_gy = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(data + idx + dim_x), _mm256_loadu_ps(data + idx - dim_x)), v_half);
 v_Jxx = _mm256_fmadd_ps(v_gx, v_gx, v_Jxx);
 v_Jyy = _mm256_fmadd_ps(v_gy, v_gy, v_Jyy);
 v_Jxy = _mm256_fmadd_ps(v_gx, v_gy, v_Jxy);
 }

 float a_xx[8], a_yy[8], a_xy[8];
 _mm256_storeu_ps(a_xx, v_Jxx);
 _mm256_storeu_ps(a_yy, v_Jyy);
 _mm256_storeu_ps(a_xy, v_Jxy);
 for (int k = 0; k < 8; k++) {
 Jxx += a_xx[k];
 Jyy += a_yy[k];
 Jxy += a_xy[k];
 }

 for (; x + 1 < dim_x; x++) {
 size_t idx = base_idx + x;
 double gx = 0.5 * ((double)data[idx + 1] - (double)data[idx - 1]);
 double gy = 0.5 * ((double)data[idx + dim_x] - (double)data[idx - dim_x]);
 Jxx += gx * gx;
 Jyy += gy * gy;
 Jxy += gx * gy;
 }
 }
 }
 // 2D coherency: (lambda1 - lambda2) / (lambda1 + lambda2) = sqrt((Jxx - Jyy)^2 + 4*Jxy^2) / (Jxx + Jyy)
 double trace = Jxx + Jyy;
 double diff = Jxx - Jyy;
 double disc = sqrt(diff * diff + 4.0 * Jxy * Jxy);
 metrics->structure_tensor_anisotropy = (trace > 1e-12) ? (disc / trace) : 0.0;
 return;
 }

 // 3D structure tensor
 const __m256 v_half = _mm256_set1_ps(0.5f);
 const size_t stride_z = dim_x * dim_y;
 for (size_t z = 1; z + 1 < dim_z; z++) {
 for (size_t y = 1; y + 1 < dim_y; y++) {
 size_t base_idx = z * stride_z + y * dim_x;
 size_t x = 1;

 __m256 v_Jxx = _mm256_setzero_ps();
 __m256 v_Jyy = _mm256_setzero_ps();
 __m256 v_Jzz = _mm256_setzero_ps();
 __m256 v_Jxy = _mm256_setzero_ps();
 __m256 v_Jxz = _mm256_setzero_ps();
 __m256 v_Jyz = _mm256_setzero_ps();

 for (; x + 8 < dim_x; x += 8) {
 size_t idx = base_idx + x;
 __m256 v_gx = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(data + idx + 1), _mm256_loadu_ps(data + idx - 1)), v_half);
 __m256 v_gy = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(data + idx + dim_x), _mm256_loadu_ps(data + idx - dim_x)), v_half);
 __m256 v_gz = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(data + idx + stride_z), _mm256_loadu_ps(data + idx - stride_z)), v_half);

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

 for (int k = 0; k < 8; k++) {
 Jxx += Jxx_arr[k];
 Jyy += Jyy_arr[k];
 Jzz += Jzz_arr[k];
 Jxy += Jxy_arr[k];
 Jxz += Jxz_arr[k];
 Jyz += Jyz_arr[k];
 }

 for (; x + 1 < dim_x; x++) {
 size_t idx = base_idx + x;
 double gx = 0.5 * ((double)data[idx + 1] - (double)data[idx - 1]);
 double gy = 0.5 * ((double)data[idx + dim_x] - (double)data[idx - dim_x]);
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

 double T = Jxx + Jyy + Jzz;
 double F2 = Jxx * Jxx + Jyy * Jyy + Jzz * Jzz + 2.0 * (Jxy * Jxy + Jxz * Jxz + Jyz * Jyz);
 double num = 1.5 * (F2 - (T * T) / 3.0);
 double anisotropy = (F2 > 1e-12 && num > 0.0) ? sqrt(num / F2) : 0.0;
 if (anisotropy > 1.0) anisotropy = 1.0;

 metrics->structure_tensor_anisotropy = anisotropy;
}

void router_evaluate_block(const float* data, size_t dim_x, size_t dim_y, size_t dim_z, RouterConfig* config, BlockAnalyticsMetrics* metrics) {
 size_t size = dim_x * dim_y * dim_z;

 kernel_autocorrelation_hurst_decision(data, size, metrics);
 kernel_spectral_gini_decision(data, size, metrics);
 kernel_structure_tensor_anisotropy_decision(data, dim_x, dim_y, dim_z, metrics);

 config->use_hilbert = (metrics->autocorrelation > 0.7 || metrics->hurst_exponent > 0.6) ? 1 : 0;
 config->use_hadamard_cs = (metrics->spectral_gini > 0.5) ? 1 : 0;
 config->use_radon = (metrics->structure_tensor_anisotropy > 0.4) ? 1 : 0;
 config->quantization_mode = ROUTER_QUANT_FLOAT16;
}
