#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * MILESTONE 2: Operatori Lineari Impliciti (A, A^T, A^+) & Null-Space Layer
 * - Fast Walsh-Hadamard Transform (FWHT) con Radix-8 AVX2 & L1 Cache Blocking
 * - Rademacher Sign Flip Zero-Branch IEEE 754 (Xorshift256 AVX2 + 0x80000000)
 * - Epilogue Fusion per il proiettore di Null-Space: x = x_range + x_net - A^+(A x_net)
 * - Trasformata di Radon Discreta in Fixed-Point Q16.16 con Non-Temporal Stores
 * ========================================================================== */

/* --- Rademacher Sign Flip (+1/-1) Zero-Branch --- */
void rademacher_flip_scalar(const float* in, float* out, size_t n, uint64_t seed);
void rademacher_flip_avx2(const float* in, float* out, size_t n, uint64_t seed);

/* --- Fast Walsh-Hadamard Transform (n potenza di 2, normalizzata 1/sqrt(n)) --- */
void fwht_inplace_scalar(float* data, size_t n);
void fwht_inplace_radix8_avx2(float* data, size_t n);

/* --- Operatore Compressive Sensing Subsampled Randomized Hadamard Transform (SRHT)
 * A = S * H * D (dove D = Rademacher flip da seed, H = FWHT normalizzata, S = subsampling
 * ai primi m coefficienti permutati ciclicamente/feistel da seed).
 * Siccome H e D sono ortogonali e simmetrici (H^T = H, D^T = D, H*H = I, D*D = I),
 * vale che A * A^T = I_m => A^+ = A^T! Quindi A * A^+ * y = y esatto a precisione di macchina.
 * buffer `scratch` deve avere dimensione almeno n float (allineato a 32/64 byte dall'Arena).
 */
void srht_forward_scalar(const float* x, float* y, size_t n, size_t m, uint64_t seed, float* scratch);
void srht_adjoint_scalar(const float* y, float* x, size_t n, size_t m, uint64_t seed, float* scratch);

void srht_forward_avx2(const float* x, float* y, size_t n, size_t m, uint64_t seed, float* scratch);
void srht_adjoint_avx2(const float* y, float* x, size_t n, size_t m, uint64_t seed, float* scratch);

/* --- Epilogue Fusion nel Layer di Null-Space:
 * Calcola x_out = x_range + f_y - A^+(A f_y)
 * fondendo la sottrazione e la somma con x_range direttamente nell'ultimo stadio
 * della farfalla inversa A^+ (senza scrivere A^+(A f_y) in RAM).
 */
void srht_nullspace_fused_scalar(
    const float* x_range,
    const float* f_y,
    float* x_out,
    size_t n,
    size_t m,
    uint64_t seed,
    float* scratch);

void srht_nullspace_fused_avx2(
    const float* x_range,
    const float* f_y,
    float* x_out,
    size_t n,
    size_t m,
    uint64_t seed,
    float* scratch);

/* --- Trasformata di Radon Discreta 2D in Fixed-Point Q16.16 --- */
void radon2d_forward_q16_16(
    const float* image,
    float* sinogram,
    size_t img_dim,
    size_t num_angles,
    size_t num_rays,
    const int32_t* cos_q16,
    const int32_t* sin_q16);

void radon2d_adjoint_q16_16(
    const float* sinogram,
    float* backproj,
    size_t img_dim,
    size_t num_angles,
    size_t num_rays,
    const int32_t* cos_q16,
    const int32_t* sin_q16);

/* Primal Paige-Saunders CGLS solver on Arena scratchpad (>= 2*M + 2*N floats, M=num_angles*num_rays, N=img_dim*img_dim) */
void radon2d_pinv_cg_q16_16(
    const float* sinogram,
    float* x_pinv,
    size_t img_dim,
    size_t num_angles,
    size_t num_rays,
    const int32_t* cos_q16,
    const int32_t* sin_q16,
    size_t max_iters,
    float* scratch_arena);

/* Filtered Back-Projection (FBP) con filtro discreto Ram-Lak su scratchpad Arena (>= m float) */
void radon2d_fbp_q16_16(
    const float* sinogram,
    float* x_fbp,
    size_t img_dim,
    size_t num_angles,
    size_t num_rays,
    const int32_t* cos_q16,
    const int32_t* sin_q16,
    float* scratch_arena);

/* Non-Temporal Streaming Store per array allineati a 32/64 byte */
void stream_copy_avx2(const float* src, float* dst, size_t n);

/* --- Separable Orthonormal 3D-DCT-II (16x16x16 = 4096 voxels) ---
 * Exact tight-frame homomorphic 3D spectral operator: A = S_low * (C_16 x C_16 x C_16),
 * where A * A^T = I_M => A^+ = A^T and A(sum X_k) = sum A(X_k).
 * `scratch` must provide >= 4096 floats from MemoryArena (zero heap allocation). */
void dct3d_16_get_mode_order(uint16_t* out_order_4096);
void dct3d_16_forward_scalar(const float* in, float* out, float* scratch);
void dct3d_16_inverse_scalar(const float* in, float* out, float* scratch);
void dct3d_16_forward_avx2(const float* in, float* out, float* scratch);
void dct3d_16_inverse_avx2(const float* in, float* out, float* scratch);
void dct3d_16_subsampled_forward_avx2(const float* in_3d, float* y_out, const uint16_t* mode_indices, size_t m, float* scratch);
void dct3d_16_subsampled_adjoint_avx2(const float* y_in, float* out_3d, const uint16_t* mode_indices, size_t m, float* scratch);
void dct3d_16_nullspace_compose_scalar(const float* x_range, const float* f_y, float* x_out, const uint16_t* mode_indices, size_t m, float* scratch);
void dct3d_16_nullspace_compose_avx2(const float* x_range, const float* f_y, float* x_out, const uint16_t* mode_indices, size_t m, float* scratch);

/* --- Unitary Orthonormal 2D Complex FFT & Subsampled MRI k-Space Operator ---
 * Planar complex representation: `x_complex = [Re(H*W), Im(H*W)]` (2*H*W floats),
 * `y_complex = [Re(M), Im(M)]` (2*M floats).
 * Power-of-2 dimensions `height, width` in [2, 1024].
 * Orthonormal scaling `1 / sqrt(H * W)` => F^* * F = I, A * A^T = I_{2M}, A^+ = A^T.
 * `scratch` must provide >= 2*H*W floats for fft2d_complex_* and >= 4*H*W floats for kspace2d_*. */
void fft2d_complex_forward_scalar(const float* in_re, const float* in_im, float* out_re, float* out_im, size_t height, size_t width, float* scratch);
void fft2d_complex_inverse_scalar(const float* in_re, const float* in_im, float* out_re, float* out_im, size_t height, size_t width, float* scratch);
void fft2d_complex_forward_avx2(const float* in_re, const float* in_im, float* out_re, float* out_im, size_t height, size_t width, float* scratch);
void fft2d_complex_inverse_avx2(const float* in_re, const float* in_im, float* out_re, float* out_im, size_t height, size_t width, float* scratch);

void kspace2d_subsampled_forward_scalar(const float* x_complex, float* y_complex, size_t height, size_t width, const uint32_t* sample_indices, size_t m_samples, float* scratch);
void kspace2d_subsampled_adjoint_scalar(const float* y_complex, float* x_complex, size_t height, size_t width, const uint32_t* sample_indices, size_t m_samples, float* scratch);
void kspace2d_subsampled_forward_avx2(const float* x_complex, float* y_complex, size_t height, size_t width, const uint32_t* sample_indices, size_t m_samples, float* scratch);
void kspace2d_subsampled_adjoint_avx2(const float* y_complex, float* x_complex, size_t height, size_t width, const uint32_t* sample_indices, size_t m_samples, float* scratch);

void kspace2d_nullspace_compose_scalar(const float* x_range, const float* f_y, float* x_out, size_t height, size_t width, const uint32_t* sample_indices, size_t m_samples, float* scratch);
void kspace2d_nullspace_compose_avx2(const float* x_range, const float* f_y, float* x_out, size_t height, size_t width, const uint32_t* sample_indices, size_t m_samples, float* scratch);

#ifdef __cplusplus
}
#endif
