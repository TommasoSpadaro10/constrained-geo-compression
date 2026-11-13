#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * MILESTONE 1: Kernel Topologici Space-Filling (Morton & Hilbert 2D/3D)
 * Doppia versione: Scalar Reference & Hardware-Optimized (BMI2 + L1 LUT + AVX2)
 * ========================================================================== */

/* --- Morton 2D (16-bit per coordinata -> 32-bit index) --- */
uint32_t morton2d_encode_scalar(uint32_t x, uint32_t y);
void     morton2d_decode_scalar(uint32_t code, uint32_t* x, uint32_t* y);

uint32_t morton2d_encode_bmi2(uint32_t x, uint32_t y);
void     morton2d_decode_bmi2(uint32_t code, uint32_t* x, uint32_t* y);

/* --- Morton 3D (21-bit per coordinata -> 63-bit index) --- */
uint64_t morton3d_encode_scalar(uint32_t x, uint32_t y, uint32_t z);
void     morton3d_decode_scalar(uint64_t code, uint32_t* x, uint32_t* y, uint32_t* z);

uint64_t morton3d_encode_bmi2(uint32_t x, uint32_t y, uint32_t z);
void     morton3d_decode_bmi2(uint64_t code, uint32_t* x, uint32_t* y, uint32_t* z);

/* --- Hilbert 2D (ordine bits <= 16, griglia 2^bits x 2^bits) --- */
uint32_t hilbert2d_xy2d_scalar(uint32_t bits, uint32_t x, uint32_t y);
void     hilbert2d_d2xy_scalar(uint32_t bits, uint32_t d, uint32_t* x, uint32_t* y);

uint32_t hilbert2d_xy2d_lut(uint32_t bits, uint32_t x, uint32_t y);
void     hilbert2d_d2xy_lut(uint32_t bits, uint32_t d, uint32_t* x, uint32_t* y);

/* --- Hilbert 3D (ordine bits <= 10, griglia 2^bits x 2^bits x 2^bits) --- */
uint64_t hilbert3d_xyz2d_scalar(uint32_t bits, uint32_t x, uint32_t y, uint32_t z);
void     hilbert3d_d2xyz_scalar(uint32_t bits, uint64_t d, uint32_t* x, uint32_t* y, uint32_t* z);

uint64_t hilbert3d_xyz2d_lut(uint32_t bits, uint32_t x, uint32_t y, uint32_t z);
void     hilbert3d_d2xyz_lut(uint32_t bits, uint64_t d, uint32_t* x, uint32_t* y, uint32_t* z);

/* --- Folding / Unfolding di Tensori 3D (D x D x D, D potenza di 2) --- */
void morton3d_fold_scalar(const float* tensor3d, float* out1d, uint32_t dim);
void morton3d_unfold_scalar(const float* in1d, float* tensor3d, uint32_t dim);

void morton3d_fold_bmi2(const float* tensor3d, float* out1d, uint32_t dim);
void morton3d_unfold_bmi2(const float* in1d, float* tensor3d, uint32_t dim);

void hilbert3d_fold_scalar(const float* tensor3d, float* out1d, uint32_t bits);
void hilbert3d_unfold_scalar(const float* in1d, float* tensor3d, uint32_t bits);

/* Tiling 3D 4x4x4 In-Register SIMD per evitare scatter/gather su cache line */
void hilbert3d_fold_tiled_avx2(const float* tensor3d, float* out1d, uint32_t bits);
void hilbert3d_unfold_tiled_avx2(const float* in1d, float* tensor3d, uint32_t bits);

#ifdef __cplusplus
}
#endif
