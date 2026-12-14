#ifndef ROUTER_KERNELS_H
#define ROUTER_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Operator types for the router
typedef enum {
    ROUTER_OPERATOR_HILBERT_FOLDING,
    ROUTER_OPERATOR_COMPRESSIVE_SENSING,
    ROUTER_OPERATOR_RADON_TRANSFORM
} RouterOperatorType;

// Quantization types
typedef enum {
    ROUTER_QUANT_NONE,
    ROUTER_QUANT_FLOAT16,
    ROUTER_QUANT_INT8,
    ROUTER_QUANT_INT4,
    ROUTER_QUANT_BINARY
} RouterQuantType;

// Reconstruction methods
typedef enum {
    ROUTER_RECON_DIRECT,
    ROUTER_RECON_CONJUGATE_GRADIENT
} RouterReconMethod;

// Constraint modes
typedef enum {
    ROUTER_CONSTRAINT_NONE,
    ROUTER_CONSTRAINT_POCS,
    ROUTER_CONSTRAINT_PRIMAL_DUAL
} RouterConstraintMode;

// Block analytics metrics structure
typedef struct {
    double autocorrelation;
    double hurst_exponent;
    double spectral_gini;
    double structure_tensor_anisotropy;
} BlockAnalyticsMetrics;

typedef struct {
    uint8_t use_hilbert;
    uint8_t use_hadamard_cs;
    uint8_t use_radon;
    RouterQuantType quantization_mode;
} RouterConfig;

// Compressed packet header structure (exactly 32 bytes)
#pragma pack(push, 1)
typedef struct {
    uint32_t magic;
    uint8_t version;
    uint8_t flags;
    uint16_t grid_dim;
    uint32_t original_size;
    uint32_t compressed_measurements;
    uint32_t rademacher_seed;
    uint32_t quant_scale;
    uint32_t quant_offset;
    uint32_t tolerance_half_width;
} CompressedPacketHeader;
#pragma pack(pop)

// Scalar reference function signatures for router kernels
void kernel_autocorrelation_hurst_scalar(const float* data, size_t size, BlockAnalyticsMetrics* metrics);
void kernel_spectral_gini_scalar(const float* data, size_t size, BlockAnalyticsMetrics* metrics);
void kernel_structure_tensor_anisotropy_scalar(const float* data, size_t dim_x, size_t dim_y, size_t dim_z, BlockAnalyticsMetrics* metrics);

// Function signatures for router kernels (AVX2-accelerated with Scalar fallback)
void kernel_autocorrelation_hurst_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics);
void kernel_spectral_gini_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics);
void kernel_structure_tensor_anisotropy_decision(const float* data, size_t dim_x, size_t dim_y, size_t dim_z, BlockAnalyticsMetrics* metrics);
void router_evaluate_block(const float* data, size_t dim_x, size_t dim_y, size_t dim_z, RouterConfig* config, BlockAnalyticsMetrics* metrics);

#ifdef __cplusplus
}
#endif

#endif // ROUTER_KERNELS_H
