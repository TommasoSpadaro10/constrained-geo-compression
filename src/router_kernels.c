#include "router_kernels.h"
#include <stddef.h>

// Dummy implementations for router kernels
void kernel_autocorrelation_hurst_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    // Placeholder implementation
    metrics->autocorrelation = 0.0;
    metrics->hurst_exponent = 0.0;
}

void kernel_spectral_gini_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    // Placeholder implementation
    metrics->spectral_gini = 0.0;
}

void kernel_structure_tensor_anisotropy_decision(const float* data, size_t size, BlockAnalyticsMetrics* metrics) {
    // Placeholder implementation
    metrics->structure_tensor_anisotropy = 0.0;
}
