#ifndef CONSTRAINED_SOLVER_HPP
#define CONSTRAINED_SOLVER_HPP

#include <cstddef>

void epilogue_fusion_avx2(const float* x_range, const float* x_neural, const float* a_dagger_out, float* x_out, size_t size);

#endif // CONSTRAINED_SOLVER_HPP
