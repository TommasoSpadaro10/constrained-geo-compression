#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <span>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include "memory_arena.hpp"
#include "space_filling_kernels.h"
#include "implicit_operators_kernels.h"
#include "neuron.hpp"

namespace nn {

/* ==========================================================================
 * MILESTONE 2 (Task Architetto): Contratto LinearOperator (A, A^T, A^+)
 * Tutti i metodi accettano MemoryArena& per operare con ZERO allocazioni
 * dinamiche (malloc/new) durante il loop critico.
 * ========================================================================== */
class LinearOperator {
public:
    virtual ~LinearOperator() = default;

    /* Dimensione del dominio x (N) e del codominio compresso y (M) */
    [[nodiscard]] virtual size_t domain_dim() const noexcept = 0;
    [[nodiscard]] virtual size_t range_dim() const noexcept = 0;

    /* y = A * x */
    virtual void forward(std::span<const float> x, std::span<float> y, MemoryArena& arena) const = 0;

    /* x = A^T * y */
    virtual void adjoint(std::span<const float> y, std::span<float> x, MemoryArena& arena) const = 0;

    /* x_range = A^+ * y (pseudo-inversa di Moore-Penrose: A * A^+ * y = y) */
    virtual void pinv(std::span<const float> y, std::span<float> x_range, MemoryArena& arena) const = 0;

    /* Epilogue-fused Range-Nullspace composition:
     * x_out = x_range + (I - A^+ A) f_y = x_range + f_y - A^+(A f_y) */
    virtual void compose_range_nullspace(
        std::span<const float> x_range,
        std::span<const float> f_y,
        std::span<float> x_out,
        MemoryArena& arena) const
    {
        ArenaScope scope(arena);
        auto af = arena.allocate_span<float>(range_dim(), 64);
        auto p_af = arena.allocate_span<float>(domain_dim(), 64);
        forward(f_y, af, arena);
        pinv(af, p_af, arena);
        const size_t n = domain_dim();
        for (size_t i = 0; i < n; ++i) {
            x_out[i] = x_range[i] + (f_y[i] - p_af[i]);
        }
    }

    /* Snodo 4: Exact Euclidean projection onto the L_inf quantization tolerance box
     *   B_inf(y_center, half_width) = { x : ||A x - y_center||_inf <= half_width }
     * For tight-frame operators (A A^T = I_M, e.g. SRHT):
     *   z = A x_in,  z_proj = clamp(z, y_center - half_width, y_center + half_width)
     *   x_out = x_in + A^+ (z_proj - z)
     * Guarantees ||A x_out - y_center||_inf <= half_width while letting the neural prior
     * move freely inside each quantization bin. Zero heap allocations (MemoryArena). */
    virtual void project_linf_box(
        std::span<const float> x_in,
        std::span<const float> y_center,
        float half_width,
        std::span<float> x_out,
        MemoryArena& arena) const
    {
        ArenaScope scope(arena);
        const size_t m = range_dim();
        const size_t n = domain_dim();
        auto z     = arena.allocate_span<float>(m, 64);
        auto dz    = arena.allocate_span<float>(m, 64);
        auto corr  = arena.allocate_span<float>(n, 64);

        forward(x_in, z, arena);
        for (size_t i = 0; i < m; ++i) {
            float lo = y_center[i] - half_width;
            float hi = y_center[i] + half_width;
            float z_clamped = std::clamp(z[i], lo, hi);
            dz[i] = z_clamped - z[i];
        }
        pinv(dz, corr, arena);
        for (size_t i = 0; i < n; ++i) {
            x_out[i] = x_in[i] + corr[i];
        }
    }

    /* Snodo 4: 1-Bit Compressive Sensing sign-consistency half-space projection
     *   C_1bit = { x : y_signs[i] * (A x)_i >= margin, for all i }
     * where y_signs[i] in {-1.0f, +1.0f}. */
    virtual void project_1bit_sign(
        std::span<const float> x_in,
        std::span<const float> y_signs,
        float margin,
        std::span<float> x_out,
        MemoryArena& arena) const
    {
        ArenaScope scope(arena);
        const size_t m = range_dim();
        const size_t n = domain_dim();
        auto z    = arena.allocate_span<float>(m, 64);
        auto dz   = arena.allocate_span<float>(m, 64);
        auto corr = arena.allocate_span<float>(n, 64);

        forward(x_in, z, arena);
        for (size_t i = 0; i < m; ++i) {
            float s = (y_signs[i] >= 0.0f) ? 1.0f : -1.0f;
            float signed_val = s * z[i];
            if (signed_val < margin) {
                dz[i] = s * (margin - signed_val);
            } else {
                dz[i] = 0.0f;
            }
        }
        pinv(dz, corr, arena);
        for (size_t i = 0; i < n; ++i) {
            x_out[i] = x_in[i] + corr[i];
        }
    }
};

/* ==========================================================================
 * Operatore Fast Walsh-Hadamard Subsampled (SRHT) in O(N log N)
 * A = S * H * D (con righe ortonormali: A * A^T = I_M => A^+ = A^T).
 * Include l'Epilogue Fusion AVX2 nel layer di Null-Space.
 * ========================================================================== */
class SRHTOperator final : public LinearOperator {
public:
    SRHTOperator(size_t n, size_t m, uint64_t seed = 0xCAFEBABE12345678ULL, bool use_avx2 = true)
        : n_(n), m_(m), seed_(seed), use_avx2_(use_avx2)
    {
        if (n == 0 || (n & (n - 1)) != 0) {
            throw std::invalid_argument("SRHTOperator: domain dimension N must be a power of 2.");
        }
        if (m == 0 || m > n) {
            throw std::invalid_argument("SRHTOperator: range dimension M must be in [1, N].");
        }
    }

    [[nodiscard]] size_t domain_dim() const noexcept override { return n_; }
    [[nodiscard]] size_t range_dim() const noexcept override { return m_; }

    void forward(std::span<const float> x, std::span<float> y, MemoryArena& arena) const override {
        if (x.size() != n_ || y.size() != m_) {
            throw std::invalid_argument("SRHTOperator::forward dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(n_, 64);
        if (use_avx2_) {
            srht_forward_avx2(x.data(), y.data(), n_, m_, seed_, scratch);
        } else {
            srht_forward_scalar(x.data(), y.data(), n_, m_, seed_, scratch);
        }
    }

    void adjoint(std::span<const float> y, std::span<float> x, MemoryArena& arena) const override {
        if (y.size() != m_ || x.size() != n_) {
            throw std::invalid_argument("SRHTOperator::adjoint dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(n_, 64);
        if (use_avx2_) {
            srht_adjoint_avx2(y.data(), x.data(), n_, m_, seed_, scratch);
        } else {
            srht_adjoint_scalar(y.data(), x.data(), n_, m_, seed_, scratch);
        }
    }

    void pinv(std::span<const float> y, std::span<float> x_range, MemoryArena& arena) const override {
        /* Per SRHT le righe di A sono ortonormali (A * A^T = I_M), quindi A^+ = A^T esatto */
        adjoint(y, x_range, arena);
    }

    void compose_range_nullspace(
        std::span<const float> x_range,
        std::span<const float> f_y,
        std::span<float> x_out,
        MemoryArena& arena) const override
    {
        if (x_range.size() != n_ || f_y.size() != n_ || x_out.size() != n_) {
            throw std::invalid_argument("SRHTOperator::compose_range_nullspace dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(n_, 64);
        if (use_avx2_) {
            srht_nullspace_fused_avx2(x_range.data(), f_y.data(), x_out.data(), n_, m_, seed_, scratch);
        } else {
            srht_nullspace_fused_scalar(x_range.data(), f_y.data(), x_out.data(), n_, m_, seed_, scratch);
        }
    }

private:
    size_t   n_;
    size_t   m_;
    uint64_t seed_;
    bool     use_avx2_;
};

/* ==========================================================================
 * Operatore Trasformata di Radon Discreta in Fixed-Point Q16.16
 * ========================================================================== */
class RadonOperator final : public LinearOperator {
public:
    RadonOperator(size_t img_dim, size_t num_angles, size_t num_rays, size_t cg_iters = 64)
        : img_dim_(img_dim),
          num_angles_(num_angles),
          num_rays_(num_rays),
          cg_iters_(cg_iters),
          cos_q16_(num_angles),
          sin_q16_(num_angles)
    {
        constexpr double kPi = 3.14159265358979323846;
        for (size_t a = 0; a < num_angles_; ++a) {
            double theta = (kPi * static_cast<double>(a)) / static_cast<double>(num_angles_);
            cos_q16_[a] = static_cast<int32_t>(std::llround(std::cos(theta) * 65536.0));
            sin_q16_[a] = static_cast<int32_t>(std::llround(std::sin(theta) * 65536.0));
        }
    }

    [[nodiscard]] size_t domain_dim() const noexcept override { return img_dim_ * img_dim_; }
    [[nodiscard]] size_t range_dim() const noexcept override { return num_angles_ * num_rays_; }

    void forward(std::span<const float> x, std::span<float> y, MemoryArena& arena) const override {
        (void)arena;
        if (x.size() != domain_dim() || y.size() != range_dim()) {
            throw std::invalid_argument("RadonOperator::forward dimension mismatch.");
        }
        radon2d_forward_q16_16(
            x.data(), y.data(), img_dim_, num_angles_, num_rays_, cos_q16_.data(), sin_q16_.data());
    }

    void adjoint(std::span<const float> y, std::span<float> x, MemoryArena& arena) const override {
        (void)arena;
        if (y.size() != range_dim() || x.size() != domain_dim()) {
            throw std::invalid_argument("RadonOperator::adjoint dimension mismatch.");
        }
        radon2d_adjoint_q16_16(
            y.data(), x.data(), img_dim_, num_angles_, num_rays_, cos_q16_.data(), sin_q16_.data());
    }

    void pinv(std::span<const float> y, std::span<float> x_range, MemoryArena& arena) const override {
        if (y.size() != range_dim() || x_range.size() != domain_dim()) {
            throw std::invalid_argument("RadonOperator::pinv dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(4 * range_dim() + domain_dim(), 64);
        radon2d_pinv_cg_q16_16(
            y.data(), x_range.data(), img_dim_, num_angles_, num_rays_,
            cos_q16_.data(), sin_q16_.data(), cg_iters_, scratch);
    }

    /* Filtered Back-Projection (Ram-Lak ramp filter + Q16.16 backprojection, zero heap allocs) */
    void fbp(std::span<const float> y, std::span<float> x_fbp, MemoryArena& arena) const {
        if (y.size() != range_dim() || x_fbp.size() != domain_dim()) {
            throw std::invalid_argument("RadonOperator::fbp dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(range_dim(), 64);
        radon2d_fbp_q16_16(
            y.data(), x_fbp.data(), img_dim_, num_angles_, num_rays_,
            cos_q16_.data(), sin_q16_.data(), scratch);
    }

private:
    size_t img_dim_;
    size_t num_angles_;
    size_t num_rays_;
    size_t cg_iters_;
    std::vector<int32_t> cos_q16_;
    std::vector<int32_t> sin_q16_;
};

/* ==========================================================================
 * Proiettori per Vincoli Convessi Fisici (Positività, Box, Control Barrier)
 * ========================================================================== */
namespace constraints {

inline void apply_positivity(std::span<float> x) noexcept {
    relu_array_kernel(x.data(), x.data(), x.size());
}

inline void apply_box(std::span<float> x, float min_val, float max_val) noexcept {
    for (float& v : x) {
        v = std::clamp(v, min_val, max_val);
    }
}

/* Control Barrier Function (CBF) safety filter per mappe di occupazione droni:
 * h(x) = safety_margin - x >= 0 => garantisce occupazione <= safety_margin nelle celle critiche */
inline void apply_cbf_safety(std::span<float> x, std::span<const uint8_t> safe_zone_mask, float max_occupancy = 0.2f) noexcept {
    const size_t n = std::min(x.size(), safe_zone_mask.size());
    for (size_t i = 0; i < n; ++i) {
        if (safe_zone_mask[i] && x[i] > max_occupancy) {
            x[i] = max_occupancy;
        }
    }
}

} // namespace constraints

/* ==========================================================================
 * Formato Binario per Pacchetti Compressi (Header + Payload Quantizzato 16-bit)
 * ========================================================================== */
#pragma pack(push, 1)
struct CompressedPacketHeader {
    uint32_t magic{0x48595052}; /* "HYPR" */
    uint16_t version{1};
    uint8_t  curve_type{1};     /* 0 = Morton, 1 = Hilbert */
    uint8_t  operator_type{0};  /* 0 = SRHT,   1 = Radon   */
    uint32_t domain_dim{0};
    uint32_t range_dim{0};
    uint64_t seed{0};
    float    scale{1.0f};
    float    zero_point{0.0f};
};
#pragma pack(pop)

/* ==========================================================================
 * Decoder Generativo Vincolato (Range-Nullspace Decomposition):
 *   x = A^+ y + (I - A^+ A) f_theta(y)
 * Garantisce per costruzione che A * x = y a precisione di macchina,
 * confinando la rete neurale f_theta esclusivamente al Null-Space Ker(A).
 * ========================================================================== */
class RangeNullspaceDecoder {
public:
    RangeNullspaceDecoder(const LinearOperator& op, const NeuralNetwork& prior_net)
        : op_(op), prior_net_(prior_net) {}

    /* Ricostruzione esatta con zero allocazioni nell'Arena per l'operatore */
    void reconstruct(
        std::span<const float> y,
        std::span<float> x_out,
        MemoryArena& arena) const
    {
        if (y.size() != op_.range_dim() || x_out.size() != op_.domain_dim()) {
            throw std::invalid_argument("RangeNullspaceDecoder::reconstruct dimension mismatch.");
        }
        ArenaScope scope(arena);
        const size_t n = op_.domain_dim();

        /* 1. Componente nel Range: x_range = A^+ y */
        auto x_range = arena.allocate_span<float>(n, 64);
        op_.pinv(y, x_range, arena);

        /* 2. Prior neurale generativo f_theta(y) */
        std::vector<float> f_vec = prior_net_.predict(y);
        if (f_vec.size() != n) {
            throw std::invalid_argument("Prior neural network output dimension must match domain_dim N.");
        }

        /* 3. Proiezione ortogonale nel Null-Space con Epilogue Fusion:
         *    x_out = x_range + (I - A^+ A) f_theta(y) */
        op_.compose_range_nullspace(x_range, f_vec, x_out, arena);
    }

    /* Overload zero-allocation completo quando f_theta(y) è già valutato su buffer Arena */
    void reconstruct_from_prior(
        std::span<const float> y,
        std::span<const float> f_y,
        std::span<float> x_out,
        MemoryArena& arena) const
    {
        ArenaScope scope(arena);
        auto x_range = arena.allocate_span<float>(op_.domain_dim(), 64);
        op_.pinv(y, x_range, arena);
        op_.compose_range_nullspace(x_range, f_y, x_out, arena);
    }

private:
    const LinearOperator& op_;
    const NeuralNetwork&  prior_net_;
};

} // namespace nn
