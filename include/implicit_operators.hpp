#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <span>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include "memory_arena.hpp"
#include "router_kernels.h"
#include "space_filling_kernels.h"
#include "implicit_operators_kernels.h"
#include "neuron.hpp"

void epilogue_fusion_avx2(
    const float* x_range,
    const float* x_neural,
    const float* a_dagger_out,
    float* x_out,
    size_t size);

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

    /* True iff rows of A form a tight orthonormal frame (A * A^T = I_M) */
    [[nodiscard]] virtual bool is_tight_frame() const noexcept { return false; }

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
        const size_t n = domain_dim();
        if (x_range.size() != n || f_y.size() != n || x_out.size() != n) {
            throw std::invalid_argument("LinearOperator::compose_range_nullspace dimension mismatch.");
        }
        ArenaScope scope(arena);
        auto af = arena.allocate_span<float>(range_dim(), 64);
        auto p_af = arena.allocate_span<float>(n, 64);
        forward(f_y, af, arena);
        pinv(af, p_af, arena);
        epilogue_fusion_avx2(x_range.data(), f_y.data(), p_af.data(), x_out.data(), n);
    }

    /* Snodo 4: Projection onto the L_inf quantization tolerance box
     *   B_inf(y_center, half_width) = { x : ||A x - y_center||_inf <= half_width }
     * - Tight-frame operators (A A^T = I_M, e.g. SRHT): exact 1-step Euclidean projection.
     * - General operators (e.g. RadonOperator): up to 4 iterative pinv-refinement steps.
     * Zero heap allocations (MemoryArena). */
    virtual void project_linf_box(
        std::span<const float> x_in,
        std::span<const float> y_center,
        float half_width,
        std::span<float> x_out,
        MemoryArena& arena) const
    {
        const size_t m = range_dim();
        const size_t n = domain_dim();
        if (x_in.size() != n || y_center.size() != m || x_out.size() != n) {
            throw std::invalid_argument("LinearOperator::project_linf_box dimension mismatch.");
        }

        const float hw = std::max(0.0f, half_width);
        ArenaScope scope(arena);
        auto z    = arena.allocate_span<float>(m, 64);
        auto dz   = arena.allocate_span<float>(m, 64);
        auto corr = arena.allocate_span<float>(n, 64);

        if (is_tight_frame()) {
            forward(x_in, z, arena);
            for (size_t i = 0; i < m; ++i) {
                float lo = y_center[i] - hw;
                float hi = y_center[i] + hw;
                float z_clamped = std::clamp(z[i], lo, hi);
                dz[i] = z_clamped - z[i];
            }
            pinv(dz, corr, arena);
            for (size_t i = 0; i < n; ++i) {
                x_out[i] = x_in[i] + corr[i];
            }
            return;
        }

        if (x_in.data() != x_out.data() && n > 0) {
            std::memcpy(x_out.data(), x_in.data(), n * sizeof(float));
        }
        for (size_t step = 0; step < 4; ++step) {
            forward(x_out, z, arena);
            float max_viol = 0.0f;
            for (size_t i = 0; i < m; ++i) {
                float lo = y_center[i] - hw;
                float hi = y_center[i] + hw;
                float d = std::clamp(z[i], lo, hi) - z[i];
                dz[i] = d;
                max_viol = std::max(max_viol, std::abs(d));
            }
            if (max_viol <= 1e-6f) {
                break;
            }
            pinv(dz, corr, arena);
            for (size_t i = 0; i < n; ++i) {
                x_out[i] += corr[i];
            }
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
        const size_t m = range_dim();
        const size_t n = domain_dim();
        if (x_in.size() != n || y_signs.size() != m || x_out.size() != n) {
            throw std::invalid_argument("LinearOperator::project_1bit_sign dimension mismatch.");
        }

        const float eff_margin = std::max(0.0f, margin);
        ArenaScope scope(arena);
        auto z    = arena.allocate_span<float>(m, 64);
        auto dz   = arena.allocate_span<float>(m, 64);
        auto corr = arena.allocate_span<float>(n, 64);

        if (is_tight_frame()) {
            forward(x_in, z, arena);
            for (size_t i = 0; i < m; ++i) {
                float s = (y_signs[i] >= 0.0f) ? 1.0f : -1.0f;
                float signed_val = s * z[i];
                dz[i] = (signed_val < eff_margin) ? (s * (eff_margin - signed_val)) : 0.0f;
            }
            pinv(dz, corr, arena);
            for (size_t i = 0; i < n; ++i) {
                x_out[i] = x_in[i] + corr[i];
            }
            return;
        }

        if (x_in.data() != x_out.data() && n > 0) {
            std::memcpy(x_out.data(), x_in.data(), n * sizeof(float));
        }
        for (size_t step = 0; step < 4; ++step) {
            forward(x_out, z, arena);
            float max_viol = 0.0f;
            for (size_t i = 0; i < m; ++i) {
                float s = (y_signs[i] >= 0.0f) ? 1.0f : -1.0f;
                float signed_val = s * z[i];
                if (signed_val < eff_margin) {
                    float gap = eff_margin - signed_val;
                    dz[i] = s * gap;
                    max_viol = std::max(max_viol, gap);
                } else {
                    dz[i] = 0.0f;
                }
            }
            if (max_viol <= 1e-6f) {
                break;
            }
            pinv(dz, corr, arena);
            for (size_t i = 0; i < n; ++i) {
                x_out[i] += corr[i];
            }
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
    [[nodiscard]] bool is_tight_frame() const noexcept override { return true; }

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
          cg_iters_(cg_iters)
    {
        validate_dims(img_dim, num_angles, num_rays);
        owned_cos_q16_.resize(num_angles_);
        owned_sin_q16_.resize(num_angles_);
        fill_trig_lut(owned_cos_q16_.data(), owned_sin_q16_.data(), num_angles_);
        cos_ptr_ = owned_cos_q16_.data();
        sin_ptr_ = owned_sin_q16_.data();
    }

    /* Zero-allocation Arena constructor for hot encode/decode loops */
    RadonOperator(size_t img_dim, size_t num_angles, size_t num_rays, size_t cg_iters, MemoryArena& arena)
        : img_dim_(img_dim),
          num_angles_(num_angles),
          num_rays_(num_rays),
          cg_iters_(cg_iters)
    {
        validate_dims(img_dim, num_angles, num_rays);
        int32_t* c_buf = arena.allocate<int32_t>(num_angles_, 64);
        int32_t* s_buf = arena.allocate<int32_t>(num_angles_, 64);
        fill_trig_lut(c_buf, s_buf, num_angles_);
        cos_ptr_ = c_buf;
        sin_ptr_ = s_buf;
    }

    RadonOperator(const RadonOperator& other)
        : img_dim_(other.img_dim_),
          num_angles_(other.num_angles_),
          num_rays_(other.num_rays_),
          cg_iters_(other.cg_iters_),
          owned_cos_q16_(other.owned_cos_q16_),
          owned_sin_q16_(other.owned_sin_q16_),
          cos_ptr_(owned_cos_q16_.empty() ? other.cos_ptr_ : owned_cos_q16_.data()),
          sin_ptr_(owned_sin_q16_.empty() ? other.sin_ptr_ : owned_sin_q16_.data())
    {}

    RadonOperator& operator=(const RadonOperator& other) {
        if (this != &other) {
            img_dim_ = other.img_dim_;
            num_angles_ = other.num_angles_;
            num_rays_ = other.num_rays_;
            cg_iters_ = other.cg_iters_;
            owned_cos_q16_ = other.owned_cos_q16_;
            owned_sin_q16_ = other.owned_sin_q16_;
            cos_ptr_ = owned_cos_q16_.empty() ? other.cos_ptr_ : owned_cos_q16_.data();
            sin_ptr_ = owned_sin_q16_.empty() ? other.sin_ptr_ : owned_sin_q16_.data();
        }
        return *this;
    }

    RadonOperator(RadonOperator&& other) noexcept
        : img_dim_(other.img_dim_),
          num_angles_(other.num_angles_),
          num_rays_(other.num_rays_),
          cg_iters_(other.cg_iters_),
          owned_cos_q16_(std::move(other.owned_cos_q16_)),
          owned_sin_q16_(std::move(other.owned_sin_q16_)),
          cos_ptr_(owned_cos_q16_.empty() ? other.cos_ptr_ : owned_cos_q16_.data()),
          sin_ptr_(owned_sin_q16_.empty() ? other.sin_ptr_ : owned_sin_q16_.data())
    {
        other.cos_ptr_ = nullptr;
        other.sin_ptr_ = nullptr;
    }

    RadonOperator& operator=(RadonOperator&& other) noexcept {
        if (this != &other) {
            img_dim_ = other.img_dim_;
            num_angles_ = other.num_angles_;
            num_rays_ = other.num_rays_;
            cg_iters_ = other.cg_iters_;
            owned_cos_q16_ = std::move(other.owned_cos_q16_);
            owned_sin_q16_ = std::move(other.owned_sin_q16_);
            cos_ptr_ = owned_cos_q16_.empty() ? other.cos_ptr_ : owned_cos_q16_.data();
            sin_ptr_ = owned_sin_q16_.empty() ? other.sin_ptr_ : owned_sin_q16_.data();
            other.cos_ptr_ = nullptr;
            other.sin_ptr_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] size_t domain_dim() const noexcept override { return img_dim_ * img_dim_; }
    [[nodiscard]] size_t range_dim() const noexcept override { return num_angles_ * num_rays_; }

    void forward(std::span<const float> x, std::span<float> y, MemoryArena& arena) const override {
        (void)arena;
        if (x.size() != domain_dim() || y.size() != range_dim()) {
            throw std::invalid_argument("RadonOperator::forward dimension mismatch.");
        }
        radon2d_forward_q16_16(
            x.data(), y.data(), img_dim_, num_angles_, num_rays_, cos_ptr_, sin_ptr_);
    }

    void adjoint(std::span<const float> y, std::span<float> x, MemoryArena& arena) const override {
        (void)arena;
        if (y.size() != range_dim() || x.size() != domain_dim()) {
            throw std::invalid_argument("RadonOperator::adjoint dimension mismatch.");
        }
        radon2d_adjoint_q16_16(
            y.data(), x.data(), img_dim_, num_angles_, num_rays_, cos_ptr_, sin_ptr_);
    }

    void pinv(std::span<const float> y, std::span<float> x_range, MemoryArena& arena) const override {
        if (y.size() != range_dim() || x_range.size() != domain_dim()) {
            throw std::invalid_argument("RadonOperator::pinv dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(4 * range_dim() + 2 * domain_dim(), 64);
        radon2d_pinv_cg_q16_16(
            y.data(), x_range.data(), img_dim_, num_angles_, num_rays_,
            cos_ptr_, sin_ptr_, cg_iters_, scratch);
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
            cos_ptr_, sin_ptr_, scratch);
    }

private:
    static void validate_dims(size_t img_dim, size_t num_angles, size_t num_rays) {
        if (img_dim == 0 || img_dim >= 32768 || num_angles == 0 || num_rays == 0 || num_rays >= 32768) {
            throw std::invalid_argument("RadonOperator: invalid dimensions (must be in [1, 32767] for Q16.16).");
        }
        if (num_angles > SIZE_MAX / num_rays) {
            throw std::invalid_argument("RadonOperator: range dimension overflow.");
        }
    }

    static void fill_trig_lut(int32_t* cos_out, int32_t* sin_out, size_t num_angles) noexcept {
        constexpr double kPi = 3.14159265358979323846;
        for (size_t a = 0; a < num_angles; ++a) {
            double theta = (kPi * static_cast<double>(a)) / static_cast<double>(num_angles);
            cos_out[a] = static_cast<int32_t>(std::llround(std::cos(theta) * 65536.0));
            sin_out[a] = static_cast<int32_t>(std::llround(std::sin(theta) * 65536.0));
        }
    }

    size_t img_dim_;
    size_t num_angles_;
    size_t num_rays_;
    size_t cg_iters_;
    std::vector<int32_t> owned_cos_q16_;
    std::vector<int32_t> owned_sin_q16_;
    const int32_t* cos_ptr_{nullptr};
    const int32_t* sin_ptr_{nullptr};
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

/* Canonical 32-byte binary packet header from router_kernels.h */
using ::CompressedPacketHeader;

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

    /* Ricostruzione esatta con zero allocazioni heap (tutto su MemoryArena) */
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

        /* 2. Prior neurale generativo f_theta(y) con zero allocazioni heap */
        auto f_buf = arena.allocate_span<float>(n, 64);
        prior_net_.predict_into(y, f_buf, arena);

        /* 3. Proiezione ortogonale nel Null-Space con Epilogue Fusion:
         *    x_out = x_range + (I - A^+ A) f_theta(y) */
        op_.compose_range_nullspace(x_range, f_buf, x_out, arena);
    }

    /* Overload zero-allocation completo quando f_theta(y) è già valutato su buffer Arena */
    void reconstruct_from_prior(
        std::span<const float> y,
        std::span<const float> f_y,
        std::span<float> x_out,
        MemoryArena& arena) const
    {
        if (y.size() != op_.range_dim() || f_y.size() != op_.domain_dim() || x_out.size() != op_.domain_dim()) {
            throw std::invalid_argument("RangeNullspaceDecoder::reconstruct_from_prior dimension mismatch.");
        }
        ArenaScope scope(arena);
        auto x_range = arena.allocate_span<float>(op_.domain_dim(), 64);
        op_.pinv(y, x_range, arena);
        op_.compose_range_nullspace(x_range, f_y, x_out, arena);
    }

private:
    const LinearOperator& op_;
    const NeuralNetwork&  prior_net_;
};

/* ==========================================================================
 * Separable Orthonormal 3D-DCT-II Operator on 16x16x16 (= 4096) Voxel Submaps
 * A = S_low * (C_16 x C_16 x C_16), with A * A^T = I_M => A^+ = A^T.
 * 100% linear, additively homomorphic, zero-allocation (MemoryArena).
 * ========================================================================== */
class DCT3DOperator final : public LinearOperator {
public:
    explicit DCT3DOperator(size_t m, size_t mode_offset = 1u)
        : m_(m), mode_offset_(mode_offset)
    {
        if (m == 0 || mode_offset + m > 4096u) {
            throw std::invalid_argument("DCT3DOperator: mode_offset + m must be in [1, 4096].");
        }
        uint16_t full_order[4096];
        dct3d_16_get_mode_order(full_order);
        modes_.assign(full_order + mode_offset, full_order + mode_offset + m);
    }

    [[nodiscard]] size_t domain_dim() const noexcept override { return 4096u; }
    [[nodiscard]] size_t range_dim() const noexcept override { return m_; }
    [[nodiscard]] bool is_tight_frame() const noexcept override { return true; }
    [[nodiscard]] const std::vector<uint16_t>& modes() const noexcept { return modes_; }

    void forward(std::span<const float> x, std::span<float> y, MemoryArena& arena) const override {
        if (x.size() != 4096u || y.size() != m_) {
            throw std::invalid_argument("DCT3DOperator::forward dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(8192u, 64);
        dct3d_16_subsampled_forward_avx2(x.data(), y.data(), modes_.data(), m_, scratch);
    }

    void adjoint(std::span<const float> y, std::span<float> x, MemoryArena& arena) const override {
        if (y.size() != m_ || x.size() != 4096u) {
            throw std::invalid_argument("DCT3DOperator::adjoint dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(8192u, 64);
        dct3d_16_subsampled_adjoint_avx2(y.data(), x.data(), modes_.data(), m_, scratch);
    }

    void pinv(std::span<const float> y, std::span<float> x_range, MemoryArena& arena) const override {
        adjoint(y, x_range, arena);
    }

    void compose_range_nullspace(
        std::span<const float> x_range,
        std::span<const float> f_y,
        std::span<float> x_out,
        MemoryArena& arena) const override
    {
        if (x_range.size() != 4096u || f_y.size() != 4096u || x_out.size() != 4096u) {
            throw std::invalid_argument("DCT3DOperator::compose_range_nullspace dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(8192u, 64);
        dct3d_16_nullspace_compose_avx2(x_range.data(), f_y.data(), x_out.data(), modes_.data(), m_, scratch);
    }

private:
    size_t m_{0};
    size_t mode_offset_{1};
    std::vector<uint16_t> modes_;
};

/* ==========================================================================
 * Unitary Subsampled 2D Complex Fourier k-Space MRI Operator (A = P_Omega * F_2D)
 * Planar complex vectors:
 *   x = [Re(H*W), Im(H*W)] in R^{2*H*W}
 *   y = [Re(M),   Im(M)]   in R^{2*M}
 * Since F_2D is unitary (1/sqrt(H*W)) and sample_indices are unique in [0, H*W),
 * A * A^T = I_{2M} => A^+ = A^T (exact tight frame, zero iterative inversion).
 * ========================================================================== */
class KSpace2DOperator final : public LinearOperator {
public:
    KSpace2DOperator(size_t height, size_t width, std::span<const uint32_t> sample_indices)
        : height_(height), width_(width), pixels_(height * width), m_samples_(sample_indices.size())
    {
        auto is_pow2 = [](size_t v) noexcept { return v >= 2u && v <= 1024u && ((v & (v - 1u)) == 0u); };
        if (!is_pow2(height) || !is_pow2(width)) {
            throw std::invalid_argument("KSpace2DOperator: height and width must be powers of 2 in [2, 1024].");
        }
        if (m_samples_ == 0u || m_samples_ > pixels_) {
            throw std::invalid_argument("KSpace2DOperator: m_samples must be in [1, height * width].");
        }
        std::vector<uint8_t> seen(pixels_, 0u);
        indices_.assign(sample_indices.begin(), sample_indices.end());
        for (uint32_t idx : indices_) {
            if (idx >= pixels_) {
                throw std::invalid_argument("KSpace2DOperator: sample index out of bounds.");
            }
            if (seen[idx] != 0u) {
                throw std::invalid_argument("KSpace2DOperator: duplicate k-space sample index breaks tight-frame A*A^T=I.");
            }
            seen[idx] = 1u;
        }
    }

    /* Official fastMRI-protocol 1D Cartesian Phase-Encode subsampling mask (unshifted DFT order):
     * Full kx readout lines for central low-frequency ACS rows + equispaced outer ky lines. */
    static std::vector<uint32_t> make_cartesian_1d_mask(
        size_t height,
        size_t width,
        size_t accel_factor,
        float center_fraction)
    {
        if (accel_factor < 1u) accel_factor = 1u;
        const size_t target_rows = std::max<size_t>(2u, (height + accel_factor / 2u) / accel_factor);
        size_t acs_rows = static_cast<size_t>(std::llround(static_cast<double>(height) * static_cast<double>(center_fraction)));
        if (acs_rows < 2u) acs_rows = 2u;
        if (acs_rows > target_rows) acs_rows = target_rows;

        std::vector<uint8_t> row_mask(height, 0u);
        const size_t acs_hi = (acs_rows + 1u) / 2u;
        const size_t acs_lo = acs_rows - acs_hi;
        for (size_t r = 0; r < acs_hi; ++r) row_mask[r] = 1u;
        for (size_t r = height - acs_lo; r < height; ++r) row_mask[r] = 1u;

        size_t chosen = acs_rows;
        std::vector<size_t> rem;
        rem.reserve(height - acs_rows);
        for (size_t r = 0; r < height; ++r) {
            if (row_mask[r] == 0u) rem.push_back(r);
        }
        const size_t need = (target_rows > chosen) ? (target_rows - chosen) : 0u;
        if (need > 0u && !rem.empty()) {
            for (size_t k = 0; k < need && k < rem.size(); ++k) {
                const size_t pos = ((2u * k + 1u) * rem.size()) / (2u * need);
                row_mask[rem[ std::min(pos, rem.size() - 1u) ]] = 1u;
            }
            chosen = 0u;
            for (uint8_t v : row_mask) chosen += v;
            for (size_t r : rem) {
                if (chosen >= target_rows) break;
                if (row_mask[r] == 0u) { row_mask[r] = 1u; ++chosen; }
            }
        }

        std::vector<uint32_t> idx;
        idx.reserve(chosen * width);
        for (size_t r = 0; r < height; ++r) {
            if (row_mask[r] != 0u) {
                for (size_t c = 0; c < width; ++c) {
                    idx.push_back(static_cast<uint32_t>(r * width + c));
                }
            }
        }
        return idx;
    }

    /* Clinical 3D-FSE 2D Variable-Density Phase-Encode Mask on (ky, kx) (unshifted DFT order):
     * Full central ACS low-frequency circle + radial inverse-polynomial density sampling. */
    static std::vector<uint32_t> make_variable_density_2d_mask(
        size_t height,
        size_t width,
        size_t accel_factor,
        size_t acs_radius,
        uint32_t seed = 20261220u)
    {
        const size_t total = height * width;
        const size_t target = std::max<size_t>(1u, total / std::max<size_t>(1u, accel_factor));
        std::vector<uint8_t> mask(total, 0u);
        size_t count = 0u;

        auto freq_coord = [](size_t k, size_t n) noexcept -> double {
            return (k <= n / 2u) ? static_cast<double>(k) : (static_cast<double>(k) - static_cast<double>(n));
        };

        for (size_t r = 0; r < height; ++r) {
            const double fy = freq_coord(r, height);
            for (size_t c = 0; c < width; ++c) {
                const double fx = freq_coord(c, width);
                if (fy * fy + fx * fx <= static_cast<double>(acs_radius * acs_radius)) {
                    mask[r * width + c] = 1u;
                    ++count;
                }
            }
        }

        // Deterministic golden-ratio / LCG variable-density importance ranking outside ACS
        struct Cand { double score; uint32_t idx; };
        std::vector<Cand> cands;
        cands.reserve(total - count);
        uint32_t st = seed ^ 0x9E3779B9u;
        const double rmax = std::hypot(static_cast<double>(height) * 0.5, static_cast<double>(width) * 0.5);
        for (size_t r = 0; r < height; ++r) {
            const double fy = freq_coord(r, height);
            for (size_t c = 0; c < width; ++c) {
                const size_t id = r * width + c;
                if (mask[id] != 0u) continue;
                const double fx = freq_coord(c, width);
                st ^= st << 13u; st ^= st >> 17u; st ^= st << 5u;
                const double u = (static_cast<double>(st & 0x00FFFFFFu) + 0.5) / 16777216.0;
                const double nr = std::hypot(fy, fx) / std::max(1.0, rmax);
                const double weight = 1.0 / std::pow(0.18 + nr, 2.2);
                cands.push_back({ -std::log(u) / weight, static_cast<uint32_t>(id) });
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score < b.score; });
        const size_t need = (target > count) ? std::min(target - count, cands.size()) : 0u;
        for (size_t i = 0; i < need; ++i) {
            mask[cands[i].idx] = 1u;
        }

        std::vector<uint32_t> idx;
        idx.reserve(target);
        for (size_t i = 0; i < total; ++i) {
            if (mask[i] != 0u) idx.push_back(static_cast<uint32_t>(i));
        }
        return idx;
    }

    [[nodiscard]] size_t height() const noexcept { return height_; }
    [[nodiscard]] size_t width() const noexcept { return width_; }
    [[nodiscard]] size_t num_kspace_samples() const noexcept { return m_samples_; }
    [[nodiscard]] size_t domain_dim() const noexcept override { return 2u * pixels_; }
    [[nodiscard]] size_t range_dim() const noexcept override { return 2u * m_samples_; }
    [[nodiscard]] bool is_tight_frame() const noexcept override { return true; }
    [[nodiscard]] const std::vector<uint32_t>& sample_indices() const noexcept { return indices_; }

    void forward(std::span<const float> x, std::span<float> y, MemoryArena& arena) const override {
        if (x.size() != 2u * pixels_ || y.size() != 2u * m_samples_) {
            throw std::invalid_argument("KSpace2DOperator::forward dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(4u * pixels_, 64);
        kspace2d_subsampled_forward_avx2(x.data(), y.data(), height_, width_, indices_.data(), m_samples_, scratch);
    }

    void adjoint(std::span<const float> y, std::span<float> x, MemoryArena& arena) const override {
        if (y.size() != 2u * m_samples_ || x.size() != 2u * pixels_) {
            throw std::invalid_argument("KSpace2DOperator::adjoint dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(4u * pixels_, 64);
        kspace2d_subsampled_adjoint_avx2(y.data(), x.data(), height_, width_, indices_.data(), m_samples_, scratch);
    }

    void pinv(std::span<const float> y, std::span<float> x_range, MemoryArena& arena) const override {
        adjoint(y, x_range, arena);
    }

    void compose_range_nullspace(
        std::span<const float> x_range,
        std::span<const float> f_y,
        std::span<float> x_out,
        MemoryArena& arena) const override
    {
        if (x_range.size() != 2u * pixels_ || f_y.size() != 2u * pixels_ || x_out.size() != 2u * pixels_) {
            throw std::invalid_argument("KSpace2DOperator::compose_range_nullspace dimension mismatch.");
        }
        ArenaScope scope(arena);
        float* scratch = arena.allocate<float>(4u * pixels_, 64);
        kspace2d_nullspace_compose_avx2(x_range.data(), f_y.data(), x_out.data(), height_, width_, indices_.data(), m_samples_, scratch);
    }

private:
    size_t height_{0};
    size_t width_{0};
    size_t pixels_{0};
    size_t m_samples_{0};
    std::vector<uint32_t> indices_;
};

} // namespace nn
