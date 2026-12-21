#ifndef CONSTRAINED_SOLVER_HPP
#define CONSTRAINED_SOLVER_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "memory_arena.hpp"
#include "implicit_operators.hpp"
#include "neural_inference_kernels.h"

/* Low-level AVX2 epilogue fusion with safe alignment check + sfence */
void epilogue_fusion_avx2(
    const float* x_range,
    const float* x_neural,
    const float* a_dagger_out,
    float* x_out,
    size_t size);

namespace nn {

constexpr uint32_t CNNW_MAGIC = 0x434E4E57u; // "CNNW"

namespace detail {

inline void residual_add_avx2(const float* a, const float* b, float* out, size_t n) noexcept {
    size_t i = 0;
#ifdef __AVX2__
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

inline void vec_sub_avx2(const float* a, const float* b, float* out, size_t n) noexcept {
    size_t i = 0;
#ifdef __AVX2__
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_sub_ps(va, vb));
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] - b[i];
    }
}

/* Scaled ADMM (v = z - u, z = clamp(x + u, min, max)) where u = lambda / rho is ALREADY scaled
 * by 1/rho: exact scaled dual update for EVERY rho > 0 is u <- u + (x - z). */
inline void admm_z_u_update_avx2(
    const float* x,
    float* z,
    float* u,
    size_t n,
    float box_min,
    float box_max) noexcept
{
    size_t i = 0;
#ifdef __AVX2__
    const __m256 vmin = _mm256_set1_ps(box_min);
    const __m256 vmax = _mm256_set1_ps(box_max);
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vu = _mm256_loadu_ps(u + i);
        __m256 vz = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(vx, vu), vmin), vmax);
        __m256 vu_new = _mm256_add_ps(vu, _mm256_sub_ps(vx, vz));
        _mm256_storeu_ps(z + i, vz);
        _mm256_storeu_ps(u + i, vu_new);
    }
#endif
    for (; i < n; ++i) {
        float zi = std::clamp(x[i] + u[i], box_min, box_max);
        z[i] = zi;
        u[i] = u[i] + (x[i] - zi);
    }
}

/* Central-difference 3D Euclidean gradient magnitude ||grad(vol)||_2 (zero heap allocation, AVX2 + scalar tail) */
inline void compute_grad3d_mag(const float* vol, float* grad_out, size_t D, size_t H, size_t W) noexcept {
#ifdef __AVX2__
    if (W == 16u) {
        const __m256 v_half = _mm256_set1_ps(0.5f);
        const __m256 v_eps  = _mm256_set1_ps(1e-12f);
        const __m256i idx_xm_lo = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
        const __m256i idx_xp_hi = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);
        for (size_t z = 0; z < D; ++z) {
            const size_t zm = (z > 0) ? (z - 1) : 0;
            const size_t zp = (z + 1 < D) ? (z + 1) : (D - 1);
            for (size_t y = 0; y < H; ++y) {
                const size_t ym = (y > 0) ? (y - 1) : 0;
                const size_t yp = (y + 1 < H) ? (y + 1) : (H - 1);
                const float* row_c  = vol + (z * H + y) * 16u;
                const float* row_yp = vol + (z * H + yp) * 16u;
                const float* row_ym = vol + (z * H + ym) * 16u;
                const float* row_zp = vol + (zp * H + y) * 16u;
                const float* row_zm = vol + (zm * H + y) * 16u;
                float* dst          = grad_out + (z * H + y) * 16u;

                const __m256 c_lo  = _mm256_loadu_ps(row_c);
                const __m256 c_hi  = _mm256_loadu_ps(row_c + 8);
                const __m256 xp_lo = _mm256_loadu_ps(row_c + 1);
                const __m256 xm_lo = _mm256_permutevar8x32_ps(c_lo, idx_xm_lo);
                const __m256 xm_hi = _mm256_loadu_ps(row_c + 7);
                const __m256 xp_hi = _mm256_permutevar8x32_ps(c_hi, idx_xp_hi);

                const __m256 gx_lo = _mm256_mul_ps(v_half, _mm256_sub_ps(xp_lo, xm_lo));
                const __m256 gx_hi = _mm256_mul_ps(v_half, _mm256_sub_ps(xp_hi, xm_hi));
                const __m256 gy_lo = _mm256_mul_ps(v_half, _mm256_sub_ps(_mm256_loadu_ps(row_yp),     _mm256_loadu_ps(row_ym)));
                const __m256 gy_hi = _mm256_mul_ps(v_half, _mm256_sub_ps(_mm256_loadu_ps(row_yp + 8), _mm256_loadu_ps(row_ym + 8)));
                const __m256 gz_lo = _mm256_mul_ps(v_half, _mm256_sub_ps(_mm256_loadu_ps(row_zp),     _mm256_loadu_ps(row_zm)));
                const __m256 gz_hi = _mm256_mul_ps(v_half, _mm256_sub_ps(_mm256_loadu_ps(row_zp + 8), _mm256_loadu_ps(row_zm + 8)));

                __m256 s_lo = _mm256_fmadd_ps(gx_lo, gx_lo, v_eps);
                s_lo = _mm256_fmadd_ps(gy_lo, gy_lo, s_lo);
                s_lo = _mm256_fmadd_ps(gz_lo, gz_lo, s_lo);
                __m256 s_hi = _mm256_fmadd_ps(gx_hi, gx_hi, v_eps);
                s_hi = _mm256_fmadd_ps(gy_hi, gy_hi, s_hi);
                s_hi = _mm256_fmadd_ps(gz_hi, gz_hi, s_hi);

                _mm256_storeu_ps(dst,     _mm256_sqrt_ps(s_lo));
                _mm256_storeu_ps(dst + 8, _mm256_sqrt_ps(s_hi));
            }
        }
        return;
    }
#endif
    for (size_t z = 0; z < D; ++z) {
        const size_t zm = (z > 0) ? (z - 1) : 0;
        const size_t zp = (z + 1 < D) ? (z + 1) : (D - 1);
        for (size_t y = 0; y < H; ++y) {
            const size_t ym = (y > 0) ? (y - 1) : 0;
            const size_t yp = (y + 1 < H) ? (y + 1) : (H - 1);
            for (size_t x = 0; x < W; ++x) {
                const size_t xm = (x > 0) ? (x - 1) : 0;
                const size_t xp = (x + 1 < W) ? (x + 1) : (W - 1);
                const float gx = 0.5f * (vol[(z * H + y) * W + xp] - vol[(z * H + y) * W + xm]);
                const float gy = 0.5f * (vol[(z * H + yp) * W + x] - vol[(z * H + ym) * W + x]);
                const float gz = 0.5f * (vol[(zp * H + y) * W + x] - vol[(zm * H + y) * W + x]);
                grad_out[(z * H + y) * W + x] = std::sqrt(gx * gx + gy * gy + gz * gz + 1e-12f);
            }
        }
    }
}

/* Complex 2D magnitude |z| = sqrt(Re^2 + Im^2 + eps) and central-difference 2D gradient ||grad(|z|)||_2 */
inline void compute_complex2d_mag_and_grad(
    const float* re,
    const float* im,
    float* mag_out,
    float* grad_out,
    size_t H,
    size_t W) noexcept
{
    const size_t P = H * W;
    size_t i = 0u;
#ifdef __AVX2__
    const __m256 v_eps = _mm256_set1_ps(1e-12f);
    for (; i + 8u <= P; i += 8u) {
        const __m256 vr = _mm256_loadu_ps(re + i);
        const __m256 vi = _mm256_loadu_ps(im + i);
        __m256 s = _mm256_fmadd_ps(vr, vr, v_eps);
        s = _mm256_fmadd_ps(vi, vi, s);
        _mm256_storeu_ps(mag_out + i, _mm256_sqrt_ps(s));
    }
#endif
    for (; i < P; ++i) {
        mag_out[i] = std::sqrt(re[i] * re[i] + im[i] * im[i] + 1e-12f);
    }

    for (size_t y = 0; y < H; ++y) {
        const size_t ym = (y > 0) ? (y - 1) : 0;
        const size_t yp = (y + 1 < H) ? (y + 1) : (H - 1);
        for (size_t x = 0; x < W; ++x) {
            const size_t xm = (x > 0) ? (x - 1) : 0;
            const size_t xp = (x + 1 < W) ? (x + 1) : (W - 1);
            const float gx = 0.5f * (mag_out[y * W + xp] - mag_out[y * W + xm]);
            const float gy = 0.5f * (mag_out[yp * W + x] - mag_out[ym * W + x]);
            grad_out[y * W + x] = std::sqrt(gx * gx + gy * gy + 1e-12f);
        }
    }
}

} // namespace detail

/* Snodo 5: C++20 Concept for compile-time static operator dispatch (zero vtable overhead) */
template <typename Op>
concept LinearOperatorLike = requires(
    const Op& op,
    std::span<const float> x_c,
    std::span<const float> y_c,
    std::span<float> x_m,
    std::span<float> y_m,
    float tol,
    MemoryArena& arena)
{
    { op.domain_dim() } -> std::convertible_to<size_t>;
    { op.range_dim() } -> std::convertible_to<size_t>;
    op.forward(x_c, y_m, arena);
    op.pinv(y_c, x_m, arena);
    op.compose_range_nullspace(x_c, x_c, x_m, arena);
    op.project_linf_box(x_c, y_c, tol, x_m, arena);
    op.project_1bit_sign(x_c, y_c, tol, x_m, arena);
};

struct UnrolledBlockWeights {
    std::span<const float> w1; // 1D: [H, IC, K] | 2D: [H, IC, K, K] | 3D(v5): [H, 2, K, K, K]
    std::span<const float> b1; // [H]
    std::span<const float> w2; // 1D: [1, H, K]  | 2D: [1, H, K, K]  | 3D(v5): [H, H, K, K, K]
    std::span<const float> b2; // [1] (v1..v4) or [H] (v5)
    std::span<const float> w3; // empty (v1..v4) or [1, H, K, K, K] (v5)
    std::span<const float> b3; // empty (v1..v4) or [1] (v5)
};

/* Zero-copy mmap (or owned buffer) container for flat binary unrolled weights (.bin)
 * version == 1: 1D-CNN, in_channels = 1 (primal x)
 * version == 2: 1D-CNN, in_channels = 2 (Primal-Dual ADMM [v, u])
 * version == 3: 2D-CNN, in_channels = 1 (2D spatial tomography/imagery)
 * version == 4: 2D-CNN, in_channels = 2 (2D Primal-Dual ADMM [v, u])
 * version == 5: 3D-CNN, in_channels = 2 (3-layer 3D Spatial Primal-Dual ADMM [v_3d, u_3d])
 * version == 6: 3D-CNN, in_channels = 4 (Physics-Conditioned 3D ADMM [v_3d, u_3d, x_range_3d, |grad_3d(x_range)|])
 * version == 7: 2D-Complex-CNN, in_channels = 6, out_channels = 2 (3-layer Complex MRI k-Space ADMM [Re_v, Im_v, Re_u, Im_u, |x_range|, |grad_2d(|x_range|)|] -> [dRe, dIm]) */
class UnrolledWeights {
public:
    UnrolledWeights() = default;
    ~UnrolledWeights();

    UnrolledWeights(const UnrolledWeights&) = delete;
    UnrolledWeights& operator=(const UnrolledWeights&) = delete;
    UnrolledWeights(UnrolledWeights&& other) noexcept;
    UnrolledWeights& operator=(UnrolledWeights&& other) noexcept;

    static UnrolledWeights load_mmap(const std::string& filepath);
    static UnrolledWeights make_random(
        uint32_t num_blocks,
        uint32_t hidden_channels,
        uint32_t kernel_size,
        uint32_t seed,
        float scale = 0.25f,
        uint32_t in_channels = 1,
        uint32_t spatial_dims = 1);

    [[nodiscard]] uint32_t num_blocks() const noexcept { return num_blocks_; }
    [[nodiscard]] uint32_t version() const noexcept { return version_; }
    [[nodiscard]] uint32_t in_channels() const noexcept { return in_channels_; }
    [[nodiscard]] uint32_t out_channels() const noexcept { return (version_ == 7u) ? 2u : 1u; }
    [[nodiscard]] uint32_t spatial_dims() const noexcept { return spatial_dims_; }
    [[nodiscard]] bool     is_2d() const noexcept { return spatial_dims_ == 2u; }
    [[nodiscard]] bool     is_3d() const noexcept { return spatial_dims_ == 3u; }
    [[nodiscard]] bool     is_complex_2d() const noexcept { return version_ == 7u; }
    [[nodiscard]] uint32_t hidden_channels() const noexcept { return hidden_channels_; }
    [[nodiscard]] uint32_t kernel_size() const noexcept { return kernel_size_; }
    [[nodiscard]] const std::vector<UnrolledBlockWeights>& blocks() const noexcept { return blocks_; }
    [[nodiscard]] bool empty() const noexcept { return blocks_.empty(); }

private:
    void parse_buffer(const uint8_t* data, size_t size_bytes);
    void release_mmap() noexcept;

    void*  mmap_ptr_{nullptr};
    size_t mmap_size_{0};
    std::vector<uint8_t> owned_buf_;

    uint32_t num_blocks_{0};
    uint32_t version_{1};
    uint32_t in_channels_{1};
    uint32_t spatial_dims_{1};
    uint32_t hidden_channels_{0};
    uint32_t kernel_size_{0};
    std::vector<UnrolledBlockWeights> blocks_;
};

struct ConstrainedSolverConfig {
    bool   use_box_constraint{false};
    float  box_min{0.0f};
    float  box_max{1.0f};
    bool   enforce_final_nullspace{true};
    // Snodo 4: measurement consistency mode
    float  measurement_tolerance{0.0f};
    bool   one_bit_mode{false};
    // Snodo 3: Primal-Dual / ADMM Unrolled mode
    bool   use_admm{false};
    float  admm_rho{1.0f};
    // Optional explicit 2D/3D spatial shape & Hilbert-3D unfolding order
    size_t   spatial_depth{0};
    size_t   spatial_height{0};
    size_t   spatial_width{0};
    uint32_t hilbert_bits{0};
    // Optional precomputed normalized x_range = A^+ y (avoids redundant pinv when caller already computed it)
    const float* precomputed_x_range{nullptr};
};

class ConstrainedSolver {
public:
    using Config = ConstrainedSolverConfig;

    explicit ConstrainedSolver(const UnrolledWeights& weights) noexcept
        : weights_(weights) {}

    [[nodiscard]] const UnrolledWeights& weights() const noexcept { return weights_; }

    /* Runtime polymorphic entry point (Snodo 5: packet-header runtime dispatch) */
    void solve(
        const LinearOperator& op,
        std::span<const float> y,
        std::span<float> x_out,
        MemoryArena& arena,
        const Config& cfg = Config{}) const;

    /* Snodo 5: Compile-time templated entry point (zero virtual-call overhead, full inlining) */
    template <LinearOperatorLike OpType>
    void solve_static(
        const OpType& op,
        std::span<const float> y,
        std::span<float> x_out,
        MemoryArena& arena,
        const Config& cfg = Config{}) const
    {
        const size_t n = op.domain_dim();
        if (y.size() != op.range_dim() || x_out.size() != n) {
            throw std::invalid_argument("ConstrainedSolver::solve_static dimension mismatch.");
        }
        if (cfg.use_box_constraint && cfg.box_min > cfg.box_max) {
            throw std::invalid_argument("ConstrainedSolver::solve_static invalid box bounds (box_min > box_max).");
        }
        if (cfg.use_admm && !(cfg.admm_rho > 0.0f && std::isfinite(cfg.admm_rho))) {
            throw std::invalid_argument("ConstrainedSolver::solve_static admm_rho must be finite and > 0.");
        }

        ArenaScope scope(arena);
        auto x_range = arena.allocate_span<float>(n, 64);
        auto x_cur   = arena.allocate_span<float>(n, 64);
        auto x_nn    = arena.allocate_span<float>(n, 64);
        auto delta   = arena.allocate_span<float>(n, 64);

        if (cfg.precomputed_x_range != nullptr) {
            std::memcpy(x_range.data(), cfg.precomputed_x_range, n * sizeof(float));
        } else {
            op.pinv(y, x_range, arena);
        }
        std::memcpy(x_cur.data(), x_range.data(), n * sizeof(float));

        const size_t H = weights_.hidden_channels();
        const size_t hid_mult = weights_.is_3d() ? (2u * H + 1u) : H;
        auto hidden = (hid_mult > 0) ? arena.allocate_span<float>(hid_mult * n, 64) : std::span<float>{};

        auto project_meas = [&](std::span<const float> src, std::span<float> dst) {
            if (cfg.one_bit_mode) {
                op.project_1bit_sign(src, y, cfg.measurement_tolerance, dst, arena);
            } else if (cfg.measurement_tolerance > 0.0f) {
                op.project_linf_box(src, y, cfg.measurement_tolerance, dst, arena);
            } else {
                op.compose_range_nullspace(x_range, src, dst, arena);
            }
        };

        if (cfg.use_admm) {
            auto z_cur = arena.allocate_span<float>(n, 64);
            auto u_cur = arena.allocate_span<float>(n, 64);
            auto v_arg = arena.allocate_span<float>(n, 64);
            std::memcpy(z_cur.data(), x_cur.data(), n * sizeof(float));
            if (cfg.use_box_constraint) {
                constraints::apply_box(z_cur, cfg.box_min, cfg.box_max);
            }
            std::memset(u_cur.data(), 0, n * sizeof(float));
            const size_t ic_n = weights_.in_channels();
            const size_t dual_floats = weights_.is_complex_2d() ? (3u * n) : (ic_n * n);
            auto dual_in = (ic_n >= 2u) ? arena.allocate_span<float>(dual_floats, 64) : std::span<float>{};
            if (ic_n == 4u) {
                prepare_physics_cond(x_range.data(), dual_in.data() + 2 * n, dual_in.data() + 3 * n, n, cfg);
            } else if (weights_.is_complex_2d()) {
                prepare_complex2d_physics_cond(x_range.data(), dual_in.data() + 2 * n, dual_in.data() + (5u * n) / 2u, n, cfg);
            }

            for (const auto& blk : weights_.blocks()) {
                detail::vec_sub_avx2(z_cur.data(), u_cur.data(), v_arg.data(), n);
                eval_block(blk, v_arg.data(), u_cur.data(), dual_in.data(), hidden.data(), delta.data(), n, cfg);
                detail::residual_add_avx2(v_arg.data(), delta.data(), x_nn.data(), n);
                project_meas(x_nn, x_cur);
                if (cfg.use_box_constraint) {
                    detail::admm_z_u_update_avx2(x_cur.data(), z_cur.data(), u_cur.data(), n, cfg.box_min, cfg.box_max);
                } else {
                    std::memcpy(z_cur.data(), x_cur.data(), n * sizeof(float));
                }
            }
            stream_copy_avx2((cfg.enforce_final_nullspace || !cfg.use_box_constraint) ? x_cur.data() : z_cur.data(), x_out.data(), n);
            return;
        }

        const size_t ic_n = weights_.in_channels();
        const size_t dual_floats = weights_.is_complex_2d() ? (3u * n) : (ic_n * n);
        auto dual_in = (ic_n >= 2u) ? arena.allocate_span<float>(dual_floats, 64) : std::span<float>{};
        if (ic_n == 4u) {
            prepare_physics_cond(x_range.data(), dual_in.data() + 2 * n, dual_in.data() + 3 * n, n, cfg);
        } else if (weights_.is_complex_2d()) {
            prepare_complex2d_physics_cond(x_range.data(), dual_in.data() + 2 * n, dual_in.data() + (5u * n) / 2u, n, cfg);
        }

        for (const auto& blk : weights_.blocks()) {
            eval_block(blk, x_cur.data(), nullptr, dual_in.data(), hidden.data(), delta.data(), n, cfg);
            detail::residual_add_avx2(x_cur.data(), delta.data(), x_nn.data(), n);
            project_meas(x_nn, x_cur);
            if (cfg.use_box_constraint) {
                constraints::apply_box(x_cur, cfg.box_min, cfg.box_max);
            }
        }

        if (cfg.use_box_constraint && cfg.enforce_final_nullspace) {
            project_meas(x_cur, x_out);
        } else {
            stream_copy_avx2(x_cur.data(), x_out.data(), n);
        }
    }

private:
    void prepare_physics_cond(
        const float* x_range,
        float* x_range_3d_out,
        float* grad_mag_3d_out,
        size_t n,
        const Config& cfg) const;

    void prepare_complex2d_physics_cond(
        const float* x_range_complex,
        float* mag_2d_out,
        float* grad_mag_2d_out,
        size_t n,
        const Config& cfg) const;

    void eval_block(
        const UnrolledBlockWeights& blk,
        const float* primal_in,
        const float* dual_u,
        float* dual_stack_buf,
        float* hidden_buf,
        float* delta_out,
        size_t n,
        const Config& cfg) const;

    const UnrolledWeights& weights_;
};

} // namespace nn

#endif // CONSTRAINED_SOLVER_HPP
