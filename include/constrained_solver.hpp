#ifndef CONSTRAINED_SOLVER_HPP
#define CONSTRAINED_SOLVER_HPP

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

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
    std::span<const float> w1; // 1D: [H, IC, K] | 2D: [H, IC, K, K]
    std::span<const float> b1; // [H]
    std::span<const float> w2; // 1D: [1, H, K]  | 2D: [1, H, K, K]
    std::span<const float> b2; // [1]
};

/* Zero-copy mmap (or owned buffer) container for flat binary unrolled weights (.bin)
 * version == 1: 1D-CNN, in_channels = 1 (primal x)
 * version == 2: 1D-CNN, in_channels = 2 (Primal-Dual ADMM [v, u])
 * version == 3: 2D-CNN, in_channels = 1 (2D spatial tomography/imagery)
 * version == 4: 2D-CNN, in_channels = 2 (2D Primal-Dual ADMM [v, u]) */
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
    [[nodiscard]] uint32_t spatial_dims() const noexcept { return spatial_dims_; }
    [[nodiscard]] bool     is_2d() const noexcept { return spatial_dims_ == 2u; }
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
    // Optional explicit 2D spatial shape (if 0 and weights.is_2d(), inferred as sqrt(N) x sqrt(N))
    size_t spatial_height{0};
    size_t spatial_width{0};
};

class ConstrainedSolver {
public:
    using Config = ConstrainedSolverConfig;

    explicit ConstrainedSolver(const UnrolledWeights& weights) noexcept
        : weights_(weights) {}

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

        ArenaScope scope(arena);
        auto x_range = arena.allocate_span<float>(n, 64);
        auto x_cur   = arena.allocate_span<float>(n, 64);
        auto x_nn    = arena.allocate_span<float>(n, 64);
        auto delta   = arena.allocate_span<float>(n, 64);

        op.pinv(y, x_range, arena);
        std::memcpy(x_cur.data(), x_range.data(), n * sizeof(float));

        const size_t H = weights_.hidden_channels();
        auto hidden = (H > 0) ? arena.allocate_span<float>(H * n, 64) : std::span<float>{};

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
            auto dual_in = (weights_.in_channels() == 2u) ? arena.allocate_span<float>(2 * n, 64) : std::span<float>{};

            for (const auto& blk : weights_.blocks()) {
                for (size_t i = 0; i < n; ++i) v_arg[i] = z_cur[i] - u_cur[i];
                eval_block(blk, v_arg.data(), u_cur.data(), dual_in.data(), hidden.data(), delta.data(), n, cfg);
                for (size_t i = 0; i < n; ++i) x_nn[i] = v_arg[i] + delta[i];
                project_meas(x_nn, x_cur);
                if (cfg.use_box_constraint) {
                    for (size_t i = 0; i < n; ++i) {
                        float zi = std::clamp(x_cur[i] + u_cur[i], cfg.box_min, cfg.box_max);
                        z_cur[i] = zi;
                        u_cur[i] += cfg.admm_rho * (x_cur[i] - zi);
                    }
                } else {
                    std::memcpy(z_cur.data(), x_cur.data(), n * sizeof(float));
                }
            }
            stream_copy_avx2((cfg.enforce_final_nullspace || !cfg.use_box_constraint) ? x_cur.data() : z_cur.data(), x_out.data(), n);
            return;
        }

        auto dual_in = (weights_.in_channels() == 2u) ? arena.allocate_span<float>(2 * n, 64) : std::span<float>{};
        if (!dual_in.empty()) std::memset(dual_in.data() + n, 0, n * sizeof(float));

        for (const auto& blk : weights_.blocks()) {
            eval_block(blk, x_cur.data(), nullptr, dual_in.data(), hidden.data(), delta.data(), n, cfg);
            for (size_t i = 0; i < n; ++i) x_nn[i] = x_cur[i] + delta[i];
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
