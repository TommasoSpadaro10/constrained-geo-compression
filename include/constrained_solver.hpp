#ifndef CONSTRAINED_SOLVER_HPP
#define CONSTRAINED_SOLVER_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "memory_arena.hpp"
#include "implicit_operators.hpp"

/* Low-level AVX2 epilogue fusion with safe alignment check + sfence */
void epilogue_fusion_avx2(
    const float* x_range,
    const float* x_neural,
    const float* a_dagger_out,
    float* x_out,
    size_t size);

namespace nn {

constexpr uint32_t CNNW_MAGIC = 0x434E4E57u; // "CNNW" exported by python/constrained_unrolled_net.py

struct UnrolledBlockWeights {
    std::span<const float> w1; // [hidden_channels, in_channels, kernel_size]
    std::span<const float> b1; // [hidden_channels]
    std::span<const float> w2; // [1, hidden_channels, kernel_size]
    std::span<const float> b2; // [1]
};

/* Zero-copy mmap (or owned buffer) container for flat binary unrolled weights (.bin)
 * version == 1: in_channels = 1 (primal x only)
 * version == 2: in_channels = 2 (Primal-Dual ADMM: [x, u] with Lagrange multiplier u as extra channel) */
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
        uint32_t in_channels = 1);

    [[nodiscard]] uint32_t num_blocks() const noexcept { return num_blocks_; }
    [[nodiscard]] uint32_t version() const noexcept { return version_; }
    [[nodiscard]] uint32_t in_channels() const noexcept { return in_channels_; }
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
    uint32_t hidden_channels_{0};
    uint32_t kernel_size_{0};
    std::vector<UnrolledBlockWeights> blocks_;
};

struct ConstrainedSolverConfig {
    bool  use_box_constraint{false};
    float box_min{0.0f};
    float box_max{1.0f};
    bool  enforce_final_nullspace{true};
    // Snodo 4: measurement consistency mode
    //   measurement_tolerance == 0.0f && !one_bit_mode  => exact equality Ax = y (Range-Nullspace)
    //   measurement_tolerance >  0.0f && !one_bit_mode  => L_inf tolerance box ||Ax - y||_inf <= measurement_tolerance (Delta/2)
    //   one_bit_mode == true                            => 1-bit CS sign consistency sign(y_i) * (Ax)_i >= measurement_tolerance
    float measurement_tolerance{0.0f};
    bool  one_bit_mode{false};
    // Snodo 3: Primal-Dual / ADMM Unrolled mode
    //   use_admm == false => POCS alternating projections
    //   use_admm == true  => Primal-Dual ADMM with scaled Lagrange multipliers u passed between unrolled steps
    bool  use_admm{false};
    float admm_rho{1.0f};
};

class ConstrainedSolver {
public:
    using Config = ConstrainedSolverConfig;

    explicit ConstrainedSolver(const UnrolledWeights& weights) noexcept
        : weights_(weights) {}

    void solve(
        const LinearOperator& op,
        std::span<const float> y,
        std::span<float> x_out,
        MemoryArena& arena,
        const Config& cfg = Config{}) const;

private:
    const UnrolledWeights& weights_;
};

} // namespace nn

#endif // CONSTRAINED_SOLVER_HPP
