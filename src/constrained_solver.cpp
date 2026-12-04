#include "constrained_solver.hpp"
#include "neural_inference_kernels.h"
#include "implicit_operators_kernels.h"

#include <immintrin.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <stdexcept>

void epilogue_fusion_avx2(
    const float* x_range,
    const float* x_neural,
    const float* a_dagger_out,
    float* x_out,
    size_t size)
{
    const __m256 vzero = _mm256_setzero_ps();
    const bool aligned_out = ((reinterpret_cast<uintptr_t>(x_out) & 31u) == 0u);
    size_t i = 0;

    if (aligned_out) {
        for (; i + 8 <= size; i += 8) {
            __m256 vr = _mm256_loadu_ps(x_range + i);
            __m256 vn = _mm256_loadu_ps(x_neural + i);
            __m256 va = _mm256_loadu_ps(a_dagger_out + i);
            __m256 res = _mm256_sub_ps(_mm256_add_ps(vr, vn), va);
            __m256 pocs = _mm256_max_ps(res, vzero);
            _mm256_stream_ps(x_out + i, pocs);
        }
        _mm_sfence();
    } else {
        for (; i + 8 <= size; i += 8) {
            __m256 vr = _mm256_loadu_ps(x_range + i);
            __m256 vn = _mm256_loadu_ps(x_neural + i);
            __m256 va = _mm256_loadu_ps(a_dagger_out + i);
            __m256 res = _mm256_sub_ps(_mm256_add_ps(vr, vn), va);
            __m256 pocs = _mm256_max_ps(res, vzero);
            _mm256_storeu_ps(x_out + i, pocs);
        }
    }

    for (; i < size; ++i) {
        float res = x_range[i] + x_neural[i] - a_dagger_out[i];
        x_out[i] = (res > 0.0f) ? res : 0.0f;
    }
}

namespace nn {

static inline void residual_add_avx2(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

static inline void vec_sub_avx2(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_sub_ps(va, vb));
    }
    for (; i < n; ++i) {
        out[i] = a[i] - b[i];
    }
}

/* Fused ADMM z-projection + scaled Lagrange dual update in AVX2:
 *   z[i] = clamp(x[i] + u[i], box_min, box_max)
 *   u[i] = u[i] + rho * (x[i] - z[i]) */
static inline void admm_z_u_update_avx2(
    const float* x,
    float* z,
    float* u,
    size_t n,
    float box_min,
    float box_max,
    float rho)
{
    const __m256 vmin = _mm256_set1_ps(box_min);
    const __m256 vmax = _mm256_set1_ps(box_max);
    const __m256 vrho = _mm256_set1_ps(rho);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vu = _mm256_loadu_ps(u + i);
        __m256 vz = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(vx, vu), vmin), vmax);
        __m256 vu_new = _mm256_fmadd_ps(vrho, _mm256_sub_ps(vx, vz), vu);
        _mm256_storeu_ps(z + i, vz);
        _mm256_storeu_ps(u + i, vu_new);
    }
    for (; i < n; ++i) {
        float zi = std::clamp(x[i] + u[i], box_min, box_max);
        z[i] = zi;
        u[i] = u[i] + rho * (x[i] - zi);
    }
}

UnrolledWeights::~UnrolledWeights() {
    release_mmap();
}

void UnrolledWeights::release_mmap() noexcept {
    if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED && mmap_size_ > 0) {
        ::munmap(mmap_ptr_, mmap_size_);
    }
    mmap_ptr_ = nullptr;
    mmap_size_ = 0;
}

UnrolledWeights::UnrolledWeights(UnrolledWeights&& other) noexcept
    : mmap_ptr_(other.mmap_ptr_),
      mmap_size_(other.mmap_size_),
      owned_buf_(std::move(other.owned_buf_)),
      num_blocks_(other.num_blocks_),
      version_(other.version_),
      in_channels_(other.in_channels_),
      hidden_channels_(other.hidden_channels_),
      kernel_size_(other.kernel_size_),
      blocks_(std::move(other.blocks_))
{
    other.mmap_ptr_ = nullptr;
    other.mmap_size_ = 0;
    other.num_blocks_ = 0;
}

UnrolledWeights& UnrolledWeights::operator=(UnrolledWeights&& other) noexcept {
    if (this != &other) {
        release_mmap();
        mmap_ptr_ = other.mmap_ptr_;
        mmap_size_ = other.mmap_size_;
        owned_buf_ = std::move(other.owned_buf_);
        num_blocks_ = other.num_blocks_;
        version_ = other.version_;
        in_channels_ = other.in_channels_;
        hidden_channels_ = other.hidden_channels_;
        kernel_size_ = other.kernel_size_;
        blocks_ = std::move(other.blocks_);
        other.mmap_ptr_ = nullptr;
        other.mmap_size_ = 0;
        other.num_blocks_ = 0;
    }
    return *this;
}

void UnrolledWeights::parse_buffer(const uint8_t* data, size_t size_bytes) {
    if (size_bytes < 5 * sizeof(uint32_t)) {
        throw std::runtime_error("UnrolledWeights: buffer too small for CNNW header.");
    }
    uint32_t hdr[5];
    std::memcpy(hdr, data, sizeof(hdr));
    if (hdr[0] != CNNW_MAGIC) {
        throw std::runtime_error("UnrolledWeights: invalid magic number (expected CNNW).");
    }

    num_blocks_      = hdr[1];
    version_         = hdr[2];
    hidden_channels_ = hdr[3];
    kernel_size_     = hdr[4];
    in_channels_     = (version_ >= 2u) ? 2u : 1u;

    const size_t w1_elems = static_cast<size_t>(hidden_channels_) * in_channels_ * kernel_size_;
    const size_t b1_elems = static_cast<size_t>(hidden_channels_);
    const size_t w2_elems = static_cast<size_t>(hidden_channels_) * kernel_size_;
    const size_t b2_elems = 1;
    const size_t block_floats = w1_elems + b1_elems + w2_elems + b2_elems;
    const size_t expected_bytes = sizeof(hdr) + static_cast<size_t>(num_blocks_) * block_floats * sizeof(float);

    if (size_bytes < expected_bytes) {
        throw std::runtime_error("UnrolledWeights: truncated weights file.");
    }

    blocks_.clear();
    blocks_.reserve(num_blocks_);

    const float* fptr = reinterpret_cast<const float*>(data + sizeof(hdr));
    for (uint32_t b = 0; b < num_blocks_; ++b) {
        UnrolledBlockWeights blk;
        blk.w1 = std::span<const float>(fptr, w1_elems); fptr += w1_elems;
        blk.b1 = std::span<const float>(fptr, b1_elems); fptr += b1_elems;
        blk.w2 = std::span<const float>(fptr, w2_elems); fptr += w2_elems;
        blk.b2 = std::span<const float>(fptr, b2_elems); fptr += b2_elems;
        blocks_.push_back(blk);
    }
}

UnrolledWeights UnrolledWeights::load_mmap(const std::string& filepath) {
    int fd = ::open(filepath.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("UnrolledWeights: cannot open file: " + filepath);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("UnrolledWeights: invalid file size: " + filepath);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) {
        throw std::runtime_error("UnrolledWeights: mmap failed for: " + filepath);
    }

    UnrolledWeights w;
    w.mmap_ptr_ = ptr;
    w.mmap_size_ = fsize;
    w.parse_buffer(static_cast<const uint8_t*>(ptr), fsize);
    return w;
}

UnrolledWeights UnrolledWeights::make_random(
    uint32_t num_blocks,
    uint32_t hidden_channels,
    uint32_t kernel_size,
    uint32_t seed,
    float scale,
    uint32_t in_channels)
{
    const uint32_t ver = (in_channels >= 2u) ? 2u : 1u;
    const uint32_t ic  = (ver == 2u) ? 2u : 1u;
    const size_t block_floats = static_cast<size_t>(hidden_channels) * ic * kernel_size
                              + static_cast<size_t>(hidden_channels)
                              + static_cast<size_t>(hidden_channels) * kernel_size
                              + 1ull;
    const size_t total_bytes = 5 * sizeof(uint32_t) + num_blocks * block_floats * sizeof(float);

    UnrolledWeights w;
    w.owned_buf_.resize(total_bytes);

    uint32_t hdr[5] = { CNNW_MAGIC, num_blocks, ver, hidden_channels, kernel_size };
    std::memcpy(w.owned_buf_.data(), hdr, sizeof(hdr));

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    float* fptr = reinterpret_cast<float*>(w.owned_buf_.data() + sizeof(hdr));
    for (size_t i = 0; i < num_blocks * block_floats; ++i) {
        fptr[i] = dist(rng);
    }

    w.parse_buffer(w.owned_buf_.data(), w.owned_buf_.size());
    return w;
}

void ConstrainedSolver::solve(
    const LinearOperator& op,
    std::span<const float> y,
    std::span<float> x_out,
    MemoryArena& arena,
    const Config& cfg) const
{
    const size_t n = op.domain_dim();
    if (y.size() != op.range_dim() || x_out.size() != n) {
        throw std::invalid_argument("ConstrainedSolver::solve dimension mismatch.");
    }

    ArenaScope scope(arena);
    auto x_range = arena.allocate_span<float>(n, 64);
    auto x_cur   = arena.allocate_span<float>(n, 64);
    auto x_nn    = arena.allocate_span<float>(n, 64);
    auto delta   = arena.allocate_span<float>(n, 64);

    // 1. Range component: x_range = A^+ y
    op.pinv(y, x_range, arena);
    std::memcpy(x_cur.data(), x_range.data(), n * sizeof(float));

    const size_t IC = weights_.in_channels();
    const size_t H  = weights_.hidden_channels();
    const size_t K  = weights_.kernel_size();
    auto hidden = (H > 0) ? arena.allocate_span<float>(H * n, 64) : std::span<float>{};

    auto project_measurements = [&](std::span<const float> src, std::span<float> dst) {
        if (cfg.one_bit_mode) {
            op.project_1bit_sign(src, y, cfg.measurement_tolerance, dst, arena);
        } else if (cfg.measurement_tolerance > 0.0f) {
            op.project_linf_box(src, y, cfg.measurement_tolerance, dst, arena);
        } else {
            op.compose_range_nullspace(x_range, src, dst, arena);
        }
    };

    if (cfg.use_admm) {
        // Snodo 3: Primal-Dual / ADMM Unrolled
        //   z = box-constrained auxiliary variable, u = scaled Lagrange dual multiplier
        auto z_cur = arena.allocate_span<float>(n, 64);
        auto u_cur = arena.allocate_span<float>(n, 64);
        auto v_arg = arena.allocate_span<float>(n, 64);
        std::memcpy(z_cur.data(), x_cur.data(), n * sizeof(float));
        if (cfg.use_box_constraint) {
            constraints::apply_box(z_cur, cfg.box_min, cfg.box_max);
        }
        std::memset(u_cur.data(), 0, n * sizeof(float));

        // 2-channel stacked buffer [x_cur, u_cur] when weights have in_channels == 2
        auto dual_in = (IC == 2) ? arena.allocate_span<float>(2 * n, 64) : std::span<float>{};

        for (const auto& blk : weights_.blocks()) {
            // Proximal argument: v = z - u
            vec_sub_avx2(z_cur.data(), u_cur.data(), v_arg.data(), n);

            if (IC == 2) {
                // Pass Lagrange multipliers u as extra channel: input = [v_arg, u_cur]
                std::memcpy(dual_in.data(),     v_arg.data(), n * sizeof(float));
                std::memcpy(dual_in.data() + n, u_cur.data(), n * sizeof(float));
                conv1d_forward_avx2(dual_in.data(), blk.w1.data(), blk.b1.data(), hidden.data(), 2, H, K, n);
            } else {
                conv1d_forward_avx2(v_arg.data(), blk.w1.data(), blk.b1.data(), hidden.data(), 1, H, K, n);
            }
            relu_epilogue_avx2(hidden.data(), H * n);
            conv1d_forward_avx2(hidden.data(), blk.w2.data(), blk.b2.data(), delta.data(), H, 1, K, n);

            // Residual primal-dual update: x_nn = (z - u) + f_theta(...)
            residual_add_avx2(v_arg.data(), delta.data(), x_nn.data(), n);

            // x-update: project onto measurement constraint set (Ax=y / L_inf box / 1-bit)
            project_measurements(x_nn, x_cur);

            // z-update & scaled Lagrange multiplier u-update (fused AVX2)
            if (cfg.use_box_constraint) {
                admm_z_u_update_avx2(x_cur.data(), z_cur.data(), u_cur.data(), n, cfg.box_min, cfg.box_max, cfg.admm_rho);
            } else {
                std::memcpy(z_cur.data(), x_cur.data(), n * sizeof(float));
            }
        }

        // Final output: x_cur already satisfies measurement consistency; z_cur satisfies box constraint
        if (cfg.enforce_final_nullspace || !cfg.use_box_constraint) {
            stream_copy_avx2(x_cur.data(), x_out.data(), n);
        } else {
            stream_copy_avx2(z_cur.data(), x_out.data(), n);
        }
        return;
    }

    // Standard POCS Unrolled loop
    for (const auto& blk : weights_.blocks()) {
        if (IC == 2) {
            auto dual_in = arena.allocate_span<float>(2 * n, 64);
            std::memcpy(dual_in.data(), x_cur.data(), n * sizeof(float));
            std::memset(dual_in.data() + n, 0, n * sizeof(float));
            conv1d_forward_avx2(dual_in.data(), blk.w1.data(), blk.b1.data(), hidden.data(), 2, H, K, n);
        } else {
            conv1d_forward_avx2(x_cur.data(), blk.w1.data(), blk.b1.data(), hidden.data(), 1, H, K, n);
        }
        relu_epilogue_avx2(hidden.data(), H * n);
        conv1d_forward_avx2(hidden.data(), blk.w2.data(), blk.b2.data(), delta.data(), H, 1, K, n);

        residual_add_avx2(x_cur.data(), delta.data(), x_nn.data(), n);
        project_measurements(x_nn, x_cur);

        if (cfg.use_box_constraint) {
            constraints::apply_box(x_cur, cfg.box_min, cfg.box_max);
        }
    }

    if (cfg.use_box_constraint && cfg.enforce_final_nullspace) {
        project_measurements(x_cur, x_out);
    } else {
        stream_copy_avx2(x_cur.data(), x_out.data(), n);
    }
}

} // namespace nn
