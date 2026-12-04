#include "constrained_solver.hpp"
#include "neural_inference_kernels.h"
#include "implicit_operators_kernels.h"

#include <immintrin.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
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
      spatial_dims_(other.spatial_dims_),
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
        spatial_dims_ = other.spatial_dims_;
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

    // v1: 1D IC=1 | v2: 1D IC=2 | v3: 2D IC=1 | v4: 2D IC=2
    spatial_dims_ = (version_ >= 3u) ? 2u : 1u;
    in_channels_  = (version_ == 2u || version_ == 4u) ? 2u : 1u;

    const size_t k_elems  = (spatial_dims_ == 2u)
        ? static_cast<size_t>(kernel_size_) * kernel_size_
        : static_cast<size_t>(kernel_size_);
    const size_t w1_elems = static_cast<size_t>(hidden_channels_) * in_channels_ * k_elems;
    const size_t b1_elems = static_cast<size_t>(hidden_channels_);
    const size_t w2_elems = static_cast<size_t>(hidden_channels_) * k_elems;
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
    uint32_t in_channels,
    uint32_t spatial_dims)
{
    const uint32_t sdim = (spatial_dims >= 2u) ? 2u : 1u;
    const uint32_t ic   = (in_channels >= 2u) ? 2u : 1u;
    uint32_t ver = 1u;
    if (sdim == 1u && ic == 2u) ver = 2u;
    else if (sdim == 2u && ic == 1u) ver = 3u;
    else if (sdim == 2u && ic == 2u) ver = 4u;

    const size_t k_elems = (sdim == 2u) ? static_cast<size_t>(kernel_size) * kernel_size : static_cast<size_t>(kernel_size);
    const size_t block_floats = static_cast<size_t>(hidden_channels) * ic * k_elems
                              + static_cast<size_t>(hidden_channels)
                              + static_cast<size_t>(hidden_channels) * k_elems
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

void ConstrainedSolver::eval_block(
    const UnrolledBlockWeights& blk,
    const float* primal_in,
    const float* dual_u,
    float* dual_stack_buf,
    float* hidden_buf,
    float* delta_out,
    size_t n,
    const Config& cfg) const
{
    const size_t IC = weights_.in_channels();
    const size_t H  = weights_.hidden_channels();
    const size_t K  = weights_.kernel_size();

    const float* net_in = primal_in;
    if (IC == 2u) {
        std::memcpy(dual_stack_buf, primal_in, n * sizeof(float));
        if (dual_u) {
            std::memcpy(dual_stack_buf + n, dual_u, n * sizeof(float));
        } else {
            std::memset(dual_stack_buf + n, 0, n * sizeof(float));
        }
        net_in = dual_stack_buf;
    }

    if (weights_.is_2d()) {
        size_t img_h = cfg.spatial_height;
        size_t img_w = cfg.spatial_width;
        if (img_h == 0 || img_w == 0 || img_h * img_w != n) {
            size_t side = static_cast<size_t>(std::llround(std::sqrt(static_cast<double>(n))));
            if (side * side != n) {
                throw std::invalid_argument("ConstrainedSolver: 2D backbone requires square domain or explicit spatial_height/width.");
            }
            img_h = side;
            img_w = side;
        }
        conv2d_forward_avx2(net_in, blk.w1.data(), blk.b1.data(), hidden_buf, IC, H, K, K, img_h, img_w);
        relu_epilogue_avx2(hidden_buf, H * n);
        conv2d_forward_avx2(hidden_buf, blk.w2.data(), blk.b2.data(), delta_out, H, 1, K, K, img_h, img_w);
    } else {
        conv1d_forward_avx2(net_in, blk.w1.data(), blk.b1.data(), hidden_buf, IC, H, K, n);
        relu_epilogue_avx2(hidden_buf, H * n);
        conv1d_forward_avx2(hidden_buf, blk.w2.data(), blk.b2.data(), delta_out, H, 1, K, n);
    }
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

    op.pinv(y, x_range, arena);
    std::memcpy(x_cur.data(), x_range.data(), n * sizeof(float));

    const size_t IC = weights_.in_channels();
    const size_t H  = weights_.hidden_channels();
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
        auto z_cur = arena.allocate_span<float>(n, 64);
        auto u_cur = arena.allocate_span<float>(n, 64);
        auto v_arg = arena.allocate_span<float>(n, 64);
        std::memcpy(z_cur.data(), x_cur.data(), n * sizeof(float));
        if (cfg.use_box_constraint) {
            constraints::apply_box(z_cur, cfg.box_min, cfg.box_max);
        }
        std::memset(u_cur.data(), 0, n * sizeof(float));
        auto dual_in = (IC == 2u) ? arena.allocate_span<float>(2 * n, 64) : std::span<float>{};

        for (const auto& blk : weights_.blocks()) {
            vec_sub_avx2(z_cur.data(), u_cur.data(), v_arg.data(), n);
            eval_block(blk, v_arg.data(), u_cur.data(), dual_in.data(), hidden.data(), delta.data(), n, cfg);
            residual_add_avx2(v_arg.data(), delta.data(), x_nn.data(), n);
            project_measurements(x_nn, x_cur);

            if (cfg.use_box_constraint) {
                admm_z_u_update_avx2(x_cur.data(), z_cur.data(), u_cur.data(), n, cfg.box_min, cfg.box_max, cfg.admm_rho);
            } else {
                std::memcpy(z_cur.data(), x_cur.data(), n * sizeof(float));
            }
        }

        if (cfg.enforce_final_nullspace || !cfg.use_box_constraint) {
            stream_copy_avx2(x_cur.data(), x_out.data(), n);
        } else {
            stream_copy_avx2(z_cur.data(), x_out.data(), n);
        }
        return;
    }

    auto dual_in = (IC == 2u) ? arena.allocate_span<float>(2 * n, 64) : std::span<float>{};
    for (const auto& blk : weights_.blocks()) {
        eval_block(blk, x_cur.data(), nullptr, dual_in.data(), hidden.data(), delta.data(), n, cfg);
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
