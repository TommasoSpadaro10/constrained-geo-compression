#include "constrained_solver.hpp"
#include "neural_inference_kernels.h"
#include "implicit_operators_kernels.h"
#include "space_filling_kernels.h"

#ifdef __AVX2__
#include <immintrin.h>
#endif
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
    size_t i = 0;
#ifdef __AVX2__
    const bool aligned_out = ((reinterpret_cast<uintptr_t>(x_out) & 31u) == 0u);
    if (aligned_out) {
        for (; i + 8 <= size; i += 8) {
            __m256 vr = _mm256_loadu_ps(x_range + i);
            __m256 vn = _mm256_loadu_ps(x_neural + i);
            __m256 va = _mm256_loadu_ps(a_dagger_out + i);
            __m256 res = _mm256_sub_ps(_mm256_add_ps(vr, vn), va);
            _mm256_stream_ps(x_out + i, res);
        }
        _mm_sfence();
    } else {
        for (; i + 8 <= size; i += 8) {
            __m256 vr = _mm256_loadu_ps(x_range + i);
            __m256 vn = _mm256_loadu_ps(x_neural + i);
            __m256 va = _mm256_loadu_ps(a_dagger_out + i);
            __m256 res = _mm256_sub_ps(_mm256_add_ps(vr, vn), va);
            _mm256_storeu_ps(x_out + i, res);
        }
    }
#endif
    for (; i < size; ++i) {
        x_out[i] = x_range[i] + x_neural[i] - a_dagger_out[i];
    }
}

namespace nn {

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
    if (!data || size_bytes < 5 * sizeof(uint32_t)) {
        throw std::runtime_error("UnrolledWeights: buffer too small for CNNW header.");
    }
    uint32_t hdr[5];
    std::memcpy(hdr, data, sizeof(hdr));
    if (hdr[0] != CNNW_MAGIC) {
        throw std::runtime_error("UnrolledWeights: invalid magic number (expected CNNW).");
    }

    const uint32_t num_blocks      = hdr[1];
    const uint32_t version         = hdr[2];
    const uint32_t hidden_channels = hdr[3];
    const uint32_t kernel_size     = hdr[4];

    if (version < 1u || version > 7u) {
        throw std::runtime_error("UnrolledWeights: invalid CNNW version (expected 1..7).");
    }
    if (num_blocks < 1u || num_blocks > 1024u) {
        throw std::runtime_error("UnrolledWeights: invalid num_blocks (expected 1..1024).");
    }
    if (hidden_channels < 1u || hidden_channels > 4096u) {
        throw std::runtime_error("UnrolledWeights: invalid hidden_channels (expected 1..4096).");
    }
    if (kernel_size < 1u || (kernel_size % 2u == 0u) || kernel_size > 63u) {
        throw std::runtime_error("UnrolledWeights: invalid kernel_size (expected odd integer in 1..63).");
    }

    // v1: 1D IC=1 | v2: 1D IC=2 | v3: 2D IC=1 | v4: 2D IC=2 | v5: 3D IC=2 | v6: 3D IC=4 | v7: 2D-Complex IC=6 OC=2
    const uint32_t spatial_dims = (version == 5u || version == 6u) ? 3u : ((version >= 3u) ? 2u : 1u);
    const uint32_t in_channels  = (version == 7u) ? 6u : ((version == 6u) ? 4u : ((version == 2u || version == 4u || version == 5u) ? 2u : 1u));
    const uint32_t out_channels = (version == 7u) ? 2u : 1u;
    const bool is_3layer        = (version >= 5u);

    const size_t k_elems = (spatial_dims == 3u)
        ? (static_cast<size_t>(kernel_size) * kernel_size * kernel_size)
        : ((spatial_dims == 2u)
            ? (static_cast<size_t>(kernel_size) * kernel_size)
            : static_cast<size_t>(kernel_size));

    const size_t w1_elems = static_cast<size_t>(hidden_channels) * in_channels * k_elems;
    const size_t b1_elems = static_cast<size_t>(hidden_channels);
    const size_t w2_elems = is_3layer
        ? (static_cast<size_t>(hidden_channels) * hidden_channels * k_elems)
        : (static_cast<size_t>(hidden_channels) * k_elems);
    const size_t b2_elems = is_3layer ? static_cast<size_t>(hidden_channels) : 1u;
    const size_t w3_elems = is_3layer ? (static_cast<size_t>(out_channels) * hidden_channels * k_elems) : 0u;
    const size_t b3_elems = is_3layer ? static_cast<size_t>(out_channels) : 0u;
    const size_t block_floats = w1_elems + b1_elems + w2_elems + b2_elems + w3_elems + b3_elems;

    if (block_floats > (SIZE_MAX - sizeof(hdr)) / (static_cast<size_t>(num_blocks) * sizeof(float))) {
        throw std::runtime_error("UnrolledWeights: CNNW payload size overflow.");
    }
    const size_t expected_bytes = sizeof(hdr) + static_cast<size_t>(num_blocks) * block_floats * sizeof(float);

    if (size_bytes < expected_bytes) {
        throw std::runtime_error("UnrolledWeights: truncated weights file.");
    }

    num_blocks_      = num_blocks;
    version_         = version;
    hidden_channels_ = hidden_channels;
    kernel_size_     = kernel_size;
    spatial_dims_    = spatial_dims;
    in_channels_     = in_channels;

    blocks_.clear();
    blocks_.reserve(num_blocks_);

    const float* fptr = reinterpret_cast<const float*>(data + sizeof(hdr));
    for (uint32_t b = 0; b < num_blocks_; ++b) {
        UnrolledBlockWeights blk;
        blk.w1 = std::span<const float>(fptr, w1_elems); fptr += w1_elems;
        blk.b1 = std::span<const float>(fptr, b1_elems); fptr += b1_elems;
        blk.w2 = std::span<const float>(fptr, w2_elems); fptr += w2_elems;
        blk.b2 = std::span<const float>(fptr, b2_elems); fptr += b2_elems;
        if (is_3layer) {
            blk.w3 = std::span<const float>(fptr, w3_elems); fptr += w3_elems;
            blk.b3 = std::span<const float>(fptr, b3_elems); fptr += b3_elems;
        }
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
    if (num_blocks < 1u || num_blocks > 1024u ||
        hidden_channels < 1u || hidden_channels > 4096u ||
        kernel_size < 1u || (kernel_size % 2u == 0u) || kernel_size > 63u) {
        throw std::runtime_error("UnrolledWeights::make_random: invalid dimensions.");
    }

    const uint32_t sdim = (spatial_dims >= 3u) ? 3u : ((spatial_dims == 2u) ? 2u : 1u);
    const uint32_t ic   = (sdim == 2u && in_channels >= 6u)
        ? 6u
        : ((sdim == 3u && in_channels >= 4u) ? 4u : ((sdim == 3u || in_channels >= 2u) ? 2u : 1u));
    uint32_t ver = 1u;
    if (sdim == 1u && ic == 2u) ver = 2u;
    else if (sdim == 2u && ic == 1u) ver = 3u;
    else if (sdim == 2u && ic == 2u) ver = 4u;
    else if (sdim == 2u && ic == 6u) ver = 7u;
    else if (sdim == 3u && ic == 2u) ver = 5u;
    else if (sdim == 3u && ic == 4u) ver = 6u;

    const uint32_t oc = (ver == 7u) ? 2u : 1u;
    const size_t k_elems = (sdim == 3u)
        ? (static_cast<size_t>(kernel_size) * kernel_size * kernel_size)
        : ((sdim == 2u) ? (static_cast<size_t>(kernel_size) * kernel_size) : static_cast<size_t>(kernel_size));
    const size_t block_floats = (ver >= 5u)
        ? (static_cast<size_t>(hidden_channels) * ic * k_elems
           + static_cast<size_t>(hidden_channels)
           + static_cast<size_t>(hidden_channels) * hidden_channels * k_elems
           + static_cast<size_t>(hidden_channels)
           + static_cast<size_t>(oc) * hidden_channels * k_elems
           + static_cast<size_t>(oc))
        : (static_cast<size_t>(hidden_channels) * ic * k_elems
           + static_cast<size_t>(hidden_channels)
           + static_cast<size_t>(hidden_channels) * k_elems
           + 1ull);
    const size_t total_bytes = 5 * sizeof(uint32_t) + static_cast<size_t>(num_blocks) * block_floats * sizeof(float);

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

void ConstrainedSolver::prepare_physics_cond(
    const float* x_range,
    float* x_range_3d_out,
    float* grad_mag_3d_out,
    size_t n,
    const Config& cfg) const
{
    size_t vol_d = cfg.spatial_depth;
    size_t vol_h = cfg.spatial_height;
    size_t vol_w = cfg.spatial_width;
    if (cfg.hilbert_bits > 0u) {
        vol_d = vol_h = vol_w = static_cast<size_t>(1u) << cfg.hilbert_bits;
        hilbert3d_unfold_tiled_avx2(x_range, x_range_3d_out, cfg.hilbert_bits);
    } else {
        if (vol_d == 0 || vol_h == 0 || vol_w == 0 || vol_d * vol_h * vol_w != n) {
            size_t side = static_cast<size_t>(std::llround(std::cbrt(static_cast<double>(n))));
            vol_d = vol_h = vol_w = side;
        }
        std::memcpy(x_range_3d_out, x_range, n * sizeof(float));
    }
    detail::compute_grad3d_mag(x_range_3d_out, grad_mag_3d_out, vol_d, vol_h, vol_w);
}

void ConstrainedSolver::prepare_complex2d_physics_cond(
    const float* x_range_complex,
    float* mag_2d_out,
    float* grad_mag_2d_out,
    size_t n,
    const Config& cfg) const
{
    if ((n & 1u) != 0u || n < 8u) {
        throw std::invalid_argument("ConstrainedSolver: CNNW v7 complex 2D requires even domain_dim N = 2*H*W.");
    }
    const size_t p = n / 2u;
    size_t img_h = cfg.spatial_height;
    size_t img_w = cfg.spatial_width;
    if (img_h == 0u || img_w == 0u || img_h * img_w != p) {
        size_t side = static_cast<size_t>(std::llround(std::sqrt(static_cast<double>(p))));
        if (side * side != p) {
            throw std::invalid_argument("ConstrainedSolver: CNNW v7 requires square complex plane or explicit spatial_height/width.");
        }
        img_h = side;
        img_w = side;
    }
    detail::compute_complex2d_mag_and_grad(x_range_complex, x_range_complex + p, mag_2d_out, grad_mag_2d_out, img_h, img_w);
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

    if (weights_.is_complex_2d()) {
        if ((n & 1u) != 0u) {
            throw std::invalid_argument("ConstrainedSolver: CNNW v7 complex 2D requires even domain_dim N = 2*H*W.");
        }
        const size_t p = n / 2u;
        size_t img_h = cfg.spatial_height;
        size_t img_w = cfg.spatial_width;
        if (img_h == 0u || img_w == 0u || img_h * img_w != p) {
            size_t side = static_cast<size_t>(std::llround(std::sqrt(static_cast<double>(p))));
            if (side * side != p) {
                throw std::invalid_argument("ConstrainedSolver: CNNW v7 requires square complex plane or explicit spatial_height/width.");
            }
            img_h = side;
            img_w = side;
        }
        std::memcpy(dual_stack_buf, primal_in, n * sizeof(float));
        if (dual_u) {
            std::memcpy(dual_stack_buf + n, dual_u, n * sizeof(float));
        } else {
            std::memset(dual_stack_buf + n, 0, n * sizeof(float));
        }
        float* h1 = hidden_buf;
        float* h2 = hidden_buf + H * p;
        conv2d_forward_fused_relu_avx2(dual_stack_buf, blk.w1.data(), blk.b1.data(), h1, 6u, H, K, K, img_h, img_w);
        conv2d_forward_fused_relu_avx2(h1, blk.w2.data(), blk.b2.data(), h2, H, H, K, K, img_h, img_w);
        conv2d_forward_avx2(h2, blk.w3.data(), blk.b3.data(), delta_out, H, 2u, K, K, img_h, img_w);
        return;
    }

    const float* net_in = primal_in;
    if (weights_.is_3d() && cfg.hilbert_bits > 0u) {
        const size_t dim = static_cast<size_t>(1u) << cfg.hilbert_bits;
        if (dim * dim * dim != n) {
            throw std::invalid_argument("ConstrainedSolver: hilbert_bits^3 does not match domain_dim N.");
        }
        hilbert3d_unfold_tiled_avx2(primal_in, dual_stack_buf, cfg.hilbert_bits);
        if (dual_u) {
            hilbert3d_unfold_tiled_avx2(dual_u, dual_stack_buf + n, cfg.hilbert_bits);
        } else {
            std::memset(dual_stack_buf + n, 0, n * sizeof(float));
        }
        net_in = dual_stack_buf;
    } else if (IC >= 2u) {
        std::memcpy(dual_stack_buf, primal_in, n * sizeof(float));
        if (dual_u) {
            std::memcpy(dual_stack_buf + n, dual_u, n * sizeof(float));
        } else {
            std::memset(dual_stack_buf + n, 0, n * sizeof(float));
        }
        net_in = dual_stack_buf;
    }

    if (weights_.is_3d()) {
        size_t vol_d = cfg.spatial_depth;
        size_t vol_h = cfg.spatial_height;
        size_t vol_w = cfg.spatial_width;
        if (cfg.hilbert_bits > 0u) {
            vol_d = vol_h = vol_w = static_cast<size_t>(1u) << cfg.hilbert_bits;
        } else if (vol_d == 0 || vol_h == 0 || vol_w == 0 || vol_d * vol_h * vol_w != n) {
            size_t side = static_cast<size_t>(std::llround(std::cbrt(static_cast<double>(n))));
            if (side * side * side != n) {
                throw std::invalid_argument("ConstrainedSolver: 3D backbone requires cubic domain or explicit spatial_depth/height/width.");
            }
            vol_d = vol_h = vol_w = side;
        }

        float* h1    = hidden_buf;
        float* h2    = hidden_buf + H * n;
        float* out3d = (cfg.hilbert_bits > 0u) ? (hidden_buf + 2u * H * n) : delta_out;

        conv3d_forward_fused_relu_avx2(net_in, blk.w1.data(), blk.b1.data(), h1, IC, H, K, vol_d, vol_h, vol_w);
        conv3d_forward_fused_relu_avx2(h1, blk.w2.data(), blk.b2.data(), h2, H, H, K, vol_d, vol_h, vol_w);
        conv3d_forward_avx2(h2, blk.w3.data(), blk.b3.data(), out3d, H, 1u, K, vol_d, vol_h, vol_w);

        if (cfg.hilbert_bits > 0u) {
            hilbert3d_fold_tiled_avx2(out3d, delta_out, cfg.hilbert_bits);
        }
    } else if (weights_.is_2d()) {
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
        conv2d_forward_fused_relu_avx2(net_in, blk.w1.data(), blk.b1.data(), hidden_buf, IC, H, K, K, img_h, img_w);
        conv2d_forward_avx2(hidden_buf, blk.w2.data(), blk.b2.data(), delta_out, H, 1, K, K, img_h, img_w);
    } else {
        conv1d_forward_fused_relu_avx2(net_in, blk.w1.data(), blk.b1.data(), hidden_buf, IC, H, K, n);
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
    if (cfg.use_box_constraint && cfg.box_min > cfg.box_max) {
        throw std::invalid_argument("ConstrainedSolver::solve invalid box bounds (box_min > box_max).");
    }
    if (cfg.use_admm && !(cfg.admm_rho > 0.0f && std::isfinite(cfg.admm_rho))) {
        throw std::invalid_argument("ConstrainedSolver::solve admm_rho must be finite and > 0.");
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

    const size_t IC = weights_.in_channels();
    const size_t H  = weights_.hidden_channels();
    const size_t hid_mult = weights_.is_3d() ? (2u * H + 1u) : H;
    auto hidden = (hid_mult > 0) ? arena.allocate_span<float>(hid_mult * n, 64) : std::span<float>{};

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
        const size_t dual_floats = weights_.is_complex_2d() ? (3u * n) : (IC * n);
        auto dual_in = (IC >= 2u) ? arena.allocate_span<float>(dual_floats, 64) : std::span<float>{};
        if (IC == 4u) {
            prepare_physics_cond(x_range.data(), dual_in.data() + 2 * n, dual_in.data() + 3 * n, n, cfg);
        } else if (weights_.is_complex_2d()) {
            prepare_complex2d_physics_cond(x_range.data(), dual_in.data() + 2 * n, dual_in.data() + (5u * n) / 2u, n, cfg);
        }

        for (const auto& blk : weights_.blocks()) {
            detail::vec_sub_avx2(z_cur.data(), u_cur.data(), v_arg.data(), n);
            eval_block(blk, v_arg.data(), u_cur.data(), dual_in.data(), hidden.data(), delta.data(), n, cfg);
            detail::residual_add_avx2(v_arg.data(), delta.data(), x_nn.data(), n);
            project_measurements(x_nn, x_cur);

            if (cfg.use_box_constraint) {
                detail::admm_z_u_update_avx2(x_cur.data(), z_cur.data(), u_cur.data(), n, cfg.box_min, cfg.box_max);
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

    const size_t dual_floats = weights_.is_complex_2d() ? (3u * n) : (IC * n);
    auto dual_in = (IC >= 2u) ? arena.allocate_span<float>(dual_floats, 64) : std::span<float>{};
    if (IC == 4u) {
        prepare_physics_cond(x_range.data(), dual_in.data() + 2 * n, dual_in.data() + 3 * n, n, cfg);
    } else if (weights_.is_complex_2d()) {
        prepare_complex2d_physics_cond(x_range.data(), dual_in.data() + 2 * n, dual_in.data() + (5u * n) / 2u, n, cfg);
    }
    for (const auto& blk : weights_.blocks()) {
        eval_block(blk, x_cur.data(), nullptr, dual_in.data(), hidden.data(), delta.data(), n, cfg);
        detail::residual_add_avx2(x_cur.data(), delta.data(), x_nn.data(), n);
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
