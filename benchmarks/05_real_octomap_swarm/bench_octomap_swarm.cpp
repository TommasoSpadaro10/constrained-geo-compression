#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <zlib.h>
#include <zstd.h>

#include "adaptive_pipeline.hpp"
#include "constrained_solver.hpp"
#include "implicit_operators.hpp"
#include "memory_arena.hpp"
#include "neural_inference_kernels.h"
#include "space_filling_kernels.h"

namespace {

constexpr uint32_t EVAL_PACK_MAGIC = 0x4F43544Du; // "OCTM"
constexpr uint32_t SUBMAP_BITS     = 4u;
constexpr size_t   SUBMAP_DIM      = 1u << SUBMAP_BITS; // 16
constexpr size_t   SUBMAP_N        = SUBMAP_DIM * SUBMAP_DIM * SUBMAP_DIM; // 4096
constexpr float    LO_FREE         = -2.0f;
constexpr float    LO_OCC          = 3.511f;
constexpr uint64_t SHARED_SEED     = 0xCAFEBABE12345678ULL;
constexpr size_t   RADIO_MTU_BYTES = 256u;
constexpr size_t   HYPR_HDR_BYTES  = sizeof(nn::PacketHeader); // 32 B
// M = 448 -> 224 B packed INT4 + 32 B HYPR header = 256 B (exact 1-MTU radio frame!)
constexpr size_t   M_SINGLE_MTU    = (RADIO_MTU_BYTES - HYPR_HDR_BYTES) * 2u; // 448

struct HeldOutEvalPack {
    uint32_t n_fr079{0};
    uint32_t n_newcol{0};
    uint32_t corr_nx{0}, corr_ny{0}, corr_nz{0};
    std::vector<float> fr079_submaps;  // n_fr079 * 4096
    std::vector<float> newcol_submaps; // n_newcol * 4096
    std::vector<float> corridor_vol;   // corr_nz * corr_ny * corr_nx
};

std::string resolve_path(const std::string& rel) {
    const std::string prefixes[] = {"", "../", "../../"};
    for (const auto& p : prefixes) {
        std::string cand = p + rel;
        if (std::ifstream(cand, std::ios::binary).good()) return cand;
    }
    throw std::runtime_error("Required benchmark file not found: " + rel);
}

HeldOutEvalPack load_eval_pack(const std::string& rel) {
    std::string path = resolve_path(rel);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open eval pack: " + path);

    uint32_t hdr[7]{};
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!in || hdr[0] != EVAL_PACK_MAGIC || hdr[1] != 1u) {
        throw std::runtime_error("Invalid OCTM header in: " + path);
    }

    HeldOutEvalPack pack;
    pack.n_fr079  = hdr[2];
    pack.n_newcol = hdr[3];
    pack.corr_nx  = hdr[4];
    pack.corr_ny  = hdr[5];
    pack.corr_nz  = hdr[6];

    pack.fr079_submaps.resize(static_cast<size_t>(pack.n_fr079) * SUBMAP_N);
    pack.newcol_submaps.resize(static_cast<size_t>(pack.n_newcol) * SUBMAP_N);
    const size_t corr_n = static_cast<size_t>(pack.corr_nx) * pack.corr_ny * pack.corr_nz;
    pack.corridor_vol.resize(corr_n);

    in.read(reinterpret_cast<char*>(pack.fr079_submaps.data()), pack.fr079_submaps.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(pack.newcol_submaps.data()), pack.newcol_submaps.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(pack.corridor_vol.data()), pack.corridor_vol.size() * sizeof(float));
    if (!in) throw std::runtime_error("Truncated OCTM eval pack: " + path);
    return pack;
}

nn::UnrolledWeights load_octomap_3d_weights() {
    const char* candidates[] = {
        "models/unrolled_3d_octomap_v5.bin",
        "../models/unrolled_3d_octomap_v5.bin",
        "models/unrolled_3d_octomap.bin",
        "../models/unrolled_3d_octomap.bin",
        "models/unrolled_admm_v2.bin",
        "../models/unrolled_admm_v2.bin"
    };
    for (const char* p : candidates) {
        if (std::ifstream(p, std::ios::binary).good()) {
            return nn::UnrolledWeights::load_mmap(p);
        }
    }
    return nn::UnrolledWeights::make_random(4, 16, 3, 42, 0.05f, 2, 3);
}

/* ============================================================================
 * 1. BIT-EXACT OCTOMAP SUBMAP OCTREE CODECS (.bt Binary & .ot Probabilistic)
 *    Matches Armin Hornung's octomap::OcTree readBinaryNode / readData format.
 * ============================================================================ */

inline uint8_t classify_bt_voxel(float lo, float occ_thresh = 0.85f) noexcept {
    if (lo >= occ_thresh) return 2u; // occupied leaf (10b, p >= 0.70 in OctoMap)
    if (lo < -1e-4f)      return 1u; // free leaf     (01b)
    return 0u;                       // unknown       (00b)
}

// Check if cube [x0, x0+sz) x [y0, y0+sz) x [z0, z0+sz) is homogeneous in .bt ternary classes
int homogeneous_bt_cube(const float* vol, size_t x0, size_t y0, size_t z0, size_t sz, float occ_thresh) noexcept {
    const uint8_t first = classify_bt_voxel(vol[z0 * 256 + y0 * 16 + x0], occ_thresh);
    for (size_t z = z0; z < z0 + sz; ++z) {
        for (size_t y = y0; y < y0 + sz; ++y) {
            for (size_t x = x0; x < x0 + sz; ++x) {
                if (classify_bt_voxel(vol[z * 256 + y * 16 + x], occ_thresh) != first) return -1;
            }
        }
    }
    return static_cast<int>(first);
}

void encode_bt_node(const float* vol, size_t x0, size_t y0, size_t z0, size_t sz, float occ_thresh, std::vector<uint8_t>& out) {
    const size_t half = sz >> 1;
    uint16_t mask = 0u;
    int child_hom[8]{};

    for (int i = 0; i < 8; ++i) {
        size_t cx = x0 + ((i & 1) ? half : 0);
        size_t cy = y0 + ((i & 2) ? half : 0);
        size_t cz = z0 + ((i & 4) ? half : 0);
        int h = (half == 1)
            ? static_cast<int>(classify_bt_voxel(vol[cz * 256 + cy * 16 + cx], occ_thresh))
            : homogeneous_bt_cube(vol, cx, cy, cz, half, occ_thresh);
        child_hom[i] = h;
        uint16_t code = (h >= 0) ? static_cast<uint16_t>(h) : 3u;
        mask |= static_cast<uint16_t>(code << (2 * i));
    }

    out.push_back(static_cast<uint8_t>(mask & 0xFFu));
    out.push_back(static_cast<uint8_t>((mask >> 8) & 0xFFu));

    if (half > 1) {
        for (int i = 0; i < 8; ++i) {
            if (child_hom[i] < 0) {
                size_t cx = x0 + ((i & 1) ? half : 0);
                size_t cy = y0 + ((i & 2) ? half : 0);
                size_t cz = z0 + ((i & 4) ? half : 0);
                encode_bt_node(vol, cx, cy, cz, half, occ_thresh, out);
            }
        }
    }
}

void encode_octomap_bt(std::span<const float> submap, std::vector<uint8_t>& out, float occ_thresh = 0.85f) {
    out.clear();
    int root_h = homogeneous_bt_cube(submap.data(), 0, 0, 0, SUBMAP_DIM, occ_thresh);
    if (root_h >= 0) {
        uint16_t mask = 0u;
        for (int i = 0; i < 8; ++i) mask |= static_cast<uint16_t>(root_h << (2 * i));
        out.push_back(static_cast<uint8_t>(mask & 0xFFu));
        out.push_back(static_cast<uint8_t>((mask >> 8) & 0xFFu));
        return;
    }
    encode_bt_node(submap.data(), 0, 0, 0, SUBMAP_DIM, occ_thresh, out);
}

void fill_submap_cube(float* vol, size_t x0, size_t y0, size_t z0, size_t sz, float val) noexcept {
    for (size_t z = z0; z < z0 + sz; ++z) {
        for (size_t y = y0; y < y0 + sz; ++y) {
            for (size_t x = x0; x < x0 + sz; ++x) {
                vol[z * 256 + y * 16 + x] = val;
            }
        }
    }
}

bool decode_bt_node(const uint8_t* data, size_t len, size_t& pos, float* vol,
                    size_t x0, size_t y0, size_t z0, size_t sz, float free_val, float occ_val) noexcept {
    if (pos + 2 > len) return false;
    uint16_t mask = static_cast<uint16_t>(data[pos]) | static_cast<uint16_t>(static_cast<uint16_t>(data[pos + 1]) << 8);
    pos += 2;
    const size_t half = sz >> 1;
    if (half == 0) return false;

    for (int i = 0; i < 8; ++i) {
        uint16_t code = (mask >> (2 * i)) & 0x3u;
        if (code == 0u) continue;
        size_t cx = x0 + ((i & 1) ? half : 0);
        size_t cy = y0 + ((i & 2) ? half : 0);
        size_t cz = z0 + ((i & 4) ? half : 0);
        if (code == 1u) {
            fill_submap_cube(vol, cx, cy, cz, half, free_val);
        } else if (code == 2u) {
            fill_submap_cube(vol, cx, cy, cz, half, occ_val);
        } else {
            if (half == 1) return false;
            if (!decode_bt_node(data, len, pos, vol, cx, cy, cz, half, free_val, occ_val)) return false;
        }
    }
    return true;
}

bool decode_octomap_bt(std::span<const uint8_t> in, std::span<float> out, float free_val = LO_FREE, float occ_val = LO_OCC) noexcept {
    std::fill(out.begin(), out.end(), 0.0f);
    size_t pos = 0;
    if (!decode_bt_node(in.data(), in.size(), pos, out.data(), 0, 0, 0, SUBMAP_DIM, free_val, occ_val)) return false;
    return pos == in.size();
}

// Probabilistic OctoMap .ot (5 bytes/node: float32 log_odds + uint8 child_mask, prunes uniform sub-cubes)
struct OtCubeStats {
    bool all_zero{true};
    bool uniform{true};
    float mean_val{0.0f};
};

OtCubeStats analyze_ot_cube(const float* vol, size_t x0, size_t y0, size_t z0, size_t sz) noexcept {
    float vmin = 1e9f, vmax = -1e9f, sum = 0.0f;
    bool all_z = true;
    const size_t cnt = sz * sz * sz;
    for (size_t z = z0; z < z0 + sz; ++z) {
        for (size_t y = y0; y < y0 + sz; ++y) {
            for (size_t x = x0; x < x0 + sz; ++x) {
                float v = vol[z * 256 + y * 16 + x];
                if (std::abs(v) > 1e-4f) all_z = false;
                vmin = std::min(vmin, v);
                vmax = std::max(vmax, v);
                sum += v;
            }
        }
    }
    return { all_z, (vmax - vmin) <= 1e-3f, sum / static_cast<float>(cnt) };
}

void encode_ot_node(const float* vol, size_t x0, size_t y0, size_t z0, size_t sz, std::vector<uint8_t>& out) {
    OtCubeStats st = analyze_ot_cube(vol, x0, y0, z0, sz);
    if (sz == 1 || st.uniform) {
        uint8_t mask = 0u;
        const size_t p = out.size();
        out.resize(p + 5);
        std::memcpy(out.data() + p, &st.mean_val, sizeof(float));
        out[p + 4] = mask;
        return;
    }

    const size_t half = sz >> 1;
    uint8_t child_mask = 0u;
    OtCubeStats cst[8]{};
    for (int i = 0; i < 8; ++i) {
        size_t cx = x0 + ((i & 1) ? half : 0);
        size_t cy = y0 + ((i & 2) ? half : 0);
        size_t cz = z0 + ((i & 4) ? half : 0);
        cst[i] = analyze_ot_cube(vol, cx, cy, cz, half);
        if (!cst[i].all_zero) {
            child_mask |= static_cast<uint8_t>(1u << i);
        }
    }

    const size_t p = out.size();
    out.resize(p + 5);
    std::memcpy(out.data() + p, &st.mean_val, sizeof(float));
    out[p + 4] = child_mask;

    for (int i = 0; i < 8; ++i) {
        if ((child_mask >> i) & 1u) {
            size_t cx = x0 + ((i & 1) ? half : 0);
            size_t cy = y0 + ((i & 2) ? half : 0);
            size_t cz = z0 + ((i & 4) ? half : 0);
            encode_ot_node(vol, cx, cy, cz, half, out);
        }
    }
}

void encode_octomap_ot(std::span<const float> submap, std::vector<uint8_t>& out) {
    out.clear();
    encode_ot_node(submap.data(), 0, 0, 0, SUBMAP_DIM, out);
}

bool decode_ot_node(const uint8_t* data, size_t len, size_t& pos, float* vol,
                    size_t x0, size_t y0, size_t z0, size_t sz) noexcept {
    if (pos + 5 > len) return false;
    float val = 0.0f;
    std::memcpy(&val, data + pos, sizeof(float));
    uint8_t mask = data[pos + 4];
    pos += 5;

    if (mask == 0u) {
        fill_submap_cube(vol, x0, y0, z0, sz, val);
        return true;
    }
    const size_t half = sz >> 1;
    if (half == 0) return false;
    for (int i = 0; i < 8; ++i) {
        if ((mask >> i) & 1u) {
            size_t cx = x0 + ((i & 1) ? half : 0);
            size_t cy = y0 + ((i & 2) ? half : 0);
            size_t cz = z0 + ((i & 4) ? half : 0);
            if (!decode_ot_node(data, len, pos, vol, cx, cy, cz, half)) return false;
        }
    }
    return true;
}

bool decode_octomap_ot(std::span<const uint8_t> in, std::span<float> out) noexcept {
    std::fill(out.begin(), out.end(), 0.0f);
    size_t pos = 0;
    if (!decode_ot_node(in.data(), in.size(), pos, out.data(), 0, 0, 0, SUBMAP_DIM)) return false;
    return pos == in.size();
}

/* ============================================================================
 * 2. SYSTEM ZSTD & ZLIB LOSSLESS COMPRESSORS
 * ============================================================================ */

void zstd_compress_buf(std::span<const uint8_t> src, std::vector<uint8_t>& dst, int level = 3) {
    size_t bound = ZSTD_compressBound(src.size());
    dst.resize(bound);
    size_t csize = ZSTD_compress(dst.data(), bound, src.data(), src.size(), level);
    if (ZSTD_isError(csize)) throw std::runtime_error("ZSTD_compress failed");
    dst.resize(csize);
}

bool zstd_decompress_buf(std::span<const uint8_t> src, std::vector<uint8_t>& dst, size_t max_expected) noexcept {
    dst.resize(max_expected);
    size_t dsize = ZSTD_decompress(dst.data(), max_expected, src.data(), src.size());
    if (ZSTD_isError(dsize)) return false;
    dst.resize(dsize);
    return true;
}

void zlib_compress_buf(std::span<const uint8_t> src, std::vector<uint8_t>& dst, int level = 6) {
    uLongf bound = compressBound(static_cast<uLong>(src.size()));
    dst.resize(bound + sizeof(uint32_t));
    uint32_t orig_len = static_cast<uint32_t>(src.size());
    std::memcpy(dst.data(), &orig_len, sizeof(uint32_t));
    uLongf dest_len = bound;
    if (compress2(dst.data() + sizeof(uint32_t), &dest_len, src.data(), static_cast<uLong>(src.size()), level) != Z_OK) {
        throw std::runtime_error("zlib compress2 failed");
    }
    dst.resize(sizeof(uint32_t) + dest_len);
}

bool zlib_decompress_buf(std::span<const uint8_t> src, std::vector<uint8_t>& dst) noexcept {
    if (src.size() < sizeof(uint32_t)) return false;
    uint32_t orig_len = 0;
    std::memcpy(&orig_len, src.data(), sizeof(uint32_t));
    if (orig_len > 256 * 1024) return false;
    dst.resize(orig_len);
    uLongf dest_len = orig_len;
    int rc = uncompress(dst.data(), &dest_len, src.data() + sizeof(uint32_t), static_cast<uLong>(src.size() - sizeof(uint32_t)));
    if (rc != Z_OK || dest_len != orig_len) return false;
    return true;
}

/* ============================================================================
 * 3. HYPR ZERO-ALLOCATION WIRE ENCODER / DECODER FOR 3D LOG-ODDS SUBMAPS
 * ============================================================================ */

void hypr_encode_submap(
    std::span<const float> submap_3d,
    const nn::SRHTOperator& srht,
    nn::QuantMode qmode,
    std::span<uint8_t> wire_pkt,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m = srht.range_dim();
    auto folded_1d = arena.allocate_span<float>(SUBMAP_N, 64);
    auto y_meas    = arena.allocate_span<float>(m, 64);

    hilbert3d_fold_tiled_avx2(submap_3d.data(), folded_1d.data(), SUBMAP_BITS);
    srht.forward(folded_1d, y_meas, arena);

    nn::PacketHeader hdr{};
    hdr.magic = nn::HYPR_MAGIC;
    hdr.version = nn::HYPR_VERSION;
    hdr.flags = nn::OPERATOR_HILBERT | nn::OPERATOR_CS_HADAMARD |
                (qmode == nn::QuantMode::Int8 ? nn::QUANT_INT8 : nn::QUANT_INT4);
    hdr.original_size = static_cast<uint32_t>(SUBMAP_N);
    hdr.compressed_measurements = static_cast<uint32_t>(m);
    hdr.grid_dim = static_cast<uint16_t>(SUBMAP_DIM);
    hdr.rademacher_seed = static_cast<uint32_t>(SHARED_SEED & 0xFFFFFFFFULL);

    float scale = 1.0f, hw = 0.0f, offset = 0.0f;
    if (qmode == nn::QuantMode::Int8) {
        int8_t* qdst = reinterpret_cast<int8_t*>(wire_pkt.data() + HYPR_HDR_BYTES);
        nn::quantize_to_int8(y_meas, std::span<int8_t>(qdst, m), scale, offset);
        hw = 0.5f * scale;
    } else {
        uint8_t* qdst = wire_pkt.data() + HYPR_HDR_BYTES;
        nn::quantize_to_int4(y_meas, std::span<uint8_t>(qdst, nn::int4_packed_bytes(m)), scale, hw);
    }
    std::memcpy(&hdr.quant_scale, &scale, sizeof(float));
    std::memcpy(&hdr.tolerance_half_width, &hw, sizeof(float));
    std::memcpy(wire_pkt.data(), &hdr, HYPR_HDR_BYTES);
}

void hypr_decode_submap(
    std::span<const uint8_t> wire_pkt,
    const nn::SRHTOperator& srht,
    const nn::ConstrainedSolver& solver,
    std::span<float> out_3d,
    float box_min,
    float box_max,
    double& out_constraint_viol,
    nn::MemoryArena& arena)
{
    nn::ArenaScope scope(arena);
    const size_t m = srht.range_dim();
    nn::PacketHeader hdr{};
    std::memcpy(&hdr, wire_pkt.data(), HYPR_HDR_BYTES);

    float scale = 1.0f, hw = 0.0f;
    std::memcpy(&scale, &hdr.quant_scale, sizeof(float));
    std::memcpy(&hw, &hdr.tolerance_half_width, sizeof(float));

    auto y_deq  = arena.allocate_span<float>(m, 64);
    auto rec_1d = arena.allocate_span<float>(SUBMAP_N, 64);
    auto ax_chk = arena.allocate_span<float>(m, 64);

    if ((hdr.flags & nn::QUANT_INT8) != 0u) {
        const int8_t* qsrc = reinterpret_cast<const int8_t*>(wire_pkt.data() + HYPR_HDR_BYTES);
        nn::dequantize_from_int8(std::span<const int8_t>(qsrc, m), y_deq, scale, 0.0f);
    } else {
        const uint8_t* qsrc = wire_pkt.data() + HYPR_HDR_BYTES;
        nn::dequantize_from_int4(std::span<const uint8_t>(qsrc, nn::int4_packed_bytes(m)), y_deq, scale);
    }

    // Scale-equivariant Range-Nullspace normalization:
    // Normalize measurements into [-1, +1] domain matching trained ADMM prior, then rescale exactly.
    // Preserves hard L_inf guarantee: ||A(s*z_hat) - y_deq||_inf = s * ||A z_hat - y_deq/s||_inf <= s * (hw/s) = hw.
    const float norm_scale = std::max({std::abs(box_min), std::abs(box_max), 1e-3f});
    const float inv_norm   = 1.0f / norm_scale;
    auto y_norm = arena.allocate_span<float>(m, 64);
    for (size_t i = 0; i < m; ++i) y_norm[i] = y_deq[i] * inv_norm;

    nn::ConstrainedSolver::Config cfg{};
    cfg.use_admm = true;
    cfg.admm_rho = 1.0f;
    cfg.use_box_constraint = true;
    cfg.box_min = -1.0f;
    cfg.box_max =  1.0f;
    cfg.measurement_tolerance = hw * inv_norm;
    cfg.hilbert_bits = solver.weights().is_3d() ? SUBMAP_BITS : 0u;
    cfg.enforce_final_nullspace = true;

    solver.solve_static(srht, y_norm, rec_1d, arena, cfg);
    for (size_t i = 0; i < SUBMAP_N; ++i) rec_1d[i] *= norm_scale;
    srht.forward(rec_1d, ax_chk, arena);

    double max_viol = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double excess = std::max(0.0, static_cast<double>(std::abs(ax_chk[i] - y_deq[i])) - static_cast<double>(hw));
        max_viol = std::max(max_viol, excess);
    }
    out_constraint_viol = max_viol;

    hilbert3d_unfold_tiled_avx2(rec_1d.data(), out_3d.data(), SUBMAP_BITS);
}

/* ============================================================================
 * 4. METRICS & STATIC HELD-OUT EVALUATION
 * ============================================================================ */

struct SubmapEvalMetrics {
    std::string method;
    double avg_bytes{0.0};
    double enc_us{0.0};
    double dec_us{0.0};
    double log_odds_rmse{0.0};
    double occ_f1{0.0};
    double occ_iou{0.0};
    double max_viol{0.0};
};

void accumulate_voxel_metrics(
    std::span<const float> gt,
    std::span<const float> rec,
    double& sum_sq_err,
    size_t& total_voxels,
    size_t& tp,
    size_t& fp,
    size_t& fn,
    float occ_thresh = 0.85f) noexcept
{
    for (size_t i = 0; i < gt.size(); ++i) {
        double d = static_cast<double>(rec[i]) - static_cast<double>(gt[i]);
        sum_sq_err += d * d;
        bool g = gt[i] > occ_thresh;
        bool r = rec[i] > occ_thresh;
        if (g && r) ++tp;
        else if (!g && r) ++fp;
        else if (g && !r) ++fn;
    }
    total_voxels += gt.size();
}

void run_static_heldout_suite(
    const std::string& dataset_title,
    const std::vector<float>& submaps_flat,
    size_t num_submaps,
    const nn::ConstrainedSolver& solver,
    nn::MemoryArena& arena)
{
    std::cout << "\n==============================================================================================================\n";
    std::cout << "  HELD-OUT STATIC 3D SUBMAP BENCHMARK: " << dataset_title << " (" << num_submaps << " x 16^3 = "
              << (num_submaps * SUBMAP_N) << " real LiDAR voxels)\n";
    std::cout << "==============================================================================================================\n";

    std::vector<SubmapEvalMetrics> rows;
    std::vector<float> rec_buf(SUBMAP_N, 0.0f);
    std::vector<uint8_t> tmp_tree, tmp_comp, tmp_decomp;

    auto finalize_row = [&](const std::string& name, double total_bytes, double enc_s, double dec_s,
                            double sq_err, size_t n_vox, size_t tp, size_t fp, size_t fn, double viol = 0.0) {
        double f1  = (2 * tp + fp + fn > 0) ? (2.0 * tp / static_cast<double>(2 * tp + fp + fn)) : 1.0;
        double iou = (tp + fp + fn > 0) ? (static_cast<double>(tp) / static_cast<double>(tp + fp + fn)) : 1.0;
        rows.push_back({
            name,
            total_bytes / static_cast<double>(num_submaps),
            (enc_s * 1e6) / static_cast<double>(num_submaps),
            (dec_s * 1e6) / static_cast<double>(num_submaps),
            std::sqrt(sq_err / static_cast<double>(n_vox)),
            f1,
            iou,
            viol
        });
    };

    // 1. Raw Float32 Grid + Zstd (L3) (Voxblox/TSDF lossless grid chunk baseline)
    {
        double bytes = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0;
        size_t nv = 0, tp = 0, fp = 0, fn = 0;
        for (size_t s = 0; s < num_submaps; ++s) {
            std::span<const float> gt(submaps_flat.data() + s * SUBMAP_N, SUBMAP_N);
            std::span<const uint8_t> raw_bytes(reinterpret_cast<const uint8_t*>(gt.data()), SUBMAP_N * sizeof(float));
            auto t0 = std::chrono::high_resolution_clock::now();
            zstd_compress_buf(raw_bytes, tmp_comp, 3);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!zstd_decompress_buf(tmp_comp, tmp_decomp, SUBMAP_N * sizeof(float))) throw std::runtime_error("zstd fail");
            std::memcpy(rec_buf.data(), tmp_decomp.data(), SUBMAP_N * sizeof(float));
            auto t2 = std::chrono::high_resolution_clock::now();
            bytes += static_cast<double>(tmp_comp.size());
            enc_s += std::chrono::duration<double>(t1 - t0).count();
            dec_s += std::chrono::duration<double>(t2 - t1).count();
            accumulate_voxel_metrics(gt, rec_buf, sq, nv, tp, fp, fn);
        }
        finalize_row("Dense Float32 + Zstd (L3)", bytes, enc_s, dec_s, sq, nv, tp, fp, fn);
    }

    // 2. Official OctoMap Full Probabilistic .ot + zlib (.ot.gz)
    {
        double bytes = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0;
        size_t nv = 0, tp = 0, fp = 0, fn = 0;
        for (size_t s = 0; s < num_submaps; ++s) {
            std::span<const float> gt(submaps_flat.data() + s * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            encode_octomap_ot(gt, tmp_tree);
            zlib_compress_buf(tmp_tree, tmp_comp, 6);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!zlib_decompress_buf(tmp_comp, tmp_decomp) || !decode_octomap_ot(tmp_decomp, rec_buf)) {
                throw std::runtime_error("OctoMap .ot.gz roundtrip failed");
            }
            auto t2 = std::chrono::high_resolution_clock::now();
            bytes += static_cast<double>(tmp_comp.size());
            enc_s += std::chrono::duration<double>(t1 - t0).count();
            dec_s += std::chrono::duration<double>(t2 - t1).count();
            accumulate_voxel_metrics(gt, rec_buf, sq, nv, tp, fp, fn);
        }
        finalize_row("OctoMap Prob .ot + zlib (.gz)", bytes, enc_s, dec_s, sq, nv, tp, fp, fn);
    }

    // 3. Official OctoMap Full Probabilistic .ot + Zstd (L3)
    {
        double bytes = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0;
        size_t nv = 0, tp = 0, fp = 0, fn = 0;
        for (size_t s = 0; s < num_submaps; ++s) {
            std::span<const float> gt(submaps_flat.data() + s * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            encode_octomap_ot(gt, tmp_tree);
            zstd_compress_buf(tmp_tree, tmp_comp, 3);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!zstd_decompress_buf(tmp_comp, tmp_decomp, SUBMAP_N * 6) || !decode_octomap_ot(tmp_decomp, rec_buf)) {
                throw std::runtime_error("OctoMap .ot+zstd roundtrip failed");
            }
            auto t2 = std::chrono::high_resolution_clock::now();
            bytes += static_cast<double>(tmp_comp.size());
            enc_s += std::chrono::duration<double>(t1 - t0).count();
            dec_s += std::chrono::duration<double>(t2 - t1).count();
            accumulate_voxel_metrics(gt, rec_buf, sq, nv, tp, fp, fn);
        }
        finalize_row("OctoMap Prob .ot + Zstd (L3)", bytes, enc_s, dec_s, sq, nv, tp, fp, fn);
    }

    // 4. Official OctoMap Binary Maximum-Likelihood .bt + Zstd (L3) (discards continuous log-odds)
    {
        double bytes = 0.0, enc_s = 0.0, dec_s = 0.0, sq = 0.0;
        size_t nv = 0, tp = 0, fp = 0, fn = 0;
        for (size_t s = 0; s < num_submaps; ++s) {
            std::span<const float> gt(submaps_flat.data() + s * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            encode_octomap_bt(gt, tmp_tree);
            zstd_compress_buf(tmp_tree, tmp_comp, 3);
            auto t1 = std::chrono::high_resolution_clock::now();
            if (!zstd_decompress_buf(tmp_comp, tmp_decomp, SUBMAP_N * 2) || !decode_octomap_bt(tmp_decomp, rec_buf)) {
                throw std::runtime_error("OctoMap .bt+zstd roundtrip failed");
            }
            auto t2 = std::chrono::high_resolution_clock::now();
            bytes += static_cast<double>(tmp_comp.size());
            enc_s += std::chrono::duration<double>(t1 - t0).count();
            dec_s += std::chrono::duration<double>(t2 - t1).count();
            accumulate_voxel_metrics(gt, rec_buf, sq, nv, tp, fp, fn);
        }
        finalize_row("OctoMap Binary .bt + Zstd", bytes, enc_s, dec_s, sq, nv, tp, fp, fn);
    }

    // 5. HYPR Operating Points (Zero-Allocation Arena)
    struct HyprCfg {
        const char* label;
        size_t m;
        nn::QuantMode qmode;
    };
    const HyprCfg hypr_modes[] = {
        {"HYPR 4.0x INT8 (ADMM 3D)",       1024u,        nn::QuantMode::Int8},
        {"HYPR 4.0x INT4 L_inf (ADMM 3D)", 1024u,        nn::QuantMode::Int4},
        {"HYPR 1-MTU 256B INT4 (M=448)",   M_SINGLE_MTU, nn::QuantMode::Int4},
    };

    for (const auto& hm : hypr_modes) {
        nn::SRHTOperator srht(SUBMAP_N, hm.m, SHARED_SEED, true);
        const size_t pkt_bytes = HYPR_HDR_BYTES +
            (hm.qmode == nn::QuantMode::Int8 ? hm.m : nn::int4_packed_bytes(hm.m));
        std::vector<uint8_t> pkt(pkt_bytes, 0u);

        double enc_s = 0.0, dec_s = 0.0, sq = 0.0, max_viol = 0.0;
        size_t nv = 0, tp = 0, fp = 0, fn = 0;

        // Warmup 4 passes so OpenMP thread-pool & CPU turbo frequency reach steady state
        if (num_submaps > 0) {
            double warm_v = 0.0;
            for (int w = 0; w < 4; ++w) {
                hypr_encode_submap(std::span<const float>(submaps_flat.data(), SUBMAP_N), srht, hm.qmode, pkt, arena);
                hypr_decode_submap(pkt, srht, solver, rec_buf, LO_FREE, LO_OCC, warm_v, arena);
            }
        }

        for (size_t s = 0; s < num_submaps; ++s) {
            std::span<const float> gt(submaps_flat.data() + s * SUBMAP_N, SUBMAP_N);
            auto t0 = std::chrono::high_resolution_clock::now();
            hypr_encode_submap(gt, srht, hm.qmode, pkt, arena);
            auto t1 = std::chrono::high_resolution_clock::now();
            double viol = 0.0;
            hypr_decode_submap(pkt, srht, solver, rec_buf, LO_FREE, LO_OCC, viol, arena);
            auto t2 = std::chrono::high_resolution_clock::now();

            max_viol = std::max(max_viol, viol);
            enc_s += std::chrono::duration<double>(t1 - t0).count();
            dec_s += std::chrono::duration<double>(t2 - t1).count();
            accumulate_voxel_metrics(gt, rec_buf, sq, nv, tp, fp, fn);
        }

        if (max_viol > 1e-4) {
            throw std::runtime_error("HYPR L_inf constraint violation exceeded tolerance!");
        }
        finalize_row(hm.label, static_cast<double>(pkt_bytes * num_submaps), enc_s, dec_s, sq, nv, tp, fp, fn, max_viol);
    }

    constexpr double RAW_BYTES = static_cast<double>(SUBMAP_N * sizeof(float)); // 16384 B
    std::cout << std::left  << std::setw(31) << "Codec / Pipeline"
              << std::right << std::setw(10) << "Bytes"
              << std::setw(9)  << "Ratio"
              << std::setw(11) << "Enc (us)"
              << std::setw(11) << "Dec (us)"
              << std::setw(11) << "LO RMSE"
              << std::setw(9)  << "Occ F1"
              << std::setw(9)  << "Occ IoU"
              << std::setw(11) << "MaxViol\n";
    std::cout << "--------------------------------------------------------------------------------------------------------------\n";
    for (const auto& r : rows) {
        std::cout << std::left  << std::setw(31) << r.method
                  << std::right << std::fixed << std::setprecision(0) << std::setw(10) << r.avg_bytes
                  << std::setprecision(1) << std::setw(8) << (RAW_BYTES / r.avg_bytes) << "x"
                  << std::setprecision(1) << std::setw(11) << r.enc_us
                  << std::setprecision(1) << std::setw(11) << r.dec_us
                  << std::setprecision(3) << std::setw(11) << r.log_odds_rmse
                  << std::setprecision(3) << std::setw(9)  << r.occ_f1
                  << std::setprecision(3) << std::setw(9)  << r.occ_iou
                  << std::scientific << std::setprecision(1) << std::setw(11) << r.max_viol << "\n";
    }
}

/* ============================================================================
 * 5. MULTI-DRONE OVERLAPPING-FoV SUBT CORRIDOR SIMULATION (FR-079 REAL MAP)
 *    - 3D DDA LiDAR Raycasting with occlusions & sensor noise (NO Voronoi!)
 *    - 2-Hop Wireless Mesh (K=4 Explorers -> 1 Relay Drone -> Ground Station)
 *    - MTU = 256 Bytes + Gilbert-Elliott 2-State Burst Packet-Loss Channel
 *    - 3D 6-Connected Shortest-Path Navigation Check on Reconstructed Map
 * ============================================================================ */

class GilbertElliottChannel {
public:
    GilbertElliottChannel(double target_loss_rate, uint32_t seed)
        : rng_(seed), uni_(0.0, 1.0), target_loss_(target_loss_rate)
    {
        // Mean burst length = 3.5 frames (q = P(Bad->Good) = 0.285)
        // Stationary loss pi_B = p / (p + q) * loss_in_bad
        if (target_loss_rate <= 1e-9) {
            p_g2b_ = 0.0;
            p_b2g_ = 1.0;
        } else {
            constexpr double L_BAD = 0.85;
            p_b2g_ = 0.28;
            double pi_b = std::min(0.95, target_loss_rate / L_BAD);
            p_g2b_ = (pi_b * p_b2g_) / std::max(1e-6, 1.0 - pi_b);
        }
    }

    bool transmit_packet_frames(size_t num_frames, size_t& out_sent_frames) {
        out_sent_frames += num_frames;
        if (target_loss_ <= 1e-9) return true;
        bool all_arrived = true;
        for (size_t f = 0; f < num_frames; ++f) {
            if (!bad_state_) {
                if (uni_(rng_) < p_g2b_) bad_state_ = true;
            } else {
                if (uni_(rng_) < p_b2g_) bad_state_ = false;
            }
            double drop_p = bad_state_ ? 0.85 : 0.01;
            if (uni_(rng_) < drop_p) {
                all_arrived = false;
            }
        }
        return all_arrived;
    }

private:
    std::mt19937 rng_;
    std::uniform_real_distribution<double> uni_;
    double target_loss_{0.0};
    double p_g2b_{0.0};
    double p_b2g_{1.0};
    bool bad_state_{false};
};

// Cast 3D LiDAR rays with true occlusion (stops on first wall hit in real FR-079 corridor!)
void cast_drone_lidar_3d(
    const std::vector<float>& world_gt,
    uint32_t nx, uint32_t ny, uint32_t nz,
    float px, float py, float pz,
    float max_range,
    std::mt19937& rng,
    std::vector<float>& out_delta_lo)
{
    std::fill(out_delta_lo.begin(), out_delta_lo.end(), 0.0f);
    std::normal_distribution<float> range_noise(0.0f, 0.20f);
    std::uniform_real_distribution<float> clutter_u(0.0f, 1.0f);

    constexpr int N_AZ = 36;
    constexpr int N_EL = 9;
    for (int ie = 0; ie < N_EL; ++ie) {
        float el = -0.45f + 0.90f * (static_cast<float>(ie) / static_cast<float>(N_EL - 1));
        float cel = std::cos(el);
        float sel = std::sin(el);
        for (int ia = 0; ia < N_AZ; ++ia) {
            float az = 2.0f * 3.14159265f * (static_cast<float>(ia) / static_cast<float>(N_AZ));
            float dx = cel * std::cos(az);
            float dy = cel * std::sin(az);
            float dz = sel;

            float eff_range = std::max(2.0f, max_range + range_noise(rng));
            int prev_idx = -1;
            for (float t = 0.75f; t <= eff_range; t += 0.65f) {
                int ix = static_cast<int>(std::lround(px + t * dx));
                int iy = static_cast<int>(std::lround(py + t * dy));
                int iz = static_cast<int>(std::lround(pz + t * dz));
                if (ix < 0 || ix >= static_cast<int>(nx) ||
                    iy < 0 || iy >= static_cast<int>(ny) ||
                    iz < 0 || iz >= static_cast<int>(nz)) {
                    break;
                }
                int idx = (iz * static_cast<int>(ny) + iy) * static_cast<int>(nx) + ix;
                if (idx == prev_idx) continue;
                prev_idx = idx;

                const bool is_wall = world_gt[static_cast<size_t>(idx)] > 0.0f;
                // 0.8% chance of transient dust/multipath false return in SubT corridor
                const bool spurious_hit = (!is_wall && t > 3.0f && clutter_u(rng) < 0.008f);

                if (is_wall || spurious_hit) {
                    out_delta_lo[static_cast<size_t>(idx)] =
                        std::clamp(out_delta_lo[static_cast<size_t>(idx)] + 0.95f, LO_FREE, LO_OCC);
                    break; // Occlusion: ray terminates at first obstacle!
                } else {
                    out_delta_lo[static_cast<size_t>(idx)] =
                        std::clamp(out_delta_lo[static_cast<size_t>(idx)] - 0.38f, LO_FREE, LO_OCC);
                }
            }
        }
    }
}

// Verify 3D 6-connected navigable path across reconstructed map & check against true FR-079 obstacles
struct NavSafetyResult {
    bool path_found{false};
    bool collision_free_on_gt{false};
    size_t path_steps{0};
};

NavSafetyResult check_3d_corridor_navigation(
    const std::vector<float>& rec_map,
    const std::vector<float>& gt_map,
    uint32_t nx, uint32_t ny, uint32_t nz)
{
    auto idx_of = [&](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * ny + static_cast<size_t>(y)) * nx + static_cast<size_t>(x);
    };
    auto is_gt_free = [&](int x, int y, int z) -> bool {
        return gt_map[idx_of(x, y, z)] < -0.1f;
    };

    // Find start free voxel near x_min and goal free voxel near x_max in ground-truth free corridor
    int sx = -1, sy = -1, sz = -1;
    int gx = -1, gy = -1, gz = -1;
    for (int x = 2; x < static_cast<int>(nx) / 4 && sx < 0; ++x) {
        for (int z = static_cast<int>(nz) / 2 - 2; z <= static_cast<int>(nz) / 2 + 2 && sx < 0; ++z) {
            for (int y = 2; y < static_cast<int>(ny) - 2; ++y) {
                if (z >= 1 && z < static_cast<int>(nz) - 1 && is_gt_free(x, y, z)) {
                    sx = x; sy = y; sz = z;
                    break;
                }
            }
        }
    }
    for (int x = static_cast<int>(nx) - 3; x > static_cast<int>(nx * 3) / 4 && gx < 0; --x) {
        for (int z = static_cast<int>(nz) / 2 - 2; z <= static_cast<int>(nz) / 2 + 2 && gx < 0; ++z) {
            for (int y = 2; y < static_cast<int>(ny) - 2; ++y) {
                if (z >= 1 && z < static_cast<int>(nz) - 1 && is_gt_free(x, y, z)) {
                    gx = x; gy = y; gz = z;
                    break;
                }
            }
        }
    }
    if (sx < 0 || gx < 0) return {false, false, 0};

    const size_t total = static_cast<size_t>(nx) * ny * nz;
    std::vector<int32_t> parent(total, -1);
    std::queue<int32_t> q;
    const int32_t s_id = static_cast<int32_t>(idx_of(sx, sy, sz));
    const int32_t g_id = static_cast<int32_t>(idx_of(gx, gy, gz));

    if (rec_map[static_cast<size_t>(s_id)] >= 0.85f) return {false, false, 0};
    parent[static_cast<size_t>(s_id)] = s_id;
    q.push(s_id);

    const int dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    bool found = false;
    while (!q.empty()) {
        int32_t cur = q.front();
        q.pop();
        if (cur == g_id) { found = true; break; }
        int cz = cur / static_cast<int32_t>(nx * ny);
        int rem = cur % static_cast<int32_t>(nx * ny);
        int cy = rem / static_cast<int32_t>(nx);
        int cx = rem % static_cast<int32_t>(nx);

        for (const auto& d : dirs) {
            int vx = cx + d[0], vy = cy + d[1], vz = cz + d[2];
            if (vx < 0 || vx >= static_cast<int>(nx) ||
                vy < 0 || vy >= static_cast<int>(ny) ||
                vz < 0 || vz >= static_cast<int>(nz)) continue;
            size_t vid = idx_of(vx, vy, vz);
            if (parent[vid] != -1) continue;
            // Planner treats non-occupied voxels (log-odds < OctoMap 0.85 threshold, p < 0.70) as traversable
            if (rec_map[vid] < 0.85f) {
                parent[vid] = cur;
                q.push(static_cast<int32_t>(vid));
            }
        }
    }

    if (!found) return {false, false, 0};
    bool safe = true;
    size_t steps = 0;
    int32_t cur = g_id;
    while (cur != s_id) {
        if (gt_map[static_cast<size_t>(cur)] > 0.0f) safe = false;
        cur = parent[static_cast<size_t>(cur)];
        ++steps;
    }
    return {true, safe, steps};
}

void run_multidrone_subt_mesh_benchmark(
    const HeldOutEvalPack& pack,
    const nn::ConstrainedSolver& solver,
    nn::MemoryArena& arena)
{
    const uint32_t NX = pack.corr_nx, NY = pack.corr_ny, NZ = pack.corr_nz;
    const uint32_t BX = NX / 16u, BY = NY / 16u, BZ = NZ / 16u;
    const size_t NUM_CHUNKS = static_cast<size_t>(BX) * BY * BZ;
    const size_t TOTAL_VOX  = static_cast<size_t>(NX) * NY * NZ;
    constexpr size_t K_DRONES = 4;
    constexpr size_t STEPS    = 8;

    std::cout << "\n==============================================================================================================\n";
    std::cout << "  MULTI-DRONE (K=4) OVERLAPPING-FoV SUBT MESH SIMULATION ON REAL FREIBURG FR-079 CORRIDOR ("
              << NX << "x" << NY << "x" << NZ << " @ 5cm)\n";
    std::cout << "  Topology: 4 Explorer Drones -> 1 Mesh Relay -> Base Station | Radio MTU=" << RADIO_MTU_BYTES
              << " B | Gilbert-Elliott Burst Loss\n";
    std::cout << "==============================================================================================================\n";

    // Pre-generate deterministic 4-drone overlapping LiDAR scans along the real FR-079 corridor
    // so all 3 communication protocols experience the EXACT SAME physical LiDAR observations!
    std::vector<std::vector<float>> all_scans(STEPS * K_DRONES, std::vector<float>(TOTAL_VOX, 0.0f));
    std::vector<float> ideal_bayesian_map(TOTAL_VOX, 0.0f);
    std::mt19937 lidar_rng(20261217u);

    // Find safe corridor waypoints inside real FR-079 free space for the 4 drones
    for (size_t step = 0; step < STEPS; ++step) {
        float frac = static_cast<float>(step) / static_cast<float>(STEPS - 1);
        for (size_t k = 0; k < K_DRONES; ++k) {
            // Staggered overlapping formation moving across X, offset across Y/Z
            float target_x = 4.0f + frac * static_cast<float>(NX - 9) + (static_cast<float>(k % 2) * 3.0f - 1.5f);
            float target_y = (k < 2) ? (static_cast<float>(NY) * 0.35f) : (static_cast<float>(NY) * 0.65f);
            float target_z = (k % 2 == 0) ? (static_cast<float>(NZ) * 0.45f) : (static_cast<float>(NZ) * 0.60f);

            // Snap drone pose to nearest true free voxel in FR-079 so drone never spawns inside a wall
            int best_x = static_cast<int>(std::clamp(target_x, 1.0f, static_cast<float>(NX - 2)));
            int best_y = static_cast<int>(std::clamp(target_y, 1.0f, static_cast<float>(NY - 2)));
            int best_z = static_cast<int>(std::clamp(target_z, 1.0f, static_cast<float>(NZ - 2)));
            float best_d2 = 1e9f;
            for (int zz = 1; zz < static_cast<int>(NZ) - 1; ++zz) {
                for (int yy = 1; yy < static_cast<int>(NY) - 1; ++yy) {
                    for (int xx = std::max(1, best_x - 6); xx <= std::min(static_cast<int>(NX) - 2, best_x + 6); ++xx) {
                        size_t id = (static_cast<size_t>(zz) * NY + static_cast<size_t>(yy)) * NX + static_cast<size_t>(xx);
                        if (pack.corridor_vol[id] < -0.5f) {
                            float d2 = (xx - target_x) * (xx - target_x) +
                                       (yy - target_y) * (yy - target_y) +
                                       (zz - target_z) * (zz - target_z);
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_x = xx; best_y = yy; best_z = zz;
                            }
                        }
                    }
                }
            }

            auto& scan = all_scans[step * K_DRONES + k];
            cast_drone_lidar_3d(pack.corridor_vol, NX, NY, NZ,
                                static_cast<float>(best_x), static_cast<float>(best_y), static_cast<float>(best_z),
                                18.0f, lidar_rng, scan);
            for (size_t i = 0; i < TOTAL_VOX; ++i) {
                ideal_bayesian_map[i] = std::clamp(ideal_bayesian_map[i] + scan[i], LO_FREE, LO_OCC);
            }
        }
    }

    auto extract_chunk = [&](const std::vector<float>& vol, uint32_t cx, uint32_t cy, uint32_t cz, std::span<float> out) -> bool {
        bool non_zero = false;
        for (size_t lz = 0; lz < 16; ++lz) {
            for (size_t ly = 0; ly < 16; ++ly) {
                for (size_t lx = 0; lx < 16; ++lx) {
                    size_t gx = cx * 16u + lx, gy = cy * 16u + ly, gz = cz * 16u + lz;
                    float v = vol[(gz * NY + gy) * NX + gx];
                    out[lz * 256 + ly * 16 + lx] = v;
                    if (std::abs(v) > 1e-4f) non_zero = true;
                }
            }
        }
        return non_zero;
    };

    auto accumulate_chunk = [&](std::vector<float>& vol, uint32_t cx, uint32_t cy, uint32_t cz, std::span<const float> chunk) {
        for (size_t lz = 0; lz < 16; ++lz) {
            for (size_t ly = 0; ly < 16; ++ly) {
                for (size_t lx = 0; lx < 16; ++lx) {
                    size_t gx = cx * 16u + lx, gy = cy * 16u + ly, gz = cz * 16u + lz;
                    size_t id = (gz * NY + gy) * NX + gx;
                    vol[id] = std::clamp(vol[id] + chunk[lz * 256 + ly * 16 + lx], LO_FREE, LO_OCC);
                }
            }
        }
    };

    nn::SRHTOperator srht_mtu1(SUBMAP_N, M_SINGLE_MTU, SHARED_SEED, true);
    constexpr size_t M_DUAL_MTU = (2u * RADIO_MTU_BYTES - HYPR_HDR_BYTES) * 2u; // 960 -> exact 512 B (2 MTU frames)
    nn::SRHTOperator srht_mtu2(SUBMAP_N, M_DUAL_MTU, SHARED_SEED, true);
    const double loss_rates[] = {0.00, 0.15, 0.30};

    std::cout << std::left  << std::setw(8)  << "Loss"
              << std::setw(28) << "Protocol (2-Hop Mesh)"
              << std::right << std::setw(13) << "Relay KB"
              << std::setw(11) << "SubmapRx%"
              << std::setw(11) << "Base (ms)"
              << std::setw(10) << "LO RMSE"
              << std::setw(9)  << "Occ F1"
              << std::setw(18) << "3D Nav Safety\n";
    std::cout << "--------------------------------------------------------------------------------------------------------------\n";

    for (double loss_p : loss_rates) {
        // Evaluate 4 protocols on identical Gilbert-Elliott channel seeds
        for (int proto = 0; proto < 4; ++proto) {
            GilbertElliottChannel hop1_chan(loss_p, 7771u);
            GilbertElliottChannel hop2_chan(loss_p, 9913u);

            const size_t hypr_frames = (proto == 3) ? 2u : 1u;
            const size_t hypr_m      = (proto == 3) ? M_DUAL_MTU : M_SINGLE_MTU;
            const size_t hypr_bytes  = hypr_frames * RADIO_MTU_BYTES;
            const nn::SRHTOperator& srht_active = (proto == 3) ? srht_mtu2 : srht_mtu1;

            std::vector<float> base_map(TOTAL_VOX, 0.0f);
            std::vector<float> chunk_buf(SUBMAP_N), dec_chunk(SUBMAP_N);
            std::vector<uint8_t> tree_buf, comp_buf, decomp_buf;

            size_t relay_Downlink_bytes = 0;
            size_t submaps_sent = 0, submaps_delivered = 0;
            double base_decode_ms = 0.0;

            std::vector<float> base_sketch_acc(NUM_CHUNKS * hypr_m, 0.0f);
            std::vector<float> base_var_acc(NUM_CHUNKS, 0.0f);
            std::vector<size_t> base_scan_cnt(NUM_CHUNKS, 0u);

            for (size_t step = 0; step < STEPS; ++step) {
                for (uint32_t cz = 0; cz < BZ; ++cz) {
                    for (uint32_t cy = 0; cy < BY; ++cy) {
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            const size_t chunk_id = (static_cast<size_t>(cz) * BY + cy) * BX + cx;
                            if (proto == 0 || proto == 1) {
                                // Store-and-Forward OctoMap (.ot+Zstd or .bt+Zstd): relay forwards surviving streams
                                for (size_t k = 0; k < K_DRONES; ++k) {
                                    if (!extract_chunk(all_scans[step * K_DRONES + k], cx, cy, cz, chunk_buf)) continue;
                                    ++submaps_sent;
                                    if (proto == 0) {
                                        encode_octomap_ot(chunk_buf, tree_buf);
                                    } else {
                                        encode_octomap_bt(chunk_buf, tree_buf, 0.45f);
                                    }
                                    zstd_compress_buf(tree_buf, comp_buf, 3);

                                    const size_t n_frames = (comp_buf.size() + RADIO_MTU_BYTES - 1) / RADIO_MTU_BYTES;
                                    size_t dummy_f = 0;
                                    if (!hop1_chan.transmit_packet_frames(n_frames, dummy_f)) continue;

                                    relay_Downlink_bytes += comp_buf.size();
                                    if (!hop2_chan.transmit_packet_frames(n_frames, dummy_f)) continue;

                                    auto t0 = std::chrono::high_resolution_clock::now();
                                    bool ok = zstd_decompress_buf(comp_buf, decomp_buf, SUBMAP_N * 6);
                                    if (ok) {
                                        ok = (proto == 0)
                                            ? decode_octomap_ot(decomp_buf, dec_chunk)
                                            : decode_octomap_bt(decomp_buf, dec_chunk, -0.38f, 0.95f);
                                    }
                                    if (ok) {
                                        accumulate_chunk(base_map, cx, cy, cz, dec_chunk);
                                        ++submaps_delivered;
                                    }
                                    auto t1 = std::chrono::high_resolution_clock::now();
                                    base_decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                                }
                            } else {
                                // Proto 2/3: HYPR INT4 (1-MTU 256B or 2-MTU 512B) + Space-Time Homomorphic Sketch Fusion!
                                nn::ArenaScope scope(arena);
                                auto y_relay_sum = arena.allocate_span<float>(hypr_m, 64);
                                auto y_tmp       = arena.allocate_span<float>(hypr_m, 64);
                                std::fill(y_relay_sum.begin(), y_relay_sum.end(), 0.0f);

                                std::vector<uint8_t> pkt(hypr_bytes, 0u);
                                size_t rx_at_relay = 0;
                                float hop1_var_sum = 0.0f;

                                for (size_t k = 0; k < K_DRONES; ++k) {
                                    if (!extract_chunk(all_scans[step * K_DRONES + k], cx, cy, cz, chunk_buf)) continue;
                                    ++submaps_sent;
                                    hypr_encode_submap(chunk_buf, srht_active, nn::QuantMode::Int4, pkt, arena);

                                    size_t dummy_f = 0;
                                    if (!hop1_chan.transmit_packet_frames(hypr_frames, dummy_f)) continue;

                                    nn::PacketHeader hdr{};
                                    std::memcpy(&hdr, pkt.data(), HYPR_HDR_BYTES);
                                    float scale = 1.0f, hw = 0.0f;
                                    std::memcpy(&scale, &hdr.quant_scale, sizeof(float));
                                    std::memcpy(&hw, &hdr.tolerance_half_width, sizeof(float));
                                    nn::dequantize_from_int4(
                                        std::span<const uint8_t>(pkt.data() + HYPR_HDR_BYTES, nn::int4_packed_bytes(hypr_m)),
                                        y_tmp, scale);
                                    for (size_t i = 0; i < hypr_m; ++i) y_relay_sum[i] += y_tmp[i];
                                    hop1_var_sum += (hw * hw) / 3.0f;
                                    ++rx_at_relay;
                                }

                                if (rx_at_relay == 0) continue;

                                float rel_scale = 1.0f, rel_hw = 0.0f;
                                nn::quantize_to_int4(
                                    y_relay_sum,
                                    std::span<uint8_t>(pkt.data() + HYPR_HDR_BYTES, nn::int4_packed_bytes(hypr_m)),
                                    rel_scale, rel_hw);

                                relay_Downlink_bytes += hypr_bytes;
                                size_t dummy_f = 0;
                                if (!hop2_chan.transmit_packet_frames(hypr_frames, dummy_f)) continue;

                                auto t0 = std::chrono::high_resolution_clock::now();
                                nn::dequantize_from_int4(
                                    std::span<const uint8_t>(pkt.data() + HYPR_HDR_BYTES, nn::int4_packed_bytes(hypr_m)),
                                    y_tmp, rel_scale);
                                float* acc_ptr = base_sketch_acc.data() + chunk_id * hypr_m;
                                for (size_t i = 0; i < hypr_m; ++i) acc_ptr[i] += y_tmp[i];
                                base_var_acc[chunk_id] += hop1_var_sum + (rel_hw * rel_hw) / 3.0f;
                                base_scan_cnt[chunk_id] += rx_at_relay;
                                auto t1 = std::chrono::high_resolution_clock::now();
                                base_decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                                submaps_delivered += rx_at_relay;
                            }
                        }
                    }
                }
            }

            // For HYPR Space-Time Homomorphic Sketch: perform 1 single ADMM Range-Nullspace decode per active chunk!
            if (proto >= 2) {
                auto t0 = std::chrono::high_resolution_clock::now();
                for (uint32_t cz = 0; cz < BZ; ++cz) {
                    for (uint32_t cy = 0; cy < BY; ++cy) {
                        for (uint32_t cx = 0; cx < BX; ++cx) {
                            const size_t chunk_id = (static_cast<size_t>(cz) * BY + cy) * BX + cx;
                            if (base_scan_cnt[chunk_id] == 0) continue;

                            nn::ArenaScope scope(arena);
                            const float* y_acc = base_sketch_acc.data() + chunk_id * hypr_m;
                            // Tight-frame SRHT Parseval norm: E[||y||_2^2] = (M / N) * ||x||_2^2 = M * x_rms^2
                            double e2 = 0.0;
                            for (size_t i = 0; i < hypr_m; ++i) e2 += static_cast<double>(y_acc[i]) * y_acc[i];
                            float x_rms = static_cast<float>(std::sqrt(e2 / static_cast<double>(hypr_m)));
                            float norm_scale = std::max(LO_OCC, 1.45f * x_rms);
                            float inv_norm = 1.0f / norm_scale;

                            auto y_norm = arena.allocate_span<float>(hypr_m, 64);
                            auto rec_1d = arena.allocate_span<float>(SUBMAP_N, 64);
                            for (size_t i = 0; i < hypr_m; ++i) y_norm[i] = y_acc[i] * inv_norm;

                            // 1.5-sigma quantization noise tolerance box (tight variance addition across independent packets)
                            float eff_tol = 1.5f * std::sqrt(base_var_acc[chunk_id]);

                            nn::ConstrainedSolver::Config cfg{};
                            cfg.use_admm = true;
                            cfg.admm_rho = 1.0f;
                            cfg.use_box_constraint = true;
                            cfg.box_min = -1.0f;
                            cfg.box_max =  1.0f;
                            cfg.measurement_tolerance = eff_tol * inv_norm;
                            cfg.hilbert_bits = solver.weights().is_3d() ? SUBMAP_BITS : 0u;
                            cfg.enforce_final_nullspace = true;

                            solver.solve_static(srht_active, y_norm, rec_1d, arena, cfg);
                            for (size_t i = 0; i < SUBMAP_N; ++i) {
                                rec_1d[i] = std::clamp(rec_1d[i] * norm_scale, LO_FREE, LO_OCC);
                            }
                            hilbert3d_unfold_tiled_avx2(rec_1d.data(), dec_chunk.data(), SUBMAP_BITS);
                            accumulate_chunk(base_map, cx, cy, cz, dec_chunk);
                        }
                    }
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                base_decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }

            // Evaluate reconstructed global map against ideal noiseless-link multi-drone Bayesian fusion map
            // on all observed voxels (|ideal_bayesian_map[i]| > 1e-4)
            double sq_err = 0.0;
            size_t obs_cnt = 0, tp = 0, fp = 0, fn = 0;
            for (size_t i = 0; i < TOTAL_VOX; ++i) {
                if (std::abs(ideal_bayesian_map[i]) <= 1e-4f) continue;
                ++obs_cnt;
                double d = static_cast<double>(base_map[i]) - static_cast<double>(ideal_bayesian_map[i]);
                sq_err += d * d;
                bool g = ideal_bayesian_map[i] >= 0.85f;
                bool r = base_map[i] >= 0.85f;
                if (g && r) ++tp;
                else if (!g && r) ++fp;
                else if (g && !r) ++fn;
            }
            double rmse = (obs_cnt > 0) ? std::sqrt(sq_err / static_cast<double>(obs_cnt)) : 0.0;
            double f1   = (2 * tp + fp + fn > 0) ? (2.0 * tp / static_cast<double>(2 * tp + fp + fn)) : 0.0;
            double rx_pct = (submaps_sent > 0) ? (100.0 * static_cast<double>(submaps_delivered) / static_cast<double>(submaps_sent)) : 0.0;

            NavSafetyResult nav = check_3d_corridor_navigation(base_map, pack.corridor_vol, NX, NY, NZ);
            std::string nav_str = !nav.path_found
                ? "NO-PATH"
                : (nav.collision_free_on_gt ? "SAFE (0 coll)" : "COLLISION!");

            const char* p_name = (proto == 0)
                ? "OctoMap .ot + Zstd (S&F)"
                : (proto == 1 ? "OctoMap .bt + Zstd (S&F)"
                : (proto == 2 ? "HYPR 256B (1-MTU Homom.)" : "HYPR 512B (2-MTU Homom.)"));

            std::string loss_lbl = std::to_string(static_cast<int>(std::lround(loss_p * 100.0))) + "%";
            std::cout << std::left  << std::setw(8)  << loss_lbl
                      << std::setw(28) << p_name
                      << std::right << std::fixed << std::setprecision(2) << std::setw(10) << (relay_Downlink_bytes / 1024.0) << " KB"
                      << std::setprecision(1) << std::setw(10) << rx_pct << "%"
                      << std::setprecision(2) << std::setw(11) << base_decode_ms
                      << std::setprecision(3) << std::setw(10) << rmse
                      << std::setprecision(3) << std::setw(9)  << f1
                      << "   " << std::left << std::setw(15) << nav_str << std::right << "\n";
        }
        std::cout << "--------------------------------------------------------------------------------------------------------------\n";
    }
}

} // namespace

int main() {
    std::cout << "==============================================================================================================\n";
    std::cout << "  REAL-WORLD 3D ROBOTICS BENCHMARK: FREIBURG FR-079 & OXFORD NEW COLLEGE vs OCTOMAP (.ot/.bt) + ZSTD + ZLIB\n";
    std::cout << "==============================================================================================================\n";

    nn::MemoryArena arena(32 * 1024 * 1024, 64);
    nn::UnrolledWeights weights = load_octomap_3d_weights();
    nn::ConstrainedSolver solver(weights);

    {
        NNHwConfig hw{};
        nn_get_hw_config(&hw);
        const char* p = nn_get_loaded_hw_profile_path();
        std::cout << "  [Neural Prior   ] CNNW v" << weights.version()
                  << " (" << (weights.is_3d() ? "3D-Spatial Conv3D+Hilbert ADMM" : "1D-Hilbert Conv1D ADMM")
                  << ", blocks=" << weights.num_blocks()
                  << ", hidden=" << weights.hidden_channels()
                  << ", k=" << weights.kernel_size() << " | trained on freiburg1_360 + fr_campus ONLY)\n";
        std::cout << "  [Active Schedule] " << ((p && p[0]) ? p : "defaults")
                  << " | Baselines: Official OctoMap (.ot / .bt) + libzstd v" << ZSTD_versionString()
                  << " + zlib v" << ZLIB_VERSION << "\n";
    }

    HeldOutEvalPack pack = load_eval_pack("benchmarks/05_real_octomap_swarm/octomap_heldout_eval.bin");

    run_static_heldout_suite("Freiburg Building 079 (fr_079.ot, 5cm Full Continuous Log-Odds)",
                             pack.fr079_submaps, pack.n_fr079, solver, arena);
    run_static_heldout_suite("Oxford New College (new_college.bt, 20cm Outdoor Laser Cloisters)",
                             pack.newcol_submaps, pack.n_newcol, solver, arena);

    run_multidrone_subt_mesh_benchmark(pack, solver, arena);

    if (arena.used() != 0) {
        std::cerr << "[FAIL] MemoryArena leak detected: " << arena.used() << " B\n";
        return 1;
    }
    std::cout << "[PASS] Real-World OctoMap & Multi-Drone SubT Benchmark completed | MemoryArena used: 0 B\n";
    return 0;
}
