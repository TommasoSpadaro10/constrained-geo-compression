// Decode-variant evaluation harness.
//
// Evaluates ONE CNNW v6 weight file (any depth/width/steps trained for the HYPR-DCT3D codec) on the
// fixed held-out decode-eval dataset (datasets/decode_eval/decode_eval_v1.bin) against:
//   - linear A^+ y baseline (no network),
//   - official LLNL ZFP fixed-rate at the byte-identical budget.
// Emits machine-readable CSV rows (PSNR, NRMSE, MassErr, decode latency mean/p50/p95) so that
// python/run_decode_experiments.py can aggregate many experiments. Optionally dumps the exact wire
// packets + ground truth + reconstructions (raw little-endian) as a reusable results dataset.
//
// Usage:
//   bench_decode_variant --dataset D --weights W --label NAME [--csv out.csv] [--dump-dir DIR] [--batch-threads N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <zfp.h>

#include "constrained_solver.hpp"
#include "implicit_operators.hpp"
#include "memory_arena.hpp"
#include "../common/hypr_dct3d_codec.hpp"

namespace {

using namespace hypr_dct3d;
constexpr size_t N = DCT_SUBMAP_N;
constexpr uint32_t DEVL_MAGIC = 0x4C564544u; // "DEVL"

struct Field {
    std::string name;
    uint32_t n_blocks{0};
    float range{1.0f};
    std::vector<float> gt;
};

std::vector<Field> load_dataset(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open dataset: " + path);
    uint32_t hdr[3]{};
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!in || hdr[0] != DEVL_MAGIC || hdr[1] != 1u) throw std::runtime_error("Invalid decode-eval dataset header");
    std::vector<Field> fields(hdr[2]);
    for (auto& f : fields) {
        char name[16]{};
        in.read(name, sizeof(name));
        in.read(reinterpret_cast<char*>(&f.n_blocks), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&f.range), sizeof(float));
        f.name = name;
    }
    for (auto& f : fields) {
        f.gt.resize(static_cast<size_t>(f.n_blocks) * N);
        in.read(reinterpret_cast<char*>(f.gt.data()), static_cast<std::streamsize>(f.gt.size() * sizeof(float)));
    }
    if (!in) throw std::runtime_error("Truncated decode-eval dataset");
    return fields;
}

double psnr_from(double sq, size_t count, double range) {
    const double nrmse = std::sqrt(sq / static_cast<double>(count)) / std::max(1e-12, range);
    return nrmse < 1e-12 ? 99.0 : 20.0 * std::log10(1.0 / nrmse);
}

void zfp_roundtrip(std::span<const float> src, double rate, std::span<float> dst) {
    std::vector<uint8_t> buf;
    zfp_field* fld = zfp_field_3d(const_cast<float*>(src.data()), zfp_type_float, 16, 16, 16);
    zfp_stream* z = zfp_stream_open(nullptr);
    zfp_stream_set_rate(z, rate, zfp_type_float, 3, zfp_false);
    buf.resize(zfp_stream_maximum_size(z, fld));
    bitstream* s = stream_open(buf.data(), buf.size());
    zfp_stream_set_bit_stream(z, s);
    zfp_stream_rewind(z);
    zfp_compress(z, fld);
    zfp_stream_rewind(z);
    zfp_field* fo = zfp_field_3d(dst.data(), zfp_type_float, 16, 16, 16);
    zfp_decompress(z, fo);
    zfp_field_free(fo);
    stream_close(s);
    zfp_stream_close(z);
    zfp_field_free(fld);
}

void dump_raw(const std::filesystem::path& p, const void* data, size_t bytes) {
    std::ofstream o(p, std::ios::binary);
    o.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

} // namespace

int main(int argc, char** argv) {
    std::string dataset_path = "datasets/decode_eval/decode_eval_v1.bin";
    std::string weights_path, label = "variant", csv_path, dump_dir;
    int batch_threads = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--dataset") dataset_path = next();
        else if (a == "--weights") weights_path = next();
        else if (a == "--label") label = next();
        else if (a == "--csv") csv_path = next();
        else if (a == "--dump-dir") dump_dir = next();
        else if (a == "--batch-threads") batch_threads = std::max(1, std::stoi(next()));
        else throw std::runtime_error("unknown arg " + a);
    }
    if (weights_path.empty()) { std::cerr << "--weights required\n"; return 2; }

    auto fields = load_dataset(dataset_path);
    nn::UnrolledWeights weights = nn::UnrolledWeights::load_mmap(weights_path.c_str());
    nn::ConstrainedSolver solver(weights);

    const HyprDct3dProfile profs[] = {DCT3D_256B, DCT3D_512B, DCT3D_1024B};
    const char* ptag[] = {"256B", "512B", "1024B"};
    const double zrate[] = {0.5, 1.0, 2.0};

    nn::MemoryArena arena(32 * 1024 * 1024, 64);
    std::vector<nn::MemoryArena> t_arenas;
    for (int t = 0; t < batch_threads; ++t) t_arenas.emplace_back(8 * 1024 * 1024, 64);

    std::ostringstream csv;
    csv << "label,field,profile,codec,psnr_db,nrmse,mass_err,dec_us_mean,dec_us_p50,dec_us_p95,blocks,weights_bytes,steps,hidden\n";
    const size_t w_bytes = std::filesystem::file_size(weights_path);

    if (!dump_dir.empty()) std::filesystem::create_directories(dump_dir);

    for (const auto& f : fields) {
        for (size_t pi = 0; pi < 3; ++pi) {
            const auto& prof = profs[pi];
            const size_t M = prof.total_modes();
            const size_t pkt_b = prof.packet_bytes();
            nn::DCT3DOperator dct_enc(M, 1u), dct_dec(M + 1u, 0u);
            const size_t nb = f.n_blocks;

            std::vector<uint8_t> pkts(nb * pkt_b);
            std::vector<float> rec(nb * N), lin(nb * N), zfp(nb * N);
            std::vector<double> lat(nb, 0.0);

            for (size_t b = 0; b < nb; ++b) {
                std::span<const float> gt(f.gt.data() + b * N, N);
                hypr_dct3d_encode_field(gt, dct_enc, prof, std::span<uint8_t>(pkts.data() + b * pkt_b, pkt_b), arena);
                zfp_roundtrip(gt, zrate[pi], std::span<float>(zfp.data() + b * N, N));
            }

            // Linear A^+ y baseline (no network): x = mu + A^T y
            for (size_t b = 0; b < nb; ++b) {
                nn::ArenaScope sc(arena);
                auto y_full = arena.allocate_span<float>(M + 1u, 64);
                HyprDct3dHeader h{};
                y_full[0] = 0.0f;
                hypr_dct3d_unpack_bands(std::span<const uint8_t>(pkts.data() + b * pkt_b, pkt_b), y_full.subspan(1u, M), h);
                std::span<float> out(lin.data() + b * N, N);
                dct_dec.pinv(y_full, out, arena);
                for (size_t i = 0; i < N; ++i) out[i] += h.mu;
            }

            // Warmup + timed neural decode
            hypr_dct3d_decode_field(std::span<const uint8_t>(pkts.data(), pkt_b), dct_dec, solver,
                                    std::span<float>(rec.data(), N), arena);
            double total_wall = 0.0;
            if (batch_threads == 1) {
                for (size_t b = 0; b < nb; ++b) {
                    auto t0 = std::chrono::high_resolution_clock::now();
                    hypr_dct3d_decode_field(std::span<const uint8_t>(pkts.data() + b * pkt_b, pkt_b), dct_dec, solver,
                                            std::span<float>(rec.data() + b * N, N), arena);
                    auto t1 = std::chrono::high_resolution_clock::now();
                    lat[b] = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    total_wall += lat[b];
                }
            } else {
                auto t0 = std::chrono::high_resolution_clock::now();
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(batch_threads)
#endif
                for (size_t b = 0; b < nb; ++b) {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    hypr_dct3d_decode_field(std::span<const uint8_t>(pkts.data() + b * pkt_b, pkt_b), dct_dec, solver,
                                            std::span<float>(rec.data() + b * N, N), t_arenas[static_cast<size_t>(tid)]);
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                total_wall = std::chrono::duration<double, std::micro>(t1 - t0).count();
                const double per = total_wall / static_cast<double>(nb);
                std::fill(lat.begin(), lat.end(), per);
            }

            auto stats = [&](const std::vector<float>& r, const char* codec, bool timed) {
                double sq = 0.0, merr = 0.0;
                for (size_t b = 0; b < nb; ++b) {
                    double s_gt = 0.0, s_rc = 0.0;
                    for (size_t i = 0; i < N; ++i) {
                        const double d = static_cast<double>(r[b * N + i]) - static_cast<double>(f.gt[b * N + i]);
                        sq += d * d;
                        s_gt += f.gt[b * N + i];
                        s_rc += r[b * N + i];
                    }
                    merr += std::abs(s_rc - s_gt) / (static_cast<double>(N) * std::max(1e-12, static_cast<double>(f.range)));
                }
                const double nrmse = std::sqrt(sq / static_cast<double>(nb * N)) / std::max(1e-12, static_cast<double>(f.range));
                double mean = 0.0, p50 = 0.0, p95 = 0.0;
                if (timed) {
                    std::vector<double> s = lat;
                    std::sort(s.begin(), s.end());
                    for (double v : s) mean += v;
                    mean /= static_cast<double>(nb);
                    p50 = s[nb / 2];
                    p95 = s[std::min(nb - 1, static_cast<size_t>(0.95 * static_cast<double>(nb)))];
                }
                char line[512];
                std::snprintf(line, sizeof(line), "%s,%s,%s,%s,%.4f,%.6e,%.4e,%.2f,%.2f,%.2f,%zu,%zu,%u,%u\n",
                              label.c_str(), f.name.c_str(), ptag[pi], codec,
                              psnr_from(sq, nb * N, f.range), nrmse, merr / static_cast<double>(nb),
                              mean, p50, p95, nb, timed ? w_bytes : size_t{0},
                              timed ? static_cast<unsigned>(weights.num_blocks()) : 0u,
                              timed ? static_cast<unsigned>(weights.hidden_channels()) : 0u);
                csv << line;
            };
            stats(zfp, "zfp", false);
            stats(lin, "linear_pinv", false);
            stats(rec, "cnnw_v6", true);

            if (!dump_dir.empty()) {
                const auto base = std::filesystem::path(dump_dir) / (f.name + "_" + ptag[pi]);
                dump_raw(base.string() + "_gt.f32", f.gt.data(), f.gt.size() * sizeof(float));
                dump_raw(base.string() + "_packets.u8", pkts.data(), pkts.size());
                dump_raw(base.string() + "_zfp.f32", zfp.data(), zfp.size() * sizeof(float));
                dump_raw(base.string() + "_linear.f32", lin.data(), lin.size() * sizeof(float));
                dump_raw(base.string() + "_" + label + ".f32", rec.data(), rec.size() * sizeof(float));
            }
        }
    }

    for (const auto& ta : t_arenas) if (ta.used() != 0) { std::cerr << "[FAIL] arena leak\n"; return 1; }
    if (arena.used() != 0) { std::cerr << "[FAIL] arena leak\n"; return 1; }

    std::cout << csv.str();
    if (!csv_path.empty()) {
        std::ofstream o(csv_path);
        o << csv.str();
    }
    return 0;
}
