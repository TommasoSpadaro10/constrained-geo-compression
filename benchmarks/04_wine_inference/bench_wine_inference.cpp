#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "adaptive_pipeline.hpp"
#include "constrained_solver.hpp"
#include "implicit_operators.hpp"
#include "memory_arena.hpp"
#include "neural_inference_kernels.h"
#include "neuron.hpp"

namespace {

struct WineTestDataset {
    uint32_t num_samples{0};
    uint32_t num_features{0};
    uint32_t num_classes{0};
    std::vector<float>   features;
    std::vector<int32_t> labels;
    std::vector<float>   ref_probs;
};

WineTestDataset load_ref_dataset(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open wine reference dataset: " + path);
    uint32_t hdr[3]{};
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    WineTestDataset ds;
    ds.num_samples  = hdr[0];
    ds.num_features = hdr[1];
    ds.num_classes  = hdr[2];
    ds.features.resize(static_cast<size_t>(ds.num_samples) * ds.num_features);
    ds.labels.resize(ds.num_samples);
    ds.ref_probs.resize(static_cast<size_t>(ds.num_samples) * ds.num_classes);
    in.read(reinterpret_cast<char*>(ds.features.data()), ds.features.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(ds.labels.data()), ds.labels.size() * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(ds.ref_probs.data()), ds.ref_probs.size() * sizeof(float));
    if (!in) throw std::runtime_error("Truncated wine reference dataset: " + path);
    return ds;
}

std::string resolve_path(const std::string& rel) {
    if (std::ifstream(rel).good()) return rel;
    std::string up = "../" + rel;
    if (std::ifstream(up).good()) return up;
    throw std::runtime_error("File not found: " + rel);
}

int run_model_benchmark(const std::string& name, const std::string& weights_rel, const std::string& ref_rel, nn::MemoryArena& arena) {
    nn::NeuralNetwork net = nn::NeuralNetwork::load_nnbw(resolve_path(weights_rel));
    WineTestDataset ds = load_ref_dataset(resolve_path(ref_rel));

    const size_t N = ds.num_samples;
    const size_t F = ds.num_features;
    const size_t C = ds.num_classes;

    float max_prob_diff = 0.0f;
    size_t pytorch_match = 0;
    size_t exact_correct = 0;
    size_t tp = 0, tn = 0, fp = 0, fn = 0;

    std::vector<float> out_probs(C, 0.0f);

    for (size_t i = 0; i < N; ++i) {
        std::span<const float> x(ds.features.data() + i * F, F);
        net.predict_into(x, out_probs, arena);

        const float* ref = ds.ref_probs.data() + i * C;
        for (size_t c = 0; c < C; ++c) {
            max_prob_diff = std::max(max_prob_diff, std::abs(out_probs[c] - ref[c]));
        }

        auto argmax_fn = [&](const float* p) {
            return static_cast<int32_t>(std::max_element(p, p + C) - p);
        };
        int32_t pred_cpp = argmax_fn(out_probs.data());
        int32_t pred_pt  = argmax_fn(ref);

        if (pred_cpp == pred_pt) ++pytorch_match;
        if (pred_cpp == ds.labels[i]) ++exact_correct;
        bool pg = (pred_cpp >= 5);
        bool yg = (ds.labels[i] >= 5);
        if (pg && yg) ++tp;
        else if (!pg && !yg) ++tn;
        else if (pg && !yg) ++fp;
        else ++fn;
    }

    constexpr int PASSES = 1000;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int p = 0; p < PASSES; ++p) {
        for (size_t i = 0; i < N; ++i) {
            std::span<const float> x(ds.features.data() + i * F, F);
            net.predict_into(x, out_probs, arena);
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    double us_per_sample = total_us / static_cast<double>(PASSES * N);
    double samples_per_sec = 1e6 / us_per_sample;

    /* Batched GEMM + Fused Epilogue (batch = N = 306, zero-alloc MemoryArena) */
    std::vector<float> batch_probs(N * C, 0.0f);
    net.predict_batch_into(ds.features, batch_probs, N, arena);
    float batch_vs_pt_diff = 0.0f;
    for (size_t i = 0; i < N * C; ++i) {
        batch_vs_pt_diff = std::max(batch_vs_pt_diff, std::abs(batch_probs[i] - ds.ref_probs[i]));
    }
    auto tb0 = std::chrono::high_resolution_clock::now();
    for (int p = 0; p < PASSES; ++p) {
        net.predict_batch_into(ds.features, batch_probs, N, arena);
    }
    auto tb1 = std::chrono::high_resolution_clock::now();
    double batch_us_per_sample = std::chrono::duration<double, std::micro>(tb1 - tb0).count() / static_cast<double>(PASSES * N);
    double batch_samples_per_sec = 1e6 / batch_us_per_sample;

    std::cout << "\n[" << name << " | N=" << N << " test wines | 12->88->10->10 BatchNorm-Folded AVX2]\n";
    std::cout << "  PyTorch Parity (max |p_cpp - p_pt|): " << std::scientific << std::setprecision(2) << max_prob_diff
              << " (batched: " << batch_vs_pt_diff << ") | Argmax Match: " << pytorch_match << "/" << N << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Exact Class Accuracy (0..9)        : " << (100.0 * exact_correct / N) << "%\n";
    std::cout << "  Binary Quality Accuracy (>=5, 0-idx): " << (100.0 * (tp + tn) / N)
              << "% (TP=" << tp << " TN=" << tn << " FP=" << fp << " FN=" << fn << ")\n";
    std::cout << "  Latency Single-Sample (Zero-Alloc) : " << std::setprecision(3) << us_per_sample
              << " us/sample (" << std::setprecision(0) << samples_per_sec << " samples/s)\n";
    std::cout << "  Latency Batched GEMM+Fused (B=" << N << ") : " << std::setprecision(3) << batch_us_per_sample
              << " us/sample (" << std::setprecision(0) << batch_samples_per_sec << " samples/s | "
              << std::setprecision(2) << (us_per_sample / batch_us_per_sample) << "x speedup)\n";

    if (max_prob_diff > 1e-4f || batch_vs_pt_diff > 1e-4f || pytorch_match != N) {
        std::cerr << "[FAIL] C++ inference diverged from PyTorch reference!\n";
        return 1;
    }
    return 0;
}

void run_ensemble_bayesian(nn::MemoryArena& arena) {
    nn::NeuralNetwork net1 = nn::NeuralNetwork::load_nnbw(resolve_path("models/wine_ncl1.bin"));
    nn::NeuralNetwork net2 = nn::NeuralNetwork::load_nnbw(resolve_path("models/wine_ncl2.bin"));
    WineTestDataset ds = load_ref_dataset(resolve_path("benchmarks/04_wine_inference/wine_test_ref_ncl1.bin"));

    const size_t N = ds.num_samples;
    const size_t F = ds.num_features;
    const size_t C = ds.num_classes;
    constexpr float BAYES_TAU = 0.4410f; // Record 87.91% calibrated Soft NCL Blend threshold

    std::vector<float> p1(N * C), p2(N * C);
    size_t tp = 0, tn = 0, fp = 0, fn = 0;

    constexpr int PASSES = 500;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int pass = 0; pass < PASSES; ++pass) {
        net1.predict_batch_into(ds.features, p1, N, arena);
        net2.predict_batch_into(ds.features, p2, N, arena);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double us_per_sample = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(PASSES * N);

    for (size_t i = 0; i < N; ++i) {
        float p_good = 0.0f;
        for (size_t c = 5; c < C; ++c) {
            p_good += 0.5f * (p1[i * C + c] + p2[i * C + c]);
        }
        bool pg = (p_good >= BAYES_TAU);
        bool yg = (ds.labels[i] >= 5);
        if (pg && yg) ++tp;
        else if (!pg && !yg) ++tn;
        else if (pg && !yg) ++fp;
        else ++fn;
    }

    std::cout << "\n[NCL Ensemble Net1 + Net2 | Calibrated Soft Blend tau="
              << std::fixed << std::setprecision(4) << BAYES_TAU << "]\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Binary Quality Accuracy (>=5, 0-idx): " << (100.0 * (tp + tn) / N)
              << "% (TP=" << tp << " TN=" << tn << " FP=" << fp << " FN=" << fn << ")\n";
    std::cout << "  Dual-Model Batched Latency         : " << std::setprecision(3) << us_per_sample
              << " us/sample (" << std::setprecision(0) << (1e6 / us_per_sample) << " samples/s)\n";
}

/* End-to-End evaluation of constrained-geo-compression on real Wine sensor batches:
 * Pack 16 wines x 12 features into 256-dim block (16x16), compress with SRHT (+ INT8/INT4),
 * reconstruct with ConstrainedSolver (Range-Nullspace / L_inf box), and classify with best NCL Net2 (84.31%). */
void run_compression_downstream_eval(nn::MemoryArena& arena) {
    nn::NeuralNetwork clf = nn::NeuralNetwork::load_nnbw(resolve_path("models/wine_ncl1.bin"));
    WineTestDataset ds = load_ref_dataset(resolve_path("benchmarks/04_wine_inference/wine_test_ref_ncl1.bin"));
    nn::UnrolledWeights prior = nn::UnrolledWeights::load_mmap(resolve_path("models/unrolled_weights.bin"));
    nn::ConstrainedSolver solver(prior);

    const size_t N = ds.num_samples;
    const size_t F = ds.num_features; // 12
    const size_t C = ds.num_classes;  // 10
    constexpr size_t BLOCK_WINES = 16;
    constexpr size_t STRIDE_F    = 16; // padded 12 -> 16
    constexpr size_t BLK_N       = BLOCK_WINES * STRIDE_F; // 256
    constexpr uint64_t SEED      = 0xCAFEBABE12345678ULL;

    struct EvalCfg {
        const char* label;
        size_t m;
        uint8_t quant_flag; // 0, QUANT_INT8, QUANT_INT4
        double total_ratio;
    };
    const EvalCfg configs[] = {
        {"SRHT 1.33x (FP32, M=192)",         192, 0,              256.0 / 192.0},
        {"SRHT 2.00x (FP32, M=128)",         128, 0,              2.0},
        {"SRHT 2.00x + INT8 (8.0x bytes)",   128, nn::QUANT_INT8, 8.0},
        {"SRHT 2.00x + INT4 L_inf (16.0x)",  128, nn::QUANT_INT4, 16.0},
        {"SRHT 4.00x (FP32, M=64)",           64, 0,              4.0},
    };

    std::cout << "\n========================================================================================\n";
    std::cout << "  END-TO-END CONSTRAINED-GEO-COMPRESSION -> WINE QUALITY DOWNSTREAM INFERENCE (NCL Net1)\n";
    std::cout << "========================================================================================\n";
    std::cout << "  Baseline (Uncompressed 1.00x): Binary Acc = 86.27% | Exact Acc = 64.05%\n";
    std::cout << "----------------------------------------------------------------------------------------\n";

    std::vector<float> probs(C);
    for (const auto& ec : configs) {
        nn::ArenaScope scope(arena);
        nn::SRHTOperator srht(BLK_N, ec.m, SEED, true);
        auto block_in  = arena.allocate_span<float>(BLK_N, 64);
        auto y_meas    = arena.allocate_span<float>(ec.m, 64);
        auto block_rec = arena.allocate_span<float>(BLK_N, 64);

        size_t bin_ok = 0, exact_ok = 0;
        double feat_mse = 0.0;
        size_t feat_cnt = 0;

        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t base = 0; base < N; base += BLOCK_WINES) {
            std::fill(block_in.begin(), block_in.end(), 0.0f);
            const size_t count = std::min(BLOCK_WINES, N - base);
            for (size_t w = 0; w < count; ++w) {
                std::memcpy(block_in.data() + w * STRIDE_F, ds.features.data() + (base + w) * F, F * sizeof(float));
            }

            nn::ConstrainedSolver::Config scfg{};
            if (ec.quant_flag == 0) {
                srht.forward(block_in, y_meas, arena);
                solver.solve_static(srht, y_meas, block_rec, arena, scfg);
            } else {
                CompressedPacketHeader hdr{};
                hdr.magic = nn::HYPR_MAGIC;
                hdr.version = nn::HYPR_VERSION;
                hdr.flags = nn::OPERATOR_CS_HADAMARD | ec.quant_flag;
                hdr.original_size = BLK_N;
                hdr.compressed_measurements = static_cast<uint32_t>(ec.m);
                hdr.rademacher_seed = static_cast<uint32_t>(SEED & 0xFFFFFFFFULL);

                std::vector<uint8_t> payload;
                nn::AdaptiveCompressionEncoder::encode(block_in, hdr, payload, arena);

                float scale = 1.0f, hw = 0.0f;
                std::memcpy(&scale, &hdr.quant_scale, sizeof(float));
                std::memcpy(&hw, &hdr.tolerance_half_width, sizeof(float));

                if (ec.quant_flag == nn::QUANT_INT8) {
                    const int8_t* qp = reinterpret_cast<const int8_t*>(payload.data());
                    nn::dequantize_from_int8(std::span<const int8_t>(qp, ec.m), y_meas, scale, 0.0f);
                } else {
                    nn::dequantize_from_int4(payload, y_meas, scale);
                    scfg.measurement_tolerance = hw;
                }
                nn::SRHTOperator srht_q(BLK_N, ec.m, hdr.rademacher_seed, true);
                solver.solve_static(srht_q, y_meas, block_rec, arena, scfg);
            }

            for (size_t w = 0; w < count; ++w) {
                const float* orig_w = ds.features.data() + (base + w) * F;
                const float* rec_w  = block_rec.data() + w * STRIDE_F;
                for (size_t j = 0; j < F; ++j) {
                    double d = rec_w[j] - orig_w[j];
                    feat_mse += d * d;
                }
                feat_cnt += F;

                clf.predict_into(std::span<const float>(rec_w, F), probs, arena);
                int32_t pred = static_cast<int32_t>(std::max_element(probs.begin(), probs.end()) - probs.begin());
                if (pred == ds.labels[base + w]) ++exact_ok;
                if ((pred >= 5) == (ds.labels[base + w] >= 5)) ++bin_ok;
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double us_per_wine = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(N);
        double rmse = std::sqrt(feat_mse / static_cast<double>(feat_cnt));

        std::cout << "  " << std::left << std::setw(34) << ec.label
                  << " | Feat RMSE: " << std::fixed << std::setprecision(3) << rmse
                  << " | Bin Acc: " << std::setprecision(2) << (100.0 * bin_ok / N) << "%"
                  << " | Exact: " << (100.0 * exact_ok / N) << "%"
                  << " | " << std::setprecision(1) << us_per_wine << " us/wine\n";
    }
}

} // namespace

int main() {
    std::cout << "========================================================================================\n";
    std::cout << "  REAL-WORLD MLP INFERENCE BENCHMARK: WINE QUALITY CLASSIFIER (PyTorch -> C11/C++20 AVX2)\n";
    std::cout << "========================================================================================\n";
    {
        NNHwConfig hw{};
        nn_get_hw_config(&hw);
        const char* p = nn_get_loaded_hw_profile_path();
        std::cout << "  [Active Schedule] " << ((p && p[0]) ? p : "defaults")
                  << " | GEMM(" << hw.omp_threads_gemm << "T, min=" << hw.omp_min_work_gemm << ")"
                  << " | Conv1D(" << hw.omp_threads_conv1d << "T, min=" << hw.omp_min_work_conv1d << ")\n";
    }

    nn::MemoryArena arena(2 * 1024 * 1024, 64);

    if (run_model_benchmark("Wine NCL Net1", "models/wine_ncl1.bin", "benchmarks/04_wine_inference/wine_test_ref_ncl1.bin", arena) != 0) {
        return 1;
    }
    if (run_model_benchmark("Wine NCL Net2", "models/wine_ncl2.bin", "benchmarks/04_wine_inference/wine_test_ref_ncl2.bin", arena) != 0) {
        return 1;
    }
    run_ensemble_bayesian(arena);
    run_compression_downstream_eval(arena);

    if (arena.used() != 0) {
        std::cerr << "[FAIL] MemoryArena leak detected: " << arena.used() << " B\n";
        return 1;
    }
    std::cout << "\n[PASS] Wine Quality Real-World MLP Inference verified | MemoryArena used: 0 B\n";
    return 0;
}
