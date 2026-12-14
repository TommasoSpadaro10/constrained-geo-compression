#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "memory_arena.hpp"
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

    std::cout << "\n[" << name << " | N=" << N << " test wines | 12->88->10->10 BatchNorm-Folded AVX2]\n";
    std::cout << "  PyTorch Parity (max |p_cpp - p_pt|): " << std::scientific << std::setprecision(2) << max_prob_diff
              << " | Argmax Match: " << pytorch_match << "/" << N << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Exact Class Accuracy (0..9)        : " << (100.0 * exact_correct / N) << "%\n";
    std::cout << "  Binary Quality Accuracy (>=5, 0-idx): " << (100.0 * (tp + tn) / N)
              << "% (TP=" << tp << " TN=" << tn << " FP=" << fp << " FN=" << fn << ")\n";
    std::cout << "  Inference Latency (Zero-Alloc)     : " << std::setprecision(3) << us_per_sample
              << " us/sample (" << std::setprecision(0) << samples_per_sec << " samples/s)\n";

    if (max_prob_diff > 1e-4f || pytorch_match != N) {
        std::cerr << "[FAIL] C++ inference diverged from PyTorch reference!\n";
        return 1;
    }
    return 0;
}

void run_ensemble_bayesian(nn::MemoryArena& arena) {
    nn::NeuralNetwork netC = nn::NeuralNetwork::load_nnbw(resolve_path("models/wine_best_ModelC.bin"));
    nn::NeuralNetwork netD = nn::NeuralNetwork::load_nnbw(resolve_path("models/wine_best_ModelD.bin"));
    WineTestDataset ds = load_ref_dataset(resolve_path("benchmarks/04_wine_inference/wine_test_ref_ModelC.bin"));

    const size_t N = ds.num_samples;
    const size_t F = ds.num_features;
    const size_t C = ds.num_classes;
    constexpr float BAYES_TAU = 0.3810f; // p* = 12.0 / (12.0 + 19.5)

    std::vector<float> pC(C), pD(C);
    size_t tp = 0, tn = 0, fp = 0, fn = 0;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < N; ++i) {
        std::span<const float> x(ds.features.data() + i * F, F);
        netC.predict_into(x, pC, arena);
        netD.predict_into(x, pD, arena);

        float p_good = 0.0f;
        for (size_t c = 5; c < C; ++c) {
            p_good += 0.5f * (pC[c] + pD[c]);
        }
        bool pg = (p_good >= BAYES_TAU);
        bool yg = (ds.labels[i] >= 5);
        if (pg && yg) ++tp;
        else if (!pg && !yg) ++tn;
        else if (pg && !yg) ++fp;
        else ++fn;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double us_per_sample = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(N);

    std::cout << "\n[Ensemble ModelC + ModelD | Bayesian Risk Threshold tau=" << BAYES_TAU << "]\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Binary Quality Accuracy (>=5, 0-idx): " << (100.0 * (tp + tn) / N)
              << "% (TP=" << tp << " TN=" << tn << " FP=" << fp << " FN=" << fn << ")\n";
    std::cout << "  Dual-Model Latency (Zero-Alloc)    : " << std::setprecision(3) << us_per_sample << " us/sample\n";
}

} // namespace

int main() {
    std::cout << "========================================================================================\n";
    std::cout << "  REAL-WORLD MLP INFERENCE BENCHMARK: WINE QUALITY CLASSIFIER (PyTorch -> C11/C++20 AVX2)\n";
    std::cout << "========================================================================================\n";

    nn::MemoryArena arena(1024 * 1024, 64);

    if (run_model_benchmark("Wine best_ModelC", "models/wine_best_ModelC.bin", "benchmarks/04_wine_inference/wine_test_ref_ModelC.bin", arena) != 0) {
        return 1;
    }
    if (run_model_benchmark("Wine best_ModelD", "models/wine_best_ModelD.bin", "benchmarks/04_wine_inference/wine_test_ref_ModelD.bin", arena) != 0) {
        return 1;
    }
    if (run_model_benchmark("Wine model_0.1.0", "models/wine_model_0_1_0.bin", "benchmarks/04_wine_inference/wine_test_ref_0_1_0.bin", arena) != 0) {
        return 1;
    }
    run_ensemble_bayesian(arena);

    if (arena.used() != 0) {
        std::cerr << "[FAIL] MemoryArena leak detected: " << arena.used() << " B\n";
        return 1;
    }
    std::cout << "\n[PASS] Wine Quality Real-World MLP Inference verified | MemoryArena used: 0 B\n";
    return 0;
}
