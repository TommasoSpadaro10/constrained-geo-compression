#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <chrono>
#include <string>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "memory_arena.hpp"
#include "space_filling_kernels.h"
#include "implicit_operators_kernels.h"
#include "implicit_operators.hpp"
#include "neural_inference_kernels.h"

namespace {

struct RooflineEntry {
    std::string name;
    double flops_per_call;
    double bytes_per_call;
    double avg_sec;
};

struct MultiCoreEntry {
    std::string name;
    double gflops_1t;
    double gflops_default_omp;
    double gflops_tuned;
};

double measure_dram_bandwidth_gbs(nn::MemoryArena& arena) {
    nn::ArenaScope scope(arena);
    constexpr size_t N = 4 * 1024 * 1024;
    auto a = arena.allocate_span<float>(N, 64);
    auto b = arena.allocate_span<float>(N, 64);
    auto c = arena.allocate_span<float>(N, 64);
    std::fill(a.begin(), a.end(), 1.0f);
    std::fill(b.begin(), b.end(), 2.0f);
    std::fill(c.begin(), c.end(), 0.5f);
    const __m256 vs = _mm256_set1_ps(3.0f);

    for (size_t i = 0; i < N; i += 8) {
        _mm256_stream_ps(&a[i], _mm256_fmadd_ps(vs, _mm256_load_ps(&b[i]), _mm256_load_ps(&c[i])));
    }
    _mm_sfence();

    constexpr int ITERS = 12;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (size_t i = 0; i < N; i += 8) {
            _mm256_stream_ps(&a[i], _mm256_fmadd_ps(vs, _mm256_load_ps(&b[i]), _mm256_load_ps(&c[i])));
        }
        _mm_sfence();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double bytes = 3.0 * static_cast<double>(N) * sizeof(float) * ITERS;
    return (bytes / 1e9) / sec;
}

double run_avx2_fma_burn(size_t iters) {
    __m256 r0 = _mm256_set1_ps(1.01f), r1 = _mm256_set1_ps(1.02f);
    __m256 r2 = _mm256_set1_ps(1.03f), r3 = _mm256_set1_ps(1.04f);
    __m256 r4 = _mm256_set1_ps(1.05f), r5 = _mm256_set1_ps(1.06f);
    __m256 r6 = _mm256_set1_ps(1.07f), r7 = _mm256_set1_ps(1.08f);
    const __m256 a = _mm256_set1_ps(0.999999f);
    const __m256 b = _mm256_set1_ps(0.000001f);

    for (size_t i = 0; i < iters; ++i) {
        r0 = _mm256_fmadd_ps(r0, a, b);
        r1 = _mm256_fmadd_ps(r1, a, b);
        r2 = _mm256_fmadd_ps(r2, a, b);
        r3 = _mm256_fmadd_ps(r3, a, b);
        r4 = _mm256_fmadd_ps(r4, a, b);
        r5 = _mm256_fmadd_ps(r5, a, b);
        r6 = _mm256_fmadd_ps(r6, a, b);
        r7 = _mm256_fmadd_ps(r7, a, b);
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(r0, r1), _mm256_add_ps(r2, r3));
    sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_add_ps(r4, r5), _mm256_add_ps(r6, r7)));
    volatile float sink = _mm_cvtss_f32(_mm256_castps256_ps128(sum));
    (void)sink;
    return static_cast<double>(iters) * 8.0 * 16.0;
}

double measure_peak_avx2_gflops() {
    constexpr size_t ITERS = 10000000ULL;
    (void)run_avx2_fma_burn(ITERS / 10);
    auto t0 = std::chrono::high_resolution_clock::now();
    double flops = run_avx2_fma_burn(ITERS);
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    return (flops / 1e9) / sec;
}

double measure_multicore_peak_avx2_gflops(int threads) {
#ifdef _OPENMP
    const int nt = (threads > 0) ? threads : omp_get_max_threads();
    constexpr size_t ITERS = 12000000ULL;
    #pragma omp parallel num_threads(nt)
    {
        (void)run_avx2_fma_burn(ITERS / 10);
    }
    double total_flops = 0.0;
    auto t0 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel num_threads(nt) reduction(+:total_flops)
    {
        total_flops += run_avx2_fma_burn(ITERS);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    return (total_flops / 1e9) / sec;
#else
    (void)threads;
    return measure_peak_avx2_gflops();
#endif
}

template <typename Fn>
double bench_gflops_with_cfg(const NNHwConfig& cfg, double flops_per_call, int warmup, int reps, Fn&& fn) {
    nn_set_hw_config(&cfg);
    for (int w = 0; w < warmup; ++w) fn();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < reps; ++r) fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    double avg_sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
    return (flops_per_call / 1e9) / avg_sec;
}

} // namespace

int main() {
    std::cout << "=====================================================================================================\n";
    std::cout << "  QA HARDWARE & ROOFLINE MODEL PROFILER (Single-Core 1T & Multi-Core GP-UCB Auto-Tuned Schedule)\n";
    std::cout << "=====================================================================================================\n";

    NNHwConfig tuned_cfg{};
    nn_get_hw_config(&tuned_cfg);
    const char* profile_path = nn_get_loaded_hw_profile_path();
    const bool has_profile = (profile_path != nullptr && profile_path[0] != '\0');

    int max_omp_threads = 1;
#ifdef _OPENMP
    max_omp_threads = omp_get_max_threads();
#endif

    nn::MemoryArena arena(96 * 1024 * 1024, 64);
    const double dram_bw_gbs    = measure_dram_bandwidth_gbs(arena);
    const double peak_gflops    = measure_peak_avx2_gflops();
    const double peak_mt_gflops = measure_multicore_peak_avx2_gflops(max_omp_threads);
    const double ridge_ai       = peak_gflops / dram_bw_gbs;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  [Hardware Profile ] Source : " << (has_profile ? profile_path : "built-in static defaults") << "\n";
    std::cout << "  [Active Schedule  ] Threads(GEMM=" << tuned_cfg.omp_threads_gemm
              << ", Conv1D=" << tuned_cfg.omp_threads_conv1d
              << ", Conv2D=" << tuned_cfg.omp_threads_conv2d << ")"
              << " | MinWork(" << tuned_cfg.omp_min_work_gemm
              << ", " << tuned_cfg.omp_min_work_conv1d
              << ", " << tuned_cfg.omp_min_work_conv2d << ")\n";
    std::cout << "  [Hardware Ceilings] Sustained DRAM Bandwidth : " << dram_bw_gbs << " GB/s\n";
    std::cout << "  [Hardware Ceilings] Single-Core AVX2 FMA Peak: " << peak_gflops << " GFLOP/s\n";
    std::cout << "  [Hardware Ceilings] Multi-Core AVX2 Peak (" << max_omp_threads << "T): " << peak_mt_gflops << " GFLOP/s\n";
    std::cout << "  [Hardware Ceilings] 1T Roofline Ridge Point  : " << ridge_ai << " FLOP/Byte\n\n";

    /* Pin to 1 thread for physically rigorous Single-Core (1T) Roofline efficiency table */
    const NNHwConfig single_thread_cfg{1, 1, 1, 262144u, 262144u, 262144u};
    const NNHwConfig default_omp_cfg{0, 0, 0, 262144u, 262144u, 262144u};
    nn_set_hw_config(&single_thread_cfg);

    std::vector<RooflineEntry> entries;
    std::vector<MultiCoreEntry> mc_entries;

    {
        nn::ArenaScope s(arena);
        constexpr size_t N = 262144;
        auto src = arena.allocate_span<float>(N, 64);
        auto dst = arena.allocate_span<float>(N, 64);
        std::fill(src.begin(), src.end(), 1.0f);
        constexpr int R = 200;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < R; ++r) stream_copy_avx2(src.data(), dst.data(), N);
        auto t1 = std::chrono::high_resolution_clock::now();
        entries.push_back({"stream_copy_avx2", 0.0, 2.0 * N * 4.0, std::chrono::duration<double>(t1 - t0).count() / R});
    }
    {
        nn::ArenaScope s(arena);
        constexpr uint32_t BITS = 5;
        constexpr size_t N = 32 * 32 * 32;
        auto in = arena.allocate_span<float>(N, 64);
        auto out = arena.allocate_span<float>(N, 64);
        std::fill(in.begin(), in.end(), 1.0f);
        constexpr int R = 300;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < R; ++r) hilbert3d_fold_tiled_avx2(in.data(), out.data(), BITS);
        auto t1 = std::chrono::high_resolution_clock::now();
        entries.push_back({"hilbert3d_fold_tiled_avx2", 0.0, 2.0 * N * 4.0, std::chrono::duration<double>(t1 - t0).count() / R});
    }
    {
        nn::ArenaScope s(arena);
        constexpr size_t N = 65536;
        auto buf = arena.allocate_span<float>(N, 64);
        std::fill(buf.begin(), buf.end(), 0.5f);
        constexpr int R = 200;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < R; ++r) fwht_inplace_radix8_avx2(buf.data(), N);
        auto t1 = std::chrono::high_resolution_clock::now();
        entries.push_back({"fwht_radix8_avx2 (64K)", N * 16.0 + N, 2.0 * N * 4.0, std::chrono::duration<double>(t1 - t0).count() / R});
    }
    {
        nn::ArenaScope s(arena);
        constexpr size_t N = 65536, M = 16384;
        auto xr = arena.allocate_span<float>(N, 64);
        auto fy = arena.allocate_span<float>(N, 64);
        auto xo = arena.allocate_span<float>(N, 64);
        auto sc = arena.allocate_span<float>(N, 64);
        std::fill(xr.begin(), xr.end(), 0.2f);
        std::fill(fy.begin(), fy.end(), 0.8f);
        constexpr int R = 100;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < R; ++r) srht_nullspace_fused_avx2(xr.data(), fy.data(), xo.data(), N, M, 0x12345678ULL, sc.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        entries.push_back({"srht_nullspace_fused_avx2", 2.0 * N * 16.0 + 4.0 * N, 3.0 * N * 4.0, std::chrono::duration<double>(t1 - t0).count() / R});
    }
    {
        nn::ArenaScope s(arena);
        constexpr size_t IC = 16, OC = 16, K = 3, L = 4096;
        auto x = arena.allocate_span<float>(IC * L, 64);
        auto w = arena.allocate_span<float>(OC * IC * K, 64);
        auto b = arena.allocate_span<float>(OC, 64);
        auto y = arena.allocate_span<float>(OC * L, 64);
        std::fill(x.begin(), x.end(), 0.5f);
        std::fill(w.begin(), w.end(), 0.1f);
        std::fill(b.begin(), b.end(), 0.0f);
        constexpr int R = 100;
        nn_set_hw_config(&single_thread_cfg);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < R; ++r) conv1d_forward_avx2(x.data(), w.data(), b.data(), y.data(), IC, OC, K, L);
        auto t1 = std::chrono::high_resolution_clock::now();
        double flops = 2.0 * OC * IC * K * L;
        double bytes = (IC * L + OC * L + OC * IC * K) * 4.0;
        double avg_1t = std::chrono::duration<double>(t1 - t0).count() / R;
        entries.push_back({"conv1d_forward_avx2 (16x16)", flops, bytes, avg_1t});

        auto fn = [&]() { conv1d_forward_avx2(x.data(), w.data(), b.data(), y.data(), IC, OC, K, L); };
        double gf_def = bench_gflops_with_cfg(default_omp_cfg, flops, 5, 80, fn);
        double gf_tun = bench_gflops_with_cfg(tuned_cfg, flops, 5, 80, fn);
        mc_entries.push_back({"conv1d_forward_avx2 (16x16)", (flops / 1e9) / avg_1t, gf_def, gf_tun});
        nn_set_hw_config(&single_thread_cfg);
    }
    {
        nn::ArenaScope s(arena);
        constexpr size_t IC = 12, OC = 12, K = 3, H = 64, W = 64;
        auto x = arena.allocate_span<float>(IC * H * W, 64);
        auto w = arena.allocate_span<float>(OC * IC * K * K, 64);
        auto b = arena.allocate_span<float>(OC, 64);
        auto y = arena.allocate_span<float>(OC * H * W, 64);
        std::fill(x.begin(), x.end(), 0.5f);
        std::fill(w.begin(), w.end(), 0.1f);
        std::fill(b.begin(), b.end(), 0.0f);
        constexpr int R = 60;
        nn_set_hw_config(&single_thread_cfg);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < R; ++r) conv2d_forward_avx2(x.data(), w.data(), b.data(), y.data(), IC, OC, K, K, H, W);
        auto t1 = std::chrono::high_resolution_clock::now();
        double flops = 2.0 * OC * IC * K * K * H * W;
        double bytes = (IC * H * W + OC * H * W + OC * IC * K * K) * 4.0;
        double avg_1t = std::chrono::duration<double>(t1 - t0).count() / R;
        entries.push_back({"conv2d_forward_avx2 (12x12)", flops, bytes, avg_1t});

        auto fn = [&]() { conv2d_forward_avx2(x.data(), w.data(), b.data(), y.data(), IC, OC, K, K, H, W); };
        double gf_def = bench_gflops_with_cfg(default_omp_cfg, flops, 5, 50, fn);
        double gf_tun = bench_gflops_with_cfg(tuned_cfg, flops, 5, 50, fn);
        mc_entries.push_back({"conv2d_forward_avx2 (12x12)", (flops / 1e9) / avg_1t, gf_def, gf_tun});
        nn_set_hw_config(&single_thread_cfg);
    }
    {
        nn::ArenaScope s(arena);
        constexpr size_t B = 64, IN = 128, OUT = 128;
        auto x = arena.allocate_span<float>(B * IN, 64);
        auto w = arena.allocate_span<float>(OUT * IN, 64);
        auto b = arena.allocate_span<float>(OUT, 64);
        auto y = arena.allocate_span<float>(B * OUT, 64);
        std::fill(x.begin(), x.end(), 0.5f);
        std::fill(w.begin(), w.end(), 0.1f);
        std::fill(b.begin(), b.end(), 0.0f);
        constexpr int R = 200;
        nn_set_hw_config(&single_thread_cfg);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < R; ++r) {
            linear_batch_forward_fused_avx2(x.data(), w.data(), b.data(), y.data(), B, IN, OUT, NN_ACT_RELU, 0.0f);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double flops = 2.0 * B * IN * OUT + B * OUT;
        double bytes = (B * IN + OUT * IN + OUT + B * OUT) * 4.0;
        double avg_1t = std::chrono::duration<double>(t1 - t0).count() / R;
        entries.push_back({"linear_batch_fused (64x128)", flops, bytes, avg_1t});

        auto fn = [&]() {
            linear_batch_forward_fused_avx2(x.data(), w.data(), b.data(), y.data(), B, IN, OUT, NN_ACT_RELU, 0.0f);
        };
        double gf_def = bench_gflops_with_cfg(default_omp_cfg, flops, 10, 150, fn);
        double gf_tun = bench_gflops_with_cfg(tuned_cfg, flops, 10, 150, fn);
        mc_entries.push_back({"linear_batch_fused (64x128)", (flops / 1e9) / avg_1t, gf_def, gf_tun});
        nn_set_hw_config(&single_thread_cfg);
    }
    {
        nn::ArenaScope s(arena);
        constexpr size_t B = 128, IN = 256, OUT = 256;
        auto x = arena.allocate_span<float>(B * IN, 64);
        auto w = arena.allocate_span<float>(OUT * IN, 64);
        auto b = arena.allocate_span<float>(OUT, 64);
        auto y = arena.allocate_span<float>(B * OUT, 64);
        std::fill(x.begin(), x.end(), 0.5f);
        std::fill(w.begin(), w.end(), 0.1f);
        std::fill(b.begin(), b.end(), 0.0f);
        double flops = 2.0 * B * IN * OUT + B * OUT;
        auto fn = [&]() {
            linear_batch_forward_fused_avx2(x.data(), w.data(), b.data(), y.data(), B, IN, OUT, NN_ACT_RELU, 0.0f);
        };
        double gf_1t  = bench_gflops_with_cfg(single_thread_cfg, flops, 5, 40, fn);
        double gf_def = bench_gflops_with_cfg(default_omp_cfg, flops, 5, 40, fn);
        double gf_tun = bench_gflops_with_cfg(tuned_cfg, flops, 5, 40, fn);
        mc_entries.push_back({"linear_batch_fused (128x256)", gf_1t, gf_def, gf_tun});
    }

    nn_set_hw_config(&tuned_cfg);

    std::cout << "  [1] SINGLE-CORE (1T) ARCHITECTURAL ROOFLINE\n";
    std::cout << std::left << std::setw(30) << "Kernel (1T)"
              << std::right << std::setw(12) << "AI (FLOP/B)"
              << std::setw(14) << "1T GFLOP/s"
              << std::setw(14) << "Eff. GB/s"
              << std::setw(18) << "Regime"
              << std::setw(12) << "% 1T Ceil\n";
    std::cout << "-----------------------------------------------------------------------------------------------------\n";

    for (const auto& e : entries) {
        double ai = (e.bytes_per_call > 0.0) ? (e.flops_per_call / e.bytes_per_call) : 0.0;
        double gflops = (e.flops_per_call / 1e9) / e.avg_sec;
        double gbs    = (e.bytes_per_call / 1e9) / e.avg_sec;
        bool compute_bound = (ai >= ridge_ai);
        double ceiling = compute_bound ? peak_gflops : (ai * dram_bw_gbs);
        double pct = (ai > 0.0)
            ? (100.0 * gflops / (ceiling + 1e-9))
            : (100.0 * gbs / (dram_bw_gbs + 1e-9));
        const bool cached_exceeds_dram = (!compute_bound && pct > 100.0);

        std::cout << std::left << std::setw(30) << e.name
                  << std::right << std::setw(12) << ai
                  << std::setw(14) << gflops
                  << std::setw(14) << gbs
                  << std::setw(18) << (compute_bound ? "Compute-Bound" : "Memory-Bound")
                  << std::setw(11) << pct << "%"
                  << (cached_exceeds_dram ? " (L2/L3 cached)" : "") << "\n";
    }

    std::cout << "\n  [2] MULTI-CORE OPENMP COMPUTE SCALING (GP-UCB hw_profile.json vs 1T & Default OpenMP)\n";
    std::cout << std::left << std::setw(30) << "Kernel (Multi-Core)"
              << std::right << std::setw(14) << "1T GFLOP/s"
              << std::setw(16) << "Def OMP GFLOP/s"
              << std::setw(16) << "Tuned GFLOP/s"
              << std::setw(12) << "vs 1T"
              << std::setw(13) << "% MT Ceil\n";
    std::cout << "-----------------------------------------------------------------------------------------------------\n";

    for (const auto& m : mc_entries) {
        double speedup = m.gflops_tuned / (m.gflops_1t + 1e-9);
        double mt_pct  = 100.0 * m.gflops_tuned / (peak_mt_gflops + 1e-9);
        std::cout << std::left << std::setw(30) << m.name
                  << std::right << std::setw(14) << m.gflops_1t
                  << std::setw(16) << m.gflops_default_omp
                  << std::setw(16) << m.gflops_tuned
                  << std::setw(11) << speedup << "x"
                  << std::setw(11) << mt_pct << "%\n";
    }
    std::cout << "=====================================================================================================\n";

    if (arena.used() != 0) return 1;
    std::cout << "[PASS] Roofline Profiler completed | MemoryArena used: 0 B\n";
    return 0;
}
