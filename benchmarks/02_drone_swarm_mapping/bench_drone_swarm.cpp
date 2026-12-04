#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <fstream>
#include <algorithm>

#include "memory_arena.hpp"
#include "implicit_operators.hpp"
#include "constrained_solver.hpp"
#include "space_filling_kernels.h"

namespace {

struct Drone {
    float x, y, z;
    float vx, vy, vz;
    float sensor_radius;
};

// Build a 3D environment occupancy map (dim^3 voxels in {0, 1}) with pillars & walls
void generate_3d_environment(std::span<float> world, size_t dim) {
    std::fill(world.begin(), world.end(), 0.0f);
    auto set_box = [&](size_t x0, size_t x1, size_t y0, size_t y1, size_t z0, size_t z1) {
        for (size_t z = z0; z < std::min(z1, dim); ++z)
            for (size_t y = y0; y < std::min(y1, dim); ++y)
                for (size_t x = x0; x < std::min(x1, dim); ++x)
                    world[z * dim * dim + y * dim + x] = 1.0f;
    };
    // Obstacle pillars & horizontal barrier
    set_box(3, 6, 3, 6, 0, 12);
    set_box(10, 13, 9, 13, 0, 14);
    set_box(5, 11, 11, 13, 4, 9);
    set_box(1, 3, 11, 14, 0, 8);
}

nn::UnrolledWeights load_best_weights() {
    const char* candidates[] = {
        "models/unrolled_weights.bin",
        "../models/unrolled_weights.bin",
        "weights/unrolled_weights.bin",
        "../weights/unrolled_weights.bin"
    };
    for (const char* p : candidates) {
        if (std::ifstream(p).good()) {
            return nn::UnrolledWeights::load_mmap(p);
        }
    }
    return nn::UnrolledWeights::make_random(3, 16, 3, 42, 0.1f);
}

double compute_l2_err(std::span<const float> a, std::span<const float> b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return std::sqrt(s);
}

struct SwarmMetrics {
    double psnr_db;
    double recall;
    double precision;
    double f1;
};

SwarmMetrics evaluate_occupancy(std::span<const float> gt, std::span<const float> rec, float thresh = 0.35f) {
    double mse = 0.0;
    size_t tp = 0, fp = 0, fn = 0;
    for (size_t i = 0; i < gt.size(); ++i) {
        double d = static_cast<double>(gt[i]) - static_cast<double>(rec[i]);
        mse += d * d;
        bool g = gt[i] >= thresh;
        bool r = rec[i] >= thresh;
        if (g && r) ++tp;
        else if (!g && r) ++fp;
        else if (g && !r) ++fn;
    }
    mse /= static_cast<double>(gt.size());
    double psnr = (mse < 1e-12) ? 99.0 : 20.0 * std::log10(1.0 / std::sqrt(mse));
    double prec = (tp + fp > 0) ? static_cast<double>(tp) / static_cast<double>(tp + fp) : 1.0;
    double rec_v = (tp + fn > 0) ? static_cast<double>(tp) / static_cast<double>(tp + fn) : 1.0;
    double f1 = (prec + rec_v > 0.0) ? (2.0 * prec * rec_v / (prec + rec_v)) : 0.0;
    return { psnr, rec_v, prec, f1 };
}

} // namespace

int main() {
    std::cout << "===================================================================================\n";
    std::cout << "  MILESTONE 5 - BENCHMARK 2: 3D DRONE SWARM MAPPING + LINEAR HOMOMORPHISM\n";
    std::cout << "===================================================================================\n";

    constexpr uint32_t BITS = 4;
    constexpr size_t DIM = 1u << BITS;        // 16x16x16 3D voxel grid
    constexpr size_t N   = DIM * DIM * DIM;   // 4096 voxels
    constexpr size_t M   = N / 4;             // 1024 measurements (4.0x radio compression)
    constexpr size_t K   = 8;                 // 8 autonomous drones
    constexpr size_t STEPS = 10;              // 10 kinematic simulation frames
    constexpr uint64_t SHARED_SEED = 0xCAFEBABE12345678ULL;

    nn::MemoryArena arena(32 * 1024 * 1024, 64);
    nn::SRHTOperator srht(N, M, SHARED_SEED, true);
    nn::UnrolledWeights weights = load_best_weights();
    nn::ConstrainedSolver solver(weights);

    std::vector<float> world(N, 0.0f);
    generate_3d_environment(world, DIM);

    // Initialize K drones distributed across the 3D arena
    std::vector<Drone> drones(K);
    for (size_t k = 0; k < K; ++k) {
        float angle = 2.0f * 3.14159265f * static_cast<float>(k) / static_cast<float>(K);
        drones[k] = {
            8.0f + 4.5f * std::cos(angle),
            8.0f + 4.5f * std::sin(angle),
            4.0f + 2.0f * static_cast<float>(k % 4),
            -0.6f * std::sin(angle),
             0.6f * std::cos(angle),
             (k % 2 == 0) ? 0.25f : -0.25f,
             6.5f
        };
    }

    auto run_scenario = [&](double packet_loss_prob, const char* label) {
        std::mt19937 rng(2026);
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        double total_decode_ms = 0.0;
        double max_homomorphism_err = 0.0;
        double max_hard_constraint_err = 0.0;
        double sum_psnr = 0.0, sum_f1 = 0.0, sum_recall = 0.0;
        size_t total_packets_sent = 0, total_packets_recv = 0;

        for (size_t step = 0; step < STEPS; ++step) {
            nn::ArenaScope scope(arena);

            auto y_sum_radio   = arena.allocate_span<float>(M, 64);
            auto x_sum_gt_3d   = arena.allocate_span<float>(N, 64);
            auto x_sum_gt_1d   = arena.allocate_span<float>(N, 64);
            auto y_direct_gt   = arena.allocate_span<float>(M, 64);
            auto local_3d      = arena.allocate_span<float>(N, 64);
            auto local_1d      = arena.allocate_span<float>(N, 64);
            auto y_local       = arena.allocate_span<float>(M, 64);
            auto x_hat_1d      = arena.allocate_span<float>(N, 64);
            auto x_hat_3d      = arena.allocate_span<float>(N, 64);
            auto Ax_hat        = arena.allocate_span<float>(M, 64);

            std::fill(y_sum_radio.begin(), y_sum_radio.end(), 0.0f);
            std::fill(x_sum_gt_3d.begin(), x_sum_gt_3d.end(), 0.0f);

            // Partition voxel observations by nearest drone (disjoint coverage -> sum(X_i) stays in [0, 1])
            for (size_t k = 0; k < K; ++k) {
                ++total_packets_sent;
                bool dropped = (uni(rng) < packet_loss_prob);

                // Update drone kinematics with bouncing bounds
                auto& d = drones[k];
                d.x = std::clamp(d.x + d.vx, 1.0f, static_cast<float>(DIM - 2));
                d.y = std::clamp(d.y + d.vy, 1.0f, static_cast<float>(DIM - 2));
                d.z = std::clamp(d.z + d.vz, 1.0f, static_cast<float>(DIM - 2));
                if (d.x <= 1.0f || d.x >= DIM - 2) d.vx = -d.vx;
                if (d.y <= 1.0f || d.y >= DIM - 2) d.vy = -d.vy;
                if (d.z <= 1.0f || d.z >= DIM - 2) d.vz = -d.vz;

                if (dropped) continue;
                ++total_packets_recv;

                // Local 3D sensor observation for drone k (Voronoi partition within sensor radius)
                std::fill(local_3d.begin(), local_3d.end(), 0.0f);
                const float r2 = d.sensor_radius * d.sensor_radius;
                for (size_t z = 0; z < DIM; ++z) {
                    for (size_t y = 0; y < DIM; ++y) {
                        for (size_t x = 0; x < DIM; ++x) {
                            const size_t idx = z * DIM * DIM + y * DIM + x;
                            if (world[idx] <= 0.0f) continue;
                            float dx = static_cast<float>(x) - d.x;
                            float dy = static_cast<float>(y) - d.y;
                            float dz = static_cast<float>(z) - d.z;
                            float dist2 = dx * dx + dy * dy + dz * dz;
                            if (dist2 <= r2) {
                                // Assign voxel to drone k only if k is the closest drone
                                bool nearest = true;
                                for (size_t j = 0; j < K; ++j) {
                                    if (j == k) continue;
                                    float jx = static_cast<float>(x) - drones[j].x;
                                    float jy = static_cast<float>(y) - drones[j].y;
                                    float jz = static_cast<float>(z) - drones[j].z;
                                    if (jx * jx + jy * jy + jz * jz < dist2) {
                                        nearest = false;
                                        break;
                                    }
                                }
                                if (nearest) {
                                    local_3d[idx] = world[idx];
                                    x_sum_gt_3d[idx] += world[idx];
                                }
                            }
                        }
                    }
                }

                // On-board drone encoder: AVX2 4x4x4 Tiled Hilbert Fold + SRHT compression
                hilbert3d_fold_tiled_avx2(local_3d.data(), local_1d.data(), BITS);
                srht.forward(local_1d, y_local, arena);

                // Radio channel homomorphic superposition: y_global = sum_i (A * X_i)
                for (size_t m_idx = 0; m_idx < M; ++m_idx) {
                    y_sum_radio[m_idx] += y_local[m_idx];
                }
            }

            // Verify linear homomorphism: || sum_i (A X_i) - A (sum_i X_i) ||_2
            hilbert3d_fold_tiled_avx2(x_sum_gt_3d.data(), x_sum_gt_1d.data(), BITS);
            srht.forward(x_sum_gt_1d, y_direct_gt, arena);
            max_homomorphism_err = std::max(max_homomorphism_err, compute_l2_err(y_sum_radio, y_direct_gt));

            // Base-station real-time decoder: ConstrainedSolver + Safety Box [0, 1] + Hilbert Unfold
            nn::ConstrainedSolver::Config cfg{};
            cfg.use_box_constraint = true;
            cfg.box_min = 0.0f;
            cfg.box_max = 1.0f;
            cfg.enforce_final_nullspace = true;

            auto t0 = std::chrono::high_resolution_clock::now();
            solver.solve(srht, y_sum_radio, x_hat_1d, arena, cfg);
            hilbert3d_unfold_tiled_avx2(x_hat_1d.data(), x_hat_3d.data(), BITS);
            auto t1 = std::chrono::high_resolution_clock::now();
            total_decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

            srht.forward(x_hat_1d, Ax_hat, arena);
            max_hard_constraint_err = std::max(max_hard_constraint_err, compute_l2_err(Ax_hat, y_sum_radio));

            // Clamp final displayed occupancy to [0, 1] for safety evaluation
            for (float& v : x_hat_3d) v = std::clamp(v, 0.0f, 1.0f);
            auto m = evaluate_occupancy(x_sum_gt_3d, x_hat_3d);
            sum_psnr += m.psnr_db;
            sum_f1 += m.f1;
            sum_recall += m.recall;
        }

        const double avg_ms = total_decode_ms / static_cast<double>(STEPS);
        std::cout << "\n[" << label << " | Packets: " << total_packets_recv << "/" << total_packets_sent
                  << " | 4.0x radio compression]\n";
        std::cout << "  Homomorphism ||sum(AX_i) - A(sum X_i)||_2 : " << std::scientific << std::setprecision(2) << max_homomorphism_err << "\n";
        std::cout << "  Hard Constraint ||A x_hat - y_sum||_2     : " << max_hard_constraint_err << "\n";
        std::cout << "  Avg Global Decode Latency                 : " << std::fixed << std::setprecision(3) << avg_ms
                  << " ms (" << std::setprecision(1) << (1000.0 / avg_ms) << " FPS)\n";
        std::cout << "  Occupancy Quality (Observed Map)          : PSNR=" << std::setprecision(2) << (sum_psnr / STEPS)
                  << " dB | Obstacle Recall=" << std::setprecision(3) << (sum_recall / STEPS)
                  << " | F1=" << (sum_f1 / STEPS) << "\n";

        if (max_homomorphism_err > 1e-4 || max_hard_constraint_err > 1e-4) {
            std::cerr << "[FAIL] Homomorphism or Hard Constraint error exceeded threshold!\n";
            std::exit(1);
        }
    };

    run_scenario(0.00, "Scenario 1: Ideal Radio Channel (0% Packet Loss)");
    run_scenario(0.20, "Scenario 2: Lossy Radio Channel (20% Packet Loss)");

    if (arena.used() != 0) {
        std::cerr << "[FAIL] MemoryArena leak detected: " << arena.used() << " B\n";
        return 1;
    }
    std::cout << "\n[PASS] Benchmark 2 (3D Drone Swarm Homomorphic Fusion) completed | MemoryArena used: 0 B\n";
    return 0;
}
