#!/usr/bin/env python3
"""
Bayesian Hardware Auto-Tuner (Gaussian Process + UCB) for constrained-geo-compression.

Calibrates OpenMP thread counts and minimum work thresholds directly against the
compiled C11/AVX2/FMA shared library (build/libnn_kernels_shared.so) using ctypes,
requiring only NumPy (zero external ML dependencies).
"""

import ctypes
import json
import os
import platform
import time
from pathlib import Path
import numpy as np


class NNHwConfig(ctypes.Structure):
    _fields_ = [
        ("omp_threads_gemm", ctypes.c_int),
        ("omp_threads_conv1d", ctypes.c_int),
        ("omp_threads_conv2d", ctypes.c_int),
        ("omp_min_work_gemm", ctypes.c_size_t),
        ("omp_min_work_conv1d", ctypes.c_size_t),
        ("omp_min_work_conv2d", ctypes.c_size_t),
    ]


def load_kernel_lib(root: Path) -> ctypes.CDLL:
    lib_path = root / "build" / "libnn_kernels_shared.so"
    if not lib_path.exists():
        raise FileNotFoundError(f"Shared library not found: {lib_path}. Build the project first.")
    lib = ctypes.CDLL(str(lib_path))

    lib.nn_set_hw_config.argtypes = [ctypes.POINTER(NNHwConfig)]
    lib.nn_set_hw_config.restype = None
    lib.nn_get_hw_config.argtypes = [ctypes.POINTER(NNHwConfig)]
    lib.nn_get_hw_config.restype = None

    f_ptr = ctypes.POINTER(ctypes.c_float)
    lib.linear_batch_forward_fused_avx2.argtypes = [
        f_ptr, f_ptr, f_ptr, f_ptr,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_float,
    ]
    lib.conv1d_forward_avx2.argtypes = [
        f_ptr, f_ptr, f_ptr, f_ptr,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    ]
    lib.conv2d_forward_avx2.argtypes = [
        f_ptr, f_ptr, f_ptr, f_ptr,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_size_t,
    ]
    return lib


def as_f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class GaussianProcessUCB:
    """Minimal pure-NumPy Gaussian Process (RBF kernel) with UCB acquisition."""

    def __init__(self, length_scale: float = 0.65, noise: float = 1e-3, beta: float = 2.0):
        self.length_scale = length_scale
        self.noise = noise
        self.beta = beta
        self.X = []
        self.y = []

    def _rbf(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sqdist = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return np.exp(-0.5 * sqdist / (self.length_scale ** 2))

    def observe(self, x: np.ndarray, val: float):
        self.X.append(np.asarray(x, dtype=np.float64))
        self.y.append(float(val))

    def select_next(self, candidates: np.ndarray, visited: set) -> int:
        unvisited = [i for i in range(len(candidates)) if i not in visited]
        if not unvisited:
            return -1
        if len(self.X) < 3:
            # Initial space-filling exploration (spread across thread axis)
            return unvisited[len(self.X) * (len(unvisited) - 1) // 3]

        X_tr = np.vstack(self.X)
        y_tr = np.array(self.y, dtype=np.float64)
        y_mean = y_tr.mean()
        y_std = y_tr.std() + 1e-9
        y_norm = (y_tr - y_mean) / y_std

        K = self._rbf(X_tr, X_tr) + self.noise * np.eye(len(X_tr))
        K_inv_y = np.linalg.solve(K, y_norm)

        X_cand = candidates[unvisited]
        K_s = self._rbf(X_cand, X_tr)
        mu = K_s @ K_inv_y
        v = np.linalg.solve(K, K_s.T)
        var = np.maximum(1.0 - np.sum(K_s * v.T, axis=1), 1e-9)
        ucb = mu + self.beta * np.sqrt(var)
        return unvisited[int(np.argmax(ucb))]


def bench_gemm(lib: ctypes.CDLL, threads: int, min_work: int) -> float:
    cfg = NNHwConfig(threads, 0, 0, min_work, 262144, 262144)
    lib.nn_set_hw_config(ctypes.byref(cfg))

    shapes = [
        (306, 12, 88, 300),   # Small Wine-like batch
        (64, 128, 128, 120),  # Medium hidden layer
        (128, 256, 256, 30),  # Large hidden layer
    ]
    gflops_list = []
    for B, IN, OUT, reps in shapes:
        x = np.ones((B, IN), dtype=np.float32) * 0.5
        w = np.ones((OUT, IN), dtype=np.float32) * 0.1
        b = np.zeros(OUT, dtype=np.float32)
        y = np.zeros((B, OUT), dtype=np.float32)
        px, pw, pb, py = as_f32_ptr(x), as_f32_ptr(w), as_f32_ptr(b), as_f32_ptr(y)
        # Warmup
        for _ in range(5):
            lib.linear_batch_forward_fused_avx2(px, pw, pb, py, B, IN, OUT, 1, 0.0)
        t0 = time.perf_counter()
        for _ in range(reps):
            lib.linear_batch_forward_fused_avx2(px, pw, pb, py, B, IN, OUT, 1, 0.0)
        dt = (time.perf_counter() - t0) / reps
        flops = 2.0 * B * IN * OUT + B * OUT
        gflops_list.append((flops / 1e9) / dt)
    # Geometric mean across small/medium/large regimes
    return float(np.exp(np.mean(np.log(gflops_list))))


def bench_conv1d(lib: ctypes.CDLL, threads: int, min_work: int) -> float:
    cfg = NNHwConfig(0, threads, 0, 262144, min_work, 262144)
    lib.nn_set_hw_config(ctypes.byref(cfg))
    IC, OC, K, L, reps = 16, 16, 3, 4096, 80
    x = np.ones((IC, L), dtype=np.float32) * 0.5
    w = np.ones((OC, IC, K), dtype=np.float32) * 0.1
    b = np.zeros(OC, dtype=np.float32)
    y = np.zeros((OC, L), dtype=np.float32)
    px, pw, pb, py = as_f32_ptr(x), as_f32_ptr(w), as_f32_ptr(b), as_f32_ptr(y)
    for _ in range(5):
        lib.conv1d_forward_avx2(px, pw, pb, py, IC, OC, K, L)
    t0 = time.perf_counter()
    for _ in range(reps):
        lib.conv1d_forward_avx2(px, pw, pb, py, IC, OC, K, L)
    dt = (time.perf_counter() - t0) / reps
    return (2.0 * OC * IC * K * L / 1e9) / dt


def bench_conv2d(lib: ctypes.CDLL, threads: int, min_work: int) -> float:
    cfg = NNHwConfig(0, 0, threads, 262144, 262144, min_work)
    lib.nn_set_hw_config(ctypes.byref(cfg))
    IC, OC, K, H, W, reps = 12, 12, 3, 64, 64, 40
    x = np.ones((IC, H, W), dtype=np.float32) * 0.5
    w = np.ones((OC, IC, K, K), dtype=np.float32) * 0.1
    b = np.zeros(OC, dtype=np.float32)
    y = np.zeros((OC, H, W), dtype=np.float32)
    px, pw, pb, py = as_f32_ptr(x), as_f32_ptr(w), as_f32_ptr(b), as_f32_ptr(y)
    for _ in range(5):
        lib.conv2d_forward_avx2(px, pw, pb, py, IC, OC, K, K, H, W)
    t0 = time.perf_counter()
    for _ in range(reps):
        lib.conv2d_forward_avx2(px, pw, pb, py, IC, OC, K, K, H, W)
    dt = (time.perf_counter() - t0) / reps
    return (2.0 * OC * IC * K * K * H * W / 1e9) / dt


def tune_kernel(name: str, eval_fn, max_threads: int, budget: int = 12):
    thread_grid = [t for t in [1, 2, 3, 4, 6, 8] if t <= max_threads]
    if max_threads not in thread_grid:
        thread_grid.append(max_threads)
    work_grid = [65536, 131072, 262144, 524288, 1048576]

    raw_candidates = [(t, mw) for t in thread_grid for mw in work_grid]
    # Normalize candidate coordinates to [0, 1] for GP RBF kernel
    norm_candidates = np.array([
        [
            (t - 1.0) / max(1.0, float(max_threads - 1)),
            (np.log2(mw) - 16.0) / 4.0,
        ]
        for (t, mw) in raw_candidates
    ], dtype=np.float64)

    default_score = eval_fn(0, 262144)
    gp = GaussianProcessUCB(length_scale=0.55, noise=1e-3, beta=2.2)
    visited = set()
    best_score = -1.0
    best_params = (0, 262144)

    for _ in range(min(budget, len(raw_candidates))):
        idx = gp.select_next(norm_candidates, visited)
        if idx < 0:
            break
        visited.add(idx)
        t, mw = raw_candidates[idx]
        score = eval_fn(t, mw)
        gp.observe(norm_candidates[idx], score)
        if score > best_score:
            best_score = score
            best_params = (t, mw)

    print(
        f"  [{name:<20}] Default: {default_score:7.2f} GFLOP/s -> "
        f"GP-UCB Best: {best_score:7.2f} GFLOP/s "
        f"(threads={best_params[0]}, min_work={best_params[1]}, gain={best_score / default_score:.2f}x)"
    )
    return best_params, default_score, best_score


def main():
    root = Path(__file__).resolve().parent.parent
    lib = load_kernel_lib(root)
    cpu_count = os.cpu_count() or 4

    print("=" * 92)
    print(f"  BAYESIAN HARDWARE AUTO-TUNER (GP-UCB) | Host: {platform.node()} ({cpu_count} logical CPUs)")
    print("=" * 92)

    (t_gemm, mw_gemm), def_gemm, opt_gemm = tune_kernel(
        "Batched GEMM (geo)", lambda t, mw: bench_gemm(lib, t, mw), cpu_count, budget=14
    )
    (t_c1d, mw_c1d), def_c1d, opt_c1d = tune_kernel(
        "Conv1D (16x16x4096)", lambda t, mw: bench_conv1d(lib, t, mw), cpu_count, budget=12
    )
    (t_c2d, mw_c2d), def_c2d, opt_c2d = tune_kernel(
        "Conv2D (12x12x64x64)", lambda t, mw: bench_conv2d(lib, t, mw), cpu_count, budget=12
    )

    profile = {
        "host": platform.node(),
        "logical_cpus": cpu_count,
        "omp_threads_gemm": t_gemm,
        "omp_threads_conv1d": t_c1d,
        "omp_threads_conv2d": t_c2d,
        "omp_min_work_gemm": mw_gemm,
        "omp_min_work_conv1d": mw_c1d,
        "omp_min_work_conv2d": mw_c2d,
        "benchmarks_gflops": {
            "gemm_geomean": {"default": round(def_gemm, 2), "tuned": round(opt_gemm, 2)},
            "conv1d_16x16": {"default": round(def_c1d, 2), "tuned": round(opt_c1d, 2)},
            "conv2d_12x12": {"default": round(def_c2d, 2), "tuned": round(opt_c2d, 2)},
        },
    }

    out_path = root / "models" / "hw_profile.json"
    out_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print("=" * 92)
    print(f"  Saved calibrated hardware profile -> {out_path}")
    print("=" * 92)


if __name__ == "__main__":
    main()
