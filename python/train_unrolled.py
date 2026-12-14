import argparse
import copy
import os
import time
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from constrained_unrolled_net import (
    ADMMUnrolledNet,
    CRadonForwardFn,
    CRadonNullspaceProjFn,
    CSRHTAdjointFn,
    CSRHTForwardFn,
    ConstrainedUnrolledNet,
    ConstrainedUnrolledNet2D,
    c_hilbert3d_fold_batch,
    c_radon_pinv,
    export_weights_to_bin,
    quantize_int4_ste,
    verify_c_avx2_network_parity,
)

DEFAULT_SEED_64 = 0xCAFEBABE12345678


def psnr(x_true: torch.Tensor, x_hat: torch.Tensor) -> float:
    mse = torch.mean((x_true - x_hat) ** 2).item()
    peak = torch.max(torch.abs(x_true)).item()
    if mse < 1e-12 or peak <= 0.0:
        return 99.0
    return 20.0 * float(np.log10(peak / np.sqrt(mse)))


# =============================================================================
# 1. PROCEDURAL & EXTERNAL DATASET LOADERS (1D, 3D HILBERT VOXELS, 2D CT)
# =============================================================================

def load_external_npz(npz_path: str, n_expected: int) -> Tuple[torch.Tensor, torch.Tensor]:
    arr = np.load(npz_path)
    tx = np.asarray(arr["train_x"], dtype=np.float32).reshape(-1, 1, n_expected)
    vx = np.asarray(arr["val_x"], dtype=np.float32).reshape(-1, 1, n_expected)
    return torch.from_numpy(tx), torch.from_numpy(vx)


def make_1d_dataset(num_samples: int, n: int, rng: np.random.Generator, nonneg_box: bool = False) -> torch.Tensor:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    data = np.zeros((num_samples, 1, n), dtype=np.float32)
    for i in range(num_samples):
        f1, f2 = rng.uniform(1.0, 6.0), rng.uniform(2.0, 11.0)
        p1, p2 = rng.uniform(0.0, 2.0 * np.pi), rng.uniform(0.0, 2.0 * np.pi)
        sig = 0.35 * np.sin(2.0 * np.pi * f1 * t + p1) + 0.25 * np.cos(2.0 * np.pi * f2 * t + p2)
        for _ in range(rng.integers(1, 3)):
            c, w = rng.uniform(0.12, 0.88), rng.uniform(0.025, 0.11)
            sig += rng.uniform(0.25, 0.55) * np.exp(-0.5 * ((t - c) / w) ** 2)
        if nonneg_box:
            sig = np.clip(0.42 + 0.5 * sig, 0.0, 1.0)
        data[i, 0] = sig
    return torch.from_numpy(data)


def make_3d_hilbert_occupancy_dataset(num_samples: int, bits: int, rng: np.random.Generator) -> torch.Tensor:
    """3D obstacle voxel maps (`dim^3`) folded via `hilbert3d_fold_tiled_avx2` (matching Drone Swarm benchmark)."""
    dim = 1 << bits
    vols = np.zeros((num_samples, dim, dim, dim), dtype=np.float32)
    for i in range(num_samples):
        n_boxes = int(rng.integers(3, 7))
        for _ in range(n_boxes):
            w = rng.integers(2, max(3, dim // 3 + 1), size=3)
            p0 = [int(rng.integers(0, max(1, dim - int(w[d])))) for d in range(3)]
            val = float(rng.uniform(0.75, 1.0))
            vols[i, p0[0]:p0[0] + w[0], p0[1]:p0[1] + w[1], p0[2]:p0[2] + w[2]] = val
        # Keep a clear central corridor similar to CBF flight safety corridor
        c0, c1 = dim // 2 - 1, dim // 2 + 1
        vols[i, :, c0:c1, c0:c1] = 0.0
    folded = c_hilbert3d_fold_batch(vols.reshape(num_samples, 1, -1), bits)
    return torch.from_numpy(folded)


def make_2d_phantom_dataset(num_samples: int, dim: int, rng: np.random.Generator) -> torch.Tensor:
    """Synthetic 2D Shepp-Logan-like medical CT phantoms in [0, 1]."""
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, dim, dtype=np.float32),
        np.linspace(-1.0, 1.0, dim, dtype=np.float32),
        indexing="ij",
    )
    data = np.zeros((num_samples, 1, dim * dim), dtype=np.float32)
    for i in range(num_samples):
        img = np.zeros((dim, dim), dtype=np.float32)
        rx0, ry0 = rng.uniform(0.58, 0.78), rng.uniform(0.70, 0.93)
        img[(xx / rx0) ** 2 + (yy / ry0) ** 2 <= 1.0] += rng.uniform(0.75, 1.0)
        img[(xx / (0.92 * rx0)) ** 2 + (yy / (0.92 * ry0)) ** 2 <= 1.0] -= rng.uniform(0.50, 0.78)
        for _ in range(int(rng.integers(3, 7))):
            cx, cy = rng.uniform(-0.42, 0.42), rng.uniform(-0.48, 0.48)
            rx, ry = rng.uniform(0.05, 0.26), rng.uniform(0.05, 0.30)
            ang = rng.uniform(-np.pi, np.pi)
            ca, sa = np.cos(ang), np.sin(ang)
            xr = ((xx - cx) * ca + (yy - cy) * sa) / rx
            yr = (-(xx - cx) * sa + (yy - cy) * ca) / ry
            img[xr * xr + yr * yr <= 1.0] += rng.uniform(-0.25, 0.55)
        data[i, 0] = np.clip(img, 0.0, 1.0).reshape(-1)
    return torch.from_numpy(data)


# =============================================================================
# 2. GENERIC BEST-CHECKPOINT TRAINER WITH COSINE LR & GRADIENT CLIPPING
# =============================================================================

def _fit_best_checkpoint(
    model: nn.Module,
    num_samples: int,
    batch_size: int,
    epochs: int,
    lr: float,
    step_loss_fn: Callable[[torch.Tensor], torch.Tensor],
    val_eval_fn: Callable[[], float],
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_psnr = -1e9
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(num_samples)
        for s in range(0, num_samples, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad()
            loss = step_loss_fn(idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                vp = val_eval_fn()
            if vp > best_psnr:
                best_psnr = vp
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return best_psnr


# =============================================================================
# 3. SPECIALIZED MODEL TRAINING PIPELINES (CNNW v1, v2, INT4-QAT, v3, v4)
# =============================================================================

def train_1d_standard(
    models_dir: str, rng: np.random.Generator, epochs: int, lr: float, verify: bool, npz_path: Optional[str] = None
) -> None:
    N, M = 512, 128
    train_x, val_x = (
        load_external_npz(npz_path, N)
        if npz_path else (make_1d_dataset(160, N, rng, False), make_1d_dataset(40, N, rng, False))
    )
    # Mix canonical 64-bit seed and randomized 32-bit HYPR packet seeds for seed-agnostic generalization
    seed_pool = [DEFAULT_SEED_64] + [int(rng.integers(1, 0x7FFFFFFF)) for _ in range(7)]
    val_y = CSRHTForwardFn.apply(val_x, M, DEFAULT_SEED_64)

    model = ConstrainedUnrolledNet(num_steps=3, in_channels=1, hidden_channels=16, kernel_size=3)
    loss_fn = nn.MSELoss()

    def fwd(y: torch.Tensor, seeds):
        x_r = CSRHTAdjointFn.apply(y, N, seeds)
        x = x_r
        for blk in model.blocks:
            x_nn = x + blk(x)
            x = x_r + x_nn - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x_nn, M, seeds), N, seeds)
        return x

    def step_fn(idx: torch.Tensor) -> torch.Tensor:
        bx = train_x[idx]
        seeds = [seed_pool[int(i) % len(seed_pool)] for i in idx.tolist()]
        by = CSRHTForwardFn.apply(bx, M, seeds)
        return loss_fn(fwd(by, seeds), bx)

    _fit_best_checkpoint(
        model, train_x.shape[0], 32, epochs, lr, step_fn, lambda: psnr(val_x, fwd(val_y, DEFAULT_SEED_64))
    )

    with torch.no_grad():
        x_hat = fwd(val_y, DEFAULT_SEED_64)
        base_p = psnr(val_x, CSRHTAdjointFn.apply(val_y, N, DEFAULT_SEED_64))
        out_p = psnr(val_x, x_hat)
        hard_err = float(torch.linalg.vector_norm(CSRHTForwardFn.apply(x_hat, M, DEFAULT_SEED_64) - val_y, dim=-1).max())

    path = os.path.join(models_dir, "unrolled_weights.bin")
    export_weights_to_bin(model, path)
    p_diff = verify_c_avx2_network_parity(model, path, 128) if verify else 0.0
    print(
        f"[1/5] 1D SRHT (CNNW v1)        : Base={base_p:5.2f} dB -> Val={out_p:5.2f} dB "
        f"| ||Ax-y||={hard_err:.2e} | C-Parity={p_diff:.2e} -> {os.path.basename(path)}"
    )


def train_1d_admm_v2(
    models_dir: str, rng: np.random.Generator, epochs: int, lr: float, verify: bool
) -> None:
    """Train CNNW v2 [v, u] jointly on smooth [0, 1] 1D signals AND 3D Hilbert-folded occupancy maps (8x8x8=512)."""
    N, M = 512, 128
    smooth_tr = make_1d_dataset(96, N, rng, nonneg_box=True)
    hilb_tr = make_3d_hilbert_occupancy_dataset(96, bits=3, rng=rng)  # (2^3)^3 = 512!
    train_x = torch.cat([smooth_tr, hilb_tr], dim=0)

    val_smooth = make_1d_dataset(24, N, rng, nonneg_box=True)
    val_hilb = make_3d_hilbert_occupancy_dataset(24, bits=3, rng=rng)
    val_x = torch.cat([val_smooth, val_hilb], dim=0)

    train_y = CSRHTForwardFn.apply(train_x, M, DEFAULT_SEED_64)
    val_y = CSRHTForwardFn.apply(val_x, M, DEFAULT_SEED_64)

    model = ADMMUnrolledNet(num_steps=3, hidden_channels=16, kernel_size=3, box_min=0.0, box_max=1.0, rho=1.0)
    loss_fn = nn.MSELoss()

    def fwd_admm(y: torch.Tensor) -> torch.Tensor:
        x_r = CSRHTAdjointFn.apply(y, N, DEFAULT_SEED_64)
        z = torch.clamp(x_r, 0.0, 1.0)
        u = torch.zeros_like(x_r)
        x = x_r
        for blk in model.blocks:
            v = z - u
            x_nn = v + blk(torch.cat([v, u], dim=1))
            x = x_r + x_nn - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x_nn, M, DEFAULT_SEED_64), N, DEFAULT_SEED_64)
            z = torch.clamp(x + u, 0.0, 1.0)
            u = u + (x - z)
        return x

    _fit_best_checkpoint(
        model,
        train_x.shape[0],
        32,
        epochs,
        lr,
        lambda idx: loss_fn(fwd_admm(train_y[idx]), train_x[idx]),
        lambda: psnr(val_x, fwd_admm(val_y)),
    )

    with torch.no_grad():
        x_hat = fwd_admm(val_y)
        base_p = psnr(val_x, CSRHTAdjointFn.apply(val_y, N, DEFAULT_SEED_64))
        out_p = psnr(val_x, x_hat)
        hard_err = float(torch.linalg.vector_norm(CSRHTForwardFn.apply(x_hat, M, DEFAULT_SEED_64) - val_y, dim=-1).max())

    path = os.path.join(models_dir, "unrolled_admm_v2.bin")
    export_weights_to_bin(model, path)
    p_diff = verify_c_avx2_network_parity(model, path, 128) if verify else 0.0
    print(
        f"[2/5] ADMM+Hilbert3D (CNNW v2) : Base={base_p:5.2f} dB -> Val={out_p:5.2f} dB "
        f"| ||Ax-y||={hard_err:.2e} | C-Parity={p_diff:.2e} -> {os.path.basename(path)}"
    )


def train_1d_int4_qat(
    models_dir: str, rng: np.random.Generator, epochs: int, lr: float, verify: bool
) -> None:
    N, M = 512, 128
    SEED_32 = DEFAULT_SEED_64 & 0xFFFFFFFF  # Matches HYPR uint32_t rademacher_seed
    train_x = make_1d_dataset(160, N, rng, nonneg_box=True)
    val_x = make_1d_dataset(40, N, rng, nonneg_box=True)

    seed_pool = [DEFAULT_SEED_64, SEED_32]
    val_y_raw = CSRHTForwardFn.apply(val_x, M, SEED_32)

    model = ConstrainedUnrolledNet(num_steps=3, in_channels=1, hidden_channels=16, kernel_size=3)
    loss_fn = nn.MSELoss()

    def fwd_qat(y_raw: torch.Tensor, seeds) -> torch.Tensor:
        y_q, hw = quantize_int4_ste(y_raw)
        x = CSRHTAdjointFn.apply(y_q, N, seeds)
        for blk in model.blocks:
            x_nn = x + blk(x)
            z = CSRHTForwardFn.apply(x_nn, M, seeds)
            z_clamped = torch.max(torch.min(z, y_q + hw), y_q - hw)
            x = x_nn + CSRHTAdjointFn.apply(z_clamped - z, N, seeds)
            x = torch.clamp(x, 0.0, 1.0)
        z = CSRHTForwardFn.apply(x, M, seeds)
        z_clamped = torch.max(torch.min(z, y_q + hw), y_q - hw)
        return x + CSRHTAdjointFn.apply(z_clamped - z, N, seeds)

    def step_fn(idx: torch.Tensor) -> torch.Tensor:
        bx = train_x[idx]
        seeds = [seed_pool[int(i) % len(seed_pool)] for i in idx.tolist()]
        by = CSRHTForwardFn.apply(bx, M, seeds)
        return loss_fn(fwd_qat(by, seeds), bx)

    _fit_best_checkpoint(
        model, train_x.shape[0], 32, epochs, lr, step_fn, lambda: psnr(val_x, fwd_qat(val_y_raw, SEED_32))
    )

    with torch.no_grad():
        y_vq, hw_v = quantize_int4_ste(val_y_raw)
        x_hat = fwd_qat(val_y_raw, SEED_32)
        base_p = psnr(val_x, CSRHTAdjointFn.apply(y_vq, N, SEED_32))
        out_p = psnr(val_x, x_hat)
        linf_excess = float(
            torch.clamp(torch.abs(CSRHTForwardFn.apply(x_hat, M, SEED_32) - y_vq) - hw_v, min=0.0).max()
        )

    path = os.path.join(models_dir, "unrolled_int4_qat.bin")
    export_weights_to_bin(model, path)
    p_diff = verify_c_avx2_network_parity(model, path, 128) if verify else 0.0
    print(
        f"[3/5] INT4 L_inf QAT (CNNW v1) : Base={base_p:5.2f} dB -> Val={out_p:5.2f} dB "
        f"| BoxExcess={linf_excess:.2e} | C-Parity={p_diff:.2e} -> {os.path.basename(path)}"
    )


def train_2d_tomography_v3(
    models_dir: str, rng: np.random.Generator, epochs: int, lr: float, verify: bool
) -> None:
    """Train CNNW v3 (2D-CNN IC=1 POCS) jointly on 2D SRHT and 2D Discrete Q16.16 Radon."""
    DIM = 32
    N = DIM * DIM
    M_SRHT = N // 4
    ANGLES, RAYS = 8, DIM  # 8 * 32 = 256 (4.0x Radon compression!)

    train_x = make_2d_phantom_dataset(96, DIM, rng)
    val_x = make_2d_phantom_dataset(24, DIM, rng)

    train_y_srht = CSRHTForwardFn.apply(train_x, M_SRHT, DEFAULT_SEED_64)
    val_y_srht = CSRHTForwardFn.apply(val_x, M_SRHT, DEFAULT_SEED_64)

    train_y_radon = CRadonForwardFn.apply(train_x, DIM, ANGLES, RAYS)
    train_xr_radon = c_radon_pinv(train_y_radon, DIM, ANGLES, RAYS, cg_iters=36)
    val_y_radon = CRadonForwardFn.apply(val_x, DIM, ANGLES, RAYS)
    val_xr_radon = c_radon_pinv(val_y_radon, DIM, ANGLES, RAYS, cg_iters=36)

    model = ConstrainedUnrolledNet2D(num_steps=3, in_channels=1, hidden_channels=12, kernel_size=3)
    loss_fn = nn.MSELoss()

    def fwd_srht(y: torch.Tensor) -> torch.Tensor:
        B = y.shape[0]
        x_r = CSRHTAdjointFn.apply(y, N, DEFAULT_SEED_64)
        x = x_r
        for blk in model.blocks:
            x_nn = x + blk(x.view(B, 1, DIM, DIM)).view(B, 1, N)
            x = x_r + x_nn - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x_nn, M_SRHT, DEFAULT_SEED_64), N, DEFAULT_SEED_64)
            x = torch.clamp(x, 0.0, 1.0)
        return x_r + x - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x, M_SRHT, DEFAULT_SEED_64), N, DEFAULT_SEED_64)

    def fwd_radon(x_r: torch.Tensor) -> torch.Tensor:
        B = x_r.shape[0]
        x = x_r
        for blk in model.blocks:
            x_nn = x + blk(x.view(B, 1, DIM, DIM)).view(B, 1, N)
            x = CRadonNullspaceProjFn.apply(x_r, x_nn, DIM, ANGLES, RAYS, 24)
            x = torch.clamp(x, 0.0, 1.0)
        return CRadonNullspaceProjFn.apply(x_r, x, DIM, ANGLES, RAYS, 24)

    def step_fn(idx: torch.Tensor) -> torch.Tensor:
        loss_s = loss_fn(fwd_srht(train_y_srht[idx]), train_x[idx])
        loss_r = loss_fn(fwd_radon(train_xr_radon[idx]), train_x[idx])
        return 0.5 * (loss_s + loss_r)

    _fit_best_checkpoint(
        model,
        train_x.shape[0],
        24,
        max(25, epochs // 2 + 10),
        lr,
        step_fn,
        lambda: 0.5 * (psnr(val_x, fwd_srht(val_y_srht)) + psnr(val_x, fwd_radon(val_xr_radon))),
    )

    with torch.no_grad():
        base_p = 0.5 * (psnr(val_x, CSRHTAdjointFn.apply(val_y_srht, N, DEFAULT_SEED_64)) + psnr(val_x, val_xr_radon))
        out_p = 0.5 * (psnr(val_x, fwd_srht(val_y_srht)) + psnr(val_x, fwd_radon(val_xr_radon)))

    path = os.path.join(models_dir, "unrolled_2d_tomo.bin")
    export_weights_to_bin(model, path)
    p_diff = verify_c_avx2_network_parity(model, path, 32) if verify else 0.0
    print(
        f"[4/5] 2D-CNN POCS (CNNW v3)    : Base={base_p:5.2f} dB -> Val={out_p:5.2f} dB "
        f"| SRHT+Radon       | C-Parity={p_diff:.2e} -> {os.path.basename(path)}"
    )


def train_2d_admm_v4(
    models_dir: str, rng: np.random.Generator, epochs: int, lr: float, verify: bool
) -> None:
    """Train CNNW v4 (2D-CNN Primal-Dual ADMM [v, u], IC=2) jointly on 2D SRHT and 2D Discrete Radon."""
    DIM = 32
    N = DIM * DIM
    M_SRHT = N // 4
    ANGLES, RAYS = 8, DIM  # 4.0x Radon compression

    train_x = make_2d_phantom_dataset(96, DIM, rng)
    val_x = make_2d_phantom_dataset(24, DIM, rng)

    train_y_srht = CSRHTForwardFn.apply(train_x, M_SRHT, DEFAULT_SEED_64)
    val_y_srht = CSRHTForwardFn.apply(val_x, M_SRHT, DEFAULT_SEED_64)

    train_y_radon = CRadonForwardFn.apply(train_x, DIM, ANGLES, RAYS)
    train_xr_radon = c_radon_pinv(train_y_radon, DIM, ANGLES, RAYS, cg_iters=36)
    val_y_radon = CRadonForwardFn.apply(val_x, DIM, ANGLES, RAYS)
    val_xr_radon = c_radon_pinv(val_y_radon, DIM, ANGLES, RAYS, cg_iters=36)

    model = ConstrainedUnrolledNet2D(num_steps=3, in_channels=2, hidden_channels=12, kernel_size=3)
    loss_fn = nn.MSELoss()

    def fwd_srht_admm(y: torch.Tensor) -> torch.Tensor:
        B = y.shape[0]
        x_r = CSRHTAdjointFn.apply(y, N, DEFAULT_SEED_64)
        z = torch.clamp(x_r, 0.0, 1.0)
        u = torch.zeros_like(x_r)
        x = x_r
        for blk in model.blocks:
            v = z - u
            dual_2d = torch.cat([v.view(B, 1, DIM, DIM), u.view(B, 1, DIM, DIM)], dim=1)
            x_nn = v + blk(dual_2d).view(B, 1, N)
            x = x_r + x_nn - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x_nn, M_SRHT, DEFAULT_SEED_64), N, DEFAULT_SEED_64)
            z = torch.clamp(x + u, 0.0, 1.0)
            u = u + (x - z)
        return x

    def fwd_radon_admm(x_r: torch.Tensor) -> torch.Tensor:
        B = x_r.shape[0]
        z = torch.clamp(x_r, 0.0, 1.0)
        u = torch.zeros_like(x_r)
        x = x_r
        for blk in model.blocks:
            v = z - u
            dual_2d = torch.cat([v.view(B, 1, DIM, DIM), u.view(B, 1, DIM, DIM)], dim=1)
            x_nn = v + blk(dual_2d).view(B, 1, N)
            x = CRadonNullspaceProjFn.apply(x_r, x_nn, DIM, ANGLES, RAYS, 24)
            z = torch.clamp(x + u, 0.0, 1.0)
            u = u + (x - z)
        return x

    def step_fn(idx: torch.Tensor) -> torch.Tensor:
        loss_s = loss_fn(fwd_srht_admm(train_y_srht[idx]), train_x[idx])
        loss_r = loss_fn(fwd_radon_admm(train_xr_radon[idx]), train_x[idx])
        return 0.5 * (loss_s + loss_r)

    _fit_best_checkpoint(
        model,
        train_x.shape[0],
        24,
        max(25, epochs // 2 + 10),
        lr,
        step_fn,
        lambda: 0.5 * (psnr(val_x, fwd_srht_admm(val_y_srht)) + psnr(val_x, fwd_radon_admm(val_xr_radon))),
    )

    with torch.no_grad():
        base_s = psnr(val_x, CSRHTAdjointFn.apply(val_y_srht, N, DEFAULT_SEED_64))
        base_r = psnr(val_x, val_xr_radon)
        out_s = psnr(val_x, fwd_srht_admm(val_y_srht))
        out_r = psnr(val_x, fwd_radon_admm(val_xr_radon))

    path = os.path.join(models_dir, "unrolled_2d_admm_v4.bin")
    export_weights_to_bin(model, path)
    p_diff = verify_c_avx2_network_parity(model, path, 32) if verify else 0.0
    print(
        f"[5/5] 2D-ADMM [v,u] (CNNW v4)  : SRHT {base_s:4.1f}->{out_s:4.1f} dB | "
        f"Radon {base_r:4.1f}->{out_r:4.1f} dB | C-Parity={p_diff:.2e} -> {os.path.basename(path)}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Physics-Informed Unrolled Neural Compression Priors (CNNW v1..v4).")
    p.add_argument("--only", choices=["all", "v1", "v2", "int4", "v3", "v4"], default="all")
    p.add_argument("--epochs", type=int, default=50, help="Training epochs for 1D models (2D models scale accordingly).")
    p.add_argument("--lr", type=float, default=3e-3, help="Initial AdamW learning rate.")
    p.add_argument("--seed", type=int, default=42, help="Global PRNG seed.")
    p.add_argument(
        "--models-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"),
    )
    p.add_argument("--dataset-npz", type=str, default=None, help="Optional .npz dataset with train_x / val_x.")
    p.add_argument("--skip-parity-check", action="store_true", help="Skip post-export C-AVX2 forward parity check.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.models_dir, exist_ok=True)
    verify = not args.skip_parity_check

    print("=====================================================================================================")
    print("  CONSTRAINED GEOMETRIC COMPRESSION - C/AVX2 IN-THE-LOOP NEURAL PRIOR TRAINING SUITE (CNNW v1..v4)")
    print("=====================================================================================================")
    t0 = time.perf_counter()

    if args.only in ("all", "v1"):
        train_1d_standard(args.models_dir, rng, args.epochs, args.lr, verify, args.dataset_npz)
    if args.only in ("all", "v2"):
        train_1d_admm_v2(args.models_dir, rng, args.epochs, args.lr, verify)
    if args.only in ("all", "int4"):
        train_1d_int4_qat(args.models_dir, rng, args.epochs, args.lr, verify)
    if args.only in ("all", "v3"):
        train_2d_tomography_v3(args.models_dir, rng, args.epochs, args.lr, verify)
    if args.only in ("all", "v4"):
        train_2d_admm_v4(args.models_dir, rng, args.epochs, args.lr, verify)

    print("-----------------------------------------------------------------------------------------------------")
    print(f"Training & C-AVX2 Parity Gate completed in {time.perf_counter() - t0:.2f}s -> {os.path.abspath(args.models_dir)}")


if __name__ == "__main__":
    main()
