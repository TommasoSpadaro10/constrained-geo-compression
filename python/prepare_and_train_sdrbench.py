#!/usr/bin/env python3
"""
Official SDRBench (Hurricane-ISABEL 100x500x500) Preparation & CNNW v5 3D Physical Field Prior Trainer.

Strict Physical-Variable Split (Zero Data Leakage):
  - Training fields ONLY:
      * Uf48.bin.f32      (East-West Wind Velocity, m/s)
      * Vf48.bin.f32      (North-South Wind Velocity, m/s)
      * QCLOUDf48.bin.f32 (Cloud Water Mixing Ratio)
  - Held-Out Evaluation fields ONLY (100% unseen physical quantities):
      * TCf48.bin.f32     (3D Hurricane Temperature, deg C)
      * QVAPORf48.bin.f32 (3D Water Vapor / Moisture Plume, kg/kg)
      * CLOUDf48.bin.f32  (3D Turbulent Cloud Density)

Trains `models/unrolled_3d_sdrbench_v5.bin` (CNNW v5: 4-step 3-layer Conv3D 3x3x3 + Hilbert3D + SRHT ADMM)
on zero-mean, unit-peak-normalized 16^3 blocks (`x_norm = (x - mu) / peak`) and exports the compact
deterministic evaluation fixture `benchmarks/06_sdrbench_third_party/sdrbench_isabel_heldout.bin`
including exact global SDRBench dynamic ranges `R = max(X) - min(X)` for official SDRBench PSNR.
"""

import argparse
import copy
import struct
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

from constrained_unrolled_net import (
    ADMMUnrolledNet3D,
    CSRHTAdjointFn,
    CSRHTForwardFn,
    c_hilbert3d_fold_batch,
    export_weights_to_bin,
    get_hilbert3d_permutations,
    quantize_int4_ste,
    verify_c_avx2_network_parity,
)

ISABEL_SHAPE = (100, 500, 500)  # (Z, Y, X)
VALID_ABS_MAX = 1e10            # Filter Hurricane-ISABEL 1e35f subterranean land-mask sentinels
SDRB_PACK_MAGIC = 0x53445242    # "SDRB"
DEFAULT_SEED_64 = 0xCAFEBABE12345678


def load_isabel_field(path: Path) -> Tuple[np.ndarray, float]:
    """Load a 100x500x500 IEEE-754 little-endian float32 Hurricane-ISABEL field and compute
    its true global physical dynamic range R = max(valid) - min(valid) per SDRBench specification."""
    arr = np.fromfile(str(path), dtype="<f4")
    if arr.size != ISABEL_SHAPE[0] * ISABEL_SHAPE[1] * ISABEL_SHAPE[2]:
        raise RuntimeError(f"Unexpected element count in {path}: {arr.size}")
    vol = arr.reshape(ISABEL_SHAPE)
    valid_mask = np.isfinite(vol) & (np.abs(vol) < VALID_ABS_MAX)
    valid_vals = vol[valid_mask]
    global_range = float(np.max(valid_vals) - np.min(valid_vals))
    return vol, global_range


def extract_clean_16x3_blocks(
    vol: np.ndarray,
    global_range: float,
    max_blocks: int,
    rng: np.random.Generator,
    stratified: bool = False,
) -> np.ndarray:
    """Extract land-mask-free 16x16x16 blocks with non-trivial physical spatial variation."""
    nz, ny, nx = vol.shape
    candidates = []
    min_std = max(1e-7, 1e-4 * global_range)

    # Stride 16 across z in [16, 96) (above terrain sentinels) and stride 32 across y, x
    for z0 in range(16, nz - 16 + 1, 16):
        for y0 in range(12, ny - 16 + 1, 28):
            for x0 in range(12, nx - 16 + 1, 28):
                blk = vol[z0:z0 + 16, y0:y0 + 16, x0:x0 + 16]
                if not np.all(np.isfinite(blk) & (np.abs(blk) < VALID_ABS_MAX)):
                    continue
                std = float(np.std(blk))
                if std >= min_std:
                    candidates.append((std, blk.copy()))

    if not candidates:
        raise RuntimeError("No valid 16^3 blocks found in volume.")

    # Sort by local spatial energy (std) so stratified sampling covers calm, mid, and eye-wall blocks
    candidates.sort(key=lambda t: t[0])
    if stratified:
        k = min(max_blocks, len(candidates))
        idxs = np.linspace(0, len(candidates) - 1, k, dtype=np.int64)
        return np.stack([candidates[i][1] for i in idxs], axis=0).astype(np.float32)

    perm = rng.permutation(len(candidates))[:min(max_blocks, len(candidates))]
    return np.stack([candidates[i][1] for i in perm], axis=0).astype(np.float32)


def extract_eyewall_plume_slab(vol: np.ndarray) -> np.ndarray:
    """Find the most active land-mask-free 64x64x16 (X=64, Y=64, Z=16) hurricane eye-wall plume slab."""
    nz, ny, nx = vol.shape
    best_std = -1.0
    best_slab = None
    for z0 in range(20, nz - 16, 12):
        for y0 in range(100, ny - 100, 32):
            for x0 in range(100, nx - 100, 32):
                slab = vol[z0:z0 + 16, y0:y0 + 64, x0:x0 + 64]
                if not np.all(np.isfinite(slab) & (np.abs(slab) < VALID_ABS_MAX)):
                    continue
                s = float(np.std(slab))
                if s > best_std:
                    best_std = s
                    best_slab = slab.copy()
    if best_slab is None:
        raise RuntimeError("Could not extract clean 64x64x16 hurricane plume slab.")
    return best_slab.astype(np.float32)


def train_sdrbench_3d_prior(
    train_blocks_3d: np.ndarray,
    models_dir: Path,
    epochs: int = 35,
    lr: float = 2.5e-3,
    seed: int = 2026,
) -> Path:
    """Train CNNW v5 (ADMMUnrolledNet3D) on zero-mean, unit-peak normalized 3D physical fields."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Zero-mean + unit-peak normalization matching HYPR packet header (quant_offset = mu, quant_scale)
    means = np.mean(train_blocks_3d, axis=(1, 2, 3), keepdims=True)
    centered = train_blocks_3d - means
    peaks = np.maximum(np.max(np.abs(centered), axis=(1, 2, 3), keepdims=True), 1e-6)
    norm_3d = (centered / peaks).astype(np.float32)

    # 3D rotational / reflectional equivariance augmentation
    aug = np.concatenate(
        [
            norm_3d,
            np.flip(norm_3d, axis=3).copy(),
            -norm_3d.copy(),
        ],
        axis=0,
    )
    perm = rng.permutation(len(aug))[:min(1600, len(aug))]
    aug = aug[perm]

    folded = c_hilbert3d_fold_batch(aug.reshape(len(aug), 1, 4096), 4)
    n_val = max(128, len(folded) // 9)
    train_x = torch.from_numpy(folded[:-n_val])
    val_x = torch.from_numpy(folded[-n_val:])

    N = 4096
    DIM = 16
    h2v_idx, v2h_idx = get_hilbert3d_permutations(4)

    model = ADMMUnrolledNet3D(num_steps=4, hidden_channels=16, kernel_size=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.04)

    def reconstruct_admm_3d(x_gt: torch.Tensor, m_meas: int, use_int4: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x_gt.shape[0]
        y_raw = CSRHTForwardFn.apply(x_gt, m_meas, DEFAULT_SEED_64)
        if use_int4:
            y, tol = quantize_int4_ste(y_raw)
        else:
            y, tol = y_raw, None
        x_base = CSRHTAdjointFn.apply(y, N, DEFAULT_SEED_64)
        z = torch.clamp(x_base, -1.0, 1.0)
        u = torch.zeros_like(x_base)
        x = x_base
        prev_x = x_base
        for blk in model.blocks:
            prev_x = x
            v = z - u
            v_3d = v[:, :, h2v_idx].view(B, 1, DIM, DIM, DIM)
            u_3d = u[:, :, h2v_idx].view(B, 1, DIM, DIM, DIM)
            delta_3d = blk(torch.cat([v_3d, u_3d], dim=1)).view(B, 1, N)
            x_nn = v + delta_3d[:, :, v2h_idx]
            if tol is not None:
                zf = CSRHTForwardFn.apply(x_nn, m_meas, DEFAULT_SEED_64)
                zc = torch.max(torch.min(zf, y + tol), y - tol)
                x = x_nn + CSRHTAdjointFn.apply(zc - zf, N, DEFAULT_SEED_64)
            else:
                af = CSRHTForwardFn.apply(x_nn, m_meas, DEFAULT_SEED_64)
                x = x_base + x_nn - CSRHTAdjointFn.apply(af, N, DEFAULT_SEED_64)
            z = torch.clamp(x + u, -1.0, 1.0)
            u = u + (x - z)
        return x, prev_x

    def physical_field_loss(x_pred: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
        B = x_pred.shape[0]
        mse = torch.mean((x_pred - x_true) ** 2)
        # 3D Euclidean finite-difference gradient matching (eliminates SRHT checkerboard ringing!)
        p3 = x_pred[:, :, h2v_idx].view(B, DIM, DIM, DIM)
        t3 = x_true[:, :, h2v_idx].view(B, DIM, DIM, DIM)
        gx = torch.mean(torch.abs((p3[:, :, :, 1:] - p3[:, :, :, :-1]) - (t3[:, :, :, 1:] - t3[:, :, :, :-1])))
        gy = torch.mean(torch.abs((p3[:, :, 1:, :] - p3[:, :, :-1, :]) - (t3[:, :, 1:, :] - t3[:, :, :-1, :])))
        gz = torch.mean(torch.abs((p3[:, 1:, :, :] - p3[:, :-1, :, :]) - (t3[:, 1:, :, :] - t3[:, :-1, :, :])))
        return mse + 0.12 * (gx + gy + gz)

    best_psnr = -1e9
    best_state = copy.deepcopy(model.state_dict())
    batch_size = 32

    print(
        f"[train] Training CNNW v5 Physical Field Prior on {len(train_x)} submaps "
        f"(val={len(val_x)}, train_vars=[Uf48, Vf48, QCLOUDf48], epochs={epochs}) ..."
    )
    t0 = time.perf_counter()
    step_id = 0
    for ep in range(epochs):
        model.train()
        idx_perm = torch.randperm(len(train_x))
        for start in range(0, len(train_x), batch_size):
            xb = train_x[idx_perm[start:start + batch_size]]
            opt.zero_grad(set_to_none=True)
            mode = step_id % 3
            step_id += 1
            if mode == 0:
                xh, xp = reconstruct_admm_3d(xb, 1024, use_int4=False)
            elif mode == 1:
                xh, xp = reconstruct_admm_3d(xb, 1024, use_int4=True)
            else:
                xh, xp = reconstruct_admm_3d(xb, 448, use_int4=True)
            loss = physical_field_loss(xh, xb) + 0.15 * physical_field_loss(xp, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                xh_4x, _ = reconstruct_admm_3d(val_x, 1024, use_int4=True)
                xh_mtu, _ = reconstruct_admm_3d(val_x, 448, use_int4=True)
                mse_4x = float(torch.mean((xh_4x - val_x) ** 2).item())
                mse_mtu = float(torch.mean((xh_mtu - val_x) ** 2).item())
                psnr_4x = 10.0 * np.log10(4.0 / max(1e-12, mse_4x))
                psnr_mtu = 10.0 * np.log10(4.0 / max(1e-12, mse_mtu))
                score = 0.5 * (psnr_4x + psnr_mtu)
                if score > best_psnr:
                    best_psnr = score
                    best_state = copy.deepcopy(model.state_dict())
            print(f"  Epoch {ep+1:2d}/{epochs} | Val Local PSNR: 4x-INT4={psnr_4x:.2f} dB | 1-MTU(256B)={psnr_mtu:.2f} dB")

    model.load_state_dict(best_state)
    out_bin = models_dir / "unrolled_3d_sdrbench_v5.bin"
    export_weights_to_bin(model, str(out_bin))
    parity = verify_c_avx2_network_parity(model, str(out_bin), 16)
    print(f"[train] Exported {out_bin} ({out_bin.stat().st_size} B) in {time.perf_counter()-t0:.1f}s | C-AVX2 Parity={parity:.2e}")
    return out_bin


def main() -> None:
    p = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    p.add_argument("--data-dir", type=Path, default=root / "datasets" / "sdrbench_isabel")
    p.add_argument("--models-dir", type=Path, default=root / "models")
    p.add_argument(
        "--out-pack",
        type=Path,
        default=root / "benchmarks" / "06_sdrbench_third_party" / "sdrbench_isabel_heldout.bin",
    )
    p.add_argument("--epochs", type=int, default=35)
    args = p.parse_args()

    rng = np.random.default_rng(2026)

    print("[sdrbench] Loading TRAINING fields (Uf48, Vf48, QCLOUDf48) ...")
    u_vol, u_rng = load_isabel_field(args.data_dir / "Uf48.bin.f32")
    v_vol, v_rng = load_isabel_field(args.data_dir / "Vf48.bin.f32")
    qc_vol, qc_rng = load_isabel_field(args.data_dir / "QCLOUDf48.bin.f32")

    b_u = extract_clean_16x3_blocks(u_vol, u_rng, 240, rng)
    b_v = extract_clean_16x3_blocks(v_vol, v_rng, 240, rng)
    b_qc = extract_clean_16x3_blocks(qc_vol, qc_rng, 180, rng)
    del u_vol, v_vol, qc_vol  # Free 300 MB immediately to keep RAM usage minimal!

    train_blocks = np.concatenate([b_u, b_v, b_qc], axis=0)
    train_sdrbench_3d_prior(train_blocks, args.models_dir, epochs=args.epochs)

    print("[sdrbench] Loading HELD-OUT EVALUATION fields (TCf48, QVAPORf48, CLOUDf48) ...")
    tc_vol, r_tc = load_isabel_field(args.data_dir / "TCf48.bin.f32")
    tc_blocks = extract_clean_16x3_blocks(tc_vol, r_tc, 16, rng, stratified=True)
    del tc_vol

    qv_vol, r_qv = load_isabel_field(args.data_dir / "QVAPORf48.bin.f32")
    qv_blocks = extract_clean_16x3_blocks(qv_vol, r_qv, 16, rng, stratified=True)
    plume_slab = extract_eyewall_plume_slab(qv_vol)
    del qv_vol

    cl_vol, r_cl = load_isabel_field(args.data_dir / "CLOUDf48.bin.f32")
    cl_blocks = extract_clean_16x3_blocks(cl_vol, r_cl, 16, rng, stratified=True)
    del cl_vol

    args.out_pack.parent.mkdir(parents=True, exist_ok=True)
    sz, sy, sx = plume_slab.shape
    with open(args.out_pack, "wb") as f:
        f.write(
            struct.pack(
                "<5I3f3I",
                SDRB_PACK_MAGIC,
                1,
                len(tc_blocks),
                len(qv_blocks),
                len(cl_blocks),
                r_tc,
                r_qv,
                r_cl,
                sx,
                sy,
                sz,
            )
        )
        f.write(tc_blocks.tobytes(order="C"))
        f.write(qv_blocks.tobytes(order="C"))
        f.write(cl_blocks.tobytes(order="C"))
        f.write(plume_slab.tobytes(order="C"))

    print(
        f"[sdrbench] Exported held-out pack -> {args.out_pack} ({args.out_pack.stat().st_size / 1024:.1f} KB) | "
        f"Global Ranges: TC={r_tc:.3f} C, QVAPOR={r_qv:.5f} kg/kg, CLOUD={r_cl:.5f} | PlumeSlab={sx}x{sy}x{sz}"
    )


if __name__ == "__main__":
    main()
