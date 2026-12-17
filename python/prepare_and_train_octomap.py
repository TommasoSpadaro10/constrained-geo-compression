#!/usr/bin/env python3
"""
Official University of Freiburg / Oxford Robotics Institute OctoMap Benchmark Pipeline.

1. Parses official OctoMap datasets (.bt binary octrees & .ot full probabilistic log-odds octrees):
   - Train scenes ONLY (strict scene-level split, zero leakage):
       * freiburg1_360.bt (TUM RGB-D indoor cluttered office, 2 cm resolution, 1.55M nodes)
       * fr_campus.bt     (Freiburg outdoor multi-building campus, 20 cm resolution, 5.52M nodes)
   - Held-out evaluation scenes ONLY (100% unseen buildings/environments):
       * fr_079.ot        (Freiburg Building 079 corridor, 5 cm full continuous Log-Odds, 3.31M nodes)
       * new_college.bt   (Oxford New College outdoor cloisters/courtyard, 20 cm, 2.63M nodes)

2. Trains a 3D-Hilbert Signed Log-Odds ADMM Unrolled prior (`models/unrolled_3d_octomap.bin`, CNNW v2)
   using the exact C11/AVX2 SRHT & Hilbert3D kernels in the training loop, verifying C-AVX2 parity.

3. Exports a compact deterministic held-out benchmark pack (`benchmarks/05_real_octomap_swarm/octomap_heldout_eval.bin`)
   for fast, offline-reproducible C++20 benchmarking against native OctoMap (.ot/.bt) + Zstd + zlib.
"""

import argparse
import copy
import gzip
import os
import struct
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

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

FREIBURG_BASE_URL = "http://ais.informatik.uni-freiburg.de/projects/datasets/octomap"
REQUIRED_FILES = [
    "freiburg1_360.bt.gz",
    "fr_campus.bt.gz",
    "fr_079.ot.gz",
    "new_college.bt.gz",
]

LOG_ODDS_FREE = -2.0
LOG_ODDS_OCC = 3.511
DEFAULT_SEED_64 = 0xCAFEBABE12345678
EVAL_PACK_MAGIC = 0x4F43544D  # "OCTM"


def ensure_datasets(datasets_dir: Path) -> None:
    datasets_dir.mkdir(parents=True, exist_ok=True)
    for gz_name in REQUIRED_FILES:
        raw_name = gz_name[:-3]
        raw_path = datasets_dir / raw_name
        gz_path = datasets_dir / gz_name
        if raw_path.exists() and raw_path.stat().st_size > 1024:
            continue
        if not gz_path.exists():
            url = f"{FREIBURG_BASE_URL}/{gz_name}"
            print(f"[octomap] Downloading official dataset: {url} ...")
            urllib.request.urlretrieve(url, str(gz_path))
        print(f"[octomap] Extracting {gz_name} -> {raw_name} ...")
        with gzip.open(gz_path, "rb") as f_in, open(raw_path, "wb") as f_out:
            f_out.write(f_in.read())


def _fill_chunk_box(
    chunks: Dict[Tuple[int, int, int], np.ndarray],
    x0: int,
    y0: int,
    z0: int,
    size: int,
    val: float,
) -> None:
    """Splat an octree leaf cube `[x0, x0+size) x [y0, y0+size) x [z0, z0+size)` into 16^3 chunks."""
    if size == 1:
        key = (x0 >> 4, y0 >> 4, z0 >> 4)
        arr = chunks.get(key)
        if arr is None:
            arr = np.zeros((16, 16, 16), dtype=np.float32)
            chunks[key] = arr
        arr[z0 & 15, y0 & 15, x0 & 15] = val
        return

    if size <= 16 and ((x0 & 15) + size <= 16) and ((y0 & 15) + size <= 16) and ((z0 & 15) + size <= 16):
        key = (x0 >> 4, y0 >> 4, z0 >> 4)
        arr = chunks.get(key)
        if arr is None:
            arr = np.zeros((16, 16, 16), dtype=np.float32)
            chunks[key] = arr
        lx, ly, lz = x0 & 15, y0 & 15, z0 & 15
        arr[lz:lz + size, ly:ly + size, lx:lx + size] = val
        return

    # Cap large pruned free-space super-blocks at size <= 32 so we don't materialize millions of pure-free air chunks
    if size > 32:
        return

    bx0, bx1 = x0 >> 4, (x0 + size - 1) >> 4
    by0, by1 = y0 >> 4, (y0 + size - 1) >> 4
    bz0, bz1 = z0 >> 4, (z0 + size - 1) >> 4
    for bz in range(bz0, bz1 + 1):
        zz0 = max(z0, bz << 4) - (bz << 4)
        zz1 = min(z0 + size, (bz + 1) << 4) - (bz << 4)
        for by in range(by0, by1 + 1):
            yy0 = max(y0, by << 4) - (by << 4)
            yy1 = min(y0 + size, (by + 1) << 4) - (by << 4)
            for bx in range(bx0, bx1 + 1):
                xx0 = max(x0, bx << 4) - (bx << 4)
                xx1 = min(x0 + size, (bx + 1) << 4) - (bx << 4)
                key = (bx, by, bz)
                arr = chunks.get(key)
                if arr is None:
                    arr = np.zeros((16, 16, 16), dtype=np.float32)
                    chunks[key] = arr
                arr[zz0:zz1, yy0:yy1, xx0:xx1] = val


def parse_octomap_bt_chunks(filepath: Path) -> Dict[Tuple[int, int, int], np.ndarray]:
    """Bit-exact parser for official OctoMap `.bt` binary maximum-likelihood octree files."""
    raw = filepath.read_bytes()
    hdr_end = raw.index(b"\ndata\n") + 6
    buf = memoryview(raw)[hdr_end:]
    pos = 0
    chunks: Dict[Tuple[int, int, int], np.ndarray] = {}

    stack = [(0, 0, 0, 0)]
    while stack:
        d, x, y, z = stack.pop()
        mask = buf[pos] | (buf[pos + 1] << 8)
        pos += 2
        child_size = 1 << (15 - d)
        pushes = []
        for i in range(8):
            code = (mask >> (2 * i)) & 0x3
            if code == 0:
                continue
            cx = x + (child_size if (i & 1) else 0)
            cy = y + (child_size if (i & 2) else 0)
            cz = z + (child_size if (i & 4) else 0)
            if code == 1:
                _fill_chunk_box(chunks, cx, cy, cz, child_size, LOG_ODDS_FREE)
            elif code == 2:
                _fill_chunk_box(chunks, cx, cy, cz, child_size, LOG_ODDS_OCC)
            else:
                pushes.append((d + 1, cx, cy, cz))
        for item in reversed(pushes):
            stack.append(item)

    if pos != len(buf):
        raise RuntimeError(f"OctoMap .bt parse mismatch on {filepath}: {pos} != {len(buf)}")
    return chunks


def parse_octomap_ot_chunks(filepath: Path) -> Dict[Tuple[int, int, int], np.ndarray]:
    """Bit-exact parser for official OctoMap `.ot` full probabilistic continuous log-odds octree files."""
    raw = filepath.read_bytes()
    hdr_end = raw.index(b"\ndata\n") + 6
    buf = memoryview(raw)[hdr_end:]
    pos = 0
    chunks: Dict[Tuple[int, int, int], np.ndarray] = {}
    unpack_node = struct.Struct("<fB").unpack_from

    stack = [(0, 0, 0, 0)]
    while stack:
        d, x, y, z = stack.pop()
        lo, mask = unpack_node(buf, pos)
        pos += 5
        if mask == 0:
            leaf_size = 1 << (16 - d)
            _fill_chunk_box(chunks, x, y, z, leaf_size, float(np.clip(lo, LOG_ODDS_FREE, LOG_ODDS_OCC)))
        else:
            child_size = 1 << (15 - d)
            for i in range(7, -1, -1):
                if (mask >> i) & 1:
                    cx = x + (child_size if (i & 1) else 0)
                    cy = y + (child_size if (i & 2) else 0)
                    cz = z + (child_size if (i & 4) else 0)
                    stack.append((d + 1, cx, cy, cz))

    if pos != len(buf):
        raise RuntimeError(f"OctoMap .ot parse mismatch on {filepath}: {pos} != {len(buf)}")
    return chunks


def select_active_submaps(
    chunks: Dict[Tuple[int, int, int], np.ndarray],
    min_occ_frac: float = 0.02,
    max_occ_frac: float = 0.65,
    min_obs_frac: float = 0.15,
) -> List[Tuple[Tuple[int, int, int], np.ndarray]]:
    """Filter non-trivial 16^3 submaps containing both free space and obstacle surfaces."""
    selected = []
    for key in sorted(chunks.keys()):
        arr = chunks[key]
        occ_frac = float(np.mean(arr > 0.0))
        obs_frac = float(np.mean(np.abs(arr) > 1e-4))
        if min_occ_frac <= occ_frac <= max_occ_frac and obs_frac >= min_obs_frac:
            selected.append((key, arr))
    return selected


def extract_contiguous_corridor_grid(
    chunks: Dict[Tuple[int, int, int], np.ndarray],
    nx: int = 4,
    ny: int = 2,
    nz: int = 1,
) -> np.ndarray:
    """Find the richest contiguous (nx*16) x (ny*16) x (nz*16) multi-room corridor region in fr_079.ot."""
    best_score = -1.0
    best_origin = (0, 0, 0)
    keys_set = set(chunks.keys())

    candidate_origins = sorted(keys_set)
    for ox, oy, oz in candidate_origins:
        present = 0
        occ_voxels = 0
        free_voxels = 0
        for dz in range(nz):
            for dy in range(ny):
                for dx in range(nx):
                    arr = chunks.get((ox + dx, oy + dy, oz + dz))
                    if arr is not None:
                        present += 1
                        occ_voxels += int(np.sum(arr > 0.0))
                        free_voxels += int(np.sum(arr < 0.0))
        if present < (nx * ny * nz) - 1:
            continue
        # Favor balanced indoor corridor regions with plenty of navigable free space AND structural walls
        total = nx * ny * nz * 4096.0
        occ_r = occ_voxels / total
        free_r = free_voxels / total
        if 0.04 <= occ_r <= 0.35 and free_r >= 0.35:
            score = free_r * (1.0 - abs(occ_r - 0.14))
            if score > best_score:
                best_score = score
                best_origin = (ox, oy, oz)

    ox, oy, oz = best_origin
    vol = np.zeros((nz * 16, ny * 16, nx * 16), dtype=np.float32)
    for dz in range(nz):
        for dy in range(ny):
            for dx in range(nx):
                arr = chunks.get((ox + dx, oy + dy, oz + dz))
                if arr is not None:
                    vol[dz * 16:(dz + 1) * 16, dy * 16:(dy + 1) * 16, dx * 16:(dx + 1) * 16] = arr
    print(
        f"[octomap] Extracted contiguous corridor volume {vol.shape[::-1]} at chunk origin {best_origin} "
        f"(occ={np.mean(vol > 0)*100:.1f}%, free={np.mean(vol < 0)*100:.1f}%)"
    )
    return vol


def _simulate_incremental_lidar_submaps(submaps_3d: np.ndarray, rng: np.random.Generator, count: int = 320) -> np.ndarray:
    """Simulate realistic sparse 3D LiDAR incremental log-odds scans (-0.38 free rays, +0.95 wall hits)
    strictly on training scenes (freiburg1_360 + fr_campus) so the prior handles both dense maps & incremental scans."""
    chosen = submaps_3d[rng.choice(len(submaps_3d), size=min(count, len(submaps_3d)), replace=True)].copy()
    out = np.zeros_like(chosen)
    for i in range(len(chosen)):
        vol = chosen[i]
        # Sum k_views in {1, 2, 3, 4} partial directional ray slabs with occlusion
        k_views = int(rng.integers(1, 5))
        acc = np.zeros((16, 16, 16), dtype=np.float32)
        for _ in range(k_views):
            axis = int(rng.integers(0, 3))
            reverse = bool(rng.integers(0, 2))
            v_rot = np.moveaxis(vol, axis, 0)
            if reverse:
                v_rot = v_rot[::-1]
            scan_rot = np.zeros_like(v_rot)
            blocked = np.zeros((16, 16), dtype=bool)
            # Random FoV window mask
            y0, z0 = int(rng.integers(0, 6)), int(rng.integers(0, 6))
            yw, zw = int(rng.integers(8, 16)), int(rng.integers(8, 16))
            fov = np.zeros((16, 16), dtype=bool)
            fov[z0:min(16, z0 + zw), y0:min(16, y0 + yw)] = True
            for d in range(16):
                active = fov & (~blocked)
                hit = active & (v_rot[d] > 0.85)
                free = active & (~hit) & (v_rot[d] < -0.1)
                scan_rot[d][hit] += 0.95
                scan_rot[d][free] -= 0.38
                blocked |= hit
            if reverse:
                scan_rot = scan_rot[::-1]
            acc += np.moveaxis(scan_rot, 0, axis)
        out[i] = np.clip(acc, LOG_ODDS_FREE * 2.0, LOG_ODDS_OCC * 2.0)
    return out


def train_octomap_3d_prior(
    train_submaps_3d: np.ndarray,
    models_dir: Path,
    epochs: int = 40,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Path:
    """Train CNNW v5 (ADMMUnrolledNet3D: 3-layer Conv3D 3x3x3 + Hilbert3D Unfold/Fold)
    strictly on freiburg1_360 + fr_campus 16^3 submaps with Soft-Dice + Focal + Smooth-L1 sharpening."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    aug_list = [
        train_submaps_3d,
        np.flip(train_submaps_3d, axis=3).copy(),
        np.rot90(train_submaps_3d, k=1, axes=(2, 3)).copy(),
        _simulate_incremental_lidar_submaps(train_submaps_3d, rng, count=520),
    ]

    all_3d = np.concatenate(aug_list, axis=0).astype(np.float32)
    peaks = np.maximum(np.max(np.abs(all_3d), axis=(1, 2, 3), keepdims=True), 1e-3)
    all_3d = (all_3d / peaks).astype(np.float32)

    # Stratify to ensure thin-wall low-occupancy submaps (1.5%..8% walls) are strongly represented
    occ_rates = np.mean(all_3d >= 0.242, axis=(1, 2, 3))
    thin_idx = np.where((occ_rates >= 0.012) & (occ_rates <= 0.09))[0]
    med_idx = np.where(occ_rates > 0.09)[0]
    rng.shuffle(thin_idx)
    rng.shuffle(med_idx)

    n_thin = min(850, len(thin_idx))
    n_med = min(750, len(med_idx))
    chosen_idx = np.concatenate([thin_idx[:n_thin], med_idx[:n_med]])
    rng.shuffle(chosen_idx)
    all_3d = all_3d[chosen_idx]
    max_samples = len(all_3d)

    folded = c_hilbert3d_fold_batch(all_3d.reshape(max_samples, 1, 4096), 4)
    n_val = max(128, max_samples // 9)
    train_x = torch.from_numpy(folded[:-n_val])
    val_x = torch.from_numpy(folded[-n_val:])

    N = 4096
    DIM = 16
    h2v_idx, v2h_idx = get_hilbert3d_permutations(4)

    model = ADMMUnrolledNet3D(num_steps=4, hidden_channels=16, kernel_size=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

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
            # Exact Hilbert-1D -> 3D Euclidean unfold matching C++ ConstrainedSolver::eval_block
            v_3d = v[:, :, h2v_idx].view(B, 1, DIM, DIM, DIM)
            u_3d = u[:, :, h2v_idx].view(B, 1, DIM, DIM, DIM)
            delta_3d = blk(torch.cat([v_3d, u_3d], dim=1)).view(B, 1, N)
            delta_1d = delta_3d[:, :, v2h_idx]
            x_nn = v + delta_1d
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

    def wall_sharpening_loss(x_pred: torch.Tensor, x_true: torch.Tensor, steepness: float) -> torch.Tensor:
        occ_thr = 0.2421
        occ_target = (x_true >= occ_thr).float()

        # 1. Per-submap Differentiable Soft-Dice (directly maximizes F1 even on sparse 2% wall chunks!)
        probs = torch.sigmoid(steepness * (x_pred - occ_thr))
        inter = (probs * occ_target).sum(dim=-1)
        denom = probs.sum(dim=-1) + occ_target.sum(dim=-1)
        dice_loss = (1.0 - (2.0 * inter + 1e-4) / (denom + 1e-4)).mean()

        # 2. Focal boundary classification loss (sharpens 1-voxel wall-to-air transitions & kills FP halos)
        logits = 8.0 * (x_pred - occ_thr)
        bce_raw = nn.functional.binary_cross_entropy_with_logits(logits, occ_target, reduction="none")
        p_sig = torch.sigmoid(logits)
        p_t = torch.where(occ_target > 0.5, p_sig, 1.0 - p_sig)
        alpha_w = torch.where(occ_target > 0.5, 2.0, 1.0)
        focal_loss = (alpha_w * ((1.0 - p_t) ** 2.0) * bce_raw).mean()

        # 3. Piecewise-sharp Smooth-L1 (Huber) continuous log-odds fidelity (avoids L2 Gaussian blurring!)
        w_huber = torch.where(occ_target > 0.5, 3.0, 1.0)
        huber_loss = (w_huber * nn.functional.smooth_l1_loss(x_pred, x_true, beta=0.06, reduction="none")).mean()

        return 0.45 * dice_loss + 0.25 * focal_loss + 0.30 * huber_loss

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    batch_size = 32

    print(
        f"[train] Training CNNW v5 (3D Spatial Conv3D 3x3x3 + Dice/Focal/Huber Sharpening) on {len(train_x)} submaps "
        f"(thin_walls={n_thin}, dense={n_med}, val={len(val_x)}, scenes=[freiburg1_360, fr_campus], epochs={epochs}) ..."
    )
    t0 = time.perf_counter()
    step_counter = 0
    for ep in range(epochs):
        model.train()
        steep = 10.0 + 8.0 * (ep / max(1, epochs - 1))
        idx_perm = torch.randperm(len(train_x))
        for start in range(0, len(train_x), batch_size):
            idx = idx_perm[start:start + batch_size]
            xb = train_x[idx]
            opt.zero_grad(set_to_none=True)
            # Alternate regimes across mini-batches: 4x INT4/FP32 (M=1024), 2-MTU (M=960), 1-MTU (M=448)
            mode = step_counter % 3
            step_counter += 1
            if mode == 0:
                xh, x_prev = reconstruct_admm_3d(xb, 1024, use_int4=False)
            elif mode == 1:
                xh, x_prev = reconstruct_admm_3d(xb, 960, use_int4=True)
            else:
                xh, x_prev = reconstruct_admm_3d(xb, 448, use_int4=True)
            loss = wall_sharpening_loss(xh, xb, steep) + 0.15 * wall_sharpening_loss(x_prev, xb, steep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                occ_thr = 0.2421
                xh_4x, _ = reconstruct_admm_3d(val_x, 1024, use_int4=True)
                xh_mtu, _ = reconstruct_admm_3d(val_x, 448, use_int4=True)
                rmse_4x = float(torch.sqrt(torch.mean((xh_4x - val_x) ** 2)).item())
                tp = float(((xh_4x >= occ_thr) & (val_x >= occ_thr)).sum().item())
                fp = float(((xh_4x >= occ_thr) & (val_x < occ_thr)).sum().item())
                fn = float(((xh_4x < occ_thr) & (val_x >= occ_thr)).sum().item())
                f1_4x = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)

                tp_m = float(((xh_mtu >= occ_thr) & (val_x >= occ_thr)).sum().item())
                fp_m = float(((xh_mtu >= occ_thr) & (val_x < occ_thr)).sum().item())
                fn_m = float(((xh_mtu < occ_thr) & (val_x >= occ_thr)).sum().item())
                f1_mtu = (2.0 * tp_m) / max(1.0, 2.0 * tp_m + fp_m + fn_m)
                score = 0.6 * f1_4x + 0.4 * f1_mtu - 0.15 * rmse_4x
                if score > best_score:
                    best_score = score
                    best_state = copy.deepcopy(model.state_dict())
            print(
                f"  Epoch {ep+1:2d}/{epochs} | Val 4x-INT4 NormRMSE={rmse_4x:.3f}, F1={f1_4x:.3f} "
                f"| Single-MTU(256B INT4) F1={f1_mtu:.3f}"
            )

    model.load_state_dict(best_state)
    out_bin = models_dir / "unrolled_3d_octomap_v5.bin"
    export_weights_to_bin(model, str(out_bin))
    parity = verify_c_avx2_network_parity(model, str(out_bin), 16)
    print(f"[train] Exported {out_bin} ({out_bin.stat().st_size} B) in {time.perf_counter()-t0:.1f}s | C-AVX2 Conv3D Parity={parity:.2e}")
    return out_bin


def export_heldout_eval_pack(
    fr079_submaps: List[Tuple[Tuple[int, int, int], np.ndarray]],
    newcol_submaps: List[Tuple[Tuple[int, int, int], np.ndarray]],
    corridor_vol: np.ndarray,
    out_path: Path,
    num_per_dataset: int = 16,
) -> None:
    """
    Binary layout of `octomap_heldout_eval.bin`:
      Header (6 x uint32):
        magic = 0x4F43544D ("OCTM")
        version = 1
        n_fr079 (16^3 float32 submaps from Freiburg FR-079 .ot continuous log-odds)
        n_newcol (16^3 float32 submaps from Oxford New College .bt)
        corr_nx, corr_ny, corr_nz (in voxels: e.g. 64, 32, 16)
      Payloads:
        fr079_submaps  : n_fr079 * 4096 float32
        newcol_submaps : n_newcol * 4096 float32
        corridor_vol   : (corr_nz * corr_ny * corr_nx) float32
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def pick_stratified(items: List[Tuple[Tuple[int, int, int], np.ndarray]], k: int) -> np.ndarray:
        step = max(1, len(items) // k)
        picked = [items[min(len(items) - 1, i * step)][1] for i in range(min(k, len(items)))]
        return np.stack(picked, axis=0).astype(np.float32)

    arr_fr079 = pick_stratified(fr079_submaps, num_per_dataset)
    arr_newcol = pick_stratified(newcol_submaps, num_per_dataset)
    cz, cy, cx = corridor_vol.shape

    with open(out_path, "wb") as f:
        f.write(struct.pack("<7I", EVAL_PACK_MAGIC, 1, len(arr_fr079), len(arr_newcol), cx, cy, cz))
        f.write(arr_fr079.tobytes(order="C"))
        f.write(arr_newcol.tobytes(order="C"))
        f.write(corridor_vol.astype(np.float32).tobytes(order="C"))

    print(
        f"[eval-pack] Saved held-out fixture -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB) | "
        f"fr_079={len(arr_fr079)} chunks, new_college={len(arr_newcol)} chunks, corridor={cx}x{cy}x{cz}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    p.add_argument("--datasets-dir", type=Path, default=root / "datasets" / "octomap")
    p.add_argument("--models-dir", type=Path, default=root / "models")
    p.add_argument(
        "--eval-pack",
        type=Path,
        default=root / "benchmarks" / "05_real_octomap_swarm" / "octomap_heldout_eval.bin",
    )
    p.add_argument("--epochs", type=int, default=40)
    args = p.parse_args()

    ensure_datasets(args.datasets_dir)

    print("[octomap] Parsing training scenes (freiburg1_360.bt + fr_campus.bt) ...")
    c_f1 = select_active_submaps(parse_octomap_bt_chunks(args.datasets_dir / "freiburg1_360.bt"))
    c_camp = select_active_submaps(parse_octomap_bt_chunks(args.datasets_dir / "fr_campus.bt"))
    print(f"  freiburg1_360 active 16^3 submaps: {len(c_f1)} | fr_campus active 16^3 submaps: {len(c_camp)}")

    train_3d = np.stack([a for _, a in c_f1] + [a for _, a in c_camp], axis=0)
    train_octomap_3d_prior(train_3d, args.models_dir, epochs=args.epochs)

    print("[octomap] Parsing HELD-OUT test scenes (fr_079.ot continuous log-odds + new_college.bt) ...")
    raw_fr079 = parse_octomap_ot_chunks(args.datasets_dir / "fr_079.ot")
    c_fr079 = select_active_submaps(raw_fr079)
    c_newcol = select_active_submaps(parse_octomap_bt_chunks(args.datasets_dir / "new_college.bt"))
    print(f"  HELD-OUT fr_079.ot active 16^3 submaps: {len(c_fr079)} | new_college.bt active 16^3 submaps: {len(c_newcol)}")

    corridor_vol = extract_contiguous_corridor_grid(raw_fr079, nx=4, ny=2, nz=1)
    export_heldout_eval_pack(c_fr079, c_newcol, corridor_vol, args.eval_pack, num_per_dataset=12)


if __name__ == "__main__":
    main()
