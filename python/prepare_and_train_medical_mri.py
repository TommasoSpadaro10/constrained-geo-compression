#!/usr/bin/env python3
"""
Clinical Medical MRI Benchmark Preparation & Constrained Unrolled Prior Trainer (CNNW v6 & CNNW v7).

Two Official Clinical Datasets — Strict Zero-Data-Leakage Protocol:
  1. Scanner Acceleration (Raw Complex k-Space, Zero Inverse Crime):
     - Dataset: Stanford Hospital 3.0T GE FSE Raw Multi-Coil ISMRMRD (.h5) from mridata.org.
     - Split  : Train strictly on distinct patient scans P_train; evaluate strictly on unseen patient P_test.
     - Models : `models/unrolled_2d_mri_kspace_v7_fast_h8.bin` (1xH8, 4.7 KB L1d)
                `models/unrolled_2d_mri_kspace_v7_h16.bin`     (3xH16 ADMM, 41.9 KB)

  2. 3D Volumetric Multi-Contrast Brain MRI Compression (Tele-Radiology & PACS Archival):
     - Dataset: Imperial College London IXI Multi-Hospital Brain MRI (.nii.gz).
     - Split  : Train ONLY on Guy's Hospital (1.5T) T1 scans (`*-Guys-*-T1.nii.gz`).
                Evaluate strictly on unseen Hammersmith Hospital (3.0T) scans (`*-HH-*.nii.gz`)
                across THREE clinical modalities: T1, T2 (unseen contrast), and MRA (unseen vascular angiography).
     - Models : `models/unrolled_3d_mri_dct_v6_fast_h4.bin` (1xH4, 3.9 KB L1d)
                `models/unrolled_3d_mri_dct_v6_h8.bin`      (1xH8, 11.3 KB L1d)

Exports compact deterministic held-out clinical evaluation fixture:
  `benchmarks/08_medical_mri/medical_mri_heldout.bin` ("MMRI" v1).
"""

import argparse
import copy
import gzip
import math
import struct
import time
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from constrained_unrolled_net import (
    ADMMComplexKSpaceNet2D,
    ADMMUnrolledNet3D,
    export_weights_to_bin,
    get_dct3d_mode_order,
    verify_c_avx2_fft2d_parity,
    verify_c_avx2_network_parity,
)
from train_sdrbench_dct_v6 import (
    build_dct16_matrix,
    compute_grad3d_mag_torch,
    dct3d_torch,
    idct3d_torch,
    quantize_band_ste,
)

MMRI_MAGIC = 0x49524D4D  # "MMRI"
SLICE_DIM = 128


# =============================================================================
# 1. ZERO-DEPENDENCY PURE-PYTHON NIFTI-1 (.nii.gz) 3D CLINICAL VOLUME LOADER
# =============================================================================

_NIFTI_DTYPES = {
    2: "u1",
    4: "i2",
    8: "i4",
    16: "f4",
    64: "f8",
    256: "i1",
    512: "u2",
    768: "u4",
}


def load_nifti_3d_f32(path: Path) -> Tuple[np.ndarray, float]:
    """Load a 3D clinical NIfTI-1 (.nii.gz) MRI volume into (Z, Y, X) float32 + global dynamic range R."""
    with gzip.open(str(path), "rb") as f:
        raw = f.read()
    if len(raw) < 352:
        raise RuntimeError(f"NIfTI file too small: {path}")

    endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    if struct.unpack(endian + "i", raw[:4])[0] != 348:
        raise RuntimeError(f"Invalid NIfTI-1 sizeof_hdr in {path}")

    dims = struct.unpack(endian + "8h", raw[40:56])
    nx, ny, nz = int(dims[1]), int(dims[2]), int(dims[3])
    datatype, _ = struct.unpack(endian + "2h", raw[70:74])
    vox_offset = max(352, int(struct.unpack(endian + "f", raw[108:112])[0]))
    scl_slope, scl_inter = struct.unpack(endian + "2f", raw[112:120])

    if datatype not in _NIFTI_DTYPES:
        raise RuntimeError(f"Unsupported NIfTI datatype={datatype} in {path}")
    dt = np.dtype(endian + _NIFTI_DTYPES[datatype])
    count = nx * ny * nz
    arr = np.frombuffer(raw, dtype=dt, offset=vox_offset, count=count).astype(np.float32)
    if np.isfinite(scl_slope) and abs(scl_slope) > 1e-12:
        arr = arr * float(scl_slope) + (float(scl_inter) if np.isfinite(scl_inter) else 0.0)

    # NIfTI stores X fastest, then Y, then Z -> reshape (nz, ny, nx) directly gives (Z, Y, X)!
    vol = np.ascontiguousarray(arr.reshape((nz, ny, nx)), dtype=np.float32)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
    g_range = float(np.max(vol) - np.min(vol))
    return vol, max(1e-6, g_range)


def extract_brain_16x3_blocks_from_files(
    paths: List[Path],
    max_blocks: int,
    rng: np.random.Generator,
    stratified: bool = False,
) -> Tuple[np.ndarray, float]:
    """Stream NIfTI volumes one at a time (<100 MB RAM) and extract intracranial 16x16x16 3D MRI blocks."""
    candidates = []
    max_global_range = 1.0
    for p in paths:
        vol, g_rng = load_nifti_3d_f32(p)
        max_global_range = max(max_global_range, g_rng)
        nz, ny, nx = vol.shape
        fg_thresh = 0.04 * g_rng
        min_std = 0.012 * g_rng
        for z0 in range(8, max(9, nz - 20), 16):
            for y0 in range(16, max(17, ny - 24), 16):
                for x0 in range(16, max(17, nx - 24), 16):
                    if z0 + 16 > nz or y0 + 16 > ny or x0 + 16 > nx:
                        continue
                    blk = vol[z0:z0 + 16, y0:y0 + 16, x0:x0 + 16]
                    if float(np.mean(blk)) < fg_thresh:
                        continue
                    s = float(np.std(blk))
                    if s >= min_std:
                        candidates.append((s, blk.copy()))
        del vol

    if not candidates:
        raise RuntimeError("No intracranial 16^3 MRI blocks extracted.")

    candidates.sort(key=lambda t: t[0])
    k = min(max_blocks, len(candidates))
    if stratified:
        idxs = np.linspace(0, len(candidates) - 1, k, dtype=np.int64)
        out = np.stack([candidates[i][1] for i in idxs], axis=0).astype(np.float32)
    else:
        perm = rng.permutation(len(candidates))[:k]
        out = np.stack([candidates[i][1] for i in perm], axis=0).astype(np.float32)
    return out, max_global_range


def extract_brain_slab(vol: np.ndarray, nx_s: int, ny_s: int, nz_s: int) -> np.ndarray:
    """Extract the most anatomically detailed central (nz_s, ny_s, nx_s) intracranial brain slab."""
    nz, ny, nx = vol.shape
    best_std = -1.0
    best = None
    for z0 in range(max(0, nz // 6), max(1, (5 * nz) // 6 - nz_s), 8):
        for y0 in range(max(0, ny // 6), max(1, (5 * ny) // 6 - ny_s), 16):
            for x0 in range(max(0, nx // 6), max(1, (5 * nx) // 6 - nx_s), 16):
                if z0 + nz_s > nz or y0 + ny_s > ny or x0 + nx_s > nx:
                    continue
                slab = vol[z0:z0 + nz_s, y0:y0 + ny_s, x0:x0 + nx_s]
                s = float(np.std(slab))
                if s > best_std:
                    best_std = s
                    best = slab.copy()
    if best is None:
        cz = max(0, (nz - nz_s) // 2)
        cy = max(0, (ny - ny_s) // 2)
        cx = max(0, (nx - nx_s) // 2)
        best = vol[cz:cz + nz_s, cy:cy + ny_s, cx:cx + nx_s].copy()
    return np.ascontiguousarray(best, dtype=np.float32)


# =============================================================================
# 2. STANFORD CLINICAL ISMRMRD (.h5) STREAMING RAW COMPLEX K-SPACE EXTRACTOR
# =============================================================================

def extract_stanford_complex_slices(h5_path: Path, out_dim: int = SLICE_DIM) -> np.ndarray:
    """Stream raw multi-coil ISMRMRD clinical k-space one slice at a time (<100 MB RAM) and extract
    dominant SVD virtual-coil complex (Re, Im) images preserving true scanner phase & thermal noise."""
    slices_out = []
    with h5py.File(str(h5_path), "r") as f:
        d = f["dataset/data"]
        heads = d["head"]
        n_ro = int(heads["number_of_samples"].max())
        n_coils = int(heads["active_channels"].max())
        pe_steps = heads["idx"]["kspace_encode_step_1"]
        slice_ids = heads["idx"]["slice"]
        n_pe = int(pe_steps.max()) + 1
        unique_slices = np.unique(slice_ids)

        raw_candidates = []
        for sid in unique_slices:
            rec_indices = np.where(slice_ids == sid)[0]
            if len(rec_indices) < 16:
                continue
            ksp = np.zeros((n_coils, n_pe, n_ro), dtype=np.complex64)
            cnt = np.zeros((n_pe,), dtype=np.float32)
            for ridx in rec_indices:
                pe = int(pe_steps[ridx])
                if cnt[pe] > 0.0:
                    # Avoid destructive interference (+S - S = 0) in RF phase-cycled / multi-echo GE FSE sequences
                    continue
                arr = d[int(ridx)]["data"]
                c_expected = n_coils * n_ro * 2
                if arr.size < c_expected:
                    continue
                cplx = arr[:c_expected].view(np.complex64).reshape(n_coils, n_ro)
                ksp[:, pe, :] = cplx
                cnt[pe] = 1.0
            nz_mask = cnt > 0
            ksp[:, nz_mask, :] /= cnt[nz_mask][None, :, None]

            # Auto-center raw spin-echo k=0 DC peak (handles GE asymmetric/fractional echo & off-center phase-encode)
            ksp_rss = np.sqrt(np.sum(np.abs(ksp) ** 2, axis=0))
            ky_echo, kx_echo = np.unravel_index(int(np.argmax(ksp_rss)), ksp_rss.shape)
            ksp_zero_dc = np.roll(ksp, (-int(ky_echo), -int(kx_echo)), axis=(-2, -1))

            # Orthonormal centered 2D IFFT from echo-aligned k-space to multi-coil complex image space
            img_coils = np.fft.fftshift(
                np.fft.ifft2(ksp_zero_dc, axes=(-2, -1), norm="ortho"),
                axes=(-2, -1),
            ).astype(np.complex64)

            if img_coils.shape[1] < out_dim or img_coils.shape[2] < out_dim:
                pad_h = max(out_dim, img_coils.shape[1])
                pad_w = max(out_dim, img_coils.shape[2])
                canvas = np.zeros((n_coils, pad_h, pad_w), dtype=np.complex64)
                y0 = (pad_h - img_coils.shape[1]) // 2
                x0 = (pad_w - img_coils.shape[2]) // 2
                canvas[:, y0:y0 + img_coils.shape[1], x0:x0 + img_coils.shape[2]] = img_coils
                img_coils = canvas

            # Downsample high-oversampled readout/phase dimensions (>= 2*out_dim) via 2x complex anti-aliasing filter
            while img_coils.shape[2] >= 2 * out_dim:
                w2 = (img_coils.shape[2] // 2) * 2
                img_coils = 0.5 * (img_coils[:, :, :w2:2] + img_coils[:, :, 1:w2:2])
            while img_coils.shape[1] >= 2 * out_dim:
                h2 = (img_coils.shape[1] // 2) * 2
                img_coils = 0.5 * (img_coils[:, :h2:2, :] + img_coils[:, 1:h2:2, :])

            # Center 128x128 diagnostic ROI on the coil-combined RSS anatomical energy centroid
            rss_2d = np.sqrt(np.sum(np.abs(img_coils) ** 2, axis=0))
            w_mass = float(np.sum(rss_2d)) + 1e-12
            yy, xx = np.indices(rss_2d.shape, dtype=np.float32)
            cy_c = int(round(float(np.sum(yy * rss_2d)) / w_mass))
            cx_c = int(round(float(np.sum(xx * rss_2d)) / w_mass))
            cy = min(max(0, cy_c - out_dim // 2), img_coils.shape[1] - out_dim)
            cx = min(max(0, cx_c - out_dim // 2), img_coils.shape[2] - out_dim)
            crop = img_coils[:, cy:cy + out_dim, cx:cx + out_dim]

            # Dominant SVD virtual coil + residual linear-phase DC Fine-Alignment
            flat = crop.reshape(n_coils, -1)
            gram = flat @ flat.conj().T
            _, eigvecs = np.linalg.eigh(gram)
            u_dom = eigvecs[:, -1]
            anchor = u_dom[int(np.argmax(np.abs(u_dom)))]
            if abs(anchor) > 1e-12:
                u_dom = u_dom * np.conj(anchor / abs(anchor))
            vcoil = np.tensordot(np.conj(u_dom), crop, axes=([0], [0])).astype(np.complex64)

            # Ensure post-crop virtual-coil k-space DC sits strictly at DFT (0, 0)
            vc_fft = np.fft.fft2(vcoil, norm="ortho")
            dy0, dx0 = np.unravel_index(int(np.argmax(np.abs(vc_fft))), vc_fft.shape)
            if dy0 != 0 or dx0 != 0:
                vcoil = np.fft.ifft2(np.roll(vc_fft, (-int(dy0), -int(dx0)), axis=(-2, -1)), norm="ortho").astype(np.complex64)

            mag = np.abs(vcoil)
            peak = float(np.max(mag))
            if peak > 1e-6:
                raw_candidates.append((float(np.mean(mag)), peak, vcoil))

        if not raw_candidates:
            raise RuntimeError(f"No valid complex MRI slices found in {h5_path}")

        med_energy = float(np.median([c[0] for c in raw_candidates]))
        for mean_m, peak, vc in raw_candidates:
            if mean_m >= 0.25 * med_energy:
                vc_norm = vc / peak
                planar = np.stack([vc_norm.real, vc_norm.imag], axis=0).astype(np.float32)
                slices_out.append(planar)

    return np.stack(slices_out, axis=0)


# =============================================================================
# 3. BIT-IDENTICAL CLINICAL K-SPACE MASKS & CNNW v7 TRAINER
# =============================================================================

def make_cartesian_1d_mask_py(height: int, width: int, accel_factor: int, center_fraction: float) -> torch.Tensor:
    """Bit-identical match to `nn::KSpace2DOperator::make_cartesian_1d_mask`."""
    accel_factor = max(1, accel_factor)
    target_rows = max(2, (height + accel_factor // 2) // accel_factor)
    acs_rows = max(2, min(target_rows, int(round(height * center_fraction))))

    row_mask = [0] * height
    acs_hi = (acs_rows + 1) // 2
    acs_lo = acs_rows - acs_hi
    for r in range(acs_hi):
        row_mask[r] = 1
    for r in range(height - acs_lo, height):
        row_mask[r] = 1

    rem = [r for r in range(height) if row_mask[r] == 0]
    need = max(0, target_rows - acs_rows)
    if need > 0 and rem:
        for k in range(min(need, len(rem))):
            pos = ((2 * k + 1) * len(rem)) // (2 * need)
            row_mask[rem[min(pos, len(rem) - 1)]] = 1
        chosen = sum(row_mask)
        for r in rem:
            if chosen >= target_rows:
                break
            if row_mask[r] == 0:
                row_mask[r] = 1
                chosen += 1

    idx = [r * width + c for r in range(height) if row_mask[r] != 0 for c in range(width)]
    return torch.tensor(idx, dtype=torch.long)


def make_variable_density_2d_mask_py(
    height: int, width: int, accel_factor: int, acs_radius: int, seed: int = 20261220
) -> torch.Tensor:
    """Bit-identical match to `nn::KSpace2DOperator::make_variable_density_2d_mask`."""
    total = height * width
    target = max(1, total // max(1, accel_factor))
    mask = [0] * total
    count = 0

    def freq_coord(k: int, n: int) -> float:
        return float(k) if k <= (n // 2) else float(k - n)

    for r in range(height):
        fy = freq_coord(r, height)
        for c in range(width):
            fx = freq_coord(c, width)
            if fy * fy + fx * fx <= float(acs_radius * acs_radius):
                mask[r * width + c] = 1
                count += 1

    cands = []
    st = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
    rmax = math.hypot(height * 0.5, width * 0.5)
    for r in range(height):
        fy = freq_coord(r, height)
        for c in range(width):
            idx_id = r * width + c
            if mask[idx_id] != 0:
                continue
            st = (st ^ ((st << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
            st = (st ^ (st >> 17)) & 0xFFFFFFFF
            st = (st ^ ((st << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
            u = (float(st & 0x00FFFFFF) + 0.5) / 16777216.0
            nr = math.hypot(fy, fx) / max(1.0, rmax)
            weight = 1.0 / math.pow(0.18 + nr, 2.2)
            cands.append((-math.log(u) / weight, idx_id))

    cands.sort(key=lambda t: t[0])
    need = min(max(0, target - count), len(cands))
    for i in range(need):
        mask[cands[i][1]] = 1

    return torch.tensor([i for i in range(total) if mask[i] != 0], dtype=torch.long)


def compute_complex2d_mag_grad_torch(xr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Match C++ `nn::detail::compute_complex2d_mag_and_grad` on (B, 2, H, W)."""
    re = xr[:, 0:1]
    im = xr[:, 1:2]
    mag = torch.sqrt(re * re + im * im + 1e-12)
    p = F.pad(mag, (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2])
    gy = 0.5 * (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1])
    grad = torch.sqrt(gx * gx + gy * gy + 1e-12)
    return mag, grad


def train_kspace_cnnw_v7(
    train_slices_np: np.ndarray,
    models_dir: Path,
    out_name: str,
    num_steps: int,
    hidden_channels: int,
    epochs: int = 45,
    lr: float = 3.0e-3,
    seed: int = 20261220,
) -> Path:
    """Train CNNW v7 (2D Complex Physics-Conditioned MRI k-Space Unrolled Prior)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Equivariance augmentation: spatial flips + complex phase rotations (e^{i k pi/2})
    base = train_slices_np  # (N, 2, H, W)
    rot90_phase = np.stack([-base[:, 1], base[:, 0]], axis=1)
    aug = np.concatenate(
        [
            base,
            np.flip(base, axis=3).copy(),
            np.flip(base, axis=2).copy(),
            rot90_phase,
            -base.copy(),
        ],
        axis=0,
    )
    perm = rng.permutation(len(aug))
    aug = aug[perm]
    n_val = max(8, min(24, len(aug) // 6))
    train_x = torch.from_numpy(aug[:-n_val])
    val_x = torch.from_numpy(aug[-n_val:])

    H = W = SLICE_DIM
    P = H * W
    masks = [
        make_cartesian_1d_mask_py(H, W, 4, 0.08),
        make_cartesian_1d_mask_py(H, W, 8, 0.04),
        make_variable_density_2d_mask_py(H, W, 4, 14),
        make_variable_density_2d_mask_py(H, W, 8, 10),
    ]

    model = ADMMComplexKSpaceNet2D(num_steps=num_steps, hidden_channels=hidden_channels, kernel_size=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.04)

    def forward_unrolled(xb: torch.Tensor, sel_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = xb.shape[0]
        z_gt = torch.complex(xb[:, 0], xb[:, 1])
        spec_gt = torch.fft.fft2(z_gt, norm="ortho").reshape(B, P)
        y_meas = spec_gt[:, sel_idx]

        spec_zf = torch.zeros_like(spec_gt)
        spec_zf[:, sel_idx] = y_meas
        z_zf = torch.fft.ifft2(spec_zf.view(B, H, W), norm="ortho")
        xr_raw = torch.stack([z_zf.real, z_zf.imag], dim=1)

        # Normalize strictly by observable zero-filled peak magnitude (matches C++ runtime decode!)
        mag_zf = torch.sqrt(xr_raw[:, 0] ** 2 + xr_raw[:, 1] ** 2)
        scales = torch.amax(mag_zf, dim=(1, 2), keepdim=True).clamp(min=1e-6)  # (B, 1, 1)
        inv_s = 1.0 / scales
        xr = xr_raw * inv_s.unsqueeze(1)
        y_norm = y_meas * inv_s.reshape(B, 1)

        mag_cond, grad_cond = compute_complex2d_mag_grad_torch(xr)

        def kspace_proj(cand: torch.Tensor) -> torch.Tensor:
            zc = torch.complex(cand[:, 0], cand[:, 1])
            sc = torch.fft.fft2(zc, norm="ortho").reshape(B, P)
            sc_p = sc.clone()
            sc_p[:, sel_idx] = y_norm
            zp = torch.fft.ifft2(sc_p.view(B, H, W), norm="ortho")
            return torch.stack([zp.real, zp.imag], dim=1)

        if num_steps == 1:
            u0 = torch.zeros_like(xr)
            inp = torch.cat([xr, u0, mag_cond, grad_cond], dim=1)
            x_nn = xr + model.blocks[0](inp)
            x_cur = kspace_proj(x_nn)
        else:
            z_admm = torch.clamp(xr, -1.5, 1.5)
            u_admm = torch.zeros_like(xr)
            x_cur = xr
            for blk in model.blocks:
                v = z_admm - u_admm
                inp = torch.cat([v, u_admm, mag_cond, grad_cond], dim=1)
                x_nn = v + blk(inp)
                x_cur = kspace_proj(x_nn)
                z_new = torch.clamp(x_cur + u_admm, -1.5, 1.5)
                u_admm = u_admm + (x_cur - z_new)
                z_admm = z_new

        return x_cur * scales.unsqueeze(1), xr_raw, xb

    best_gain = -1e9
    best_state = copy.deepcopy(model.state_dict())
    batch_size = 8
    step_id = 0
    t0 = time.perf_counter()
    print(f"[kspace-v7] Training {out_name} (steps={num_steps}, H={hidden_channels}) on {len(train_x)} slices (val={len(val_x)}) ...")

    for ep in range(epochs):
        model.train()
        perm_t = torch.randperm(len(train_x))
        for st in range(0, len(train_x), batch_size):
            xb = train_x[perm_t[st:st + batch_size]]
            if len(xb) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            sel = masks[step_id % len(masks)]
            step_id += 1

            x_hat, _, x_gt = forward_unrolled(xb, sel)
            cplx_mse = torch.mean((x_hat - x_gt) ** 2)
            mag_hat = torch.sqrt(x_hat[:, 0] ** 2 + x_hat[:, 1] ** 2 + 1e-12)
            mag_gt = torch.sqrt(x_gt[:, 0] ** 2 + x_gt[:, 1] ** 2 + 1e-12)
            mag_mse = torch.mean((mag_hat - mag_gt) ** 2)
            gx = torch.mean(torch.abs((mag_hat[:, :, 1:] - mag_hat[:, :, :-1]) - (mag_gt[:, :, 1:] - mag_gt[:, :, :-1])))
            gy = torch.mean(torch.abs((mag_hat[:, 1:, :] - mag_hat[:, :-1, :]) - (mag_gt[:, 1:, :] - mag_gt[:, :-1, :])))
            loss = 0.55 * cplx_mse + 0.45 * mag_mse + 0.06 * (gx + gy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 9 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                gains = []
                p_zf_l, p_nn_l = [], []
                for m_idx in (0, 2):  # 4x 1D Cartesian & 4x 2D Variable-Density
                    xh, xzf, xgt = forward_unrolled(val_x, masks[m_idx])
                    mh = torch.sqrt(xh[:, 0] ** 2 + xh[:, 1] ** 2)
                    mz = torch.sqrt(xzf[:, 0] ** 2 + xzf[:, 1] ** 2)
                    mg = torch.sqrt(xgt[:, 0] ** 2 + xgt[:, 1] ** 2)
                    p_zf = -10.0 * math.log10(max(1e-12, float(torch.mean((mz - mg) ** 2))))
                    p_nn = -10.0 * math.log10(max(1e-12, float(torch.mean((mh - mg) ** 2))))
                    p_zf_l.append(p_zf)
                    p_nn_l.append(p_nn)
                    gains.append(p_nn - p_zf)
                avg_g = sum(gains) / len(gains)
                if avg_g > best_gain:
                    best_gain = avg_g
                    best_state = copy.deepcopy(model.state_dict())
                print(
                    f"  Epoch {ep+1:2d}/{epochs} | 4x-1D: {p_zf_l[0]:.2f}->{p_nn_l[0]:.2f} dB "
                    f"| 4x-2D: {p_zf_l[1]:.2f}->{p_nn_l[1]:.2f} dB (avg gain {avg_g:+.2f} dB)"
                )

    model.load_state_dict(best_state)
    out_path = models_dir / out_name
    export_weights_to_bin(model, str(out_path))
    parity = verify_c_avx2_network_parity(model, str(out_path), spatial_size=32)
    print(f"[kspace-v7] Exported {out_path} ({out_path.stat().st_size} B) in {time.perf_counter()-t0:.1f}s | C-AVX2 Parity={parity:.2e}")
    return out_path


# =============================================================================
# 4. 3D VOLUMETRIC BRAIN MRI CNNW v6 TRAINER (1.5T Guy's T1 ONLY)
# =============================================================================

def train_3d_mri_dct_v6(
    train_blocks_3d: np.ndarray,
    models_dir: Path,
    out_name: str,
    hidden_channels: int,
    epochs: int = 36,
    lr: float = 3.8e-3,
    seed: int = 20261220,
) -> Path:
    """Train L1-resident 1-step CNNW v6 prior on zero-mean unit-peak 16^3 Guy's 1.5T T1 Brain blocks."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    C = build_dct16_matrix()
    mode_order_t = torch.from_numpy(get_dct3d_mode_order())

    means = np.mean(train_blocks_3d, axis=(1, 2, 3), keepdims=True)
    centered = train_blocks_3d - means
    peaks = np.maximum(np.max(np.abs(centered), axis=(1, 2, 3), keepdims=True), 1e-6)
    norm_3d = (centered / peaks).astype(np.float32)

    aug = np.concatenate([norm_3d, np.flip(norm_3d, axis=3).copy(), -norm_3d.copy()], axis=0)
    perm = rng.permutation(len(aug))[:min(1536, len(aug))]
    aug = aug[perm]
    n_val = 160
    train_x = torch.from_numpy(aug[:-n_val])
    val_x = torch.from_numpy(aug[-n_val:])

    packets = [
        [(1, 32, 16), (33, 64, 8), (97, 192, 4)],     # 256 B (64x)
        [(1, 64, 16), (65, 160, 8), (225, 384, 4)],   # 512 B (32x)
        [(1, 128, 16), (129, 384, 8), (513, 704, 4)], # 1024 B (16x)
    ]

    model = ADMMUnrolledNet3D(num_steps=1, hidden_channels=hidden_channels, kernel_size=3, in_channels=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.04)

    def eval_batch(xb: torch.Tensor, bands):
        B = xb.shape[0]
        m_tot = sum(c for _, c, _ in bands)
        sel = mode_order_t[1:1 + m_tot]
        spec_gt = dct3d_torch(xb, C).reshape(B, 4096)
        yq = torch.cat([quantize_band_ste(spec_gt[:, mode_order_t[s0:s0 + cnt]], bits)[0] for s0, cnt, bits in bands], dim=-1)
        spec_r = torch.zeros((B, 4096), dtype=xb.dtype)
        spec_r[:, sel] = yq
        xr = idct3d_torch(spec_r.view(B, 16, 16, 16), C)
        xr5 = xr.unsqueeze(1)
        gr5 = compute_grad3d_mag_torch(xr5)
        inp = torch.cat([xr5, torch.zeros_like(xr5), xr5, gr5], dim=1)
        x_nn = xr + model.blocks[0](inp).squeeze(1)
        spec_nn = dct3d_torch(x_nn, C).reshape(B, 4096)
        spec_p = spec_nn.clone()
        spec_p[:, sel] = yq
        spec_p[:, mode_order_t[0]] = 0.0
        return idct3d_torch(spec_p.view(B, 16, 16, 16), C), xr

    best_psnr = -1e9
    best_state = copy.deepcopy(model.state_dict())
    step_id = 0
    t0 = time.perf_counter()
    print(f"[mri-3d-v6] Training {out_name} (1xH{hidden_channels}) on {len(train_x)} Guy's 1.5T T1 submaps ...")

    for ep in range(epochs):
        model.train()
        perm_t = torch.randperm(len(train_x))
        for st in range(0, len(train_x), 32):
            xb = train_x[perm_t[st:st + 32]]
            if len(xb) < 4:
                continue
            opt.zero_grad(set_to_none=True)
            xh, _ = eval_batch(xb, packets[step_id % 3])
            step_id += 1
            mse = torch.mean((xh - xb) ** 2)
            gx = torch.mean(torch.abs((xh[:, :, :, 1:] - xh[:, :, :, :-1]) - (xb[:, :, :, 1:] - xb[:, :, :, :-1])))
            gy = torch.mean(torch.abs((xh[:, :, 1:, :] - xh[:, :, :-1, :]) - (xb[:, :, 1:, :] - xb[:, :, :-1, :])))
            gz = torch.mean(torch.abs((xh[:, 1:, :, :] - xh[:, :-1, :, :]) - (xb[:, 1:, :, :] - xb[:, :-1, :, :])))
            loss = mse + 0.08 * (gx + gy + gz)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 9 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                xh0, xr0 = eval_batch(val_x, packets[0])
                xh1, xr1 = eval_batch(val_x, packets[1])
                pb0 = 10.0 * math.log10(4.0 / max(1e-12, float(torch.mean((xr0 - val_x) ** 2))))
                pn0 = 10.0 * math.log10(4.0 / max(1e-12, float(torch.mean((xh0 - val_x) ** 2))))
                pb1 = 10.0 * math.log10(4.0 / max(1e-12, float(torch.mean((xr1 - val_x) ** 2))))
                pn1 = 10.0 * math.log10(4.0 / max(1e-12, float(torch.mean((xh1 - val_x) ** 2))))
                avg_p = 0.5 * (pn0 + pn1)
                if avg_p > best_psnr:
                    best_psnr = avg_p
                    best_state = copy.deepcopy(model.state_dict())
                print(f"  Epoch {ep+1:2d}/{epochs} | 256B: {pb0:.2f}->{pn0:.2f} dB | 512B: {pb1:.2f}->{pn1:.2f} dB")

    model.load_state_dict(best_state)
    out_path = models_dir / out_name
    export_weights_to_bin(model, str(out_path))
    parity = verify_c_avx2_network_parity(model, str(out_path), spatial_size=16)
    print(f"[mri-3d-v6] Exported {out_path} ({out_path.stat().st_size} B) in {time.perf_counter()-t0:.1f}s | C-AVX2 Parity={parity:.2e}")
    return out_path


def write_mmri_v2_pack(
    out_path: Path,
    slices_128: np.ndarray,
    slices_256: np.ndarray,
    t1_blks: np.ndarray,
    t2_blks: np.ndarray,
    mra_blks: np.ndarray,
    iop_blks: np.ndarray,
    ranges_4: Tuple[float, float, float, float],
    slab: np.ndarray,
    rng_slab: float,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nz_s, ny_s, nx_s = slab.shape
    with open(out_path, "wb") as f:
        f.write(struct.pack("<2I", MMRI_MAGIC, 2))
        f.write(struct.pack(
            "<8I",
            len(slices_128), 128,
            len(slices_256), 256,
            len(t1_blks), len(t2_blks), len(mra_blks), len(iop_blks),
        ))
        f.write(struct.pack("<4f", *ranges_4))
        f.write(struct.pack("<3If", nx_s, ny_s, nz_s, rng_slab))
        f.write(np.ascontiguousarray(slices_128, dtype="<f4").tobytes())
        if len(slices_256) > 0:
            f.write(np.ascontiguousarray(slices_256, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(t1_blks, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(t2_blks, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(mra_blks, dtype="<f4").tobytes())
        if len(iop_blks) > 0:
            f.write(np.ascontiguousarray(iop_blks, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(slab, dtype="<f4").tobytes())
    print(f"[fixture-v2] Wrote {out_path} ({out_path.stat().st_size / 1048576:.2f} MB).")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=root / "datasets" / "medical_mri")
    ap.add_argument("--models-dir", type=Path, default=root / "models")
    ap.add_argument("--out-fixture", type=Path, default=root / "benchmarks" / "08_medical_mri" / "medical_mri_heldout.bin")
    ap.add_argument("--out-large-eval", type=Path, default=root / "datasets" / "medical_mri" / "medical_mri_large_eval.bin")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--skip-2d-train", action="store_true", help="Reuse existing trained 2D k-space CNNW v7 models if present")
    ap.add_argument("--skip-3d-train", action="store_true", help="Reuse existing trained 3D IXI models if present")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    fft_diff = verify_c_avx2_fft2d_parity(64, 64)
    print(f"[parity-gate] PyTorch torch.fft.fft2(norm='ortho') <-> C11 fft2d_complex_forward_avx2 max_diff = {fft_diff:.2e}")

    # 1. Load & Split Multi-Patient Stanford Raw Complex k-Space Cohort (strictly disjoint patients!)
    stanford_files = sorted((args.data_dir / "stanford_kspace").glob("*.h5"))
    if len(stanford_files) < 2:
        raise RuntimeError(f"Expected >= 2 distinct Stanford patient .h5 scans, found {len(stanford_files)}")

    n_test_patients = 3 if len(stanford_files) >= 6 else (2 if len(stanford_files) >= 4 else 1)
    train_h5 = stanford_files[:-n_test_patients]
    heldout_h5 = stanford_files[-n_test_patients:]
    print(f"[stanford-kspace] Train patients ({len(train_h5)}): {[p.name for p in train_h5]}")
    print(f"[stanford-kspace] Held-Out Unseen Patients ({len(heldout_h5)}): {[p.name for p in heldout_h5]}")

    train_slices = np.concatenate([extract_stanford_complex_slices(p, 128) for p in train_h5], axis=0)
    test_128_all = np.concatenate([extract_stanford_complex_slices(p, 128) for p in heldout_h5], axis=0)
    test_256_all = np.concatenate([extract_stanford_complex_slices(p, 256) for p in heldout_h5], axis=0)

    sel_128_large = np.linspace(0, len(test_128_all) - 1, min(48, len(test_128_all)), dtype=np.int64)
    sel_256_large = np.linspace(0, len(test_256_all) - 1, min(20, len(test_256_all)), dtype=np.int64)
    sel_128_fast  = np.linspace(0, len(test_128_all) - 1, min(12, len(test_128_all)), dtype=np.int64)

    test_128_large = test_128_all[sel_128_large]
    test_256_large = test_256_all[sel_256_large]
    test_128_fast  = test_128_all[sel_128_fast]
    print(
        f"[stanford-kspace] Train 128x128 slices={len(train_slices)} | "
        f"Held-Out Large: {len(test_128_large)}x(128^2) + {len(test_256_large)}x(256^2)"
    )

    m2d_h8  = args.models_dir / "unrolled_2d_mri_kspace_v7_fast_h8.bin"
    m2d_h16 = args.models_dir / "unrolled_2d_mri_kspace_v7_h16.bin"
    if not (args.skip_2d_train and m2d_h8.exists() and m2d_h16.exists()):
        train_kspace_cnnw_v7(train_slices, args.models_dir, "unrolled_2d_mri_kspace_v7_fast_h8.bin", num_steps=1, hidden_channels=8, epochs=45, lr=3.2e-3, seed=args.seed)
        train_kspace_cnnw_v7(train_slices, args.models_dir, "unrolled_2d_mri_kspace_v7_h16.bin",     num_steps=3, hidden_channels=16, epochs=45, lr=2.5e-3, seed=args.seed + 7)
    else:
        print("[stanford-kspace] Reusing already-trained CNNW v7 models.")

    # 2. Load & Split 3-Hospital / 2-Manufacturer IXI 3D Brain Cohort:
    #    Train ONLY: Guy's Hospital (Philips 1.5T T1)
    #    Eval ONLY : Hammersmith (Philips 3.0T T1, T2, MRA) + Institute of Psychiatry (GE 1.5T Cross-Vendor T1!)
    guys_t1_files = sorted((args.data_dir / "ixi_t1").glob("*-Guys-*-T1.nii.gz"))
    hh_t1_files   = sorted((args.data_dir / "ixi_t1").glob("*-HH-*-T1.nii.gz"))
    hh_t2_files   = sorted((args.data_dir / "ixi_t2").glob("*-HH-*-T2.nii.gz"))
    hh_mra_files  = sorted((args.data_dir / "ixi_mra").glob("*-HH-*-MRA.nii.gz"))
    iop_files = sorted((args.data_dir / "ixi_t1").glob("*-IOP-*.nii.gz")) + sorted((args.data_dir / "ixi_t2").glob("*-IOP-*.nii.gz"))
    if not (guys_t1_files and hh_t1_files and hh_t2_files and hh_mra_files):
        raise RuntimeError("Missing Guy's 1.5T or Hammersmith 3.0T NIfTI volumes in datasets/medical_mri/ixi_*")

    print(
        f"[ixi-3d] Train Guy's (Philips 1.5T T1): {len(guys_t1_files)} vols | "
        f"Held-Out HH (Philips 3.0T) -> T1:{len(hh_t1_files)}, T2:{len(hh_t2_files)}, MRA:{len(hh_mra_files)} | "
        f"IOP (GE 1.5T Cross-Vendor T1+T2) -> {len(iop_files)} vols"
    )

    m3d_h4 = args.models_dir / "unrolled_3d_mri_dct_v6_fast_h4.bin"
    m3d_h8 = args.models_dir / "unrolled_3d_mri_dct_v6_h8.bin"
    if not (args.skip_3d_train and m3d_h4.exists() and m3d_h8.exists()):
        train_3d_blocks, _ = extract_brain_16x3_blocks_from_files(guys_t1_files, max_blocks=800, rng=rng, stratified=False)
        train_3d_mri_dct_v6(train_3d_blocks, args.models_dir, "unrolled_3d_mri_dct_v6_fast_h4.bin", hidden_channels=4, epochs=36, lr=4.0e-3, seed=args.seed)
        train_3d_mri_dct_v6(train_3d_blocks, args.models_dir, "unrolled_3d_mri_dct_v6_h8.bin",      hidden_channels=8, epochs=36, lr=3.5e-3, seed=args.seed + 13)
    else:
        print("[ixi-3d] Reusing already-trained Guy's 1.5T T1 models.")

    t1_large,  rng_t1  = extract_brain_16x3_blocks_from_files(hh_t1_files,  max_blocks=256, rng=rng, stratified=True)
    t2_large,  rng_t2  = extract_brain_16x3_blocks_from_files(hh_t2_files,  max_blocks=256, rng=rng, stratified=True)
    mra_large, rng_mra = extract_brain_16x3_blocks_from_files(hh_mra_files, max_blocks=256, rng=rng, stratified=True)
    if iop_files:
        iop_large, rng_iop = extract_brain_16x3_blocks_from_files(iop_files, max_blocks=256, rng=rng, stratified=True)
    else:
        iop_large, rng_iop = np.empty((0, 16, 16, 16), dtype=np.float32), 1.0

    slab_vol, rng_slab = load_nifti_3d_f32(hh_t1_files[0])
    slab_large = extract_brain_slab(slab_vol, 128, 128, 32)
    slab_fast  = extract_brain_slab(slab_vol, 64, 64, 16)
    del slab_vol

    def sub32(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0:
            return arr
        idx = np.linspace(0, len(arr) - 1, min(24, len(arr)), dtype=np.int64)
        return arr[idx]

    ranges_4 = (rng_t1, rng_t2, rng_mra, rng_iop)

    # A) Massive Held-Out Clinical Stress Dataset (1,024 3D blocks + 48x128^2 + 20x256^2 + 128x128x32 slab)
    write_mmri_v2_pack(
        args.out_large_eval,
        test_128_large, test_256_large,
        t1_large, t2_large, mra_large, iop_large,
        ranges_4, slab_large, rng_slab,
    )

    # B) Compact Git-Tracked CTest Fixture (<3.8 MB, fast <1.2s execution)
    write_mmri_v2_pack(
        args.out_fixture,
        test_128_fast, np.empty((0, 2, 256, 256), dtype=np.float32),
        sub32(t1_large), sub32(t2_large), sub32(mra_large), sub32(iop_large),
        ranges_4, slab_fast, rng_slab,
    )


if __name__ == "__main__":
    main()
