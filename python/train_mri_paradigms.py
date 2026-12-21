#!/usr/bin/env python3
"""
Unified Multi-Paradigm Medical MRI Trainer (`CNNW v7` 2D Complex k-Space + `CNNW v6` 3D Volumetric Brain).

Implements 6 Training Paradigms inspired by `wine_quality_classification` and adapted to continuous MRI physics
with ZERO C++ inference overhead (identical `2xH12` = 15.7 KB L1 `CNNW v7` & `1xH8` = 11.3 KB L1 `CNNW v6` binaries):
  1. `cfg1_euclidean_random_ref`         : Fase 0 Baseline (Random split, Euclidean AdamW, Cosine LR, L2 + Grad)
  2. `cfg2_voronoi_mahalanobis_ks`       : Cured Alt 2 (Mahalanobis Kennard-Stone + Exact Voronoi Cell Mass Weights)
  3. `cfg3_bayes_clinical_focal_hfen`    : Adapted Fase 3 (Asymmetric 19.5:12.0 Lesion/Vessel Risk + Local SSIM + Laplacian HFEN)
  4. `cfg4_twostage_ncl_ortho_distill`   : Cured Fase 2 (Joint Dual-Net NCL + Mahalanobis Latent Ortho -> Stage-2 Frozen Consensus Consolidation)
  5. `cfg5_kfac_riemannian_warm_restarts`: Adapted `natural_gradient.py` (K-FAC Fisher-Mahalanobis Whitening + CosineAnnealingWarmRestarts)
  6. `cfg6_ssdu_unified_medical_prior`   : Unified Medical Synthesis (Voronoi-MKS + K-FAC + Clinical Focal/SSIM/HFEN + Dual-Mask SSDU + 2-Stage NCL)
"""

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from constrained_unrolled_net import (
    ADMMComplexKSpaceNet2D,
    ADMMUnrolledNet3D,
    export_weights_to_bin,
    get_dct3d_mode_order,
    verify_c_avx2_network_parity,
)
from prepare_and_train_medical_mri import (
    SLICE_DIM,
    compute_complex2d_mag_grad_torch,
    extract_brain_16x3_blocks_from_files,
    extract_stanford_complex_slices,
    make_cartesian_1d_mask_py,
    make_variable_density_2d_mask_py,
)
from train_sdrbench_dct_v6 import (
    build_dct16_matrix,
    compute_grad3d_mag_torch,
    dct3d_torch,
    idct3d_torch,
    quantize_band_ste,
)


# =============================================================================
# 1. VORONOI-WEIGHTED MAHALANOBIS KENNARD-STONE (CURES L2 DENSITY-SHIFT BIAS)
# =============================================================================

def descriptors_2d_complex(slices_np: np.ndarray) -> np.ndarray:
    """8-D radiological-spectral descriptors for (N, 2, H, W) complex MRI slices."""
    with torch.no_grad():
        xt = torch.from_numpy(slices_np)
        mag, grad = compute_complex2d_mag_grad_torch(xt)
        mag = mag.squeeze(1)
        grad = grad.squeeze(1)
        z = torch.complex(xt[:, 0], xt[:, 1])
        spec2 = torch.abs(torch.fft.fft2(z, norm="ortho")) ** 2
        B, H, W = mag.shape

        std = torch.std(mag, dim=(1, 2)).clamp(min=1e-6)
        zn = (mag - torch.mean(mag, dim=(1, 2), keepdim=True)) / std[:, None, None]
        skew = torch.mean(zn ** 3, dim=(1, 2))
        kurt = torch.log1p(torch.mean(zn ** 4, dim=(1, 2)).clamp(min=0.0))
        g_mean = torch.mean(grad, dim=(1, 2))
        g_p98 = torch.quantile(grad.reshape(B, -1), 0.98, dim=1)
        phase_var = torch.std(torch.atan2(xt[:, 1], xt[:, 0]) * (mag > 0.15), dim=(1, 2))

        tot_e = torch.sum(spec2, dim=(1, 2)).clamp(min=1e-8)
        r = H // 8
        lo_mask = torch.zeros((H, W), dtype=torch.bool)
        lo_mask[:r, :r] = True; lo_mask[:r, -r:] = True; lo_mask[-r:, :r] = True; lo_mask[-r:, -r:] = True
        e_lo = torch.sum(spec2[:, lo_mask], dim=1) / tot_e
        e_hi = 1.0 - e_lo

        feats = torch.stack([torch.log(std), skew, kurt, g_mean, g_p98, phase_var, e_lo, e_hi], dim=1).numpy()
    mu = feats.mean(axis=0, keepdims=True)
    sd = np.maximum(feats.std(axis=0, keepdims=True), 1e-6)
    return ((feats - mu) / sd).astype(np.float32)


def descriptors_3d_brain(blocks_np: np.ndarray, C: torch.Tensor, mode_order: np.ndarray) -> np.ndarray:
    """8-D radiological-spectral descriptors for (N, 16, 16, 16) 3D Brain blocks."""
    with torch.no_grad():
        bt = torch.from_numpy(blocks_np)
        grad = compute_grad3d_mag_torch(bt.unsqueeze(1)).squeeze(1)
        spec2 = (dct3d_torch(bt, C).reshape(len(blocks_np), 4096)[:, mode_order]) ** 2
        std = torch.std(bt, dim=(1, 2, 3)).clamp(min=1e-6)
        zn = bt / std[:, None, None, None]
        skew = torch.mean(zn ** 3, dim=(1, 2, 3))
        kurt = torch.log1p(torch.mean(zn ** 4, dim=(1, 2, 3)).clamp(min=0.0))
        g_mean = torch.mean(grad, dim=(1, 2, 3))
        g_max = torch.amax(grad, dim=(1, 2, 3))
        tot_e = torch.sum(spec2[:, 1:], dim=1).clamp(min=1e-8)
        e_lo = torch.sum(spec2[:, 1:97], dim=1) / tot_e
        e_mid = torch.sum(spec2[:, 97:609], dim=1) / tot_e
        e_hi = torch.sum(spec2[:, 609:], dim=1) / tot_e
        feats = torch.stack([torch.log(std), skew, kurt, g_mean, g_max, e_lo, e_mid, e_hi], dim=1).numpy()
    mu = feats.mean(axis=0, keepdims=True)
    sd = np.maximum(feats.std(axis=0, keepdims=True), 1e-6)
    return ((feats - mu) / sd).astype(np.float32)


def voronoi_mahalanobis_ks_split(
    items: np.ndarray,
    feats: np.ndarray,
    n_train: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select `n_train` prototypes via Mahalanobis Kennard-Stone and compute exact Voronoi Cell Mass
    importance weights so convex-hull coverage has ZERO population density-shift bias."""
    n, d = feats.shape
    n_train = min(n - 4, max(8, n_train))
    cov = (feats.T @ feats) / max(1, n - 1) + 1e-3 * np.eye(d, dtype=np.float32)
    inv_cov = np.linalg.inv(cov).astype(np.float32)

    # Whitened coordinates -> Euclidean distance in Z equals exact Mahalanobis distance in F!
    eig_w, eig_v = np.linalg.eigh(inv_cov)
    w_mat = eig_v @ np.diag(np.sqrt(np.maximum(eig_w, 1e-6))) @ eig_v.T
    Z = feats @ w_mat
    sq = np.sum(Z * Z, axis=1, keepdims=True)
    d2 = np.maximum(0.0, sq + sq.T - 2.0 * (Z @ Z.T))

    i0, i1 = np.unravel_index(int(np.argmax(d2)), d2.shape)
    chosen = [int(i0), int(i1)]
    used = np.zeros(n, dtype=bool)
    used[i0] = True; used[i1] = True
    min_d2 = np.minimum(d2[:, i0], d2[:, i1])
    min_d2[used] = -1.0

    for _ in range(2, n_train):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        used[nxt] = True
        min_d2 = np.minimum(min_d2, d2[:, nxt])
        min_d2[used] = -1.0

    tr_idx = np.array(chosen, dtype=np.int64)
    va_idx = np.where(~used)[0]

    # Exact Voronoi cell population counts across full empirical distribution
    nearest_proto = np.argmin(d2[:, tr_idx], axis=1)
    counts = np.bincount(nearest_proto, minlength=len(tr_idx)).astype(np.float32)
    mean_cnt = float(n) / float(len(tr_idx))
    weights = np.clip(counts / max(1e-6, mean_cnt), 0.40, 3.20)
    weights = (weights / np.mean(weights)).astype(np.float32)

    perm = rng.permutation(len(tr_idx))
    return items[tr_idx[perm]], weights[perm], items[va_idx]


# =============================================================================
# 2. MAHALANOBIS LATENT ORTHOGONALITY, CLINICAL LOSSES & UNIVERSAL CONV K-FAC
# =============================================================================

def mahalanobis_latent_ortho(h1: torch.Tensor, h2: torch.Tensor, is_3d: bool, eps: float = 1e-3) -> torch.Tensor:
    """Port of Wine `LatentMahalanobisOrthogonalityLoss` on pooled 2D/3D spatial latents."""
    if is_3d:
        z1 = F.adaptive_avg_pool3d(h1, 2).flatten(1)
        z2 = F.adaptive_avg_pool3d(h2, 2).flatten(1)
    else:
        z1 = F.adaptive_avg_pool2d(h1, 2).flatten(1)
        z2 = F.adaptive_avg_pool2d(h2, 2).flatten(1)
    B, D = z1.shape
    z = torch.cat([z1, z2], dim=0)
    mu = z.mean(dim=0, keepdim=True)
    zc, z1c, z2c = z - mu, z1 - mu, z2 - mu
    cov = (zc.T @ zc) / max(1, 2 * B - 1)
    M = torch.linalg.inv(cov + eps * torch.eye(D, device=z.device, dtype=z.dtype))
    z1_M, z2_M = z1c @ M, z2c @ M
    inner = (z1_M * z2c).sum(dim=1)
    n1 = (z1_M * z1c).sum(dim=1).clamp(min=1e-8)
    n2 = (z2_M * z2c).sum(dim=1).clamp(min=1e-8)
    return torch.mean((inner ** 2) / (n1 * n2))


def local_ssim_loss_2d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Fast vectorized 5x5 local SSIM loss `1 - SSIM(x, y)` on (B, 1, H, W)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx = F.avg_pool2d(x, 5, stride=1, padding=2)
    my = F.avg_pool2d(y, 5, stride=1, padding=2)
    vx = (F.avg_pool2d(x * x, 5, stride=1, padding=2) - mx * mx).clamp(min=0.0)
    vy = (F.avg_pool2d(y * y, 5, stride=1, padding=2) - my * my).clamp(min=0.0)
    vxy = F.avg_pool2d(x * y, 5, stride=1, padding=2) - mx * my
    ssim = ((2.0 * mx * my + c1) * (2.0 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2) + 1e-12)
    return 1.0 - torch.mean(ssim)


def local_ssim_loss_3d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Fast vectorized 3x3x3 local 3D-SSIM loss `1 - SSIM(x, y)` on (B, 1, D, H, W)."""
    c1, c2 = 0.02 ** 2, 0.06 ** 2
    mx = F.avg_pool3d(x, 3, stride=1, padding=1)
    my = F.avg_pool3d(y, 3, stride=1, padding=1)
    vx = (F.avg_pool3d(x * x, 3, stride=1, padding=1) - mx * mx).clamp(min=0.0)
    vy = (F.avg_pool3d(y * y, 3, stride=1, padding=1) - my * my).clamp(min=0.0)
    vxy = F.avg_pool3d(x * y, 3, stride=1, padding=1) - mx * my
    ssim = ((2.0 * mx * my + c1) * (2.0 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2) + 1e-12)
    return 1.0 - torch.mean(ssim)


def laplacian_hfen_2d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """2D High-Frequency Error Norm via discrete 5-point Laplacian operator."""
    k = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]], device=x.device, dtype=x.dtype)
    lx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k)
    ly = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), k)
    return torch.mean((lx - ly) ** 2)


def laplacian_hfen_3d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """3D High-Frequency Error Norm via 7-point 3D Laplacian operator."""
    p_x = F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")
    p_y = F.pad(y, (1, 1, 1, 1, 1, 1), mode="replicate")
    lx = (p_x[:, :, 2:, 1:-1, 1:-1] + p_x[:, :, :-2, 1:-1, 1:-1] +
          p_x[:, :, 1:-1, 2:, 1:-1] + p_x[:, :, 1:-1, :-2, 1:-1] +
          p_x[:, :, 1:-1, 1:-1, 2:] + p_x[:, :, 1:-1, 1:-1, :-2] - 6.0 * x)
    ly = (p_y[:, :, 2:, 1:-1, 1:-1] + p_y[:, :, :-2, 1:-1, 1:-1] +
          p_y[:, :, 1:-1, 2:, 1:-1] + p_y[:, :, 1:-1, :-2, 1:-1] +
          p_y[:, :, 1:-1, 1:-1, 2:] + p_y[:, :, 1:-1, 1:-1, :-2] - 6.0 * y)
    return torch.mean((lx - ly) ** 2)


class ConvFisherMahalanobisPreconditioner:
    """Universal 2D/3D Convolutional K-FAC Riemannian Natural Gradient Preconditioner
    (adapts `FisherMahalanobisPreconditioner` from `wine_quality_classification/src/training/natural_gradient.py`)."""

    def __init__(
        self,
        models: List[nn.Module],
        damping: float = 0.08,
        ema: float = 0.95,
        invert_every: int = 12,
        blend: float = 0.45,
    ):
        self.damping = damping
        self.ema = ema
        self.invert_every = invert_every
        self.blend = blend
        self.step_count = 0
        self.modules: List[Union[nn.Conv2d, nn.Conv3d]] = []
        self.act_patches: Dict[nn.Module, torch.Tensor] = {}
        self.grad_outs: Dict[nn.Module, torch.Tensor] = {}
        self.A_mats: Dict[nn.Module, torch.Tensor] = {}
        self.S_mats: Dict[nn.Module, torch.Tensor] = {}
        self.inv_A: Dict[nn.Module, torch.Tensor] = {}
        self.inv_S: Dict[nn.Module, torch.Tensor] = {}
        self.hooks = []

        for m in models:
            for mod in m.modules():
                if isinstance(mod, (nn.Conv2d, nn.Conv3d)):
                    self.modules.append(mod)
                    self.hooks.append(mod.register_forward_hook(self._fwd_hook(mod)))
                    self.hooks.append(mod.register_full_backward_hook(self._bwd_hook(mod)))

    def _fwd_hook(self, mod: nn.Module):
        def hook(m, inp, out):
            if not m.training or inp[0] is None:
                return
            x = inp[0].detach()
            if isinstance(m, nn.Conv2d):
                p = F.pad(x, (1, 1, 1, 1))
                stride = 8 if x.shape[-1] >= 64 else 4
                patches = (
                    p.unfold(2, 3, stride).unfold(3, 3, stride)
                    .permute(0, 2, 3, 1, 4, 5)
                    .reshape(-1, m.in_channels * 9)
                )
            else:
                p = F.pad(x, (1, 1, 1, 1, 1, 1))
                patches = (
                    p.unfold(2, 3, 4).unfold(3, 3, 4).unfold(4, 3, 4)
                    .permute(0, 2, 3, 4, 1, 5, 6, 7)
                    .reshape(-1, m.in_channels * 27)
                )
            self.act_patches[mod] = patches
        return hook

    def _bwd_hook(self, mod: nn.Module):
        def hook(m, grad_in, grad_out):
            if not m.training or grad_out[0] is None:
                return
            go = grad_out[0].detach()
            if isinstance(m, nn.Conv2d):
                stride = 8 if go.shape[-1] >= 64 else 4
                g = go[:, :, ::stride, ::stride].permute(0, 2, 3, 1).reshape(-1, m.out_channels)
            else:
                g = go[:, :, ::4, ::4, ::4].permute(0, 2, 3, 4, 1).reshape(-1, m.out_channels)
            self.grad_outs[mod] = g
        return hook

    def step(self) -> None:
        with torch.no_grad():
            self.step_count += 1
            recompute = (self.step_count % self.invert_every == 0) or (len(self.inv_A) < len(self.modules))
            gamma = float(math.sqrt(self.damping))
            for mod in self.modules:
                if mod not in self.act_patches or mod not in self.grad_outs or mod.weight.grad is None:
                    continue
                a = self.act_patches[mod]
                s = self.grad_outs[mod]
                ns = max(1, min(a.shape[0], s.shape[0]))
                A = (a[:ns].T @ a[:ns]) / float(ns)
                S = (s[:ns].T @ s[:ns]) / float(ns)
                if mod not in self.A_mats:
                    self.A_mats[mod] = A.clone(); self.S_mats[mod] = S.clone()
                else:
                    self.A_mats[mod].mul_(self.ema).add_(A, alpha=1.0 - self.ema)
                    self.S_mats[mod].mul_(self.ema).add_(S, alpha=1.0 - self.ema)
                if recompute or mod not in self.inv_A:
                    da, ds = A.shape[0], S.shape[0]
                    self.inv_A[mod] = torch.linalg.inv(self.A_mats[mod] + gamma * torch.eye(da, device=a.device, dtype=a.dtype))
                    self.inv_S[mod] = torch.linalg.inv(self.S_mats[mod] + gamma * torch.eye(ds, device=s.device, dtype=s.dtype))

                invA, invS = self.inv_A[mod], self.inv_S[mod]
                gw = mod.weight.grad.reshape(mod.out_channels, -1)
                gnat = invS @ gw @ invA
                wn, gnn = torch.norm(gw), torch.norm(gnat).clamp(min=1e-8)
                if wn > 1e-12:
                    mod.weight.grad.copy_(((1.0 - self.blend) * gw + self.blend * gnat * (wn / gnn)).view_as(mod.weight.grad))
                if mod.bias is not None and mod.bias.grad is not None:
                    gb = mod.bias.grad
                    gbn = invS @ gb
                    bn, gbnn = torch.norm(gb), torch.norm(gbn).clamp(min=1e-8)
                    if bn > 1e-12:
                        mod.bias.grad.copy_((1.0 - self.blend) * gb + self.blend * gbn * (bn / gbnn))

    def close(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def eval_3layer_block_safe(blk: nn.Sequential, inp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Out-of-place ReLU evaluation (100% safe with K-FAC full_backward_hook)."""
    h1 = F.relu(blk[0](inp), inplace=False)
    h2 = F.relu(blk[2](h1), inplace=False)
    out = blk[4](h2)
    return out, h2


# =============================================================================
# 3. PARADIGM TRAINER A: 2D COMPLEX K-SPACE (`CNNW v7`, FIXED 2xH12 = 15.7 KB L1)
# =============================================================================

def train_paradigm_kspace_v7(
    raw_slices: np.ndarray,
    out_bin: Path,
    cfg: dict,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    rot90 = np.stack([-raw_slices[:, 1], raw_slices[:, 0]], axis=1)
    pool = np.concatenate([raw_slices, np.flip(raw_slices, axis=3).copy(), np.flip(raw_slices, axis=2).copy(), rot90], axis=0)
    if len(pool) > 320:
        pool = pool[rng.permutation(len(pool))[:320]]

    n_val = max(24, len(pool) // 6)
    if cfg.get("split_mode", "random") == "voronoi_mahalanobis_ks":
        feats = descriptors_2d_complex(pool)
        tr_np, tr_w_np, va_np = voronoi_mahalanobis_ks_split(pool, feats, len(pool) - n_val, rng)
    else:
        perm = rng.permutation(len(pool))
        tr_np = pool[perm[:-n_val]]
        va_np = pool[perm[-n_val:]]
        tr_w_np = np.ones(len(tr_np), dtype=np.float32)

    train_x = torch.from_numpy(tr_np)
    train_w = torch.from_numpy(tr_w_np)
    val_x   = torch.from_numpy(va_np)

    H = W = SLICE_DIM
    P = H * W
    masks = [
        make_cartesian_1d_mask_py(H, W, 4, 0.08),
        make_cartesian_1d_mask_py(H, W, 8, 0.04),
        make_variable_density_2d_mask_py(H, W, 4, 14),
        make_variable_density_2d_mask_py(H, W, 8, 10),
    ]

    steps = int(cfg.get("kspace_steps", 2))
    hid   = int(cfg.get("kspace_hidden", 12))
    epochs = int(cfg.get("kspace_epochs", 42))
    lr = float(cfg.get("kspace_lr", 3.2e-3))

    model = ADMMComplexKSpaceNet2D(num_steps=steps, hidden_channels=hid, kernel_size=3)
    use_ncl = float(cfg.get("ncl_lambda", 0.0)) > 0.0
    peer: Optional[ADMMComplexKSpaceNet2D] = None
    teacher_ens_1: Optional[ADMMComplexKSpaceNet2D] = None
    teacher_ens_2: Optional[ADMMComplexKSpaceNet2D] = None
    if use_ncl:
        torch.manual_seed(seed + 7919)
        peer = ADMMComplexKSpaceNet2D(num_steps=steps, hidden_channels=hid, kernel_size=3)
        torch.manual_seed(seed)

    params = list(model.parameters()) + (list(peer.parameters()) if peer is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    if cfg.get("scheduler", "cosine") == "warm_restarts":
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(10, epochs // 3), T_mult=2, eta_min=lr * 0.04)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.04)

    precond: Optional[ConvFisherMahalanobisPreconditioner] = None
    if float(cfg.get("natural_grad_blend", 0.0)) > 0.0:
        ml = [model] + ([peer] if peer is not None else [])
        precond = ConvFisherMahalanobisPreconditioner(
            ml, damping=float(cfg.get("natural_grad_damping", 0.08)), blend=float(cfg.get("natural_grad_blend", 0.45))
        )

    def run_net(net: ADMMComplexKSpaceNet2D, xb: torch.Tensor, sel_idx: torch.Tensor):
        B = xb.shape[0]
        z_gt = torch.complex(xb[:, 0], xb[:, 1])
        spec_gt = torch.fft.fft2(z_gt, norm="ortho").reshape(B, P)
        y_meas = spec_gt[:, sel_idx]

        spec_zf = torch.zeros_like(spec_gt)
        spec_zf[:, sel_idx] = y_meas
        z_zf = torch.fft.ifft2(spec_zf.view(B, H, W), norm="ortho")
        xr_raw = torch.stack([z_zf.real, z_zf.imag], dim=1)
        scales = torch.amax(torch.sqrt(xr_raw[:, 0] ** 2 + xr_raw[:, 1] ** 2), dim=(1, 2), keepdim=True).clamp(min=1e-6)
        inv_s = 1.0 / scales
        xr = xr_raw * inv_s.unsqueeze(1)
        y_norm = y_meas * inv_s.reshape(B, 1)
        mag_c, grad_c = compute_complex2d_mag_grad_torch(xr)

        def kproj(cand: torch.Tensor) -> torch.Tensor:
            sc = torch.fft.fft2(torch.complex(cand[:, 0], cand[:, 1]), norm="ortho").reshape(B, P)
            scp = sc.clone(); scp[:, sel_idx] = y_norm
            zp = torch.fft.ifft2(scp.view(B, H, W), norm="ortho")
            return torch.stack([zp.real, zp.imag], dim=1)

        latents = []
        if steps == 1:
            dlt, h2 = eval_3layer_block_safe(net.blocks[0], torch.cat([xr, torch.zeros_like(xr), mag_c, grad_c], dim=1))
            latents.append(h2)
            x_cur = kproj(xr + dlt)
        else:
            za = torch.clamp(xr, -1.5, 1.5); ua = torch.zeros_like(xr); x_cur = xr
            for blk in net.blocks:
                v = za - ua
                dlt, h2 = eval_3layer_block_safe(blk, torch.cat([v, ua, mag_c, grad_c], dim=1))
                latents.append(h2)
                x_cur = kproj(v + dlt)
                zn = torch.clamp(x_cur + ua, -1.5, 1.5)
                ua = ua + (x_cur - zn); za = zn
        return x_cur * scales.unsqueeze(1), xr_raw, latents, spec_gt

    bayes_asym = float(cfg.get("clinical_bayes_asym", 0.0))
    ssim_w     = float(cfg.get("ssim_weight", 0.0))
    hfen_w     = float(cfg.get("hfen_weight", 0.0))
    ssdu_w     = float(cfg.get("ssdu_weight", 0.0))
    ncl_lam    = float(cfg.get("ncl_lambda", 0.0))
    ortho_lam  = float(cfg.get("ortho_lambda", 0.0))
    stage2_ep  = int(round(0.72 * epochs))

    def loss_fn(xh: torch.Tensor, xb: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
        per_b_cplx = torch.mean((xh - xb) ** 2, dim=(1, 2, 3))
        mh = torch.sqrt(xh[:, 0:1] ** 2 + xh[:, 1:2] ** 2 + 1e-12)
        mg = torch.sqrt(xb[:, 0:1] ** 2 + xb[:, 1:2] ** 2 + 1e-12)
        diff_m = mh - mg
        if bayes_asym > 0.0:
            # Wine Fase 3 Asymmetric Risk (19.5 : 12.0 => +0.625 extra penalty on False-Negative lesion/vessel erasure!)
            mu_m = torch.mean(mg, dim=(2, 3), keepdim=True)
            sd_m = torch.std(mg, dim=(2, 3), keepdim=True).clamp(min=1e-5)
            salient = torch.sigmoid(2.0 * (mg - mu_m) / sd_m)
            under = (diff_m < 0.0).to(xh.dtype)
            pix_w = 1.0 + bayes_asym * salient * under
            pix_w = pix_w / torch.mean(pix_w, dim=(2, 3), keepdim=True).clamp(min=1e-6)
            per_b_mag = torch.mean(pix_w * (diff_m ** 2), dim=(1, 2, 3))
        else:
            per_b_mag = torch.mean(diff_m ** 2, dim=(1, 2, 3))

        gx = torch.mean(torch.abs((mh[:, :, :, 1:] - mh[:, :, :, :-1]) - (mg[:, :, :, 1:] - mg[:, :, :, :-1])), dim=(1, 2, 3))
        gy = torch.mean(torch.abs((mh[:, :, 1:, :] - mh[:, :, :-1, :]) - (mg[:, :, 1:, :] - mg[:, :, :-1, :])), dim=(1, 2, 3))
        base = torch.mean(wb * (0.55 * per_b_cplx + 0.45 * per_b_mag + 0.06 * (gx + gy)))
        if ssim_w > 0.0:
            base = base + ssim_w * local_ssim_loss_2d(mh, mg)
        if hfen_w > 0.0:
            base = base + hfen_w * laplacian_hfen_2d(mh, mg)
        return base

    best_gain = -1e9
    best_state = copy.deepcopy(model.state_dict())
    best_peer_state = copy.deepcopy(peer.state_dict()) if peer is not None else None
    step_id = 0
    t0 = time.perf_counter()

    for ep in range(epochs):
        if use_ncl and ep == stage2_ep and peer is not None and best_peer_state is not None:
            # Stage 2 Consolidation: freeze best Dual-NCL Teacher Consensus (M1* + M2*)/2 and remove repulsive bias!
            teacher_ens_1 = copy.deepcopy(model); teacher_ens_1.load_state_dict(best_state); teacher_ens_1.eval()
            teacher_ens_2 = copy.deepcopy(peer);  teacher_ens_2.load_state_dict(best_peer_state); teacher_ens_2.eval()

        model.train()
        if peer is not None and ep < stage2_ep:
            peer.train()
        perm_t = torch.randperm(len(train_x))
        for st in range(0, len(train_x), 8):
            idx_b = perm_t[st:st + 8]
            if len(idx_b) < 2:
                continue
            xb, wb = train_x[idx_b], train_w[idx_b]
            opt.zero_grad(set_to_none=True)
            sel = masks[step_id % len(masks)]
            step_id += 1

            xh1, _, lat1, spec_gt = run_net(model, xb, sel)
            loss = loss_fn(xh1, xb, wb)

            if ssdu_w > 0.0 and len(sel) > 32:
                # Self-Supervised Dual-Mask Equivariance: 80% sub-mask predicts held-out 20% measured k-space
                perm_m = torch.randperm(len(sel))
                cut = int(0.80 * len(sel))
                sub_sel, hold_sel = sel[perm_m[:cut]], sel[perm_m[cut:]]
                xh_sub, _, _, _ = run_net(model, xb, sub_sel)
                spec_sub = torch.fft.fft2(torch.complex(xh_sub[:, 0], xh_sub[:, 1]), norm="ortho").reshape(len(xb), P)
                loss = loss + ssdu_w * torch.mean(torch.abs(spec_sub[:, hold_sel] - spec_gt[:, hold_sel]) ** 2)

            if use_ncl and peer is not None:
                if ep < stage2_ep:
                    xh2, _, lat2, _ = run_net(peer, xb, sel)
                    loss2 = loss_fn(xh2, xb, wb)
                    e1 = (xh1 - xb).reshape(len(xb), -1)
                    e2 = (xh2 - xb).reshape(len(xb), -1)
                    ncl_cov = torch.mean(torch.mean(e1 * e2, dim=1))
                    loss = loss + loss2 + ncl_lam * ncl_cov
                    if ortho_lam > 0.0:
                        loss = loss + ortho_lam * mahalanobis_latent_ortho(lat1[-1], lat2[-1], is_3d=False)
                elif teacher_ens_1 is not None and teacher_ens_2 is not None:
                    with torch.no_grad():
                        t1_out, _, _, _ = run_net(teacher_ens_1, xb, sel)
                        t2_out, _, _, _ = run_net(teacher_ens_2, xb, sel)
                        t_ens = 0.5 * (t1_out + t2_out)
                    loss = 0.55 * loss + 0.45 * torch.mean((xh1 - t_ens) ** 2)

            loss.backward()
            if precond is not None:
                precond.step()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 7 == 0 or ep == epochs - 1 or (use_ncl and ep + 1 == stage2_ep):
            model.eval()
            if peer is not None:
                peer.eval()
            with torch.no_grad():
                gains = []
                for mi in (0, 2, 3):
                    xh, xzf, _, _ = run_net(model, val_x, masks[mi])
                    mh = torch.sqrt(xh[:, 0] ** 2 + xh[:, 1] ** 2)
                    mz = torch.sqrt(xzf[:, 0] ** 2 + xzf[:, 1] ** 2)
                    mg = torch.sqrt(val_x[:, 0] ** 2 + val_x[:, 1] ** 2)
                    p_zf = -10.0 * math.log10(max(1e-12, float(torch.mean((mz - mg) ** 2))))
                    p_nn = -10.0 * math.log10(max(1e-12, float(torch.mean((mh - mg) ** 2))))
                    gains.append(p_nn - p_zf)
                avg_g = sum(gains) / len(gains)
                if avg_g > best_gain:
                    best_gain = avg_g
                    best_state = copy.deepcopy(model.state_dict())
                    if peer is not None:
                        best_peer_state = copy.deepcopy(peer.state_dict())

    if precond is not None:
        precond.close()
    model.load_state_dict(best_state)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    export_weights_to_bin(model, str(out_bin))
    verify_c_avx2_network_parity(model, str(out_bin), spatial_size=32)
    return time.perf_counter() - t0


# =============================================================================
# 4. PARADIGM TRAINER B: 3D BRAIN COMPRESSION (`CNNW v6`, FIXED 1xH8 = 11.3 KB L1)
# =============================================================================

def train_paradigm_3d_v6(
    raw_blocks: np.ndarray,
    out_bin: Path,
    cfg: dict,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    C = build_dct16_matrix()
    mode_np = get_dct3d_mode_order()
    mode_t  = torch.from_numpy(mode_np)

    means = np.mean(raw_blocks, axis=(1, 2, 3), keepdims=True)
    centered = raw_blocks - means
    peaks = np.maximum(np.max(np.abs(centered), axis=(1, 2, 3), keepdims=True), 1e-6)
    norm_3d = (centered / peaks).astype(np.float32)

    n_val = 140
    if cfg.get("split_mode", "random") == "voronoi_mahalanobis_ks":
        feats = descriptors_3d_brain(norm_3d, C, mode_np)
        tr_h, tr_wh, va_h = voronoi_mahalanobis_ks_split(norm_3d, feats, min(620, len(norm_3d) - 70), rng)
        tr_np = np.concatenate([tr_h, -tr_h.copy()], axis=0)
        tr_w_np = np.concatenate([tr_wh, tr_wh], axis=0)
        va_np = np.concatenate([va_h[:70], -va_h[:70].copy()], axis=0)
        perm = rng.permutation(len(tr_np))
        tr_np, tr_w_np = tr_np[perm], tr_w_np[perm]
    else:
        aug = np.concatenate([norm_3d, np.flip(norm_3d, axis=3).copy(), -norm_3d.copy()], axis=0)
        perm = rng.permutation(len(aug))[:min(1440, len(aug))]
        aug = aug[perm]
        tr_np = aug[:-n_val]
        va_np = aug[-n_val:]
        tr_w_np = np.ones(len(tr_np), dtype=np.float32)

    train_x = torch.from_numpy(tr_np)
    train_w = torch.from_numpy(tr_w_np)
    val_x   = torch.from_numpy(va_np)

    packets = [
        [(1, 32, 16), (33, 64, 8), (97, 192, 4)],     # 256 B
        [(1, 64, 16), (65, 160, 8), (225, 384, 4)],   # 512 B
        [(1, 128, 16), (129, 384, 8), (513, 704, 4)], # 1024 B
    ]

    hid = int(cfg.get("brain3d_hidden", 8))
    epochs = int(cfg.get("brain3d_epochs", 36))
    lr = float(cfg.get("brain3d_lr", 3.5e-3))

    model = ADMMUnrolledNet3D(num_steps=1, hidden_channels=hid, kernel_size=3, in_channels=4)
    use_ncl = float(cfg.get("ncl_lambda", 0.0)) > 0.0
    peer: Optional[ADMMUnrolledNet3D] = None
    t_ens_1: Optional[ADMMUnrolledNet3D] = None
    t_ens_2: Optional[ADMMUnrolledNet3D] = None
    if use_ncl:
        torch.manual_seed(seed + 8191)
        peer = ADMMUnrolledNet3D(num_steps=1, hidden_channels=hid, kernel_size=3, in_channels=4)
        torch.manual_seed(seed)

    params = list(model.parameters()) + (list(peer.parameters()) if peer is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    if cfg.get("scheduler", "cosine") == "warm_restarts":
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(9, epochs // 3), T_mult=2, eta_min=lr * 0.04)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.04)

    precond: Optional[ConvFisherMahalanobisPreconditioner] = None
    if float(cfg.get("natural_grad_blend", 0.0)) > 0.0:
        ml = [model] + ([peer] if peer is not None else [])
        precond = ConvFisherMahalanobisPreconditioner(
            ml, damping=float(cfg.get("natural_grad_damping", 0.08)), blend=float(cfg.get("natural_grad_blend", 0.45))
        )

    def prep_3d(xb: torch.Tensor, bands):
        B = xb.shape[0]
        m_tot = sum(c for _, c, _ in bands)
        sel = mode_t[1:1 + m_tot]
        spec_gt = dct3d_torch(xb, C).reshape(B, 4096)
        yq = torch.cat([quantize_band_ste(spec_gt[:, mode_t[s0:s0 + cnt]], bits)[0] for s0, cnt, bits in bands], dim=-1)
        sr = torch.zeros((B, 4096), dtype=xb.dtype); sr[:, sel] = yq
        xr = idct3d_torch(sr.view(B, 16, 16, 16), C)
        xr5 = xr.unsqueeze(1)
        gr5 = compute_grad3d_mag_torch(xr5)
        inp = torch.cat([xr5, torch.zeros_like(xr5), xr5, gr5], dim=1)
        return xr, inp, yq, sel

    def fwd_3d(net: ADMMUnrolledNet3D, xr: torch.Tensor, inp: torch.Tensor, yq: torch.Tensor, sel: torch.Tensor):
        B = xr.shape[0]
        dlt, h2 = eval_3layer_block_safe(net.blocks[0], inp)
        x_nn = xr + dlt.squeeze(1)
        sn = dct3d_torch(x_nn, C).reshape(B, 4096)
        sp = sn.clone(); sp[:, sel] = yq; sp[:, mode_t[0]] = 0.0
        return idct3d_torch(sp.view(B, 16, 16, 16), C), h2

    bayes_asym = float(cfg.get("clinical_bayes_asym", 0.0))
    ssim_w     = float(cfg.get("ssim_weight", 0.0))
    hfen_w     = float(cfg.get("hfen_weight", 0.0))
    ncl_lam    = float(cfg.get("ncl_lambda", 0.0))
    ortho_lam  = float(cfg.get("ortho_lambda", 0.0))
    stage2_ep  = int(round(0.72 * epochs))

    def loss_3d(xh: torch.Tensor, xb: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
        diff = xh - xb
        if bayes_asym > 0.0:
            # Penalize attenuating sharp high-amplitude structures (MRA vessels / cortical boundaries)
            ax = torch.abs(xb)
            sal = torch.sigmoid(2.0 * (ax - 0.35) / 0.25)
            under = (torch.abs(xh) < ax).to(xh.dtype)
            vw = 1.0 + bayes_asym * sal * under
            vw = vw / torch.mean(vw, dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
            per_b = torch.mean(vw * (diff ** 2), dim=(1, 2, 3))
        else:
            per_b = torch.mean(diff ** 2, dim=(1, 2, 3))

        gx = torch.mean(torch.abs((xh[:, :, :, 1:] - xh[:, :, :, :-1]) - (xb[:, :, :, 1:] - xb[:, :, :, :-1])), dim=(1, 2, 3))
        gy = torch.mean(torch.abs((xh[:, :, 1:, :] - xh[:, :, :-1, :]) - (xb[:, :, 1:, :] - xb[:, :, :-1, :])), dim=(1, 2, 3))
        gz = torch.mean(torch.abs((xh[:, 1:, :, :] - xh[:, :-1, :, :]) - (xb[:, 1:, :, :] - xb[:, :-1, :, :])), dim=(1, 2, 3))
        base = torch.mean(wb * (per_b + 0.08 * (gx + gy + gz)))
        if ssim_w > 0.0:
            base = base + 0.5 * ssim_w * local_ssim_loss_3d(xh.unsqueeze(1), xb.unsqueeze(1))
        if hfen_w > 0.0:
            base = base + 0.25 * hfen_w * laplacian_hfen_3d(xh.unsqueeze(1), xb.unsqueeze(1))
        return base

    best_p = -1e9
    best_state = copy.deepcopy(model.state_dict())
    best_peer = copy.deepcopy(peer.state_dict()) if peer is not None else None
    step_id = 0
    t0 = time.perf_counter()

    for ep in range(epochs):
        if use_ncl and ep == stage2_ep and peer is not None and best_peer is not None:
            t_ens_1 = copy.deepcopy(model); t_ens_1.load_state_dict(best_state); t_ens_1.eval()
            t_ens_2 = copy.deepcopy(peer);  t_ens_2.load_state_dict(best_peer);  t_ens_2.eval()

        model.train()
        if peer is not None and ep < stage2_ep:
            peer.train()
        perm_t = torch.randperm(len(train_x))
        for st in range(0, len(train_x), 32):
            idx_b = perm_t[st:st + 32]
            if len(idx_b) < 4:
                continue
            xb, wb = train_x[idx_b], train_w[idx_b]
            opt.zero_grad(set_to_none=True)
            xr, inp, yq, sel = prep_3d(xb, packets[step_id % 3])
            step_id += 1
            xh1, h1 = fwd_3d(model, xr, inp, yq, sel)
            loss = loss_3d(xh1, xb, wb)

            if use_ncl and peer is not None:
                if ep < stage2_ep:
                    xh2, h2 = fwd_3d(peer, xr, inp, yq, sel)
                    loss2 = loss_3d(xh2, xb, wb)
                    e1 = (xh1 - xb).reshape(len(xb), -1)
                    e2 = (xh2 - xb).reshape(len(xb), -1)
                    loss = loss + loss2 + ncl_lam * torch.mean(torch.mean(e1 * e2, dim=1))
                    if ortho_lam > 0.0:
                        loss = loss + ortho_lam * mahalanobis_latent_ortho(h1, h2, is_3d=True)
                elif t_ens_1 is not None and t_ens_2 is not None:
                    with torch.no_grad():
                        o1, _ = fwd_3d(t_ens_1, xr, inp, yq, sel)
                        o2, _ = fwd_3d(t_ens_2, xr, inp, yq, sel)
                        te = 0.5 * (o1 + o2)
                    loss = 0.55 * loss + 0.45 * torch.mean((xh1 - te) ** 2)

            loss.backward()
            if precond is not None:
                precond.step()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 6 == 0 or ep == epochs - 1 or (use_ncl and ep + 1 == stage2_ep):
            model.eval()
            with torch.no_grad():
                ps = []
                for pi in (0, 1, 2):
                    xr_v, inp_v, yq_v, sel_v = prep_3d(val_x, packets[pi])
                    xh_v, _ = fwd_3d(model, xr_v, inp_v, yq_v, sel_v)
                    ps.append(10.0 * math.log10(4.0 / max(1e-12, float(torch.mean((xh_v - val_x) ** 2)))))
                avg_p = sum(ps) / 3.0
                if avg_p > best_p:
                    best_p = avg_p
                    best_state = copy.deepcopy(model.state_dict())
                    if peer is not None:
                        best_peer = copy.deepcopy(peer.state_dict())

    if precond is not None:
        precond.close()
    model.load_state_dict(best_state)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    export_weights_to_bin(model, str(out_bin))
    verify_c_avx2_network_parity(model, str(out_bin), spatial_size=16)
    return time.perf_counter() - t0


def main() -> None:
    import json
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--data-dir", type=Path, default=root / "datasets" / "medical_mri")
    ap.add_argument("--out-2d", type=Path, required=True)
    ap.add_argument("--out-3d", type=Path, required=True)
    args = ap.parse_args()

    exps = json.loads(args.config_json.read_text(encoding="utf-8"))["experiments"]
    cfg = next(e for e in exps if e["label"] == args.label)
    seed = int(cfg.get("seed", 20261221))
    rng = np.random.default_rng(seed)

    stanford_files = sorted((args.data_dir / "stanford_kspace").glob("*.h5"))
    n_test = 3 if len(stanford_files) >= 6 else (2 if len(stanford_files) >= 4 else 1)
    train_h5 = stanford_files[:-n_test]
    train_slices = np.concatenate([extract_stanford_complex_slices(p, 128) for p in train_h5], axis=0)

    guys_t1_files = sorted((args.data_dir / "ixi_t1").glob("*-Guys-*-T1.nii.gz"))
    train_3d, _ = extract_brain_16x3_blocks_from_files(guys_t1_files, max_blocks=800, rng=rng, stratified=False)

    print(f"[{args.label}] Training CNNW v7 (2D Complex k-Space) & CNNW v6 (3D Brain) | desc={cfg.get('description', '')}")
    t2d = train_paradigm_kspace_v7(train_slices, args.out_2d, cfg, seed)
    t3d = train_paradigm_3d_v6(train_3d, args.out_3d, cfg, seed + 101)
    print(f"[{args.label}] Done in {t2d+t3d:.1f}s (2D={t2d:.1f}s, 3D={t3d:.1f}s) -> {args.out_2d.name}, {args.out_3d.name}")


if __name__ == "__main__":
    main()
