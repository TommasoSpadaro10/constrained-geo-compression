#!/usr/bin/env python3
"""
Train CNNW v6 (Physics-Conditioned 4-Channel 3D Spatial ADMM: [v_3d, u_3d, x_range_3d, |grad_3d(x_range)|])
for the 3-Band Homomorphic 3D-DCT-II Operator (`DCT3DOperator`: 256 B / 512 B / 1024 B exact MTU).

Supports Wine-Quality-inspired training paradigms (zero C++ inference overhead — exports standard CNNW v6 .bin):
  - Deterministic Kennard-Stone Space Enveloping (`--split-mode kennard_stone`)
  - Asymmetric Front Cost-Sensitive & High-Frequency Spectral Nullspace Loss (`--front-cost-alpha`, `--spectral-null-weight`)
  - Mahalanobis Latent & Channel Orthogonality (`--ortho-lambda`)
  - Joint Dual-Network Negative Correlation Learning + Online Consensus Distillation (`--ncl-lambda`)
  - Kronecker-Factored Fisher-Mahalanobis Natural Gradient Preconditioning (`--natural-grad-blend`)

Strict Physical-Variable Split (Zero Data Leakage):
  - Train ONLY on: Uf48.bin.f32, Vf48.bin.f32, QCLOUDf48.bin.f32
  - Never touches held-out evaluation fields: TCf48, QVAPORf48, CLOUDf48.
"""

import argparse
import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from constrained_unrolled_net import (
    ADMMUnrolledNet3D,
    export_weights_to_bin,
    get_dct3d_mode_order,
    verify_c_avx2_network_parity,
)
from prepare_and_train_sdrbench import extract_clean_16x3_blocks, load_isabel_field


def build_dct16_matrix() -> torch.Tensor:
    n = 16
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    C = np.cos(np.pi * (i + 0.5) * k / n) * np.sqrt(2.0 / n)
    C[0, :] /= np.sqrt(2.0)
    return torch.from_numpy(C.astype(np.float32))


def dct3d_torch(x: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal separable 3D-DCT-II on (B, 16, 16, 16)."""
    t = torch.einsum("ij,bjkl->bikl", C, x)
    t = torch.einsum("ij,bkjl->bkil", C, t)
    t = torch.einsum("ij,bklj->bkli", C, t)
    return t


def idct3d_torch(X: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal separable 3D-IDCT-II on (B, 16, 16, 16)."""
    t = torch.einsum("ji,bjkl->bikl", C, X)
    t = torch.einsum("ji,bkjl->bkil", C, t)
    t = torch.einsum("ji,bklj->bkli", C, t)
    return t


def compute_grad3d_mag_torch(vol: torch.Tensor) -> torch.Tensor:
    """Central-difference 3D Euclidean gradient magnitude matching C++ `detail::compute_grad3d_mag`."""
    p = F.pad(vol, (1, 1, 1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (p[:, :, 1:-1, 1:-1, 2:] - p[:, :, 1:-1, 1:-1, :-2])
    gy = 0.5 * (p[:, :, 1:-1, 2:, 1:-1] - p[:, :, 1:-1, :-2, 1:-1])
    gz = 0.5 * (p[:, :, 2:, 1:-1, 1:-1] - p[:, :, :-2, 1:-1, 1:-1])
    return torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)


def quantize_band_ste(v: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    qmax = float((1 << (bits - 1)) - 1)
    mx = torch.amax(torch.abs(v), dim=-1, keepdim=True)
    sc = torch.where(mx > 1e-12, mx / qmax, torch.ones_like(mx))
    q_int = torch.clamp(torch.round(v / sc), -qmax, qmax)
    q = v + (q_int * sc - v).detach()
    return q, 0.5 * sc


# =============================================================================
# WINE-INSPIRED GEOMETRIC PREPROCESSING, ORTHOGONALITY & NATURAL GRADIENT
# =============================================================================

def compute_submap_descriptors(blocks_3d: np.ndarray, C: torch.Tensor, mode_order: np.ndarray) -> np.ndarray:
    """Compute standardized 8-D physical-spectral descriptors for Kennard-Stone Space Enveloping."""
    with torch.no_grad():
        bt = torch.from_numpy(blocks_3d)
        grad = compute_grad3d_mag_torch(bt.unsqueeze(1)).squeeze(1)
        spec2 = (dct3d_torch(bt, C).reshape(len(blocks_3d), 4096)[:, mode_order]) ** 2

        std = torch.std(bt, dim=(1, 2, 3)).clamp(min=1e-6)
        z = bt / std[:, None, None, None]
        skew = torch.mean(z ** 3, dim=(1, 2, 3))
        kurt = torch.log1p(torch.mean(z ** 4, dim=(1, 2, 3)).clamp(min=0.0))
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


def kennard_stone_split(
    blocks: np.ndarray,
    field_ids: np.ndarray,
    n_train: int,
    n_val: int,
    C: torch.Tensor,
    mode_order: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified Kennard-Stone convex-hull Space Enveloping across physical variables.
    Training blocks occupy the outer geometric envelope; Validation blocks lie strictly inside (pure interpolation)."""
    feats = compute_submap_descriptors(blocks, C, mode_order)
    unique_f = np.unique(field_ids)
    train_idx_list, val_idx_list = [], []

    for fid in unique_f:
        loc = np.where(field_ids == fid)[0]
        F_sub = feats[loc]
        m = len(loc)
        k_tr = min(m - 2, int(round(n_train * (m / len(blocks)))))
        k_va = min(m - k_tr, int(round(n_val * (m / len(blocks)))))

        # Pairwise squared Euclidean distance in 8-D standardized descriptor space
        sq = np.sum(F_sub * F_sub, axis=1, keepdims=True)
        d2 = np.maximum(0.0, sq + sq.T - 2.0 * (F_sub @ F_sub.T))
        i0, i1 = np.unravel_index(int(np.argmax(d2)), d2.shape)
        chosen = [int(i0), int(i1)]
        used = np.zeros(m, dtype=bool)
        used[i0] = True
        used[i1] = True
        min_d2 = np.minimum(d2[:, i0], d2[:, i1])
        min_d2[used] = -1.0

        for _ in range(2, k_tr):
            nxt = int(np.argmax(min_d2))
            chosen.append(nxt)
            used[nxt] = True
            min_d2 = np.minimum(min_d2, d2[:, nxt])
            min_d2[used] = -1.0

        rem = np.where(~used)[0]
        if len(rem) > k_va:
            rem = rng.choice(rem, size=k_va, replace=False)
        train_idx_list.append(loc[np.array(chosen, dtype=np.int64)])
        val_idx_list.append(loc[rem])

    tr_idx = np.concatenate(train_idx_list)
    va_idx = np.concatenate(val_idx_list)
    rng.shuffle(tr_idx)
    return blocks[tr_idx], blocks[va_idx]


def mahalanobis_latent_orthogonality(h1: torch.Tensor, h2: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Port of Wine Quality `LatentMahalanobisOrthogonalityLoss` on 2x2x2 octant-pooled 3D latent vectors."""
    # h1, h2: (B, H, 16, 16, 16) -> pool to (B, H * 8) so 2*B >= D gives well-conditioned precision M
    z1 = F.adaptive_avg_pool3d(h1, 2).flatten(1)
    z2 = F.adaptive_avg_pool3d(h2, 2).flatten(1)
    B, D = z1.shape
    z = torch.cat([z1, z2], dim=0)
    mu = z.mean(dim=0, keepdim=True)
    zc = z - mu
    z1c = z1 - mu
    z2c = z2 - mu

    cov = (zc.T @ zc) / max(1, 2 * B - 1)
    M = torch.linalg.inv(cov + eps * torch.eye(D, device=z.device, dtype=z.dtype))
    z1_M = z1c @ M
    z2_M = z2c @ M
    inner_M = (z1_M * z2c).sum(dim=1)
    n1 = (z1_M * z1c).sum(dim=1).clamp(min=1e-8)
    n2 = (z2_M * z2c).sum(dim=1).clamp(min=1e-8)
    return torch.mean((inner_M ** 2) / (n1 * n2))


def channel_decorrelation_loss(h: torch.Tensor) -> torch.Tensor:
    """Intra-block filter decorrelation across the H 3D hidden feature maps (prevents redundant channels in H=2/4)."""
    B, Hc, _, _, _ = h.shape
    if Hc <= 1:
        return torch.zeros((), device=h.device, dtype=h.dtype)
    flat = h.permute(1, 0, 2, 3, 4).reshape(Hc, -1)
    flat = flat - flat.mean(dim=1, keepdim=True)
    norm = flat / (torch.norm(flat, dim=1, keepdim=True).clamp(min=1e-6))
    gram = norm @ norm.T
    off_diag = gram - torch.diag(torch.diag(gram))
    return torch.sum(off_diag ** 2) / float(Hc * (Hc - 1))


class Conv3dFisherMahalanobisPreconditioner:
    """Kronecker-Factored Natural Gradient (K-FAC) Preconditioner for `nn.Conv3d` with Convex Blending.
    Adapts `FisherMahalanobisPreconditioner` from `wine_quality_classification/src/training/natural_gradient.py`."""

    def __init__(self, models: List[nn.Module], damping: float = 0.1, ema: float = 0.95, invert_every: int = 15, blend: float = 0.5):
        self.damping = damping
        self.ema = ema
        self.invert_every = invert_every
        self.blend = blend
        self.step_count = 0
        self.modules: List[nn.Conv3d] = []
        self.act_patches: Dict[nn.Conv3d, torch.Tensor] = {}
        self.grad_outs: Dict[nn.Conv3d, torch.Tensor] = {}
        self.A_mats: Dict[nn.Conv3d, torch.Tensor] = {}
        self.S_mats: Dict[nn.Conv3d, torch.Tensor] = {}
        self.inv_A: Dict[nn.Conv3d, torch.Tensor] = {}
        self.inv_S: Dict[nn.Conv3d, torch.Tensor] = {}
        self.hooks = []

        for m in models:
            for mod in m.modules():
                if isinstance(mod, nn.Conv3d):
                    self.modules.append(mod)
                    self.hooks.append(mod.register_forward_hook(self._fwd_hook(mod)))
                    self.hooks.append(mod.register_full_backward_hook(self._bwd_hook(mod)))

    def _fwd_hook(self, mod: nn.Conv3d):
        def hook(m, inp, out):
            if not m.training or inp[0] is None:
                return
            x = inp[0].detach()  # (B, Cin, 16, 16, 16)
            p = F.pad(x, (1, 1, 1, 1, 1, 1))
            # Stride-4 3D subsampling (4x4x4 = 64 spatial sites/block) keeps K-FAC exact & <0.15ms
            patches = (
                p.unfold(2, 3, 4).unfold(3, 3, 4).unfold(4, 3, 4)
                .permute(0, 2, 3, 4, 1, 5, 6, 7)
                .reshape(-1, m.in_channels * 27)
            )
            self.act_patches[mod] = patches
        return hook

    def _bwd_hook(self, mod: nn.Conv3d):
        def hook(m, grad_in, grad_out):
            if not m.training or grad_out[0] is None:
                return
            g = grad_out[0].detach()[:, :, ::4, ::4, ::4]  # (B, Cout, 4, 4, 4)
            self.grad_outs[mod] = g.permute(0, 2, 3, 4, 1).reshape(-1, m.out_channels)
        return hook

    def step(self) -> None:
        with torch.no_grad():
            self.step_count += 1
            recompute = (self.step_count % self.invert_every == 0) or (len(self.inv_A) < len(self.modules))
            gamma = float(np.sqrt(self.damping))

            for mod in self.modules:
                if mod not in self.act_patches or mod not in self.grad_outs or mod.weight.grad is None:
                    continue
                a = self.act_patches[mod]
                s = self.grad_outs[mod]
                n_sites = max(1, a.shape[0])
                A = (a.T @ a) / float(n_sites)
                S = (s.T @ s) / float(n_sites)

                if mod not in self.A_mats:
                    self.A_mats[mod] = A.clone()
                    self.S_mats[mod] = S.clone()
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
                w_norm = torch.norm(gw)
                gn_norm = torch.norm(gnat).clamp(min=1e-8)
                if w_norm > 1e-12:
                    g_final = (1.0 - self.blend) * gw + self.blend * (gnat * (w_norm / gn_norm))
                    mod.weight.grad.copy_(g_final.view_as(mod.weight.grad))

                if mod.bias is not None and mod.bias.grad is not None:
                    gb = mod.bias.grad
                    gb_nat = invS @ gb
                    bn = torch.norm(gb)
                    gbn = torch.norm(gb_nat).clamp(min=1e-8)
                    if bn > 1e-12:
                        mod.bias.grad.copy_((1.0 - self.blend) * gb + self.blend * (gb_nat * (bn / gbn)))

    def close(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def eval_block_with_latent(blk: nn.Sequential, inp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run 3-layer Conv3D block `(c1 -> ReLU -> c2 -> ReLU -> c3)` out-of-place (safe with K-FAC backward hooks)."""
    h1 = F.relu(blk[0](inp), inplace=False)
    h2 = F.relu(blk[2](h1), inplace=False)
    out = blk[4](h2)
    return out, h2


def main() -> None:
    p = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    p.add_argument("--data-dir", type=Path, default=root / "datasets" / "sdrbench_isabel")
    p.add_argument("--models-dir", type=Path, default=root / "models")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-steps", type=int, default=3)
    p.add_argument("--hidden-channels", type=int, default=16)
    p.add_argument("--out-name", type=str, default="unrolled_3d_sdrbench_dct_v6.bin")
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--grad-loss-weight", type=float, default=0.08)
    p.add_argument("--batch-size", type=int, default=32)
    # Wine-Quality-inspired configuration axes:
    p.add_argument("--split-mode", choices=["random", "kennard_stone"], default="random")
    p.add_argument("--front-cost-alpha", type=float, default=0.0, help="Asymmetric boundary/front voxel penalty weight")
    p.add_argument("--spectral-null-weight", type=float, default=0.0, help="High-frequency unmeasured DCT nullspace loss weight")
    p.add_argument("--ortho-lambda", type=float, default=0.0, help="Mahalanobis latent & channel orthogonality penalty")
    p.add_argument("--ncl-lambda", type=float, default=0.0, help="Dual-network Negative Correlation Learning + self-distillation")
    p.add_argument("--natural-grad-blend", type=float, default=0.0, help="K-FAC Fisher-Mahalanobis natural gradient blend in [0, 1]")
    p.add_argument("--natural-grad-damping", type=float, default=0.1)
    p.add_argument("--scheduler", choices=["cosine", "warm_restarts"], default="cosine")
    p.add_argument("--patience", type=int, default=0, help="Early stopping patience in eval checkpoints (0=disabled)")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    C = build_dct16_matrix()
    mode_order_np = get_dct3d_mode_order()
    mode_order_t = torch.from_numpy(mode_order_np)

    print(f"[dct-v6] Loading TRAINING fields ONLY (Uf48, Vf48, QCLOUDf48) | split={args.split_mode} ...")
    per_field = 360 if args.split_mode == "kennard_stone" else 260
    u_vol, u_rng = load_isabel_field(args.data_dir / "Uf48.bin.f32")
    v_vol, v_rng = load_isabel_field(args.data_dir / "Vf48.bin.f32")
    qc_vol, qc_rng = load_isabel_field(args.data_dir / "QCLOUDf48.bin.f32")

    b_u = extract_clean_16x3_blocks(u_vol, u_rng, per_field, rng)
    b_v = extract_clean_16x3_blocks(v_vol, v_rng, per_field, rng)
    b_qc = extract_clean_16x3_blocks(qc_vol, qc_rng, per_field, rng)
    del u_vol, v_vol, qc_vol

    raw_blocks = np.concatenate([b_u, b_v, b_qc], axis=0)
    raw_fids = np.concatenate([
        np.zeros(len(b_u), dtype=np.int32),
        np.ones(len(b_v), dtype=np.int32),
        np.full(len(b_qc), 2, dtype=np.int32),
    ])
    means = np.mean(raw_blocks, axis=(1, 2, 3), keepdims=True)
    centered = raw_blocks - means
    peaks = np.maximum(np.max(np.abs(centered), axis=(1, 2, 3), keepdims=True), 1e-6)
    norm_3d = (centered / peaks).astype(np.float32)

    if args.split_mode == "kennard_stone":
        # Polar-balanced Kennard-Stone Space Enveloping: select convex-hull prototypes + preserve [-x, +x] sign symmetry
        tr_half, va_half = kennard_stone_split(norm_3d, raw_fids, 688, 80, C, mode_order_np, rng)
        tr_np = np.concatenate([tr_half, -tr_half.copy()], axis=0)
        va_np = np.concatenate([va_half, -va_half.copy()], axis=0)
        rng.shuffle(tr_np)
        train_x = torch.from_numpy(tr_np)
        val_x = torch.from_numpy(va_np)
    else:
        aug = np.concatenate([norm_3d, np.flip(norm_3d, axis=3).copy(), -norm_3d.copy()], axis=0)
        perm = rng.permutation(len(aug))[:min(1536, len(aug))]
        aug = aug[perm]
        n_val = 160
        train_x = torch.from_numpy(aug[:-n_val])
        val_x = torch.from_numpy(aug[-n_val:])

    PACKETS = [
        [(1, 32, 16), (33, 64, 8), (97, 192, 4)],     # 256 B exact (M=288)
        [(1, 64, 16), (65, 160, 8), (225, 384, 4)],   # 512 B exact (M=608)
        [(1, 128, 16), (129, 384, 8), (513, 704, 4)], # 1024 B exact (M=1216)
    ]

    model = ADMMUnrolledNet3D(
        num_steps=args.num_steps,
        hidden_channels=args.hidden_channels,
        kernel_size=3,
        in_channels=4,
    )
    peer_model: Optional[ADMMUnrolledNet3D] = None
    if args.ncl_lambda > 0.0:
        torch.manual_seed(args.seed + 9973)
        peer_model = ADMMUnrolledNet3D(
            num_steps=args.num_steps,
            hidden_channels=args.hidden_channels,
            kernel_size=3,
            in_channels=4,
        )
        torch.manual_seed(args.seed)

    params = list(model.parameters()) + (list(peer_model.parameters()) if peer_model is not None else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "warm_restarts":
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(10, args.epochs // 3), T_mult=2, eta_min=args.lr * 0.03)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.04)

    precond: Optional[Conv3dFisherMahalanobisPreconditioner] = None
    if args.natural_grad_blend > 0.0:
        mlist = [model] + ([peer_model] if peer_model is not None else [])
        precond = Conv3dFisherMahalanobisPreconditioner(
            mlist, damping=args.natural_grad_damping, ema=0.95, invert_every=15, blend=args.natural_grad_blend
        )

    def run_net_on_precomputed(
        net: ADMMUnrolledNet3D,
        x_range: torch.Tensor,
        x_range_5d: torch.Tensor,
        grad_5d: torch.Tensor,
        y_q: torch.Tensor,
        sel_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        B = x_range.shape[0]
        latents: List[torch.Tensor] = []
        if args.num_steps == 1:
            u0 = torch.zeros_like(x_range_5d)
            inp = torch.cat([x_range_5d, u0, x_range_5d, grad_5d], dim=1)
            delta, h2 = eval_block_with_latent(net.blocks[0], inp)
            latents.append(h2)
            x_nn = x_range + delta.squeeze(1)
            spec_nn = dct3d_torch(x_nn, C).reshape(B, 4096)
            spec_proj = spec_nn.clone()
            spec_proj[:, sel_idx] = y_q
            spec_proj[:, mode_order_t[0]] = 0.0
            x = idct3d_torch(spec_proj.view(B, 16, 16, 16), C)
            return x, spec_proj, latents

        z = torch.clamp(x_range, -1.25, 1.25)
        u = torch.zeros_like(x_range)
        x = x_range
        spec_proj = torch.zeros((B, 4096), dtype=x_range.dtype)
        for blk in net.blocks:
            v = z - u
            inp = torch.cat([v.unsqueeze(1), u.unsqueeze(1), x_range_5d, grad_5d], dim=1)
            delta, h2 = eval_block_with_latent(blk, inp)
            latents.append(h2)
            x_nn = v + delta.squeeze(1)
            spec_nn = dct3d_torch(x_nn, C).reshape(B, 4096)
            spec_proj = spec_nn.clone()
            spec_proj[:, sel_idx] = y_q
            spec_proj[:, mode_order_t[0]] = 0.0
            x = idct3d_torch(spec_proj.view(B, 16, 16, 16), C)
            z = torch.clamp(x + u, -1.25, 1.25)
            u = u + (x - z)
        return x, spec_proj, latents

    def prepare_measurements(x_gt: torch.Tensor, bands: List[Tuple[int, int, int]]):
        B = x_gt.shape[0]
        m_total = sum(cnt for _, cnt, _ in bands)
        sel_idx = mode_order_t[1:1 + m_total]
        null_idx = mode_order_t[1 + m_total:]
        spec_gt = dct3d_torch(x_gt, C).reshape(B, 4096)
        y_q_parts = []
        for s0, cnt, bits in bands:
            idx_b = mode_order_t[s0:s0 + cnt]
            q_b, _ = quantize_band_ste(spec_gt[:, idx_b], bits)
            y_q_parts.append(q_b)
        y_q = torch.cat(y_q_parts, dim=-1)
        spec_r = torch.zeros((B, 4096), dtype=x_gt.dtype)
        spec_r[:, sel_idx] = y_q
        x_range = idct3d_torch(spec_r.view(B, 16, 16, 16), C)
        x_range_5d = x_range.unsqueeze(1)
        grad_5d = compute_grad3d_mag_torch(x_range_5d)
        return spec_gt, y_q, sel_idx, null_idx, x_range, x_range_5d, grad_5d

    def reconstruction_loss(
        xh: torch.Tensor,
        spec_xh: torch.Tensor,
        xb: torch.Tensor,
        spec_gt: torch.Tensor,
        null_idx: torch.Tensor,
        front_weights: Optional[torch.Tensor],
    ) -> torch.Tensor:
        sq = (xh - xb) ** 2
        mse = torch.mean(front_weights * sq) if front_weights is not None else torch.mean(sq)
        gx = torch.mean(torch.abs((xh[:, :, :, 1:] - xh[:, :, :, :-1]) - (xb[:, :, :, 1:] - xb[:, :, :, :-1])))
        gy = torch.mean(torch.abs((xh[:, :, 1:, :] - xh[:, :, :-1, :]) - (xb[:, :, 1:, :] - xb[:, :, :-1, :])))
        gz = torch.mean(torch.abs((xh[:, 1:, :, :] - xh[:, :-1, :, :]) - (xb[:, 1:, :, :] - xb[:, :-1, :, :])))
        loss = mse + args.grad_loss_weight * (gx + gy + gz)
        if args.spectral_null_weight > 0.0 and null_idx.numel() > 0:
            loss = loss + args.spectral_null_weight * torch.mean((spec_xh[:, null_idx] - spec_gt[:, null_idx]) ** 2)
        return loss

    best_gain = -1e9
    best_state = copy.deepcopy(model.state_dict())
    no_improve_checks = 0
    batch_size = args.batch_size

    print(
        f"[train] CNNW v6 (steps={args.num_steps}, H={args.hidden_channels}, split={args.split_mode}, "
        f"front={args.front_cost_alpha}, ortho={args.ortho_lambda}, ncl={args.ncl_lambda}, natgrad={args.natural_grad_blend}) "
        f"on {len(train_x)} submaps (val={len(val_x)}, epochs={args.epochs}) ..."
    )
    t0 = time.perf_counter()
    step_id = 0
    for ep in range(args.epochs):
        model.train()
        if peer_model is not None:
            peer_model.train()
        idx_perm = torch.randperm(len(train_x))
        for start in range(0, len(train_x), batch_size):
            xb = train_x[idx_perm[start:start + batch_size]]
            if len(xb) < 4:
                continue
            opt.zero_grad(set_to_none=True)
            bands = PACKETS[step_id % len(PACKETS)]
            step_id += 1

            spec_gt, y_q, sel_idx, null_idx, x_range, x_range_5d, grad_5d = prepare_measurements(xb, bands)
            front_w: Optional[torch.Tensor] = None
            if args.front_cost_alpha > 0.0:
                gt_grad = compute_grad3d_mag_torch(xb.unsqueeze(1)).squeeze(1)
                g_mean = torch.mean(gt_grad, dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
                front_w = 1.0 + args.front_cost_alpha * torch.clamp(gt_grad / g_mean, max=6.0)

            xh1, spec1, lat1 = run_net_on_precomputed(model, x_range, x_range_5d, grad_5d, y_q, sel_idx)
            loss = reconstruction_loss(xh1, spec1, xb, spec_gt, null_idx, front_w)

            if args.ortho_lambda > 0.0:
                c_ortho = sum(channel_decorrelation_loss(h) for h in lat1) / float(len(lat1))
                if len(lat1) > 1:
                    c_ortho = c_ortho + mahalanobis_latent_orthogonality(lat1[0], lat1[-1])
                loss = loss + args.ortho_lambda * c_ortho

            if peer_model is not None:
                xh2, spec2, lat2 = run_net_on_precomputed(peer_model, x_range, x_range_5d, grad_5d, y_q, sel_idx)
                loss2 = reconstruction_loss(xh2, spec2, xb, spec_gt, null_idx, front_w)
                # Wine Negative Correlation Learning on 3D voxel residuals e1 * e2
                e1 = (xh1 - xb).reshape(len(xb), -1)
                e2 = (xh2 - xb).reshape(len(xb), -1)
                ncl_cov = torch.mean(torch.mean(e1 * e2, dim=1))
                # Online ensemble consensus distillation into primary deployable network (zero inference overhead!)
                x_ens_detached = (0.5 * (xh1 + xh2)).detach()
                distill = torch.mean((xh1 - x_ens_detached) ** 2)
                loss = loss + loss2 + args.ncl_lambda * ncl_cov + 0.35 * distill
                if args.ortho_lambda > 0.0:
                    loss = loss + args.ortho_lambda * mahalanobis_latent_orthogonality(lat1[-1], lat2[-1])

            loss.backward()
            if precond is not None:
                precond.step()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            model.eval()
            if peer_model is not None:
                peer_model.eval()
            with torch.no_grad():
                def eval_candidate(cand: ADMMUnrolledNet3D) -> Tuple[float, float, float, float]:
                    _, yq0, sel0, _, xr0, xr0_5d, gr0_5d = prepare_measurements(val_x, PACKETS[0])
                    xh0, _, _ = run_net_on_precomputed(cand, xr0, xr0_5d, gr0_5d, yq0, sel0)
                    _, yq1, sel1, _, xr1, xr1_5d, gr1_5d = prepare_measurements(val_x, PACKETS[1])
                    xh1_v, _, _ = run_net_on_precomputed(cand, xr1, xr1_5d, gr1_5d, yq1, sel1)
                    pb0 = 10.0 * np.log10(4.0 / max(1e-12, float(torch.mean((xr0 - val_x) ** 2))))
                    pn0 = 10.0 * np.log10(4.0 / max(1e-12, float(torch.mean((xh0 - val_x) ** 2))))
                    pb1 = 10.0 * np.log10(4.0 / max(1e-12, float(torch.mean((xr1 - val_x) ** 2))))
                    pn1 = 10.0 * np.log10(4.0 / max(1e-12, float(torch.mean((xh1_v - val_x) ** 2))))
                    return pb0, pn0, pb1, pn1

                p_b256, p_n256, p_b512, p_n512 = eval_candidate(model)
                chosen_state = model.state_dict()
                if peer_model is not None:
                    _, p2_256, _, p2_512 = eval_candidate(peer_model)
                    if 0.5 * (p2_256 + p2_512) > 0.5 * (p_n256 + p_n512):
                        p_n256, p_n512 = p2_256, p2_512
                        chosen_state = peer_model.state_dict()

                avg_psnr = 0.5 * (p_n256 + p_n512)
                if avg_psnr > best_gain + 1e-4:
                    best_gain = avg_psnr
                    best_state = copy.deepcopy(chosen_state)
                    no_improve_checks = 0
                else:
                    no_improve_checks += 1
            print(
                f"  Epoch {ep+1:2d}/{args.epochs} | 256B(64x): {p_b256:.2f}->{p_n256:.2f} dB ({p_n256-p_b256:+.2f}) "
                f"| 512B(32x): {p_b512:.2f}->{p_n512:.2f} dB ({p_n512-p_b512:+.2f})"
            )
            if args.patience > 0 and no_improve_checks >= args.patience:
                print(f"  [early-stop] Calibrated patience ({args.patience} checks) reached at epoch {ep+1}.")
                break

    if precond is not None:
        precond.close()

    model.load_state_dict(best_state)
    out_bin = args.models_dir / args.out_name
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    export_weights_to_bin(model, str(out_bin))
    parity = verify_c_avx2_network_parity(model, str(out_bin), 16)
    print(f"[train] Exported {out_bin} ({out_bin.stat().st_size} B) in {time.perf_counter()-t0:.1f}s | C-AVX2 CNNW v6 Parity={parity:.2e}")


if __name__ == "__main__":
    main()
