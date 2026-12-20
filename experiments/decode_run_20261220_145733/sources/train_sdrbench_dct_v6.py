#!/usr/bin/env python3
"""
Train CNNW v6 (Physics-Conditioned 4-Channel 3D Spatial ADMM: [v_3d, u_3d, x_range_3d, |grad_3d(x_range)|])
for the 3-Band Homomorphic 3D-DCT-II Operator (`DCT3DOperator`: 256 B / 512 B / 1024 B exact MTU).

Strict Physical-Variable Split (Zero Data Leakage):
  - Train ONLY on: Uf48.bin.f32, Vf48.bin.f32, QCLOUDf48.bin.f32
  - Never touches held-out evaluation fields: TCf48, QVAPORf48, CLOUDf48.

Exports `models/unrolled_3d_sdrbench_dct_v6.bin` (CNNW v6) and verifies C11 AVX2 Conv3D parity (< 1e-5).
"""

import argparse
import copy
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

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
    # vol: (B, 1, D, H, W)
    # Replicate-pad by 1 so boundary indices clamp identically to C++ (zm = max(0, z-1), zp = min(D-1, z+1))
    p = torch.nn.functional.pad(vol, (1, 1, 1, 1, 1, 1), mode="replicate")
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


def main() -> None:
    p = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    p.add_argument("--data-dir", type=Path, default=root / "datasets" / "sdrbench_isabel")
    p.add_argument("--models-dir", type=Path, default=root / "models")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--num-steps", type=int, default=3)
    p.add_argument("--hidden-channels", type=int, default=16)
    p.add_argument("--out-name", type=str, default="unrolled_3d_sdrbench_dct_v6.bin")
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--grad-loss-weight", type=float, default=0.08)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    print("[dct-v6] Loading TRAINING fields ONLY (Uf48, Vf48, QCLOUDf48) ...")
    u_vol, u_rng = load_isabel_field(args.data_dir / "Uf48.bin.f32")
    v_vol, v_rng = load_isabel_field(args.data_dir / "Vf48.bin.f32")
    qc_vol, qc_rng = load_isabel_field(args.data_dir / "QCLOUDf48.bin.f32")

    b_u = extract_clean_16x3_blocks(u_vol, u_rng, 260, rng)
    b_v = extract_clean_16x3_blocks(v_vol, v_rng, 260, rng)
    b_qc = extract_clean_16x3_blocks(qc_vol, qc_rng, 260, rng)
    del u_vol, v_vol, qc_vol

    raw_blocks = np.concatenate([b_u, b_v, b_qc], axis=0)
    means = np.mean(raw_blocks, axis=(1, 2, 3), keepdims=True)
    centered = raw_blocks - means
    peaks = np.maximum(np.max(np.abs(centered), axis=(1, 2, 3), keepdims=True), 1e-6)
    norm_3d = (centered / peaks).astype(np.float32)

    aug = np.concatenate([norm_3d, np.flip(norm_3d, axis=3).copy(), -norm_3d.copy()], axis=0)
    perm = rng.permutation(len(aug))[:min(1536, len(aug))]
    aug = aug[perm]

    n_val = 160
    train_x = torch.from_numpy(aug[:-n_val])  # (N_tr, 16, 16, 16)
    val_x = torch.from_numpy(aug[-n_val:])

    C = build_dct16_matrix()
    mode_order_t = torch.from_numpy(get_dct3d_mode_order())

    # Exact 3-band packet operating points (256 B = 1-MTU, 512 B = 2-MTU, 1024 B = 4-MTU)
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
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.04)

    def forward_dct_admm_v6(x_gt: torch.Tensor, bands: List[Tuple[int, int, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x_gt.shape[0]
        m_total = sum(cnt for _, cnt, _ in bands)
        sel_idx = mode_order_t[1:1 + m_total]

        spec_gt = dct3d_torch(x_gt, C).reshape(B, 4096)
        y_q_parts = []
        for s0, cnt, bits in bands:
            idx_b = mode_order_t[s0:s0 + cnt]
            q_b, _ = quantize_band_ste(spec_gt[:, idx_b], bits)
            y_q_parts.append(q_b)
        y_q = torch.cat(y_q_parts, dim=-1)  # (B, M)

        # x_range = A^+ y_q (exact orthonormal inverse on selected modes)
        spec_r = torch.zeros((B, 4096), dtype=x_gt.dtype)
        spec_r[:, sel_idx] = y_q
        x_range = idct3d_torch(spec_r.view(B, 16, 16, 16), C)  # (B, 16, 16, 16)
        x_range_5d = x_range.unsqueeze(1)
        grad_5d = compute_grad3d_mag_torch(x_range_5d)

        if args.num_steps == 1:
            u0 = torch.zeros_like(x_range_5d)
            inp = torch.cat([x_range_5d, u0, x_range_5d, grad_5d], dim=1)
            x_nn = x_range + model.blocks[0](inp).squeeze(1)
            spec_nn = dct3d_torch(x_nn, C).reshape(B, 4096)
            spec_proj = spec_nn.clone()
            spec_proj[:, sel_idx] = y_q
            spec_proj[:, mode_order_t[0]] = 0.0
            x = idct3d_torch(spec_proj.view(B, 16, 16, 16), C)
            return x, x_range

        z = torch.clamp(x_range, -1.25, 1.25)
        u = torch.zeros_like(x_range)
        x = x_range
        for blk in model.blocks:
            v = z - u
            inp = torch.cat([v.unsqueeze(1), u.unsqueeze(1), x_range_5d, grad_5d], dim=1)  # (B, 4, 16, 16, 16)
            x_nn = v + blk(inp).squeeze(1)

            # Exact Range-Nullspace projection: x = x_range + x_nn - A^+(A x_nn)
            # In orthogonal 3D-DCT basis this replaces ONLY the M measured modes with y_q!
            spec_nn = dct3d_torch(x_nn, C).reshape(B, 4096)
            spec_proj = spec_nn.clone()
            spec_proj[:, sel_idx] = y_q
            spec_proj[:, mode_order_t[0]] = 0.0  # Exact zero-mean DC conservation!
            x = idct3d_torch(spec_proj.view(B, 16, 16, 16), C)

            z = torch.clamp(x + u, -1.25, 1.25)
            u = u + (x - z)
        return x, x_range

    best_gain = -1e9
    best_state = copy.deepcopy(model.state_dict())
    batch_size = args.batch_size

    print(
        f"[train] Training CNNW v6 (IC=4: [v, u, x_range, |grad|], 3D-DCT-II Range-Nullspace ADMM) "
        f"on {len(train_x)} submaps (val={len(val_x)}, epochs={args.epochs}) ..."
    )
    t0 = time.perf_counter()
    step_id = 0
    for ep in range(args.epochs):
        model.train()
        idx_perm = torch.randperm(len(train_x))
        for start in range(0, len(train_x), batch_size):
            xb = train_x[idx_perm[start:start + batch_size]]
            opt.zero_grad(set_to_none=True)
            bands = PACKETS[step_id % len(PACKETS)]
            step_id += 1
            xh, _ = forward_dct_admm_v6(xb, bands)
            mse = torch.mean((xh - xb) ** 2)
            # 3D gradient smoothness loss to sharpen turbulent cloud/front boundaries in the nullspace
            gx = torch.mean(torch.abs((xh[:, :, :, 1:] - xh[:, :, :, :-1]) - (xb[:, :, :, 1:] - xb[:, :, :, :-1])))
            gy = torch.mean(torch.abs((xh[:, :, 1:, :] - xh[:, :, :-1, :]) - (xb[:, :, 1:, :] - xb[:, :, :-1, :])))
            gz = torch.mean(torch.abs((xh[:, 1:, :, :] - xh[:, :-1, :, :]) - (xb[:, 1:, :, :] - xb[:, :-1, :, :])))
            loss = mse + args.grad_loss_weight * (gx + gy + gz)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                xh_256, xr_256 = forward_dct_admm_v6(val_x, PACKETS[0])
                xh_512, xr_512 = forward_dct_admm_v6(val_x, PACKETS[1])
                p_b256 = 10.0 * np.log10(4.0 / max(1e-12, float(torch.mean((xr_256 - val_x) ** 2))))
                p_n256 = 10.0 * np.log10(4.0 / max(1e-12, float(torch.mean((xh_256 - val_x) ** 2))))
                p_b512 = 10.0 * np.log10(4.0 / max(1e-12, float(torch.mean((xr_512 - val_x) ** 2))))
                p_n512 = 10.0 * np.log10(4.0 / max(1e-12, float(torch.mean((xh_512 - val_x) ** 2))))
                avg_psnr = 0.5 * (p_n256 + p_n512)
                if avg_psnr > best_gain:
                    best_gain = avg_psnr
                    best_state = copy.deepcopy(model.state_dict())
            print(
                f"  Epoch {ep+1:2d}/{args.epochs} | 256B(64x): {p_b256:.2f}->{p_n256:.2f} dB ({p_n256-p_b256:+.2f}) "
                f"| 512B(32x): {p_b512:.2f}->{p_n512:.2f} dB ({p_n512-p_b512:+.2f})"
            )

    model.load_state_dict(best_state)
    out_bin = args.models_dir / args.out_name
    export_weights_to_bin(model, str(out_bin))
    parity = verify_c_avx2_network_parity(model, str(out_bin), 16)
    print(f"[train] Exported {out_bin} ({out_bin.stat().st_size} B) in {time.perf_counter()-t0:.1f}s | C-AVX2 CNNW v6 Parity={parity:.2e}")


if __name__ == "__main__":
    main()
