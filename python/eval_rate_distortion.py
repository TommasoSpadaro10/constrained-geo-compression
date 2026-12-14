import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch

from constrained_unrolled_net import (
    ADMMUnrolledNet,
    CRadonForwardFn,
    CRadonNullspaceProjFn,
    CSRHTAdjointFn,
    CSRHTForwardFn,
    ConstrainedUnrolledNet,
    ConstrainedUnrolledNet2D,
    c_radon_fbp,
    c_radon_pinv,
    load_weights_from_bin,
    quantize_1bit_ste,
    quantize_int4_ste,
    quantize_int8_ste,
)
from train_unrolled import DEFAULT_SEED_64, make_1d_dataset, make_2d_phantom_dataset, psnr


def _hydrate_model_from_bin(filepath: str) -> torch.nn.Module:
    parsed = load_weights_from_bin(filepath)
    ver = int(parsed["version"])
    k = int(parsed["num_blocks"])
    h = int(parsed["hidden_channels"])
    ksz = int(parsed["kernel_size"])

    if ver == 1:
        model = ConstrainedUnrolledNet(num_steps=k, in_channels=1, hidden_channels=h, kernel_size=ksz)
    elif ver == 2:
        model = ADMMUnrolledNet(num_steps=k, hidden_channels=h, kernel_size=ksz)
    elif ver == 3:
        model = ConstrainedUnrolledNet2D(num_steps=k, in_channels=1, hidden_channels=h, kernel_size=ksz)
    else:
        model = ConstrainedUnrolledNet2D(num_steps=k, in_channels=2, hidden_channels=h, kernel_size=ksz)

    with torch.no_grad():
        for blk_mod, blk_np in zip(model.blocks, parsed["blocks"]):
            blk_mod[0].weight.copy_(torch.from_numpy(blk_np["w1"]).view_as(blk_mod[0].weight))
            blk_mod[0].bias.copy_(torch.from_numpy(blk_np["b1"]).view_as(blk_mod[0].bias))
            blk_mod[2].weight.copy_(torch.from_numpy(blk_np["w2"]).view_as(blk_mod[2].weight))
            blk_mod[2].bias.copy_(torch.from_numpy(blk_np["b2"]).view_as(blk_mod[2].bias))
    model.eval()
    return model


def _ssim_batch(x_ref: torch.Tensor, x_rec: torch.Tensor) -> float:
    mu_x = x_ref.mean(dim=-1, keepdim=True)
    mu_y = x_rec.mean(dim=-1, keepdim=True)
    dx = x_ref - mu_x
    dy = x_rec - mu_y
    vx = (dx * dx).mean(dim=-1, keepdim=True)
    vy = (dy * dy).mean(dim=-1, keepdim=True)
    cov = (dx * dy).mean(dim=-1, keepdim=True)
    c1, c2 = 1e-4, 9e-4
    ssim = ((2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2))
    return float(ssim.mean().item())


def evaluate_1d_rate_distortion(models_dir: str, rng: np.random.Generator) -> List[Dict[str, object]]:
    N = 512
    test_x = make_1d_dataset(32, N, rng, nonneg_box=True)
    m_v2 = _hydrate_model_from_bin(os.path.join(models_dir, "unrolled_admm_v2.bin"))
    m_q4 = _hydrate_model_from_bin(os.path.join(models_dir, "unrolled_int4_qat.bin"))

    rows: List[Dict[str, object]] = []
    for m_meas in (256, 128, 64):
        y_raw = CSRHTForwardFn.apply(test_x, m_meas, DEFAULT_SEED_64)
        for q_name, bits_per_meas in (("FP32", 32), ("INT8", 8), ("INT4", 4), ("1-Bit", 1)):
            t0 = time.perf_counter()
            with torch.no_grad():
                if q_name == "FP32":
                    y_q, tol = y_raw, None
                elif q_name == "INT8":
                    y_q, tol = quantize_int8_ste(y_raw)
                elif q_name == "INT4":
                    y_q, tol = quantize_int4_ste(y_raw)
                else:
                    y_q, tol = quantize_1bit_ste(y_raw)

                x_base = CSRHTAdjointFn.apply(y_q, N, DEFAULT_SEED_64)

                if q_name == "INT4":
                    x = x_base
                    for blk in m_q4.blocks:
                        x_nn = x + blk(x)
                        z = CSRHTForwardFn.apply(x_nn, m_meas, DEFAULT_SEED_64)
                        zc = torch.max(torch.min(z, y_q + tol), y_q - tol)
                        x = torch.clamp(x_nn + CSRHTAdjointFn.apply(zc - z, N, DEFAULT_SEED_64), 0.0, 1.0)
                    z = CSRHTForwardFn.apply(x, m_meas, DEFAULT_SEED_64)
                    zc = torch.max(torch.min(z, y_q + tol), y_q - tol)
                    x_hat = x + CSRHTAdjointFn.apply(zc - z, N, DEFAULT_SEED_64)
                    res = float(torch.clamp(torch.abs(CSRHTForwardFn.apply(x_hat, m_meas, DEFAULT_SEED_64) - y_q) - tol, min=0.0).max())
                elif q_name == "1-Bit":
                    signs = torch.where(y_q >= 0.0, torch.ones_like(y_q), -torch.ones_like(y_q))
                    x = x_base
                    for blk in m_q4.blocks:
                        x_nn = x + blk(x)
                        z = CSRHTForwardFn.apply(x_nn, m_meas, DEFAULT_SEED_64)
                        sv = signs * z
                        dz = torch.where(sv < tol, signs * (tol - sv), torch.zeros_like(z))
                        x = torch.clamp(x_nn + CSRHTAdjointFn.apply(dz, N, DEFAULT_SEED_64), 0.0, 1.0)
                    z = CSRHTForwardFn.apply(x, m_meas, DEFAULT_SEED_64)
                    sv = signs * z
                    dz = torch.where(sv < tol, signs * (tol - sv), torch.zeros_like(z))
                    x_hat = x + CSRHTAdjointFn.apply(dz, N, DEFAULT_SEED_64)
                    res = float(torch.clamp(tol - signs * CSRHTForwardFn.apply(x_hat, m_meas, DEFAULT_SEED_64), min=0.0).max())
                else:
                    z_var = torch.clamp(x_base, 0.0, 1.0)
                    u_var = torch.zeros_like(x_base)
                    x = x_base
                    for blk in m_v2.blocks:
                        v = z_var - u_var
                        x_nn = v + blk(torch.cat([v, u_var], dim=1))
                        x = x_base + x_nn - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x_nn, m_meas, DEFAULT_SEED_64), N, DEFAULT_SEED_64)
                        z_var = torch.clamp(x + u_var, 0.0, 1.0)
                        u_var = u_var + (x - z_var)
                    x_hat = x
                    res = float(torch.linalg.vector_norm(CSRHTForwardFn.apply(x_hat, m_meas, DEFAULT_SEED_64) - y_q, dim=-1).max())
            dt_ms = (time.perf_counter() - t0) * 1000.0 / test_x.shape[0]

            total_bits = m_meas * bits_per_meas
            bps = total_bits / float(N)
            total_ratio = (N * 32.0) / float(total_bits)
            b_psnr = psnr(test_x, x_base)
            n_psnr = psnr(test_x, x_hat)
            rows.append({
                "domain": "1D-SRHT",
                "m": m_meas,
                "quant": q_name,
                "total_ratio": round(total_ratio, 1),
                "bits_per_sample": round(bps, 3),
                "base_psnr_db": round(b_psnr, 2),
                "neural_psnr_db": round(n_psnr, 2),
                "gain_db": round(n_psnr - b_psnr, 2),
                "ssim": round(_ssim_batch(test_x, x_hat), 4),
                "constraint_residual": res,
                "latency_ms": round(dt_ms, 3),
            })
    return rows


def evaluate_2d_tomo_rate_distortion(models_dir: str, rng: np.random.Generator) -> List[Dict[str, object]]:
    DIM = 64
    N = DIM * DIM
    test_x = make_2d_phantom_dataset(12, DIM, rng)
    v4_path = os.path.join(models_dir, "unrolled_2d_admm_v4.bin")
    v3_path = os.path.join(models_dir, "unrolled_2d_tomo.bin")
    m_2d = _hydrate_model_from_bin(v4_path if os.path.exists(v4_path) else v3_path)
    is_v4 = getattr(m_2d, "in_channels", 1) >= 2

    rows: List[Dict[str, object]] = []
    for angles in (32, 16, 8):
        rays = DIM
        m_meas = angles * rays
        with torch.no_grad():
            sino = CRadonForwardFn.apply(test_x, DIM, angles, rays)
            x_fbp = torch.clamp(c_radon_fbp(sino, DIM, angles, rays), 0.0, 1.0)
            x_cg = c_radon_pinv(sino, DIM, angles, rays, cg_iters=90)

            B = test_x.shape[0]
            z = torch.clamp(x_cg, 0.0, 1.0)
            u = torch.zeros_like(x_cg)
            x = x_cg
            for blk in m_2d.blocks:
                v = z - u
                inp = (
                    torch.cat([v.view(B, 1, DIM, DIM), u.view(B, 1, DIM, DIM)], dim=1)
                    if is_v4 else v.view(B, 1, DIM, DIM)
                )
                x_nn = v + blk(inp).view(B, 1, N)
                x = CRadonNullspaceProjFn.apply(x_cg, x_nn, DIM, angles, rays, 64)
                z = torch.clamp(x + u, 0.0, 1.0)
                u = u + (x - z)

            sino_hat = CRadonForwardFn.apply(x, DIM, angles, rays)
            rel_res = float(
                (torch.linalg.vector_norm(sino_hat - sino, dim=-1) / (torch.linalg.vector_norm(sino, dim=-1) + 1e-12)).max()
            )
            rows.append({
                "domain": f"2D-Radon ({angles}x{rays})",
                "total_ratio": round(N / float(m_meas), 1),
                "fbp_psnr_db": round(psnr(test_x, x_fbp), 2),
                "cgls_psnr_db": round(psnr(test_x, x_cg), 2),
                "neural_psnr_db": round(psnr(test_x, x), 2),
                "ssim": round(_ssim_batch(test_x, x), 4),
                "rel_residual": rel_res,
            })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Rate-Distortion-Constraint Pareto Evaluation Suite.")
    p.add_argument(
        "--models-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"),
    )
    p.add_argument("--output-json", type=str, default=None, help="Optional output JSON path.")
    args = p.parse_args()

    rng = np.random.default_rng(1234)
    rd_1d = evaluate_1d_rate_distortion(args.models_dir, rng)
    rd_2d = evaluate_2d_tomo_rate_distortion(args.models_dir, rng)

    print("=========================================================================================================")
    print("  RATE-DISTORTION-CONSTRAINT PARETO TABLE (1D SRHT + QUANTIZATION: FP32 / INT8 / INT4 / 1-BIT)")
    print("=========================================================================================================")
    print(f"{'M':>4} | {'Quant':<6} | {'Ratio':>6} | {'Bit/Smp':>7} | {'Base dB':>8} | {'Neural dB':>9} | {'Gain':>7} | {'SSIM':>6} | {'Residual':>9}")
    print("---------------------------------------------------------------------------------------------------------")
    for r in rd_1d:
        print(
            f"{r['m']:>4} | {r['quant']:<6} | {r['total_ratio']:>5.1f}x | {r['bits_per_sample']:>7.3f} | "
            f"{r['base_psnr_db']:>8.2f} | {r['neural_psnr_db']:>9.2f} | {r['gain_db']:>+6.2f} | "
            f"{r['ssim']:>6.4f} | {r['constraint_residual']:>9.2e}"
        )

    print("\n=========================================================================================================")
    print("  2D Q16.16 RADON TOMOGRAPHY PARETO TABLE (64x64 CT PHANTOMS: FBP vs PRIMAL CGLS vs CNNW v4)")
    print("=========================================================================================================")
    print(f"{'Geometry':<20} | {'Ratio':>6} | {'FBP PSNR':>9} | {'CGLS PSNR':>10} | {'Neural PSNR':>12} | {'SSIM':>6} | {'Rel ||Ax-y||':>12}")
    print("---------------------------------------------------------------------------------------------------------")
    for r in rd_2d:
        print(
            f"{r['domain']:<20} | {r['total_ratio']:>5.1f}x | {r['fbp_psnr_db']:>8.2f} | "
            f"{r['cgls_psnr_db']:>9.2f} | {r['neural_psnr_db']:>11.2f} | {r['ssim']:>6.4f} | {r['rel_residual']:>12.2e}"
        )

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump({"srht_1d": rd_1d, "radon_2d": rd_2d}, f, indent=2)
        print(f"\nSaved Rate-Distortion report -> {args.output_json}")


if __name__ == "__main__":
    main()
