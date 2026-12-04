import ctypes
import os
import time
import numpy as np
import torch
import torch.nn as nn

from constrained_unrolled_net import (
    ConstrainedUnrolledNet,
    ADMMUnrolledNet,
    ConstrainedUnrolledNet2D,
    export_weights_to_bin,
)


def _load_c_kernels(so_path: str):
    lib = ctypes.CDLL(so_path)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    lib.srht_forward_avx2.argtypes = [
        c_float_p, c_float_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_void_p
    ]
    lib.srht_forward_avx2.restype = None
    lib.srht_adjoint_avx2.argtypes = [
        c_float_p, c_float_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_void_p
    ]
    lib.srht_adjoint_avx2.restype = None
    return lib


_C_LIB = _load_c_kernels(os.path.join(os.path.dirname(__file__), "..", "build", "libnn_kernels_shared.so"))


def _c_srht_forward_batch(x_np: np.ndarray, m: int, seed: int) -> np.ndarray:
    B, C, N = x_np.shape
    assert C == 1
    out = np.empty((B, 1, m), dtype=np.float32)
    scratch = np.empty(N, dtype=np.float32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    s_ptr = scratch.ctypes.data_as(ctypes.c_void_p)
    for b in range(B):
        x_b = np.ascontiguousarray(x_np[b, 0], dtype=np.float32)
        y_b = out[b, 0]
        _C_LIB.srht_forward_avx2(x_b.ctypes.data_as(c_float_p), y_b.ctypes.data_as(c_float_p), N, m, seed, s_ptr)
    return out


def _c_srht_adjoint_batch(y_np: np.ndarray, n: int, seed: int) -> np.ndarray:
    B, C, M = y_np.shape
    assert C == 1
    out = np.empty((B, 1, n), dtype=np.float32)
    scratch = np.empty(n, dtype=np.float32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    s_ptr = scratch.ctypes.data_as(ctypes.c_void_p)
    for b in range(B):
        y_b = np.ascontiguousarray(y_np[b, 0], dtype=np.float32)
        x_b = out[b, 0]
        _C_LIB.srht_adjoint_avx2(y_b.ctypes.data_as(c_float_p), x_b.ctypes.data_as(c_float_p), n, M, seed, s_ptr)
    return out


class CSRHTForwardFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, m: int, seed: int):
        ctx.n = x.shape[-1]
        ctx.seed = seed
        y_np = _c_srht_forward_batch(x.detach().cpu().numpy(), m, seed)
        return torch.from_numpy(y_np).to(x.device)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        gx_np = _c_srht_adjoint_batch(grad_y.detach().cpu().numpy(), ctx.n, ctx.seed)
        return torch.from_numpy(gx_np).to(grad_y.device), None, None


class CSRHTAdjointFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y: torch.Tensor, n: int, seed: int):
        ctx.m = y.shape[-1]
        ctx.seed = seed
        x_np = _c_srht_adjoint_batch(y.detach().cpu().numpy(), n, seed)
        return torch.from_numpy(x_np).to(y.device)

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor):
        gy_np = _c_srht_forward_batch(grad_x.detach().cpu().numpy(), ctx.m, ctx.seed)
        return torch.from_numpy(gy_np).to(grad_x.device), None, None


def psnr(x_true: torch.Tensor, x_hat: torch.Tensor) -> float:
    mse = torch.mean((x_true - x_hat) ** 2).item()
    peak = torch.max(torch.abs(x_true)).item()
    if mse < 1e-12 or peak <= 0.0:
        return 99.0
    return 20.0 * np.log10(peak / np.sqrt(mse))


def make_1d_dataset(num_samples: int, n: int, rng: np.random.Generator, nonneg_box: bool = False) -> torch.Tensor:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    data = np.zeros((num_samples, 1, n), dtype=np.float32)
    for i in range(num_samples):
        f1, f2 = rng.uniform(1.0, 5.0), rng.uniform(2.0, 9.0)
        p1, p2 = rng.uniform(0.0, 2.0 * np.pi), rng.uniform(0.0, 2.0 * np.pi)
        sig = 0.35 * np.sin(2.0 * np.pi * f1 * t + p1) + 0.25 * np.cos(2.0 * np.pi * f2 * t + p2)
        c, w = rng.uniform(0.15, 0.85), rng.uniform(0.03, 0.12)
        sig += 0.5 * np.exp(-0.5 * ((t - c) / w) ** 2)
        if nonneg_box:
            sig = np.clip(0.45 + 0.5 * sig, 0.0, 1.0)
        data[i, 0] = sig
    return torch.from_numpy(data)


def make_2d_phantom_dataset(num_samples: int, dim: int, rng: np.random.Generator) -> torch.Tensor:
    """Synthetic 2D ellipse phantoms in [0, 1] mimicking medical CT slices."""
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, dim, dtype=np.float32),
        np.linspace(-1.0, 1.0, dim, dtype=np.float32),
        indexing='ij',
    )
    data = np.zeros((num_samples, 1, dim * dim), dtype=np.float32)
    for i in range(num_samples):
        img = np.zeros((dim, dim), dtype=np.float32)
        # Outer ring + 3..5 random interior ellipses
        rx0, ry0 = rng.uniform(0.55, 0.80), rng.uniform(0.65, 0.90)
        img[(xx / rx0) ** 2 + (yy / ry0) ** 2 <= 1.0] += rng.uniform(0.6, 1.0)
        img[(xx / (0.9 * rx0)) ** 2 + (yy / (0.9 * ry0)) ** 2 <= 1.0] -= rng.uniform(0.3, 0.6)
        for _ in range(rng.integers(3, 6)):
            cx, cy = rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45)
            rx, ry = rng.uniform(0.06, 0.28), rng.uniform(0.06, 0.28)
            ang = rng.uniform(-np.pi, np.pi)
            ca, sa = np.cos(ang), np.sin(ang)
            xr = ((xx - cx) * ca + (yy - cy) * sa) / rx
            yr = (-(xx - cx) * sa + (yy - cy) * ca) / ry
            img[xr * xr + yr * yr <= 1.0] += rng.uniform(-0.25, 0.55)
        data[i, 0] = np.clip(img, 0.0, 1.0).reshape(-1)
    return torch.from_numpy(data)


def quantize_int4_ste(y: torch.Tensor):
    """Symmetric INT4 [-7, +7] quantization with Straight-Through Estimator + half-width Delta/2."""
    max_abs = torch.amax(torch.abs(y), dim=-1, keepdim=True).clamp(min=1e-6)
    scale = max_abs / 7.0
    q = torch.clamp(torch.round(y / scale), -7.0, 7.0)
    y_q = (y + (q * scale - y).detach())
    half_width = 0.5 * scale.detach()
    return y_q, half_width


def train_1d_standard(models_dir: str, rng: np.random.Generator):
    N, M, SEED = 512, 128, 0xCAFEBABE12345678
    train_x = make_1d_dataset(128, N, rng, nonneg_box=False)
    val_x = make_1d_dataset(32, N, rng, nonneg_box=False)
    train_y = CSRHTForwardFn.apply(train_x, M, SEED)
    val_y = CSRHTForwardFn.apply(val_x, M, SEED)

    model = ConstrainedUnrolledNet(num_steps=3, in_channels=1, hidden_channels=16, kernel_size=3)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    def fwd(y):
        x_r = CSRHTAdjointFn.apply(y, N, SEED)
        x = x_r
        for blk in model.blocks:
            x_nn = x + blk(x)
            x = x_r + x_nn - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x_nn, M, SEED), N, SEED)
        return x

    for _ in range(50):
        perm = torch.randperm(train_x.shape[0])
        for s in range(0, train_x.shape[0], 32):
            idx = perm[s:s + 32]
            opt.zero_grad()
            loss_fn(fwd(train_y[idx]), train_x[idx]).backward()
            opt.step()

    with torch.no_grad():
        base_p = psnr(val_x, CSRHTAdjointFn.apply(val_y, N, SEED))
        out_p = psnr(val_x, fwd(val_y))
    path = os.path.join(models_dir, "unrolled_weights.bin")
    export_weights_to_bin(model, path)
    print(f"[1/4] 1D SRHT (CNNW v1)       : Baseline={base_p:.2f} dB -> Trained={out_p:.2f} dB -> {path}")


def train_1d_admm_v2(models_dir: str, rng: np.random.Generator):
    N, M, SEED = 512, 128, 0xCAFEBABE12345678
    train_x = make_1d_dataset(128, N, rng, nonneg_box=True)
    val_x = make_1d_dataset(32, N, rng, nonneg_box=True)
    train_y = CSRHTForwardFn.apply(train_x, M, SEED)
    val_y = CSRHTForwardFn.apply(val_x, M, SEED)

    model = ADMMUnrolledNet(num_steps=3, hidden_channels=16, kernel_size=3, box_min=0.0, box_max=1.0, rho=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    def fwd_admm(y):
        x_r = CSRHTAdjointFn.apply(y, N, SEED)
        z = torch.clamp(x_r, 0.0, 1.0)
        u = torch.zeros_like(x_r)
        x = x_r
        for blk in model.blocks:
            v = z - u
            x_nn = v + blk(torch.cat([v, u], dim=1))
            x = x_r + x_nn - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x_nn, M, SEED), N, SEED)
            z = torch.clamp(x + u, 0.0, 1.0)
            u = u + (x - z)
        return x

    for _ in range(50):
        perm = torch.randperm(train_x.shape[0])
        for s in range(0, train_x.shape[0], 32):
            idx = perm[s:s + 32]
            opt.zero_grad()
            loss_fn(fwd_admm(train_y[idx]), train_x[idx]).backward()
            opt.step()

    with torch.no_grad():
        base_p = psnr(val_x, CSRHTAdjointFn.apply(val_y, N, SEED))
        out_p = psnr(val_x, fwd_admm(val_y))
    path = os.path.join(models_dir, "unrolled_admm_v2.bin")
    export_weights_to_bin(model, path)
    print(f"[2/4] 1D ADMM [v,u] (CNNW v2) : Baseline={base_p:.2f} dB -> Trained={out_p:.2f} dB -> {path}")


def train_1d_int4_qat(models_dir: str, rng: np.random.Generator):
    N, M, SEED = 512, 128, 0xCAFEBABE12345678
    train_x = make_1d_dataset(128, N, rng, nonneg_box=True)
    val_x = make_1d_dataset(32, N, rng, nonneg_box=True)
    train_y_raw = CSRHTForwardFn.apply(train_x, M, SEED)
    val_y_raw = CSRHTForwardFn.apply(val_x, M, SEED)

    model = ConstrainedUnrolledNet(num_steps=3, in_channels=1, hidden_channels=16, kernel_size=3)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    def fwd_qat(y_raw):
        y_q, hw = quantize_int4_ste(y_raw)
        x = CSRHTAdjointFn.apply(y_q, N, SEED)
        for blk in model.blocks:
            x_nn = x + blk(x)
            z = CSRHTForwardFn.apply(x_nn, M, SEED)
            z_clamped = torch.max(torch.min(z, y_q + hw), y_q - hw)
            x = x_nn + CSRHTAdjointFn.apply(z_clamped - z, N, SEED)
            x = torch.clamp(x, 0.0, 1.0)
        z = CSRHTForwardFn.apply(x, M, SEED)
        z_clamped = torch.max(torch.min(z, y_q + hw), y_q - hw)
        return x + CSRHTAdjointFn.apply(z_clamped - z, N, SEED)

    for _ in range(50):
        perm = torch.randperm(train_x.shape[0])
        for s in range(0, train_x.shape[0], 32):
            idx = perm[s:s + 32]
            opt.zero_grad()
            loss_fn(fwd_qat(train_y_raw[idx]), train_x[idx]).backward()
            opt.step()

    with torch.no_grad():
        y_vq, _ = quantize_int4_ste(val_y_raw)
        base_p = psnr(val_x, CSRHTAdjointFn.apply(y_vq, N, SEED))
        out_p = psnr(val_x, fwd_qat(val_y_raw))
    path = os.path.join(models_dir, "unrolled_int4_qat.bin")
    export_weights_to_bin(model, path)
    print(f"[3/4] INT4 L_inf QAT (CNNW v1): Baseline={base_p:.2f} dB -> Trained={out_p:.2f} dB -> {path}")


def train_2d_tomography_v3(models_dir: str, rng: np.random.Generator):
    DIM = 32
    N = DIM * DIM
    M = N // 4
    SEED = 0xCAFEBABE12345678
    train_x = make_2d_phantom_dataset(96, DIM, rng)
    val_x = make_2d_phantom_dataset(24, DIM, rng)
    train_y = CSRHTForwardFn.apply(train_x, M, SEED)
    val_y = CSRHTForwardFn.apply(val_x, M, SEED)

    model = ConstrainedUnrolledNet2D(num_steps=3, in_channels=1, hidden_channels=12, kernel_size=3)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    def fwd_2d(y):
        B = y.shape[0]
        x_r = CSRHTAdjointFn.apply(y, N, SEED)
        x = x_r
        for blk in model.blocks:
            delta_2d = blk(x.view(B, 1, DIM, DIM)).view(B, 1, N)
            x_nn = x + delta_2d
            x = x_r + x_nn - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x_nn, M, SEED), N, SEED)
            x = torch.clamp(x, 0.0, 1.0)
        return x_r + x - CSRHTAdjointFn.apply(CSRHTForwardFn.apply(x, M, SEED), N, SEED)

    for _ in range(45):
        perm = torch.randperm(train_x.shape[0])
        for s in range(0, train_x.shape[0], 24):
            idx = perm[s:s + 24]
            opt.zero_grad()
            loss_fn(fwd_2d(train_y[idx]), train_x[idx]).backward()
            opt.step()

    with torch.no_grad():
        base_p = psnr(val_x, CSRHTAdjointFn.apply(val_y, N, SEED))
        out_p = psnr(val_x, fwd_2d(val_y))
    path = os.path.join(models_dir, "unrolled_2d_tomo.bin")
    export_weights_to_bin(model, path)
    print(f"[4/4] 2D-CNN Tomo (CNNW v3)   : Baseline={base_p:.2f} dB -> Trained={out_p:.2f} dB -> {path}")


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)
    t0 = time.perf_counter()
    train_1d_standard(models_dir, rng)
    train_1d_admm_v2(models_dir, rng)
    train_1d_int4_qat(models_dir, rng)
    train_2d_tomography_v3(models_dir, rng)
    print(f"All 4 specialized models trained & exported in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
