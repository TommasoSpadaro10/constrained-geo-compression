import ctypes
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn

from constrained_unrolled_net import ConstrainedUnrolledNet, export_weights_to_bin


def _load_c_kernels(so_path: str):
    lib = ctypes.CDLL(so_path)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    lib.srht_forward_avx2.argtypes = [
        c_float_p, c_float_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, c_float_p
    ]
    lib.srht_forward_avx2.restype = None
    lib.srht_adjoint_avx2.argtypes = [
        c_float_p, c_float_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, c_float_p
    ]
    lib.srht_adjoint_avx2.restype = None
    return lib


_C_LIB = _load_c_kernels(os.path.join(os.path.dirname(__file__), "..", "build", "libnn_kernels_shared.so"))


def _c_srht_forward_batch(x_np: np.ndarray, m: int, seed: int) -> np.ndarray:
    """Apply C srht_forward_avx2 to each signal in (B, 1, N)."""
    B, C, N = x_np.shape
    assert C == 1
    out = np.empty((B, 1, m), dtype=np.float32)
    scratch = np.empty(N, dtype=np.float32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    s_ptr = scratch.ctypes.data_as(c_float_p)
    for b in range(B):
        x_b = np.ascontiguousarray(x_np[b, 0], dtype=np.float32)
        y_b = out[b, 0]
        _C_LIB.srht_forward_avx2(
            x_b.ctypes.data_as(c_float_p),
            y_b.ctypes.data_as(c_float_p),
            N, m, seed, s_ptr
        )
    return out


def _c_srht_adjoint_batch(y_np: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Apply C srht_adjoint_avx2 (= A^T = A^dagger) to each measurement in (B, 1, M)."""
    B, C, M = y_np.shape
    assert C == 1
    out = np.empty((B, 1, n), dtype=np.float32)
    scratch = np.empty(n, dtype=np.float32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    s_ptr = scratch.ctypes.data_as(c_float_p)
    for b in range(B):
        y_b = np.ascontiguousarray(y_np[b, 0], dtype=np.float32)
        x_b = out[b, 0]
        _C_LIB.srht_adjoint_avx2(
            y_b.ctypes.data_as(c_float_p),
            x_b.ctypes.data_as(c_float_p),
            n, M, seed, s_ptr
        )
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


class CSRHTUnrolledNet(ConstrainedUnrolledNet):
    """Unrolled network using exact C AVX2 SRHT kernels inside PyTorch Autograd."""

    def forward_c_srht(self, y: torch.Tensor, n: int, m: int, seed: int) -> torch.Tensor:
        x_range = CSRHTAdjointFn.apply(y, n, seed)
        x = x_range
        for block in self.blocks:
            x_nn = x + block(x)
            # Null-space projection: x_range + x_nn - A^+(A x_nn)
            Ax_nn = CSRHTForwardFn.apply(x_nn, m, seed)
            x = x_range + x_nn - CSRHTAdjointFn.apply(Ax_nn, n, seed)
        return x


def make_synthetic_dataset(num_samples: int, n: int, rng: np.random.Generator) -> torch.Tensor:
    """Smooth + piecewise-smooth 1D signals (mimicking Hilbert-folded 3D physical fields)."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    data = np.zeros((num_samples, 1, n), dtype=np.float32)
    for i in range(num_samples):
        f1 = rng.uniform(1.0, 5.0)
        f2 = rng.uniform(2.0, 9.0)
        p1 = rng.uniform(0.0, 2.0 * np.pi)
        p2 = rng.uniform(0.0, 2.0 * np.pi)
        sig = 0.5 * np.sin(2.0 * np.pi * f1 * t + p1) + 0.3 * np.cos(2.0 * np.pi * f2 * t + p2)
        # Add localized Gaussian bump
        c = rng.uniform(0.15, 0.85)
        w = rng.uniform(0.03, 0.12)
        sig += 0.6 * np.exp(-0.5 * ((t - c) / w) ** 2)
        data[i, 0] = sig
    return torch.from_numpy(data)


def psnr(x_true: torch.Tensor, x_hat: torch.Tensor) -> float:
    mse = torch.mean((x_true - x_hat) ** 2).item()
    peak = torch.max(torch.abs(x_true)).item()
    if mse < 1e-12:
        return 99.0
    return 20.0 * np.log10(peak / np.sqrt(mse))


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    N = 512
    M = 128  # 4x compression
    SEED = 0xCAFEBABE12345678

    train_x = make_synthetic_dataset(128, N, rng)
    val_x = make_synthetic_dataset(32, N, rng)

    train_y = CSRHTForwardFn.apply(train_x, M, SEED)
    val_y = CSRHTForwardFn.apply(val_x, M, SEED)

    # Baseline linear pseudo-inverse A^+ y
    with torch.no_grad():
        val_pinv = CSRHTAdjointFn.apply(val_y, N, SEED)
        base_psnr = psnr(val_x, val_pinv)

    model = CSRHTUnrolledNet(num_steps=3, in_channels=1, hidden_channels=16, kernel_size=3)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    t0 = time.perf_counter()
    epochs = 60
    batch_size = 32
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(train_x.shape[0])
        for start in range(0, train_x.shape[0], batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            pred = model.forward_c_srht(train_y[idx], N, M, SEED)
            loss = loss_fn(pred, train_x[idx])
            loss.backward()
            opt.step()

    elapsed = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        val_pred = model.forward_c_srht(val_y, N, M, SEED)
        trained_psnr = psnr(val_x, val_pred)
        # Check hard constraint ||A x_hat - y||_2
        val_Ax = CSRHTForwardFn.apply(val_pred, M, SEED)
        hard_err = torch.linalg.norm(val_Ax - val_y).item() / np.sqrt(val_x.shape[0])

    out_path = os.path.join(os.path.dirname(__file__), "..", "models", "unrolled_weights.bin")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    export_weights_to_bin(model, out_path)
    print(f"Training completed in {elapsed:.2f}s ({epochs} epochs, C-AVX2 SRHT autograd bridge)")
    print(f"  Linear A^+y Baseline PSNR: {base_psnr:.2f} dB")
    print(f"  Unrolled Constrained PSNR: {trained_psnr:.2f} dB (+{trained_psnr - base_psnr:.2f} dB gain)")
    print(f"  Hard Constraint ||Ax-y||_2: {hard_err:.3e}")
    print(f"  Exported weights -> {out_path}")


if __name__ == "__main__":
    main()
