import ctypes
import math
import os
import struct
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# 1. LAZY C11 / AVX2 SHARED LIBRARY BRIDGE & 64-BYTE ALIGNED BUFFERS
# =============================================================================

_C_LIB_INSTANCE: Optional[ctypes.CDLL] = None


def aligned_empty_f32(num_floats: int, align_bytes: int = 64) -> np.ndarray:
    """Allocate a 1D float32 NumPy array aligned to `align_bytes` (32/64B for AVX2)."""
    if num_floats <= 0:
        return np.empty(0, dtype=np.float32)
    raw = np.empty(num_floats * 4 + align_bytes, dtype=np.uint8)
    addr = raw.ctypes.data
    offset = (-addr) % align_bytes
    return raw[offset:offset + num_floats * 4].view(np.float32)


def get_c_lib(so_path: Optional[str] = None) -> ctypes.CDLL:
    """Lazily load and bind `libnn_kernels_shared.so` C11/AVX2 symbols."""
    global _C_LIB_INSTANCE
    if _C_LIB_INSTANCE is not None and so_path is None:
        return _C_LIB_INSTANCE

    if so_path is None:
        so_path = os.environ.get(
            "CGC_KERNELS_SO",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "libnn_kernels_shared.so"),
        )
    if not os.path.exists(so_path):
        raise FileNotFoundError(
            f"Shared C kernel library not found at '{so_path}'. "
            "Build target 'nn_kernels_shared' on the Linux AVX2 host first."
        )

    lib = ctypes.CDLL(so_path)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_sz = ctypes.c_size_t

    # Implicit SRHT operators
    lib.srht_forward_avx2.argtypes = [c_float_p, c_float_p, c_sz, c_sz, ctypes.c_uint64, c_float_p]
    lib.srht_forward_avx2.restype = None

    lib.srht_adjoint_avx2.argtypes = [c_float_p, c_float_p, c_sz, c_sz, ctypes.c_uint64, c_float_p]
    lib.srht_adjoint_avx2.restype = None

    lib.srht_nullspace_fused_avx2.argtypes = [
        c_float_p, c_float_p, c_float_p, c_sz, c_sz, ctypes.c_uint64, c_float_p
    ]
    lib.srht_nullspace_fused_avx2.restype = None

    # Implicit Q16.16 Discrete 2D Radon operators + Primal CGLS + Shepp-Logan FBP
    lib.radon2d_forward_q16_16.argtypes = [c_float_p, c_float_p, c_sz, c_sz, c_sz, c_i32_p, c_i32_p]
    lib.radon2d_forward_q16_16.restype = None

    lib.radon2d_adjoint_q16_16.argtypes = [c_float_p, c_float_p, c_sz, c_sz, c_sz, c_i32_p, c_i32_p]
    lib.radon2d_adjoint_q16_16.restype = None

    lib.radon2d_pinv_cg_q16_16.argtypes = [
        c_float_p, c_float_p, c_sz, c_sz, c_sz, c_i32_p, c_i32_p, c_sz, c_float_p
    ]
    lib.radon2d_pinv_cg_q16_16.restype = None

    lib.radon2d_fbp_q16_16.argtypes = [
        c_float_p, c_float_p, c_sz, c_sz, c_sz, c_i32_p, c_i32_p, c_float_p
    ]
    lib.radon2d_fbp_q16_16.restype = None

    # 3D Hilbert L1-tiled space-filling curve
    lib.hilbert3d_fold_tiled_avx2.argtypes = [c_float_p, c_float_p, ctypes.c_uint32]
    lib.hilbert3d_fold_tiled_avx2.restype = None

    lib.hilbert3d_unfold_tiled_avx2.argtypes = [c_float_p, c_float_p, ctypes.c_uint32]
    lib.hilbert3d_unfold_tiled_avx2.restype = None

    # Neural inference AVX2 kernels (for automated Python <-> C parity gate)
    lib.conv1d_forward_avx2.argtypes = [
        c_float_p, c_float_p, c_float_p, c_float_p, c_sz, c_sz, c_sz, c_sz
    ]
    lib.conv1d_forward_avx2.restype = None

    lib.conv2d_forward_avx2.argtypes = [
        c_float_p, c_float_p, c_float_p, c_float_p, c_sz, c_sz, c_sz, c_sz, c_sz, c_sz
    ]
    lib.conv2d_forward_avx2.restype = None

    lib.conv2d_forward_fused_relu_avx2.argtypes = [
        c_float_p, c_float_p, c_float_p, c_float_p, c_sz, c_sz, c_sz, c_sz, c_sz, c_sz
    ]
    lib.conv2d_forward_fused_relu_avx2.restype = None

    lib.conv3d_forward_avx2.argtypes = [
        c_float_p, c_float_p, c_float_p, c_float_p, c_sz, c_sz, c_sz, c_sz, c_sz, c_sz
    ]
    lib.conv3d_forward_avx2.restype = None

    lib.conv3d_forward_fused_relu_avx2.argtypes = [
        c_float_p, c_float_p, c_float_p, c_float_p, c_sz, c_sz, c_sz, c_sz, c_sz, c_sz
    ]
    lib.conv3d_forward_fused_relu_avx2.restype = None

    lib.dct3d_16_get_mode_order.argtypes = [ctypes.POINTER(ctypes.c_uint16)]
    lib.dct3d_16_get_mode_order.restype = None

    lib.fft2d_complex_forward_avx2.argtypes = [
        c_float_p, c_float_p, c_float_p, c_float_p, c_sz, c_sz, c_float_p
    ]
    lib.fft2d_complex_forward_avx2.restype = None

    lib.fft2d_complex_inverse_avx2.argtypes = [
        c_float_p, c_float_p, c_float_p, c_float_p, c_sz, c_sz, c_float_p
    ]
    lib.fft2d_complex_inverse_avx2.restype = None

    lib.relu_epilogue_avx2.argtypes = [c_float_p, c_sz]
    lib.relu_epilogue_avx2.restype = None

    if _C_LIB_INSTANCE is None:
        _C_LIB_INSTANCE = lib
    return lib


def _validate_srht_dims(n: int, m: int) -> None:
    if n < 8 or (n & (n - 1)) != 0:
        raise ValueError(f"SRHT domain dimension N must be a power of 2 >= 8 (got N={n}).")
    if m < 1 or m > n:
        raise ValueError(f"SRHT range dimension M must be in [1, N={n}] (got M={m}).")


def _normalize_seeds(seed_or_seeds: Union[int, Sequence[int]], batch_size: int) -> List[int]:
    if isinstance(seed_or_seeds, (int, np.integer)):
        s = int(seed_or_seeds) & 0xFFFFFFFFFFFFFFFF
        return [s] * batch_size
    seeds = [int(s) & 0xFFFFFFFFFFFFFFFF for s in seed_or_seeds]
    if len(seeds) != batch_size:
        raise ValueError(f"Expected {batch_size} seeds, got {len(seeds)}.")
    return seeds


@lru_cache(maxsize=32)
def make_radon_tables(num_angles: int) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-identical Q16.16 cos/sin lookup tables matching `nn::RadonOperator`."""
    if num_angles < 1 or num_angles >= 32768:
        raise ValueError(f"Invalid num_angles={num_angles}.")
    cos_q16 = np.empty(num_angles, dtype=np.int32)
    sin_q16 = np.empty(num_angles, dtype=np.int32)
    for a in range(num_angles):
        theta = (math.pi * float(a)) / float(num_angles)
        cos_q16[a] = int(round(math.cos(theta) * 65536.0))
        sin_q16[a] = int(round(math.sin(theta) * 65536.0))
    return cos_q16, sin_q16


# =============================================================================
# 2. BATCH C/AVX2 WRAPPERS & EXACT PYTORCH AUTOGRAD FUNCTIONS
# =============================================================================

def _c_srht_forward_batch(x_np: np.ndarray, m: int, seeds: List[int]) -> np.ndarray:
    lib = get_c_lib()
    B, C, N = x_np.shape
    if C != 1:
        raise ValueError(f"SRHT expects C=1 channel, got C={C}.")
    _validate_srht_dims(N, m)

    out = np.empty((B, 1, m), dtype=np.float32)
    scratch = aligned_empty_f32(N, 64)
    x_buf = aligned_empty_f32(N, 64)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    s_ptr = scratch.ctypes.data_as(c_float_p)
    x_ptr = x_buf.ctypes.data_as(c_float_p)

    for b in range(B):
        np.copyto(x_buf, x_np[b, 0], casting="unsafe")
        y_b = out[b, 0]
        lib.srht_forward_avx2(x_ptr, y_b.ctypes.data_as(c_float_p), N, m, seeds[b], s_ptr)
    return out


def _c_srht_adjoint_batch(y_np: np.ndarray, n: int, seeds: List[int]) -> np.ndarray:
    lib = get_c_lib()
    B, C, M = y_np.shape
    if C != 1:
        raise ValueError(f"SRHT adjoint expects C=1 channel, got C={C}.")
    _validate_srht_dims(n, M)

    out = np.empty((B, 1, n), dtype=np.float32)
    scratch = aligned_empty_f32(n, 64)
    y_buf = aligned_empty_f32(M, 64)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    s_ptr = scratch.ctypes.data_as(c_float_p)
    y_ptr = y_buf.ctypes.data_as(c_float_p)

    for b in range(B):
        np.copyto(y_buf, y_np[b, 0], casting="unsafe")
        x_b = out[b, 0]
        lib.srht_adjoint_avx2(y_ptr, x_b.ctypes.data_as(c_float_p), n, M, seeds[b], s_ptr)
    return out


class CSRHTForwardFn(torch.autograd.Function):
    """Exact differentiable y = A x via C11/AVX2 SRHT (`grad_x = A^T grad_y`)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, m: int, seed: Union[int, Sequence[int]]):
        B = x.shape[0]
        ctx.n = x.shape[-1]
        ctx.seeds = _normalize_seeds(seed, B)
        y_np = _c_srht_forward_batch(x.detach().to(dtype=torch.float32, device="cpu").numpy(), m, ctx.seeds)
        return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        gx_np = _c_srht_adjoint_batch(
            grad_y.detach().to(dtype=torch.float32, device="cpu").numpy(), ctx.n, ctx.seeds
        )
        return torch.from_numpy(gx_np).to(device=grad_y.device, dtype=grad_y.dtype), None, None


class CSRHTAdjointFn(torch.autograd.Function):
    """Exact differentiable x = A^T y via C11/AVX2 SRHT (`grad_y = A grad_x`)."""

    @staticmethod
    def forward(ctx, y: torch.Tensor, n: int, seed: Union[int, Sequence[int]]):
        B = y.shape[0]
        ctx.m = y.shape[-1]
        ctx.seeds = _normalize_seeds(seed, B)
        x_np = _c_srht_adjoint_batch(y.detach().to(dtype=torch.float32, device="cpu").numpy(), n, ctx.seeds)
        return torch.from_numpy(x_np).to(device=y.device, dtype=y.dtype)

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor):
        gy_np = _c_srht_forward_batch(
            grad_x.detach().to(dtype=torch.float32, device="cpu").numpy(), ctx.m, ctx.seeds
        )
        return torch.from_numpy(gy_np).to(device=grad_x.device, dtype=grad_x.dtype), None, None


def _validate_radon_dims(img_dim: int, num_angles: int, num_rays: int) -> None:
    if not (1 <= img_dim < 32768 and 1 <= num_angles < 32768 and 1 <= num_rays < 32768):
        raise ValueError(
            f"Radon dimensions must be in [1, 32767] (got img_dim={img_dim}, angles={num_angles}, rays={num_rays})."
        )


def _c_radon_forward_batch(x_np: np.ndarray, img_dim: int, num_angles: int, num_rays: int) -> np.ndarray:
    lib = get_c_lib()
    _validate_radon_dims(img_dim, num_angles, num_rays)
    B, C, N = x_np.shape
    if C != 1 or N != img_dim * img_dim:
        raise ValueError(f"Radon forward expects shape (B, 1, {img_dim * img_dim}), got {x_np.shape}.")
    cos_q16, sin_q16 = make_radon_tables(num_angles)
    M = num_angles * num_rays
    out = np.empty((B, 1, M), dtype=np.float32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    cos_p = cos_q16.ctypes.data_as(c_i32_p)
    sin_p = sin_q16.ctypes.data_as(c_i32_p)

    for b in range(B):
        xb = np.ascontiguousarray(x_np[b, 0], dtype=np.float32)
        lib.radon2d_forward_q16_16(
            xb.ctypes.data_as(c_float_p), out[b, 0].ctypes.data_as(c_float_p),
            img_dim, num_angles, num_rays, cos_p, sin_p,
        )
    return out


def _c_radon_adjoint_batch(y_np: np.ndarray, img_dim: int, num_angles: int, num_rays: int) -> np.ndarray:
    lib = get_c_lib()
    _validate_radon_dims(img_dim, num_angles, num_rays)
    B, C, M = y_np.shape
    if C != 1 or M != num_angles * num_rays:
        raise ValueError(f"Radon adjoint expects shape (B, 1, {num_angles * num_rays}), got {y_np.shape}.")
    cos_q16, sin_q16 = make_radon_tables(num_angles)
    N = img_dim * img_dim
    out = np.empty((B, 1, N), dtype=np.float32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    cos_p = cos_q16.ctypes.data_as(c_i32_p)
    sin_p = sin_q16.ctypes.data_as(c_i32_p)

    for b in range(B):
        yb = np.ascontiguousarray(y_np[b, 0], dtype=np.float32)
        lib.radon2d_adjoint_q16_16(
            yb.ctypes.data_as(c_float_p), out[b, 0].ctypes.data_as(c_float_p),
            img_dim, num_angles, num_rays, cos_p, sin_p,
        )
    return out


def _c_radon_pinv_batch(
    y_np: np.ndarray, img_dim: int, num_angles: int, num_rays: int, cg_iters: int = 64
) -> np.ndarray:
    lib = get_c_lib()
    _validate_radon_dims(img_dim, num_angles, num_rays)
    B, C, M = y_np.shape
    N = img_dim * img_dim
    if C != 1 or M != num_angles * num_rays:
        raise ValueError(f"Radon pinv expects shape (B, 1, {num_angles * num_rays}), got {y_np.shape}.")
    cos_q16, sin_q16 = make_radon_tables(num_angles)
    out = np.empty((B, 1, N), dtype=np.float32)
    scratch = aligned_empty_f32(4 * M + 2 * N, 64)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    cos_p = cos_q16.ctypes.data_as(c_i32_p)
    sin_p = sin_q16.ctypes.data_as(c_i32_p)
    s_ptr = scratch.ctypes.data_as(c_float_p)

    for b in range(B):
        yb = np.ascontiguousarray(y_np[b, 0], dtype=np.float32)
        lib.radon2d_pinv_cg_q16_16(
            yb.ctypes.data_as(c_float_p), out[b, 0].ctypes.data_as(c_float_p),
            img_dim, num_angles, num_rays, cos_p, sin_p, cg_iters, s_ptr,
        )
    return out


def c_radon_pinv(
    y: torch.Tensor, img_dim: int, num_angles: int, num_rays: int, cg_iters: int = 64
) -> torch.Tensor:
    x_np = _c_radon_pinv_batch(
        y.detach().to(dtype=torch.float32, device="cpu").numpy(), img_dim, num_angles, num_rays, cg_iters
    )
    return torch.from_numpy(x_np).to(device=y.device, dtype=y.dtype)


def c_radon_fbp(y: torch.Tensor, img_dim: int, num_angles: int, num_rays: int) -> torch.Tensor:
    lib = get_c_lib()
    _validate_radon_dims(img_dim, num_angles, num_rays)
    if y.ndim != 3:
        raise ValueError(f"Radon FBP expects 3D tensor (B, 1, M), got shape {tuple(y.shape)}.")
    y_np = y.detach().to(dtype=torch.float32, device="cpu").numpy()
    B, C, M = y_np.shape
    if C != 1 or M != num_angles * num_rays:
        raise ValueError(f"Radon FBP expects shape (B, 1, {num_angles * num_rays}), got {y_np.shape}.")
    N = img_dim * img_dim
    cos_q16, sin_q16 = make_radon_tables(num_angles)
    out = np.empty((B, 1, N), dtype=np.float32)
    scratch = aligned_empty_f32(M, 64)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    for b in range(B):
        yb = np.ascontiguousarray(y_np[b, 0], dtype=np.float32)
        lib.radon2d_fbp_q16_16(
            yb.ctypes.data_as(c_float_p), out[b, 0].ctypes.data_as(c_float_p),
            img_dim, num_angles, num_rays,
            cos_q16.ctypes.data_as(c_i32_p), sin_q16.ctypes.data_as(c_i32_p),
            scratch.ctypes.data_as(c_float_p),
        )
    return torch.from_numpy(out).to(device=y.device, dtype=y.dtype)


class CRadonForwardFn(torch.autograd.Function):
    """Exact differentiable 2D Q16.16 Radon forward projection (`grad_x = A^T grad_y`)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, img_dim: int, num_angles: int, num_rays: int):
        ctx.params = (img_dim, num_angles, num_rays)
        y_np = _c_radon_forward_batch(
            x.detach().to(dtype=torch.float32, device="cpu").numpy(), img_dim, num_angles, num_rays
        )
        return torch.from_numpy(y_np).to(device=x.device, dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        img_dim, num_angles, num_rays = ctx.params
        gx_np = _c_radon_adjoint_batch(
            grad_y.detach().to(dtype=torch.float32, device="cpu").numpy(), img_dim, num_angles, num_rays
        )
        return torch.from_numpy(gx_np).to(device=grad_y.device, dtype=grad_y.dtype), None, None, None


class CRadonAdjointFn(torch.autograd.Function):
    """Exact differentiable 2D Q16.16 Radon backprojection (`grad_y = A grad_x`)."""

    @staticmethod
    def forward(ctx, y: torch.Tensor, img_dim: int, num_angles: int, num_rays: int):
        ctx.params = (img_dim, num_angles, num_rays)
        x_np = _c_radon_adjoint_batch(
            y.detach().to(dtype=torch.float32, device="cpu").numpy(), img_dim, num_angles, num_rays
        )
        return torch.from_numpy(x_np).to(device=y.device, dtype=y.dtype)

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor):
        img_dim, num_angles, num_rays = ctx.params
        gy_np = _c_radon_forward_batch(
            grad_x.detach().to(dtype=torch.float32, device="cpu").numpy(), img_dim, num_angles, num_rays
        )
        return torch.from_numpy(gy_np).to(device=grad_x.device, dtype=grad_x.dtype), None, None, None


class CRadonNullspaceProjFn(torch.autograd.Function):
    """Differentiable Radon Range-Nullspace projection:
        x_out = x_range + (I - P) x_nn,   where P = (A^T A + eps I)^-1 A^T A.
    Since P commutes with A^T A, P is symmetric (P^T = P), so the exact VJP w.r.t. x_nn is (I - P) grad_out!
    """

    @staticmethod
    def forward(
        ctx, x_range: torch.Tensor, x_nn: torch.Tensor, img_dim: int, num_angles: int, num_rays: int, cg_iters: int = 48
    ):
        ctx.params = (img_dim, num_angles, num_rays, cg_iters)
        x_np = x_nn.detach().to(dtype=torch.float32, device="cpu").numpy()
        ax_np = _c_radon_forward_batch(x_np, img_dim, num_angles, num_rays)
        px_np = _c_radon_pinv_batch(ax_np, img_dim, num_angles, num_rays, cg_iters)
        proj = torch.from_numpy(px_np).to(device=x_nn.device, dtype=x_nn.dtype)
        return x_range + (x_nn - proj)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        img_dim, num_angles, num_rays, cg_iters = ctx.params
        g_np = grad_out.detach().to(dtype=torch.float32, device="cpu").numpy()
        ag_np = _c_radon_forward_batch(g_np, img_dim, num_angles, num_rays)
        pg_np = _c_radon_pinv_batch(ag_np, img_dim, num_angles, num_rays, cg_iters)
        g_proj = torch.from_numpy(pg_np).to(device=grad_out.device, dtype=grad_out.dtype)
        return grad_out, grad_out - g_proj, None, None, None, None


def c_hilbert3d_fold_batch(vol_3d: np.ndarray, bits: int) -> np.ndarray:
    """Fold batch of 3D cubes `(B, 1, N)` with `N = (2**bits)**3` (`bits >= 2`) into 1D Hilbert order."""
    if not (2 <= bits <= 10):
        raise ValueError(f"hilbert3d_fold_tiled_avx2 requires bits in [2, 10], got {bits}.")
    lib = get_c_lib()
    dim = 1 << bits
    n = dim * dim * dim
    B = vol_3d.shape[0]
    out = np.empty((B, 1, n), dtype=np.float32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    for b in range(B):
        vb = np.ascontiguousarray(vol_3d[b].reshape(-1), dtype=np.float32)
        if vb.size != n:
            raise ValueError(f"hilbert3d_fold_batch expected {n} elements per sample, got {vb.size}.")
        lib.hilbert3d_fold_tiled_avx2(vb.ctypes.data_as(c_float_p), out[b, 0].ctypes.data_as(c_float_p), bits)
    return out


def c_hilbert3d_unfold_batch(seq_1d: np.ndarray, bits: int) -> np.ndarray:
    """Unfold batch of 1D Hilbert sequences `(B, 1, N)` back into 3D grid `(B, 1, N)`."""
    if not (2 <= bits <= 10):
        raise ValueError(f"hilbert3d_unfold_tiled_avx2 requires bits in [2, 10], got {bits}.")
    lib = get_c_lib()
    dim = 1 << bits
    n = dim * dim * dim
    B = seq_1d.shape[0]
    out = np.empty((B, 1, n), dtype=np.float32)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    for b in range(B):
        sb = np.ascontiguousarray(seq_1d[b].reshape(-1), dtype=np.float32)
        if sb.size != n:
            raise ValueError(f"hilbert3d_unfold_batch expected {n} elements per sample, got {sb.size}.")
        lib.hilbert3d_unfold_tiled_avx2(sb.ctypes.data_as(c_float_p), out[b, 0].ctypes.data_as(c_float_p), bits)
    return out


def get_hilbert3d_permutations(bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return exact integer index tensors `(h2v_idx, v2h_idx)` derived from C11 `hilbert3d_*_tiled_avx2`
    so PyTorch unfolds `x_3d = x_1d[:, :, h2v_idx]` and folds `x_1d = x_3d[:, :, v2h_idx]` natively in autograd."""
    dim = 1 << bits
    n = dim * dim * dim
    ramp = np.arange(n, dtype=np.float32).reshape(1, 1, n)
    h2v = np.rint(c_hilbert3d_unfold_batch(ramp, bits).reshape(-1)).astype(np.int64)
    v2h = np.rint(c_hilbert3d_fold_batch(ramp, bits).reshape(-1)).astype(np.int64)
    return torch.from_numpy(h2v), torch.from_numpy(v2h)


# =============================================================================
# 3. STE QUANTIZERS MATCHING `include/adaptive_pipeline.hpp` BIT-FOR-BIT
# =============================================================================

def quantize_int8_ste(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 [-127, +127] STE quantizer + half_width = Delta / 2."""
    max_abs = torch.amax(torch.abs(y), dim=-1, keepdim=True)
    scale = torch.where(max_abs > 1e-12, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(y / scale), -127.0, 127.0)
    y_q = y + (q * scale - y).detach()
    half_width = torch.where(max_abs > 1e-12, 0.5 * scale, torch.zeros_like(scale)).detach()
    return y_q, half_width


def quantize_int4_ste(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT4 [-7, +7] STE quantizer + half_width = Delta / 2."""
    max_abs = torch.amax(torch.abs(y), dim=-1, keepdim=True)
    scale = torch.where(max_abs > 1e-12, max_abs / 7.0, torch.full_like(max_abs, 1e-6))
    q = torch.clamp(torch.round(y / scale), -7.0, 7.0)
    y_q = y + (q * scale - y).detach()
    half_width = (0.5 * scale).detach()
    return y_q, half_width


def quantize_1bit_ste(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-Bit CS sign quantizer (`>= 0 -> +scale, < 0 -> -scale`) + margin = 0.05 * scale."""
    mean_abs = torch.mean(torch.abs(y), dim=-1, keepdim=True)
    scale = torch.where(mean_abs > 1e-12, mean_abs, torch.zeros_like(mean_abs))
    signs = torch.where(y >= 0.0, torch.ones_like(y), -torch.ones_like(y))
    y_hard = signs * scale
    y_q = y + (y_hard - y).detach()
    margin = (0.05 * scale).detach()
    return y_q, margin


# =============================================================================
# 4. PHYSICS-INFORMED UNROLLED NEURAL ARCHITECTURES (CNNW v1 .. v4)
# =============================================================================

def _apply_op(M: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if v.dim() == 3:
        return v @ M.transpose(-1, -2)
    return M @ v


class NullSpaceProjection(nn.Module):
    """Hard constraint projection onto the affine subspace Ax = y:
    x_proj = A^dagger y + (I - A^dagger A) x_nn
    """

    def __init__(self):
        super().__init__()

    def forward(self, x_nn: torch.Tensor, y: torch.Tensor, A: torch.Tensor, A_dagger: torch.Tensor) -> torch.Tensor:
        x_range = _apply_op(A_dagger, y)
        null_proj = x_nn - _apply_op(A_dagger, _apply_op(A, x_nn))
        return x_range + null_proj


class ConstrainedUnrolledNet(nn.Module):
    """Constrained 1D unrolled neural network with null-space projection (CNNW v1)."""

    def __init__(self, num_steps: int = 3, in_channels: int = 1, hidden_channels: int = 16, kernel_size: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Conv1d(hidden_channels, 1, kernel_size, padding=kernel_size // 2),
            )
            for _ in range(num_steps)
        ])
        self.null_space_proj = NullSpaceProjection()

    def forward(self, y: torch.Tensor, A: torch.Tensor, A_dagger: torch.Tensor) -> torch.Tensor:
        x = _apply_op(A_dagger, y)
        for block in self.blocks:
            x_nn = x + block(x)
            x = self.null_space_proj(x_nn, y, A, A_dagger)
        return x


class ADMMUnrolledNet(nn.Module):
    """Snodo 3: Primal-Dual / Scaled ADMM Unrolled 1D network with [v, u] channels (CNNW v2)."""

    def __init__(
        self,
        num_steps: int = 3,
        hidden_channels: int = 16,
        kernel_size: int = 3,
        box_min: float = 0.0,
        box_max: float = 1.0,
        rho: float = 1.0,
    ):
        super().__init__()
        if rho <= 0.0:
            raise ValueError("ADMM rho must be strictly positive.")
        self.box_min = box_min
        self.box_max = box_max
        self.rho = rho
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(2, hidden_channels, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Conv1d(hidden_channels, 1, kernel_size, padding=kernel_size // 2),
            )
            for _ in range(num_steps)
        ])
        self.null_space_proj = NullSpaceProjection()

    def forward(self, y: torch.Tensor, A: torch.Tensor, A_dagger: torch.Tensor) -> torch.Tensor:
        x = _apply_op(A_dagger, y)
        z = torch.clamp(x, self.box_min, self.box_max)
        u = torch.zeros_like(x)
        for block in self.blocks:
            v = z - u
            dual_in = torch.cat([v, u], dim=1)
            x_nn = v + block(dual_in)
            x = self.null_space_proj(x_nn, y, A, A_dagger)
            z = torch.clamp(x + u, self.box_min, self.box_max)
            # Exact Scaled ADMM update (u = lambda / rho => u^{k+1} = u^k + (x^{k+1} - z^{k+1}))
            u = u + (x - z)
        return x


class ConstrainedUnrolledNet2D(nn.Module):
    """2D-CNN Unrolled network for 2D Tomography / Imagery reconstruction:
    - in_channels == 1 -> CNNW v3 (2D POCS / Range-Nullspace)
    - in_channels == 2 -> CNNW v4 (2D Primal-Dual Scaled ADMM [v, u])
    """

    def __init__(
        self,
        num_steps: int = 3,
        in_channels: int = 1,
        hidden_channels: int = 12,
        kernel_size: int = 3,
        box_min: float = 0.0,
        box_max: float = 1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.box_min = box_min
        self.box_max = box_max
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Conv2d(hidden_channels, 1, kernel_size, padding=kernel_size // 2),
            )
            for _ in range(num_steps)
        ])
        self.null_space_proj = NullSpaceProjection()

    def forward(
        self,
        y: torch.Tensor,
        A: torch.Tensor,
        A_dagger: torch.Tensor,
        height: Optional[int] = None,
        width: Optional[int] = None,
        use_admm: Optional[bool] = None,
    ) -> torch.Tensor:
        x_r = _apply_op(A_dagger, y)
        B, _, N = x_r.shape
        if height is None or width is None:
            side = int(round(math.sqrt(N)))
            if side * side != N:
                raise ValueError(f"Explicit height/width required for non-square N={N}.")
            height, width = side, side

        admm_mode = (self.in_channels >= 2) if use_admm is None else use_admm
        if admm_mode:
            x = x_r
            z = torch.clamp(x_r, self.box_min, self.box_max)
            u = torch.zeros_like(x_r)
            for blk in self.blocks:
                v = z - u
                if self.in_channels >= 2:
                    net_in = torch.cat([v.view(B, 1, height, width), u.view(B, 1, height, width)], dim=1)
                else:
                    net_in = v.view(B, 1, height, width)
                x_nn = v + blk(net_in).view(B, 1, N)
                x = self.null_space_proj(x_nn, y, A, A_dagger)
                z = torch.clamp(x + u, self.box_min, self.box_max)
                u = u + (x - z)
            return x

        x = x_r
        for blk in self.blocks:
            if self.in_channels >= 2:
                net_in = torch.cat(
                    [x.view(B, 1, height, width), torch.zeros((B, 1, height, width), device=x.device, dtype=x.dtype)],
                    dim=1,
                )
            else:
                net_in = x.view(B, 1, height, width)
            x_nn = x + blk(net_in).view(B, 1, N)
            x = self.null_space_proj(x_nn, y, A, A_dagger)
            x = torch.clamp(x, self.box_min, self.box_max)
        return self.null_space_proj(x, y, A, A_dagger)


class ADMMUnrolledNet3D(nn.Module):
    """CNNW v5/v6: 3-Layer 3D Euclidean Spatial Primal-Dual ADMM Unrolled Network.
    - in_channels=2 (CNNW v5): `[v_3d, u_3d]`
    - in_channels=4 (CNNW v6): Physics-Conditioned `[v_3d, u_3d, x_range_3d, |grad_3d(x_range)|]`"""

    def __init__(
        self,
        num_steps: int = 4,
        hidden_channels: int = 16,
        kernel_size: int = 3,
        box_min: float = -1.0,
        box_max: float = 1.0,
        in_channels: int = 2,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.box_min = box_min
        self.box_max = box_max
        pad = kernel_size // 2

        self.blocks = nn.ModuleList()
        for _ in range(num_steps):
            c1 = nn.Conv3d(in_channels, hidden_channels, kernel_size, padding=pad)
            c2 = nn.Conv3d(hidden_channels, hidden_channels, kernel_size, padding=pad)
            c3 = nn.Conv3d(hidden_channels, 1, kernel_size, padding=pad)
            # Zero-init final projection layer so unrolled network starts cleanly at exact A^+ y baseline
            nn.init.zeros_(c3.weight)
            nn.init.zeros_(c3.bias)
            self.blocks.append(nn.Sequential(c1, nn.ReLU(inplace=True), c2, nn.ReLU(inplace=True), c3))


class ADMMComplexKSpaceNet2D(nn.Module):
    """CNNW v7: 3-Layer 2D Complex Physics-Conditioned MRI k-Space ADMM Unrolled Network.
    Inputs (6 channels): `[Re(v), Im(v), Re(u), Im(u), |x_range|, |grad_2d(|x_range|)|]`
    Outputs (2 channels): `[dRe, dIm]` planar complex spatial residual."""

    def __init__(
        self,
        num_steps: int = 3,
        hidden_channels: int = 16,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.in_channels = 6
        self.out_channels = 2
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        pad = kernel_size // 2

        self.blocks = nn.ModuleList()
        for _ in range(num_steps):
            c1 = nn.Conv2d(6, hidden_channels, kernel_size, padding=pad)
            c2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=pad)
            c3 = nn.Conv2d(hidden_channels, 2, kernel_size, padding=pad)
            nn.init.zeros_(c3.weight)
            nn.init.zeros_(c3.bias)
            self.blocks.append(nn.Sequential(c1, nn.ReLU(inplace=True), c2, nn.ReLU(inplace=True), c3))


def verify_c_avx2_fft2d_parity(height: int = 64, width: int = 64) -> float:
    """Verify bit-level/FP32 equivalence between `torch.fft.fft2(..., norm='ortho')` and C11 `fft2d_complex_forward_avx2`."""
    lib = get_c_lib()
    rng = np.random.default_rng(20261220)
    re = aligned_empty_f32(height * width, 64)
    im = aligned_empty_f32(height * width, 64)
    np.copyto(re, rng.standard_normal(height * width, dtype=np.float32))
    np.copyto(im, rng.standard_normal(height * width, dtype=np.float32))

    out_re = aligned_empty_f32(height * width, 64)
    out_im = aligned_empty_f32(height * width, 64)
    scratch = aligned_empty_f32(2 * height * width, 64)
    c_float_p = ctypes.POINTER(ctypes.c_float)

    lib.fft2d_complex_forward_avx2(
        re.ctypes.data_as(c_float_p),
        im.ctypes.data_as(c_float_p),
        out_re.ctypes.data_as(c_float_p),
        out_im.ctypes.data_as(c_float_p),
        height,
        width,
        scratch.ctypes.data_as(c_float_p),
    )

    z_torch = torch.complex(
        torch.from_numpy(re.reshape(height, width)),
        torch.from_numpy(im.reshape(height, width)),
    )
    f_torch = torch.fft.fft2(z_torch, norm="ortho")
    diff_re = float(np.max(np.abs(f_torch.real.numpy().reshape(-1) - out_re)))
    diff_im = float(np.max(np.abs(f_torch.imag.numpy().reshape(-1) - out_im)))
    max_diff = max(diff_re, diff_im)
    if max_diff > 1e-4:
        raise AssertionError(f"C-AVX2 2D Complex FFT parity failed: max_diff={max_diff:.3e}")
    return max_diff


def get_dct3d_mode_order() -> np.ndarray:
    """Return exact 4096-element 3D-DCT-II mode ordering table matching C11 `dct3d_16_get_mode_order`."""
    lib = get_c_lib()
    out = np.empty(4096, dtype=np.uint16)
    lib.dct3d_16_get_mode_order(out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
    return out.astype(np.int64)


# =============================================================================
# 5. FLAT BINARY `CNNW` SERIALIZATION, PARSER & AUTOMATED C-AVX2 PARITY GATE
# =============================================================================

CNNW_MAGIC = 0x434E4E57


def export_weights_to_bin(model: nn.Module, filepath: str) -> Dict[str, int]:
    """Export 1D, 2D, or 3D unrolled model weights to flat binary CNNW format (v1..v7)."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    conv0 = model.blocks[0][0]
    in_ch = int(conv0.in_channels)
    hid_ch = int(conv0.out_channels)
    is_3d = isinstance(conv0, nn.Conv3d)
    is_2d = isinstance(conv0, nn.Conv2d)
    k_sz = int(conv0.kernel_size[0])
    if k_sz % 2 == 0 or k_sz < 1:
        raise ValueError(f"CNNW requires positive odd kernel_size, got {k_sz}.")

    if is_3d:
        ver = 6 if in_ch >= 4 else 5
    elif is_2d:
        ver = 7 if (in_ch == 6 and len(model.blocks[0]) >= 5) else (4 if in_ch >= 2 else 3)
    else:
        ver = 2 if in_ch >= 2 else 1

    with open(filepath, "wb") as f:
        f.write(struct.pack("<5I", CNNW_MAGIC, len(model.blocks), ver, hid_ch, k_sz))
        for block in model.blocks:
            w1 = np.ascontiguousarray(block[0].weight.detach().cpu().numpy(), dtype=np.float32)
            b1 = np.ascontiguousarray(block[0].bias.detach().cpu().numpy(), dtype=np.float32)
            w2 = np.ascontiguousarray(block[2].weight.detach().cpu().numpy(), dtype=np.float32)
            b2 = np.ascontiguousarray(block[2].bias.detach().cpu().numpy(), dtype=np.float32)
            w1.tofile(f)
            b1.tofile(f)
            w2.tofile(f)
            b2.tofile(f)
            if ver >= 5:
                w3 = np.ascontiguousarray(block[4].weight.detach().cpu().numpy(), dtype=np.float32)
                b3 = np.ascontiguousarray(block[4].bias.detach().cpu().numpy(), dtype=np.float32)
                w3.tofile(f)
                b3.tofile(f)

    return {
        "num_blocks": len(model.blocks),
        "version": ver,
        "in_channels": in_ch,
        "out_channels": 2 if ver == 7 else 1,
        "hidden_channels": hid_ch,
        "kernel_size": k_sz,
        "spatial_dims": 3 if is_3d else (2 if is_2d else 1),
        "bytes": os.path.getsize(filepath),
    }


def load_weights_from_bin(filepath: str) -> Dict[str, object]:
    """Parse a CNNW v1..v7 flat binary file from disk (matching C++ `UnrolledWeights::parse_buffer`)."""
    with open(filepath, "rb") as f:
        raw = f.read()
    if len(raw) < 20:
        raise ValueError("File too small for CNNW header.")
    magic, num_blocks, ver, hid_ch, k_sz = struct.unpack("<5I", raw[:20])
    if magic != CNNW_MAGIC or ver not in (1, 2, 3, 4, 5, 6, 7):
        raise ValueError(f"Invalid CNNW header: magic=0x{magic:08X}, version={ver}.")

    sdim = 3 if ver in (5, 6) else (2 if ver >= 3 else 1)
    in_ch = 6 if ver == 7 else (4 if ver == 6 else (2 if ver in (2, 4, 5) else 1))
    out_ch = 2 if ver == 7 else 1
    k_elems = (k_sz ** 3) if sdim == 3 else ((k_sz * k_sz) if sdim == 2 else k_sz)
    w1_elems = hid_ch * in_ch * k_elems
    b1_elems = hid_ch
    w2_elems = (hid_ch * hid_ch * k_elems) if ver >= 5 else (hid_ch * k_elems)
    b2_elems = hid_ch if ver >= 5 else 1
    w3_elems = (out_ch * hid_ch * k_elems) if ver >= 5 else 0
    b3_elems = out_ch if ver >= 5 else 0
    block_floats = w1_elems + b1_elems + w2_elems + b2_elems + w3_elems + b3_elems
    expected_bytes = 20 + num_blocks * block_floats * 4
    if len(raw) < expected_bytes:
        raise ValueError(f"Truncated CNNW file: {len(raw)} < {expected_bytes} bytes.")

    floats = np.frombuffer(raw, dtype=np.float32, offset=20, count=num_blocks * block_floats).copy()
    blocks = []
    idx = 0
    for _ in range(num_blocks):
        w1 = floats[idx:idx + w1_elems]; idx += w1_elems
        b1 = floats[idx:idx + b1_elems]; idx += b1_elems
        w2 = floats[idx:idx + w2_elems]; idx += w2_elems
        b2 = floats[idx:idx + b2_elems]; idx += b2_elems
        entry = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
        if ver >= 5:
            w3 = floats[idx:idx + w3_elems]; idx += w3_elems
            b3 = floats[idx:idx + b3_elems]; idx += b3_elems
            entry["w3"] = w3
            entry["b3"] = b3
        blocks.append(entry)

    return {
        "num_blocks": num_blocks,
        "version": ver,
        "in_channels": in_ch,
        "spatial_dims": sdim,
        "hidden_channels": hid_ch,
        "kernel_size": k_sz,
        "blocks": blocks,
    }


def verify_c_avx2_network_parity(model: nn.Module, filepath: str, spatial_size: int = 32) -> float:
    """Verify bit-level/FP32 forward parity (`< 1e-5`) between PyTorch `model.blocks` and
    the exported `.bin` executed through C11 `conv1d_forward_avx2` / `conv2d_forward_avx2` + `relu_epilogue_avx2`.
    """
    lib = get_c_lib()
    parsed = load_weights_from_bin(filepath)
    in_ch = int(parsed["in_channels"])
    hid_ch = int(parsed["hidden_channels"])
    k_sz = int(parsed["kernel_size"])
    sdim = int(parsed["spatial_dims"])

    rng = np.random.default_rng(2026)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    max_diff = 0.0

    model.eval()
    with torch.no_grad():
        for b_idx, blk_py in enumerate(model.blocks):
            blk_c = parsed["blocks"][b_idx]
            if sdim == 3:
                D = H = W = min(16, max(8, spatial_size))
                n = D * H * W
                x_np = rng.standard_normal((1, in_ch, D, H, W), dtype=np.float32)
                y_py = blk_py(torch.from_numpy(x_np)).numpy().reshape(-1)

                in_flat = aligned_empty_f32(in_ch * n, 64)
                np.copyto(in_flat, x_np.reshape(-1))
                hid1_buf = aligned_empty_f32(hid_ch * n, 64)
                hid2_buf = aligned_empty_f32(hid_ch * n, 64)
                out_buf = aligned_empty_f32(n, 64)

                lib.conv3d_forward_fused_relu_avx2(
                    in_flat.ctypes.data_as(c_float_p),
                    blk_c["w1"].ctypes.data_as(c_float_p),
                    blk_c["b1"].ctypes.data_as(c_float_p),
                    hid1_buf.ctypes.data_as(c_float_p),
                    in_ch, hid_ch, k_sz, D, H, W,
                )
                lib.conv3d_forward_fused_relu_avx2(
                    hid1_buf.ctypes.data_as(c_float_p),
                    blk_c["w2"].ctypes.data_as(c_float_p),
                    blk_c["b2"].ctypes.data_as(c_float_p),
                    hid2_buf.ctypes.data_as(c_float_p),
                    hid_ch, hid_ch, k_sz, D, H, W,
                )
                lib.conv3d_forward_avx2(
                    hid2_buf.ctypes.data_as(c_float_p),
                    blk_c["w3"].ctypes.data_as(c_float_p),
                    blk_c["b3"].ctypes.data_as(c_float_p),
                    out_buf.ctypes.data_as(c_float_p),
                    hid_ch, 1, k_sz, D, H, W,
                )
            elif sdim == 2 and int(parsed["version"]) == 7:
                H = W = spatial_size
                n = H * W
                x_np = rng.standard_normal((1, in_ch, H, W), dtype=np.float32)
                y_py = blk_py(torch.from_numpy(x_np)).numpy().reshape(-1)

                in_flat = aligned_empty_f32(in_ch * n, 64)
                np.copyto(in_flat, x_np.reshape(-1))
                hid1_buf = aligned_empty_f32(hid_ch * n, 64)
                hid2_buf = aligned_empty_f32(hid_ch * n, 64)
                out_buf = aligned_empty_f32(2 * n, 64)

                lib.conv2d_forward_fused_relu_avx2(
                    in_flat.ctypes.data_as(c_float_p),
                    blk_c["w1"].ctypes.data_as(c_float_p),
                    blk_c["b1"].ctypes.data_as(c_float_p),
                    hid1_buf.ctypes.data_as(c_float_p),
                    in_ch, hid_ch, k_sz, k_sz, H, W,
                )
                lib.conv2d_forward_fused_relu_avx2(
                    hid1_buf.ctypes.data_as(c_float_p),
                    blk_c["w2"].ctypes.data_as(c_float_p),
                    blk_c["b2"].ctypes.data_as(c_float_p),
                    hid2_buf.ctypes.data_as(c_float_p),
                    hid_ch, hid_ch, k_sz, k_sz, H, W,
                )
                lib.conv2d_forward_avx2(
                    hid2_buf.ctypes.data_as(c_float_p),
                    blk_c["w3"].ctypes.data_as(c_float_p),
                    blk_c["b3"].ctypes.data_as(c_float_p),
                    out_buf.ctypes.data_as(c_float_p),
                    hid_ch, 2, k_sz, k_sz, H, W,
                )
            elif sdim == 2:
                H = W = spatial_size
                n = H * W
                x_np = rng.standard_normal((1, in_ch, H, W), dtype=np.float32)
                y_py = blk_py(torch.from_numpy(x_np)).numpy().reshape(-1)

                in_flat = aligned_empty_f32(in_ch * n, 64)
                np.copyto(in_flat, x_np.reshape(-1))
                hid_buf = aligned_empty_f32(hid_ch * n, 64)
                out_buf = aligned_empty_f32(n, 64)

                lib.conv2d_forward_avx2(
                    in_flat.ctypes.data_as(c_float_p),
                    blk_c["w1"].ctypes.data_as(c_float_p),
                    blk_c["b1"].ctypes.data_as(c_float_p),
                    hid_buf.ctypes.data_as(c_float_p),
                    in_ch, hid_ch, k_sz, k_sz, H, W,
                )
                lib.relu_epilogue_avx2(hid_buf.ctypes.data_as(c_float_p), hid_ch * n)
                lib.conv2d_forward_avx2(
                    hid_buf.ctypes.data_as(c_float_p),
                    blk_c["w2"].ctypes.data_as(c_float_p),
                    blk_c["b2"].ctypes.data_as(c_float_p),
                    out_buf.ctypes.data_as(c_float_p),
                    hid_ch, 1, k_sz, k_sz, H, W,
                )
            else:
                n = max(64, spatial_size)
                x_np = rng.standard_normal((1, in_ch, n), dtype=np.float32)
                y_py = blk_py(torch.from_numpy(x_np)).numpy().reshape(-1)

                in_flat = aligned_empty_f32(in_ch * n, 64)
                np.copyto(in_flat, x_np.reshape(-1))
                hid_buf = aligned_empty_f32(hid_ch * n, 64)
                out_buf = aligned_empty_f32(n, 64)

                lib.conv1d_forward_avx2(
                    in_flat.ctypes.data_as(c_float_p),
                    blk_c["w1"].ctypes.data_as(c_float_p),
                    blk_c["b1"].ctypes.data_as(c_float_p),
                    hid_buf.ctypes.data_as(c_float_p),
                    in_ch, hid_ch, k_sz, n,
                )
                lib.relu_epilogue_avx2(hid_buf.ctypes.data_as(c_float_p), hid_ch * n)
                lib.conv1d_forward_avx2(
                    hid_buf.ctypes.data_as(c_float_p),
                    blk_c["w2"].ctypes.data_as(c_float_p),
                    blk_c["b2"].ctypes.data_as(c_float_p),
                    out_buf.ctypes.data_as(c_float_p),
                    hid_ch, 1, k_sz, n,
                )

            diff = float(np.max(np.abs(y_py - out_buf)))
            max_diff = max(max_diff, diff)

    if max_diff > 1e-5:
        raise AssertionError(f"C-AVX2 parity failed for {filepath}: max_diff={max_diff:.3e} > 1e-5")
    return max_diff
