import torch
import torch.nn as nn
import struct
import os
import numpy as np


def _apply_op(M: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply operator M to v: column-vector layout -> M @ v, (N, C, L) layout -> along last axis."""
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

    def __init__(self, num_steps=3, in_channels=1, hidden_channels=16, kernel_size=3):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(num_steps):
            self.blocks.append(nn.Sequential(
                nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Conv1d(hidden_channels, 1, kernel_size, padding=kernel_size // 2)
            ))
        self.null_space_proj = NullSpaceProjection()

    def forward(self, y, A, A_dagger):
        x = _apply_op(A_dagger, y)
        for block in self.blocks:
            x_nn = x + block(x)
            x = self.null_space_proj(x_nn, y, A, A_dagger)
        return x


class ADMMUnrolledNet(nn.Module):
    """Snodo 3: Primal-Dual / ADMM Unrolled network passing Lagrange multipliers u as extra channel (CNNW v2)."""

    def __init__(self, num_steps=3, hidden_channels=16, kernel_size=3, box_min=0.0, box_max=1.0, rho=1.0):
        super().__init__()
        self.box_min = box_min
        self.box_max = box_max
        self.rho = rho
        self.blocks = nn.ModuleList()
        for _ in range(num_steps):
            self.blocks.append(nn.Sequential(
                nn.Conv1d(2, hidden_channels, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Conv1d(hidden_channels, 1, kernel_size, padding=kernel_size // 2)
            ))
        self.null_space_proj = NullSpaceProjection()

    def forward(self, y, A, A_dagger):
        x = _apply_op(A_dagger, y)
        z = torch.clamp(x, self.box_min, self.box_max)
        u = torch.zeros_like(x)
        for block in self.blocks:
            v = z - u
            dual_in = torch.cat([v, u], dim=1)
            x_nn = v + block(dual_in)
            x = self.null_space_proj(x_nn, y, A, A_dagger)
            z = torch.clamp(x + u, self.box_min, self.box_max)
            u = u + self.rho * (x - z)
        return x


class ConstrainedUnrolledNet2D(nn.Module):
    """2D-CNN Unrolled network for 2D Tomography / Imagery reconstruction (CNNW v3/v4)."""

    def __init__(self, num_steps=3, in_channels=1, hidden_channels=16, kernel_size=3):
        super().__init__()
        self.in_channels = in_channels
        self.blocks = nn.ModuleList()
        for _ in range(num_steps):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Conv2d(hidden_channels, 1, kernel_size, padding=kernel_size // 2)
            ))


def export_weights_to_bin(model, filepath):
    """Export 1D or 2D unrolled model weights to flat binary CNNW format (v1..v4)."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    conv0 = model.blocks[0][0]
    in_ch = conv0.in_channels
    hid_ch = conv0.out_channels
    is_2d = isinstance(conv0, nn.Conv2d)
    k_sz = conv0.kernel_size[0]

    if not is_2d:
        ver = 2 if in_ch >= 2 else 1
    else:
        ver = 4 if in_ch >= 2 else 3

    with open(filepath, 'wb') as f:
        f.write(struct.pack('<5I', 0x434E4E57, len(model.blocks), ver, hid_ch, k_sz))
        for block in model.blocks:
            weight_1 = np.ascontiguousarray(block[0].weight.detach().cpu().numpy(), dtype=np.float32)
            bias_1 = np.ascontiguousarray(block[0].bias.detach().cpu().numpy(), dtype=np.float32)
            weight_2 = np.ascontiguousarray(block[2].weight.detach().cpu().numpy(), dtype=np.float32)
            bias_2 = np.ascontiguousarray(block[2].bias.detach().cpu().numpy(), dtype=np.float32)
            weight_1.tofile(f)
            bias_1.tofile(f)
            weight_2.tofile(f)
            bias_2.tofile(f)
