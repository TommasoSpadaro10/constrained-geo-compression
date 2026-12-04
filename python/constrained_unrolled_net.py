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
    """Constrained unrolled neural network with null-space projection."""

    def __init__(self, num_steps=3, in_channels=1, hidden_channels=16, kernel_size=3):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(num_steps):
            self.blocks.append(nn.Sequential(
                nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=kernel_size//2),
                nn.ReLU(),
                nn.Conv1d(hidden_channels, in_channels, kernel_size, padding=kernel_size//2)
            ))
        self.null_space_proj = NullSpaceProjection()

    def forward(self, y, A, A_dagger):
        x = _apply_op(A_dagger, y)
        for block in self.blocks:
            x_nn = x + block(x)
            x = self.null_space_proj(x_nn, y, A, A_dagger)
        return x



class ADMMUnrolledNet(nn.Module):
    """Snodo 3: Primal-Dual / ADMM Unrolled network passing Lagrange multipliers u as an extra channel."""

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
            dual_in = torch.cat([v, u], dim=1)  # (B, 2, N): primal + Lagrange multiplier channel
            x_nn = v + block(dual_in)
            x = self.null_space_proj(x_nn, y, A, A_dagger)
            z = torch.clamp(x + u, self.box_min, self.box_max)
            u = u + self.rho * (x - z)
        return x

def export_weights_to_bin(model, filepath):
    """Export model weights to binary format."""
    with open(filepath, 'wb') as f:
        # Write header: magic number, num_blocks, version, weight_size, bias_size
        in_ch = model.blocks[0][0].in_channels
        hid_ch = model.blocks[0][0].out_channels
        k_sz = model.blocks[0][0].kernel_size[0]
        ver = 2 if in_ch >= 2 else 1
        f.write(struct.pack('<5I', 0x434E4E57, len(model.blocks), ver, hid_ch, k_sz))
        
        for block in model.blocks:
            # Extract weights and biases from first Conv1d (block[0])
            weight_1 = block[0].weight.detach().cpu().numpy().astype(np.float32)
            bias_1 = block[0].bias.detach().cpu().numpy().astype(np.float32)
            
            # Extract weights and biases from second Conv1d (block[2])
            weight_2 = block[2].weight.detach().cpu().numpy().astype(np.float32)
            bias_2 = block[2].bias.detach().cpu().numpy().astype(np.float32)
            
            # Write first Conv1d weights and biases
            weight_1.tofile(f)
            bias_1.tofile(f)
            
            # Write second Conv1d weights and biases
            weight_2.tofile(f)
            bias_2.tofile(f)


if __name__ == '__main__':
    os.makedirs('weights', exist_ok=True)
    model = ConstrainedUnrolledNet(num_steps=3)
    y = torch.randn(1, 1, 64)
    A = torch.eye(64)
    A_dagger = torch.eye(64)
    out = model(y, A, A_dagger)
    print('Output shape:', tuple(out.shape))
    export_weights_to_bin(model, 'weights/unrolled_weights.bin')
    print('Esportazione pesi completata: weights/unrolled_weights.bin')
