import torch
import torch.nn as nn


class NullSpaceProjection(nn.Module):
    """Hard constraint projection onto the affine subspace Ax = y:
    x_proj = A^dagger y + (I - A^dagger A) x_nn
    """

    def __init__(self):
        super().__init__()

    def forward(self, x_nn: torch.Tensor, y: torch.Tensor, A: torch.Tensor, A_dagger: torch.Tensor) -> torch.Tensor:
        x_range = A_dagger @ y
        null_proj = x_nn - A_dagger @ (A @ x_nn)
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
        x = A_dagger @ y
        for block in self.blocks:
            x_nn = x + block(x)
            x = self.null_space_proj(x_nn, y, A, A_dagger)
        return x
