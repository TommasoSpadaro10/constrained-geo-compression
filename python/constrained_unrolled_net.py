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
