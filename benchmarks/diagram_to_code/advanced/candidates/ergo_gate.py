import torch
import torch.nn.functional as F


def forward(branch: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    a = torch.sigmoid(weight)
    b = torch.sqrt(1 + a) * torch.exp(-F.softplus(weight) / 2)
    return a * branch + b * residual
