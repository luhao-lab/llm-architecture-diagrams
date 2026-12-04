import torch


def forward(branch, residual, weight):
    a = torch.sigmoid(weight)
    b = torch.sqrt(1 - a.square())
    return a * branch + b * residual
