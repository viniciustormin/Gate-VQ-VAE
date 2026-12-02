"""Toy 2D: 8 gaussianas em círculo (centros (cos 2*pi*i/8, sin 2*pi*i/8), desvio 0.05)."""

import math

import torch
from torch import nn

N_CLUSTERS, STD = 8, 0.05


def toy_centers() -> torch.Tensor:
    ang = 2 * math.pi * torch.arange(N_CLUSTERS) / N_CLUSTERS
    return torch.stack([ang.cos(), ang.sin()], 1)


def make_toy_data(n_train=8000, n_test=2000, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    centers = toy_centers()

    def sample(n):
        comp = torch.randint(0, N_CLUSTERS, (n,), generator=g)
        return centers[comp] + STD * torch.randn(n, 2, generator=g)

    return {"train": sample(n_train), "test": sample(n_test)}


def mlp(d_in=2, hidden=64, d_out=2) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, d_out),
    )  # fmt: skip
