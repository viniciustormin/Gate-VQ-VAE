"""VQ-VAE convolucional (CIFAR-10) e o MLP do toy. Idênticos em todas as variantes."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from gatevq.quantizer import Quantizer
from gatevq.toy import mlp


class ResBlock(nn.Module):
    def __init__(self, ch=128, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(), nn.Conv2d(ch, hidden, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden, ch, 1)
        )

    def forward(self, x):
        return x + self.net(x)


def conv_encoder(d=64):
    return nn.Sequential(
        nn.Conv2d(3, 64, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(128, 128, 3, padding=1),
        ResBlock(), ResBlock(),
        nn.Conv2d(128, d, 1),
    )  # fmt: skip


def conv_decoder(d=64):
    return nn.Sequential(
        nn.Conv2d(d, 128, 1),
        ResBlock(), ResBlock(),
        nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Sigmoid(),
    )  # fmt: skip


class Out(NamedTuple):
    x_hat: torch.Tensor
    z: torch.Tensor  # [N, d], um vetor por posição
    z_q: torch.Tensor
    idx: torch.Tensor
    e: torch.Tensor


class VQVAE(nn.Module):
    def __init__(self, encoder, decoder, quantizer, conv):
        super().__init__()
        self.encoder, self.decoder, self.quantizer, self.conv = encoder, decoder, quantizer, conv

    def forward(self, x) -> Out:
        h = self.encoder(x)
        if self.conv:
            B, d, H, W = h.shape
            z = h.permute(0, 2, 3, 1).reshape(-1, d)
        else:
            z = h
        z_q, idx, e = self.quantizer(z)
        hq = z_q.reshape(B, H, W, d).permute(0, 3, 1, 2) if self.conv else z_q
        return Out(self.decoder(hq), z, z_q, idx, e)

    def _tokens(self, x):
        h = self.encoder(x)
        return h.permute(0, 2, 3, 1).reshape(-1, h.shape[1]) if self.conv else h

    @torch.no_grad()
    def init_tau(self, x, tau_mult) -> float:
        return self.quantizer.set_tau(self._tokens(x), tau_mult)

    @torch.no_grad()
    def reset_dead_codes(self, x, step):
        return self.quantizer.reset_dead(self._tokens(x), step)


def build_model(cfg) -> VQVAE:
    """Mesma seed => mesmos pesos e mesmo codebook em qualquer estimador."""
    conv = cfg["task"] == "cifar10"
    with torch.random.fork_rng(devices=[]):  # pesos com gerador próprio; não toca o RNG global
        torch.manual_seed(cfg["seed"])
        enc, dec = (conv_encoder(cfg["d"]), conv_decoder(cfg["d"])) if conv else (mlp(), mlp())
    q = Quantizer(
        cfg["K"], cfg["d"], cfg["estimator"], cfg["seed"], cfg["codebook_init_range"],
        cfg["ema_decay"], cfg["ema_eps"], cfg["dead_reset_every"],
    )  # fmt: skip
    return VQVAE(enc, dec, q, conv)
