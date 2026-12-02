"""Quantização vetorial com quatro estimadores de gradiente.

Este é o ÚNICO lugar onde as variantes diferem. Nas quatro o forward é idêntico (o decoder
recebe exatamente e_k*); só o backward muda. Os termos de perda ficam em losses.py.

Notação: d_j = ||z - e_j||^2, k* = argmin_j d_j, p = softmax(-d / tau), sg = .detach().

  ste      z_q = z + sg(e_k* - z)                    codebook no Adam (perda de codebook)
  ste_ema  igual a ste; codebook por EMA fora do otimizador
  moe      z_q = (p_k* / sg(p_k*)) e_k*              gradiente do router (z e E)
  moe_cb   z_q = z - sg(z) + (ph_k* / sg(ph_k*)) e_k*, ph = softmax(-dist(sg(z), E) / tau)

Desvio declarado: ste e ste_ema usam a forma `sg(e_k*) + (z - sg(z))`, matematicamente igual a
`z + sg(e_k* - z)` (mesmos gradientes), mas com forward exatamente e_k* (a forma literal soma e
subtrai z em ponto flutuante e não devolve e_k* bit a bit).
"""

from __future__ import annotations

import torch
from torch import nn

# moe_enc e moe_cb_cl completam o fatorial (gradiente do encoder x gradiente do codebook):
#   moe_enc   : gate só no encoder; o codebook aprende pela perda de codebook (como o A)
#   moe_cb_cl : como o D, mais a perda de codebook do A
ESTIMATORS = ("ste", "ste_ema", "moe", "moe_cb", "moe_enc", "moe_cb_cl")


def sqdist(z: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Distâncias quadradas [N, K] entre z [N, d] e o codebook [K, d]."""
    return (z * z).sum(1, keepdim=True) - 2 * z @ codebook.T + (codebook * codebook).sum(1)[None]


def quantize(z, codebook, estimator, tau=None):
    """Devolve (z_q, idx, e): e = codebook[idx] com gradiente para o codebook (usado nas perdas)."""
    if estimator in ("ste", "ste_ema"):
        with torch.no_grad():
            idx = sqdist(z, codebook).argmin(1)
        e = codebook[idx]
        z_q = e.detach() + (z - z.detach())
    elif estimator == "moe":
        d = sqdist(z, codebook)
        idx = d.argmin(1)
        p_k = torch.softmax(-d / tau, 1).gather(1, idx[:, None])
        e = codebook[idx]
        z_q = (p_k / p_k.detach()) * e
    elif estimator == "moe_enc":
        d = sqdist(z, codebook.detach())  # o gate leva gradiente só ao encoder
        idx = d.argmin(1)
        p_k = torch.softmax(-d / tau, 1).gather(1, idx[:, None])
        e = codebook[idx]
        z_q = (p_k / p_k.detach()) * e.detach()
    elif estimator in ("moe_cb", "moe_cb_cl"):
        d = sqdist(z.detach(), codebook)
        idx = d.argmin(1)
        p_k = torch.softmax(-d / tau, 1).gather(1, idx[:, None])
        e = codebook[idx]
        z_q = z - z.detach() + (p_k / p_k.detach()) * e
    else:
        raise ValueError(f"estimador desconhecido: {estimator!r} (válidos: {ESTIMATORS})")
    return z_q, idx, e


class Quantizer(nn.Module):
    def __init__(
        self, K, d, estimator, seed, init_range=None, ema_decay=0.99, ema_eps=1e-5,
        dead_reset_every=0,
    ):  # fmt: skip
        super().__init__()
        if estimator not in ESTIMATORS:
            raise ValueError(f"estimador desconhecido: {estimator!r} (válidos: {ESTIMATORS})")
        self.K, self.d, self.estimator = K, d, estimator
        self.ema_decay, self.ema_eps, self.seed = ema_decay, ema_eps, seed
        self.dead_reset_every = dead_reset_every
        init_range = 1.0 / K if init_range is None else init_range
        # gerador próprio: o codebook não depende do RNG global nem do estimador
        g = torch.Generator().manual_seed(seed)
        codebook = (torch.rand(K, d, generator=g) * 2 - 1) * init_range
        if estimator == "ste_ema":
            self.register_buffer("codebook", codebook)
            # cluster_size começa em 1 (não 0) e embed_sum no codebook inicial: com 0, a divisão
            # joga para longe os códigos ainda não escolhidos
            self.register_buffer("cluster_size", torch.ones(K))
            self.register_buffer("embed_sum", codebook.clone())
        else:
            self.codebook = nn.Parameter(codebook)
        self.register_buffer("tau", torch.tensor(float("nan")))
        if dead_reset_every:  # janela de uso por código (só existe com a reinicialização ligada)
            self.register_buffer("usage", torch.zeros(K, dtype=torch.long))

    @torch.no_grad()
    def set_tau(self, z: torch.Tensor, tau_mult: float) -> float:
        """tau = tau_mult * mediana de min_j d_j, no batch dado, sem gradiente (chamar uma vez)."""
        dmin = sqdist(z, self.codebook).min(1).values
        self.tau.fill_(tau_mult * dmin.median().item())
        return self.tau.item()

    def forward(self, z):
        z_q, idx, e = quantize(z, self.codebook, self.estimator, self.tau)
        if self.training and self.dead_reset_every:
            with torch.no_grad():
                self.usage += torch.bincount(idx, minlength=self.K)
        if self.estimator == "ste_ema" and self.training:
            self._ema_update(z.detach(), idx)  # depois do forward: e acima usa o codebook de antes
        return z_q, idx, e

    @torch.no_grad()
    def _ema_update(self, z, idx):
        counts = torch.bincount(idx, minlength=self.K).to(z.dtype)
        batch_sum = torch.zeros_like(self.embed_sum).index_add_(0, idx, z)
        self.cluster_size.mul_(self.ema_decay).add_(counts, alpha=1 - self.ema_decay)
        self.embed_sum.mul_(self.ema_decay).add_(batch_sum, alpha=1 - self.ema_decay)
        n = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.ema_eps) / (n + self.K * self.ema_eps) * n
        self.codebook.copy_(self.embed_sum / smoothed[:, None])

    @torch.no_grad()
    def reset_dead(self, z, step):
        """Códigos sem nenhum uso na janela recebem saídas do encoder do batch dado (gerador por
        (seed, passo): retomar um checkpoint reproduz). Zera a janela e devolve os índices
        reiniciados, para o chamador zerar o estado do Adam dessas linhas."""
        dead = (self.usage == 0).nonzero().flatten()
        self.usage.zero_()
        if len(dead) == 0:
            return dead
        g = torch.Generator().manual_seed(self.seed * 7919 + step)
        pick = torch.randint(0, z.shape[0], (len(dead),), generator=g).to(z.device)
        new = z[pick].to(self.codebook.dtype)
        self.codebook.data[dead] = new  # `.data` serve para buffer e para Parameter
        if self.estimator == "ste_ema":
            self.embed_sum[dead] = new
            self.cluster_size[dead] = 1.0
        return dead
