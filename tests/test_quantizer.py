"""Testes do quantizador em float64 (CPU): 32 vetores, d = 8, K = 16."""

import pytest
import torch

from gatevq.quantizer import ESTIMATORS, quantize, sqdist

N, D, K = 32, 8, 16


@pytest.fixture
def data():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(N, D, generator=g, dtype=torch.float64)
    E = torch.randn(K, D, generator=g, dtype=torch.float64)
    grad_out = torch.randn(N, D, generator=g, dtype=torch.float64)  # g = dL_rec/dz_q
    tau = sqdist(z, E).median().item()  # p fica longe de one-hot, senão o teste é vazio
    return z, E, grad_out, tau


def grads(estimator, z, E, g, tau):
    z = z.clone().requires_grad_()
    E = E.clone().requires_grad_()
    z_q, idx, _ = quantize(z, E, estimator, tau)
    loss = (z_q * g).sum()  # dL_rec/dz_q = g
    dz, dE = torch.autograd.grad(loss, [z, E], allow_unused=True)
    return z_q, idx, dz, dE


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_forward_e_exatamente_o_codigo_escolhido(data, estimator):
    z, E, g, tau = data
    z_q, idx, _ = grads(estimator, z, E, g, tau)[:3]
    assert idx.unique().numel() > 1
    assert torch.equal(z_q.detach(), E[idx])


def test_ste_dz_igual_g_e_dE_zero(data):
    z, E, g, tau = data
    for est in ("ste", "ste_ema"):
        _, _, dz, dE = grads(est, z, E, g, tau)
        assert torch.equal(dz, g)
        assert dE is None or torch.count_nonzero(dE) == 0


def per_row_expected(z, E, g, tau, i):
    """Fórmulas de C para a linha i: dz e dE (válido só para j != k*)."""
    d = sqdist(z[i : i + 1], E)[0]
    k = d.argmin()
    p = torch.softmax(-d / tau, 0)
    ebar = p @ E
    s = g[i] @ E[k]
    dz = (2 / tau) * s * (E[k] - ebar)
    dE = (2 * p / tau)[:, None] * s * (E - z[i])
    return k, dz, dE


def test_moe_dz_bate_com_a_formula(data):
    z, E, g, tau = data
    _, _, dz, _ = grads("moe", z, E, g, tau)
    for i in range(N):
        _, dz_i, _ = per_row_expected(z, E, g, tau, i)
        assert torch.allclose(dz[i], dz_i, atol=1e-6, rtol=0)


@pytest.mark.parametrize("estimator", ["moe", "moe_cb"])
def test_dE_dos_nao_escolhidos_bate_com_a_formula(data, estimator):
    z, E, g, tau = data
    for i in range(N):
        _, _, _, dE = grads(estimator, z[i : i + 1], E, g[i : i + 1], tau)
        k, _, dE_i = per_row_expected(z, E, g, tau, i)
        mask = torch.arange(K) != k
        assert torch.allclose(dE[mask], dE_i[mask], atol=1e-6, rtol=0)


def test_moe_cb_dz_igual_g_e_codigos_nao_escolhidos_recebem_gradiente(data):
    z, E, g, tau = data
    _, idx, dz, dE = grads("moe_cb", z, E, g, tau)
    assert torch.equal(dz, g)
    nao_escolhidos = torch.tensor([j for j in range(K) if j not in set(idx.tolist())])
    assert len(nao_escolhidos) > 0, "o teste precisa de códigos não escolhidos"
    assert (dE[nao_escolhidos].abs().sum(1) > 0).all()
