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


def test_moe_enc_dz_bate_com_a_formula_de_c_e_codebook_nao_recebe_gradiente_do_gate(data):
    z, E, g, tau = data
    _, _, dz, dE = grads("moe_enc", z, E, g, tau)
    for i in range(N):
        _, dz_i, _ = per_row_expected(z, E, g, tau, i)
        assert torch.allclose(dz[i], dz_i, atol=1e-6, rtol=0)
    assert (
        dE is None or torch.count_nonzero(dE) == 0
    )  # o codebook aprende pela perda, não pelo gate


def test_moe_cb_cl_tem_os_mesmos_gradientes_de_d_e_a_perda_de_codebook_do_a(data):
    from gatevq.losses import vq_loss

    z, E, g, tau = data
    _, _, dz_a, dE_a = grads("moe_cb_cl", z, E, g, tau)
    _, _, dz_b, dE_b = grads("moe_cb", z, E, g, tau)
    assert torch.equal(dz_a, dz_b) and torch.equal(dE_a, dE_b)
    e = E[sqdist(z, E).argmin(1)]
    assert vq_loss("moe_cb_cl", z, e) == vq_loss("ste", z, e) != vq_loss("moe_cb", z, e)
    assert vq_loss("moe_enc", z, e) == vq_loss("ste", z, e)


def test_reset_dead_substitui_so_os_mortos_por_saidas_do_encoder_e_e_reproduzivel():
    from gatevq.quantizer import Quantizer

    zz = torch.randn(40, 8, dtype=torch.float64)
    for est in ("ste", "ste_ema"):
        q = Quantizer(16, 8, est, seed=0, dead_reset_every=5).double()
        before = q.codebook.detach().clone()
        q.usage[:] = 3
        q.usage[[2, 7, 11]] = 0  # mortos
        dead = q.reset_dead(zz, step=100)
        assert dead.tolist() == [2, 7, 11] and int(q.usage.sum()) == 0
        alive = torch.tensor([j for j in range(16) if j not in (2, 7, 11)])
        assert torch.equal(q.codebook.detach()[alive], before[alive])
        assert all(
            any(torch.equal(q.codebook.detach()[j], row) for row in zz) for j in dead.tolist()
        )
        if est == "ste_ema":
            assert (q.cluster_size[dead] == 1).all()
        q2 = Quantizer(16, 8, est, seed=0, dead_reset_every=5).double()
        q2.usage[:] = 3
        q2.usage[[2, 7, 11]] = 0
        q2.reset_dead(zz, step=100)
        assert torch.equal(q.codebook.detach(), q2.codebook.detach())  # mesmo (seed, passo)


def test_sem_reset_nao_ha_buffer_usage_e_o_state_dict_nao_muda():
    from gatevq.quantizer import Quantizer

    assert "usage" not in Quantizer(16, 8, "ste", seed=0).state_dict()
    assert "usage" in Quantizer(16, 8, "ste", seed=0, dead_reset_every=5).state_dict()
