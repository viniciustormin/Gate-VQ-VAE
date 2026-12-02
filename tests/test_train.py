"""Testes de treino em CPU com imagens sintéticas (não dependem do CIFAR em disco)."""

import json
import math

import pytest
import torch

from gatevq.metrics import evaluate
from gatevq.models import build_model
from gatevq.quantizer import ESTIMATORS
from gatevq.train import Run, resolve_config, run, run_dir_for

CPU = torch.device("cpu")


def synthetic():
    g = torch.Generator().manual_seed(1)
    return {k: torch.rand(n, 3, 32, 32, generator=g) for k, n in
            [("train", 64), ("val", 32), ("test", 32)]}  # fmt: skip


def cfg_for(estimator, steps, seed=0, **kw):
    over = [f"estimator={json.dumps(estimator)}", f"steps={steps}", f"seed={seed}", "K=16",
            "batch=16", "eval_every=10", "timing_steps=2", "timing_warmup=1"]  # fmt: skip
    return resolve_config(None, over + [f"{k}={json.dumps(v)}" for k, v in kw.items()])


def test_mesma_inicializacao_nas_quatro_variantes():
    sds = {e: build_model(cfg_for(e, 1)).state_dict() for e in ESTIMATORS}
    ref = sds["ste"]
    for e, sd in sds.items():
        # tau é NaN até o 1º batch (NaN != NaN); cluster_size/embed_sum só existem no ste_ema
        for k, v in ref.items():
            if k != "quantizer.tau":
                assert torch.equal(v, sd[k]), (e, k)
        assert sd["quantizer.codebook"].shape == ref["quantizer.codebook"].shape
    # outra seed muda tudo
    other = build_model(cfg_for("ste", 1, seed=1)).state_dict()
    assert not torch.equal(ref["quantizer.codebook"], other["quantizer.codebook"])


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_mesma_seed_mesma_perda_apos_100_passos(tmp_path, estimator):
    rows = []
    for i in range(2):
        d = run(cfg_for(estimator, 100, experiment=f"rep{i}"), tmp_path, device="cpu",
                data=synthetic())  # fmt: skip
        rows.append((d / "metrics.csv").read_text())
    assert rows[0] == rows[1]
    assert math.isfinite(float(rows[0].splitlines()[-1].split(",")[1]))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_retomar_do_checkpoint_reproduz_o_treino_continuo(tmp_path, estimator):
    full = run(cfg_for(estimator, 20, experiment="full"), tmp_path, device="cpu", data=synthetic())
    # treina 10 passos (checkpoint em 10) e retoma até 20
    half_cfg = cfg_for(estimator, 10, experiment="half")
    half = run(half_cfg, tmp_path, device="cpu", data=synthetic())
    (half / "test_metrics.json").unlink()
    cont_cfg = cfg_for(estimator, 20, experiment="half")  # mesma pasta (steps não entra no nome)
    run(cont_cfg, tmp_path, resume=True, device="cpu", data=synthetic())
    a = torch.load(full / "checkpoint.pt", weights_only=True)
    b = torch.load(half / "checkpoint.pt", weights_only=True)
    assert a["step"] == b["step"] == 20
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k]), k
    assert (full / "metrics.csv").read_text() == (half / "metrics.csv").read_text()


def test_grava_reconstrucoes_das_8_primeiras_imagens_do_teste(tmp_path):
    import numpy as np

    data = synthetic()
    d = run(cfg_for("ste_ema", 10), tmp_path, device="cpu", data=data)
    ck = torch.load(d / "checkpoint.pt", weights_only=True)
    recon = np.load(d / "recon_test8.npy")
    assert recon.shape == (8, 3, 32, 32)
    m = build_model(cfg_for("ste_ema", 10))
    m.load_state_dict(ck["model"])  # o checkpoint é anterior ao finish: o EMA não pode ter mudado
    m.eval()
    with torch.no_grad():
        assert np.array_equal(recon, m(data["test"][:8]).x_hat.numpy())


def test_execucao_concluida_e_pulada(tmp_path, capsys):
    cfg = cfg_for("ste", 10)
    d = run(cfg, tmp_path, device="cpu", data=synthetic())
    mtime = (d / "test_metrics.json").stat().st_mtime_ns
    run(cfg, tmp_path, device="cpu", data=synthetic())
    assert (d / "test_metrics.json").stat().st_mtime_ns == mtime
    assert "pulando" in capsys.readouterr().out


def test_ema_usa_codebook_de_antes_e_nao_e_parametro():
    cfg = cfg_for("ste_ema", 1)
    m = build_model(cfg)
    assert "codebook" not in dict(m.named_parameters())
    x = synthetic()["train"][:16]
    before = m.quantizer.codebook.clone()
    out = m(x)
    assert torch.equal(out.z_q.detach(), before[out.idx])  # forward usou o codebook de antes
    assert not torch.equal(before, m.quantizer.codebook)  # e o EMA atualizou depois


def test_metricas_codebook_uniforme_tem_perplexidade_K():
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.quantizer = type("Q", (), {"K": 4})()

        def forward(self, x):
            n = x.shape[0]
            idx = torch.arange(n) % 4
            z = torch.zeros(n, 2)
            return type("O", (), {"x_hat": x, "z": z, "e": z, "idx": idx})()

    r = evaluate(Fake(), torch.rand(8, 3, 4, 4), image=True)
    assert r["active_pct"] == 100 and math.isclose(r["perplexity"], 4)
    assert r["mse"] == 0 and r["quant_error"] == 0


def test_run_classe_existe():
    assert Run


@pytest.mark.parametrize("estimator", ["ste", "ste_ema", "moe_cb"])
def test_retomar_com_reinicializacao_de_mortos_reproduz_o_treino_continuo(
    tmp_path, monkeypatch, estimator
):
    """Simula uma interrupção REAL (mesma config, steps = 20): guarda o checkpoint do passo 10, que
    já vem depois da reinicialização do passo 10, e retoma dele. Uma execução curta com steps = 10
    não serve: pela regra 'nunca reiniciar no último passo' ela pularia o reset do passo 10."""
    import shutil

    orig = Run.save

    def save_and_keep_step10(self):
        orig(self)
        if self.step == 10:
            shutil.copy(self.dir / "checkpoint.pt", self.dir / "ck10.pt")

    monkeypatch.setattr(Run, "save", save_and_keep_step10)
    kw = {"dead_reset_every": 10}
    full = run(cfg_for(estimator, 20, experiment="rfull", **kw), tmp_path, device="cpu",
               data=synthetic())  # fmt: skip
    resumed_cfg = cfg_for(estimator, 20, experiment="rres", **kw)
    d = run_dir_for(resumed_cfg, tmp_path)
    d.mkdir(parents=True)
    shutil.copy(full / "ck10.pt", d / "checkpoint.pt")
    run(resumed_cfg, tmp_path, resume=True, device="cpu", data=synthetic())
    a = torch.load(full / "checkpoint.pt", weights_only=True)["model"]
    b = torch.load(d / "checkpoint.pt", weights_only=True)["model"]
    assert all(torch.equal(v, b[k]) for k, v in a.items())


def test_rep_so_muda_o_nome_da_pasta_quando_maior_que_zero(tmp_path):
    from gatevq.train import run_dir_for

    assert run_dir_for(cfg_for("ste", 5), tmp_path).name == "ste_K16_tau1_s0"
    assert run_dir_for(cfg_for("ste", 5, rep=3), tmp_path).name == "ste_K16_tau1_s0_r3"
