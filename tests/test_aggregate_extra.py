"""Encanamento e regras do scripts/aggregate_extra.py com execuções falsas (não testa ciência)."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "aggregate_extra", Path(__file__).parents[1] / "scripts" / "aggregate_extra.py"
)
ax = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ax)


def mk(d, mse, active, perp=100.0, val=None):
    d.mkdir(parents=True, exist_ok=True)
    tm = {"mse": mse, "active_pct": active, "perplexity": perp, "quant_error": 0.1, "steps": 30000}
    json.dump(tm, open(d / "test_metrics.json", "w"))
    with open(d / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "train_rec", "val_mse", "val_active_pct"])
        w.writerow([30000, 0.0, mse if val is None else val, active])


def fake(root):
    """D sem reset: 80% ativos; A+reset e B+reset: 50%; MSE de D menor que o de A e B (reset)."""
    j = lambda i: 1e-4 * (i % 3)  # noqa: E731  (ruído pequeno e determinístico entre seeds)
    for est in ax.EST:
        for k in (256, 1024, 4096):
            for s in range(10):
                if k == 256 and s >= 5:
                    continue
                act = {"ste": 40, "ste_ema": 40, "moe": 30, "moe_cb": 80}[est] + s % 3
                mse = {"ste": 0.0040, "ste_ema": 0.0040, "moe": 0.0100, "moe_cb": 0.0030}[est] + j(
                    s
                )
                mk(root / Path(*ax.main_dir(est, k, s)), mse, act)
    for est in ("moe", "moe_cb"):
        for t in (0.1, 10):
            for s in range(5):
                mk(root / "exp2a_tau" / f"{est}_K1024_tau{t:g}_s{s}", 0.01, 20.0)
        mk(root / "exp2a_tau" / f"{est}_K1024_tau1_s0", 0.01, 20.0)
        for s in range(5):
            mk(root / "exp2a_tau" / f"{est}_K1024_tau1_s{s}", 0.0100, 30.0 if s else 0.5)
        for k in (256, 1024, 4096):
            for t in (0.3, 3):
                for s in range(3):
                    mk(root / "exp6_tau" / f"{est}_K{k}_tau{t:g}_s{s}", 0.02, 10.0)
    for est in ("ste", "ste_ema", "moe_cb"):
        for k in (1024, 4096):
            for s in range(5):
                mk(root / "exp4_reset" / f"{est}_K{k}_tau1_s{s}", 0.0035 + j(s), 50 + s % 3)
    for est in ("moe_enc", "moe_cb_cl"):
        for k in (1024, 4096):
            for s in range(5):
                mk(root / "exp5_factorial" / f"{est}_K{k}_tau1_s{s}", 0.008 + j(s), 35 + s % 3)
    for est in ("ste", "moe", "moe_cb"):
        for r in range(5):
            mk(
                root / "exp7_noise" / (f"{est}_K1024_tau1_s0" + (f"_r{r}" if r else "")),
                0.004 + j(r),
                40 + r,
            )
    for est in ("ste", "moe_cb"):
        for k in (1024, 4096):
            for s in range(3):
                mk(root / "exp9_long" / f"{est}_K{k}_tau1_s{s}", 0.0030 + j(s), 60.0)


def test_holm_e_regra_do_pre_registro():
    assert np.allclose(ax.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    a, b = np.array([80.0, 81, 82]), np.array([50.0, 51, 52])
    assert ax.rule(a, b, min_diff=5.0) == "first higher"
    assert ax.rule(b, a, min_diff=5.0) == "second higher"
    assert ax.rule(np.array([50.0, 60]), np.array([55.0, 65]), min_diff=5.0) == "no distinction"
    assert (
        ax.rule(np.array([0.003, 0.0031]), np.array([0.004, 0.0041]), lower=True) == "first lower"
    )


def test_exps_4_a_9_geram_tabelas_e_decisoes_esperadas(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "results"
    fake(runs)
    ax.exp4(runs, out)
    ax.exp5(runs, out)
    ax.exp6(runs, out)
    ax.exp7(runs, out)
    ax.exp8(runs, out)
    ax.exp9(runs, out)
    t = out / "tables"
    for f in ["exp4_reset.csv", "exp4_reset_decisions.csv", "exp5_effects.csv", "exp5_cells.csv",
              "exp6_tau.csv", "exp6_tau_decisions.csv", "exp7_noise.csv", "exp8_tests.csv",
              "exp8_collapse.csv", "exp9_long.csv", "exp9_long_decisions.csv"]:  # fmt: skip
        assert (t / f).stat().st_size > 0, f
    dec = list(csv.DictReader(open(t / "exp4_reset_decisions.csv")))
    first = next(r for r in dec if r["utilization_advantage_persists"] != "")
    assert first["utilization_advantage_persists"] == "True"  # D 80% contra A, B + reset ~51%
    assert first["mse_advantage_persists"] == "True"  # D 0,0030 contra ~0,0035
    gap = list(csv.DictReader(open(t / "exp9_long_decisions.csv")))
    closes = {(r["K"], r["steps"]): r["gap_closes"] for r in gap}
    # 100 mil passos: A e D iguais (0,0030) -> fecha; 30 mil: D 0,0030 contra A 0,0040 (25%) -> não
    assert closes[("1024", "100000")] == "True" and closes[("1024", "30000")] == "False"
    col = {r["round"]: int(r["n_collapsed"]) for r in csv.DictReader(open(t / "exp8_collapse.csv"))}
    assert col["exp2a_tau repetition seeds 0-4"] == 1 and col["all"] == 1
    tests = list(csv.DictReader(open(t / "exp8_tests.csv")))
    assert len(tests) == 24 and {r["K"] for r in tests} == {"1024", "4096"}
    eff = list(csv.DictReader(open(t / "exp5_effects.csv")))
    assert len(eff) == 12  # 3 efeitos x 2 métricas x 2 K
