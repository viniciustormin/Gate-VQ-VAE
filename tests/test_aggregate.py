"""Encanamento do scripts/aggregate.py com execuções falsas (não testa ciência)."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import stats

spec = importlib.util.spec_from_file_location(
    "aggregate", Path(__file__).parents[1] / "scripts" / "aggregate.py"
)
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)


def fake_runs(root):
    rng = np.random.default_rng(0)
    for i, est in enumerate(agg.EST):
        for s in agg.SEEDS:
            d = agg.run_dir(root, est, s)
            d.mkdir(parents=True)
            tm = {
                "mse": 0.01 + 0.002 * i + rng.normal(0, 1e-4),
                "psnr": 20 + i + rng.normal(),
                "active_pct": 10.0 * (i + 1) + rng.normal(),
                "perplexity": 50.0 * (i + 1) + rng.normal(),
                "perplexity_over_K": 0.05 * (i + 1),
                "quant_error": 0.1 + rng.normal(0, 1e-3),
            }
            json.dump(tm, open(d / "test_metrics.json", "w"))
            with open(d / "metrics.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["step", "train_rec", "val_mse", "val_active_pct"])
                for step in (1000, 15000, 30000):
                    w.writerow(
                        [step, 0.02, 0.02 - step * 1e-7 * (i + 1), 5.0 + step / 1000 * (i + 1)]
                    )
            np.save(d / "recon_test8.npy", rng.random((8, 3, 32, 32)).astype(np.float32))
    json.dump({"ms_per_step": {e: [10.0 + i, 10.5 + i, 11.0 + i] for i, e in enumerate(agg.EST)}},
              open(root / "exp2_main" / "timing_isolated.json", "w"))  # fmt: skip


def test_exp2_gera_tabelas_e_figuras_e_p_bate_com_scipy(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "results"
    fake_runs(runs)
    imgs = np.random.default_rng(1).integers(0, 255, (8, 32, 32, 3), dtype=np.uint8)
    tests = agg.exp2(runs, out, test_images=imgs)
    for f in ["tables/tab1_main.csv", "tables/tab1_main.tex", "tables/tab1_tests.csv",
              "figures/fig3_curves.pdf", "figures/fig4_recon.pdf"]:  # fmt: skip
        assert (out / f).stat().st_size > 0, f
    assert len(tests) == 12  # 4 comparações x 3 métricas
    data = agg.load(runs)
    xa, xb = agg.col(data, "moe", "mse"), agg.col(data, "ste", "mse")
    want = stats.ttest_ind(xa, xb, equal_var=False).pvalue
    got = next(r["p"] for r in tests if r["comparison"] == "C vs A" and r["metric"] == "Test MSE")
    assert got == want
    rows = list(csv.DictReader(open(out / "tables" / "tab1_tests.csv")))
    assert {r["comparison"] for r in rows} == {"C vs A", "D vs A", "D vs B", "C vs D"}


def test_exp3_gera_csv_e_figura(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "results"
    fake_runs(runs)
    rng = np.random.default_rng(2)
    for est in agg.EST:
        for k in (256, 4096):
            for s in agg.SEEDS:
                d = agg.exp3_dir(runs, est, k, s)
                d.mkdir(parents=True)
                tm = {"mse": 0.01 + rng.random() * 1e-3, "active_pct": 30.0 + rng.random(),
                      "perplexity": 100.0 + rng.random(), "perplexity_over_K": 0.1}  # fmt: skip
                json.dump(tm, open(d / "test_metrics.json", "w"))
    rows = agg.exp3(runs, out)
    assert len(rows) == 12  # 4 variantes x 3 K
    assert (out / "figures" / "fig5_K.pdf").stat().st_size > 0
    got = {(r["estimator"], r["K"]) for r in csv.DictReader(open(out / "tables" / "exp3_K.csv"))}
    assert ("moe", "256") in {(e, str(k)) for e, k in got} or ("moe", 256) in got


def test_sensibilidade_de_c_e_d_marca_principal_e_pos_hoc(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "results"
    fake_runs(runs)
    (out / "tables").mkdir(parents=True)
    rng = np.random.default_rng(3)
    for est in ("moe", "moe_cb"):
        for s in agg.SEEDS:
            d = runs / "exp2a_tau" / f"{est}_K1024_tau1_s{s}"
            d.mkdir(parents=True)
            active = 0.5 if (est == "moe" and s == 0) else 40.0
            tm = {"mse": 0.01 + rng.random() * 1e-3, "active_pct": active,
                  "perplexity": 100.0 + rng.random()}  # fmt: skip
            json.dump(tm, open(d / "test_metrics.json", "w"))
    rows = agg.exp2_sensitivity(runs, out)
    assert len(rows) == 6  # C e D x (Fase 5, repetição, conjunto)
    primary = [r for r in rows if r["analysis"] == "primary"]
    assert len(primary) == 2 and all(r["round"] == "Phase 5 (primary)" for r in primary)
    rep_c = next(r for r in rows if r["variant"] == "C" and r["round"].startswith("repetition"))
    assert rep_c["n_collapsed"] == 1  # a seed 0 de moe tem 0,5% de ativos (< 1%)
    pooled = next(r for r in rows if r["variant"] == "C" and r["round"].startswith("pooled"))
    assert pooled["n_runs"] == 10
