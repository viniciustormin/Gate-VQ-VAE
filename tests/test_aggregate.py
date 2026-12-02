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
