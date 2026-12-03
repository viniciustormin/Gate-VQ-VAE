"""Regras do scripts/aggregate_extra2.py (exps 10 e 11) com dados construídos."""

import csv
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "aggregate_extra2", Path(__file__).parents[1] / "scripts" / "aggregate_extra2.py"
)
ax2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ax2)


def curve(path, mses, acts):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "train_rec", "val_mse", "val_active_pct"])
        for i, (m, a) in enumerate(zip(mses, acts, strict=True)):
            w.writerow([2000 * (i + 1), 0.0, m, a])


def test_degradacao_tardia(tmp_path):
    curve(tmp_path / "a.csv", [0.010, 0.004, 0.0039, 0.0066], [10, 80, 86, 27])
    d = ax2.degradation(tmp_path / "a.csv")
    assert (
        d["degraded"]
        and d["step_of_min"] == 6000
        and round(d["active_ratio_final_over_max"], 3) == 0.314
    )
    curve(tmp_path / "b.csv", [0.010, 0.004, 0.0039, 0.0041], [10, 80, 86, 85])
    assert not ax2.degradation(tmp_path / "b.csv")["degraded"]  # 0,0041 / 0,0039 = 1,05 < 1,15


def test_vence_so_sem_sobreposicao():
    assert ax2.wins(np.array([0.0024, 0.0025]), np.array([0.0027, 0.0028]), lower=True)
    assert not ax2.wins(np.array([0.0024, 0.0028]), np.array([0.0027, 0.0029]), lower=True)
    assert ax2.wins(np.array([99.0, 100]), np.array([90.0, 95]), lower=False)
