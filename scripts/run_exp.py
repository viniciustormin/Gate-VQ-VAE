"""Roda configs x seeds em sequência (execuções concluídas são puladas).

uv run python scripts/run_exp.py configs/exp1_toy/*.yaml --seeds 0 1 2 [--device cpu]
"""

import argparse

from gatevq.train import resolve_config, run

ap = argparse.ArgumentParser()
ap.add_argument("configs", nargs="+")
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--runs-dir", default="runs")
ap.add_argument("--device")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--override", nargs="*", default=[], help="k=v (v em JSON), vale para todas")
a = ap.parse_args()
for path in a.configs:
    for seed in a.seeds:
        cfg = resolve_config(path, [*a.override, f"seed={seed}"])
        run(cfg, a.runs_dir, a.resume, a.device)
