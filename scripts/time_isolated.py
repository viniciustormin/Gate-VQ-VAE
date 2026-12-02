"""Tempo por passo de treino de cada variante, UMA POR VEZ (sem as outras execuções do projeto).

    uv run python scripts/time_isolated.py --out runs/exp2_main/timing_isolated.json [--K 1024]

Mesma definição do plano: média de 200 passos após 50 de aquecimento, com sincronização da GPU
(gatevq.train.time_per_step). Usa pesos iniciais (o custo de um passo não depende do treino) e o
batch real. 3 repetições por variante. Outros usuários da GPU podem inflar o valor: nvidia-smi
no início vai no JSON para conferir.
"""

import argparse
import json
import subprocess

import torch

from gatevq.data import Sampler, load_cifar10, to_float
from gatevq.models import build_model
from gatevq.quantizer import ESTIMATORS
from gatevq.train import pick_device, resolve_config, time_per_step

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=1024)
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()

dev = pick_device()
x_train = load_cifar10("data")["train"].to(dev)
out = {"K": a.K, "device": str(dev), "torch": torch.__version__, "ms_per_step": {}}
try:
    out["nvidia_smi"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=20,
    ).stdout.strip()  # fmt: skip
except (OSError, subprocess.TimeoutExpired):
    out["nvidia_smi"] = "indisponível"
for est in ESTIMATORS:
    cfg = resolve_config(None, [f'estimator="{est}"', f"K={a.K}"])
    sampler = Sampler(len(x_train), cfg["batch"], cfg["seed"])
    model = build_model(cfg).to(dev)
    model.init_tau(to_float(x_train[sampler.indices(0).to(dev)]), cfg["tau_mult"])
    out["ms_per_step"][est] = [
        time_per_step(model, cfg, x_train, sampler, dev) for _ in range(a.reps)
    ]
    print(est, [round(v, 2) for v in out["ms_per_step"][est]], flush=True)
json.dump(out, open(a.out, "w"), indent=2)
