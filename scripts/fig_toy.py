"""Experimento 1 (toy 2D): fig2_toy.pdf e exp1_toy.csv a partir de runs/exp1_toy.

    uv run python scripts/fig_toy.py [--runs runs/exp1_toy] [--out results]

EXPECTATIVA E CRITÉRIO (escritos ANTES de rodar; não retunar depois de ver o dado):
- Hipótese do plano: moe e moe_cb deixam mais códigos ativos (de 16) que ste, sem piorar o MSE de
  teste. Não tenho medida prévia no toy com este protocolo (o smoke de 200 passos em CIFAR não
  conta). Os 16 códigos nascem todos em [-0.1, 0.1]^2, perto do centro do círculo de dados, então
  espero ste com vários códigos mortos.
- Critério: uma variante "ativa mais códigos" que outra só se a diferença das MÉDIAS de códigos
  ativos for >= 2 códigos E os intervalos [mín, máx] das 3 seeds não se sobrepuserem. Para o MSE
  vale a mesma regra de não sobreposição. Fora disso: "sem distinção com n = 3". Com n = 3 isto é
  descritivo, não um teste estatístico.
- Desvio padrão amostral (ddof = 1). A figura mostra a seed 0, uma variante por painel.
- Se algum resultado contrariar a hipótese, reportar como saiu.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from gatevq.models import build_model
from gatevq.toy import make_toy_data, toy_centers

VARIANTS = [("ste", "A  STE"), ("ste_ema", "B  STE + EMA"), ("moe", "C  MoE gate"),
            ("moe_cb", "D  MoE gate (codebook path)")]  # fmt: skip
K = 16


def run_dir(runs, est, seed):
    return Path(runs) / f"{est}_K{K}_tau1_s{seed}"


def active_mask(d, data):
    """(códigos usados no teste, saídas z do encoder no teste), recalculados do checkpoint."""
    ck = torch.load(d / "checkpoint.pt", weights_only=True)
    m = build_model(ck["cfg"])
    m.load_state_dict(ck["model"])
    m.eval()
    with torch.no_grad():
        out = m(data["test"])
    return np.isin(np.arange(K), out.idx.numpy()), out.z.numpy()


def table(runs, out):
    rows = []
    for est, _ in VARIANTS:
        ms = [json.load(open(run_dir(runs, est, s) / "test_metrics.json")) for s in range(3)]
        act = np.array([round(m["active_pct"] / 100 * K) for m in ms], dtype=float)
        mse = np.array([m["mse"] for m in ms])
        rows.append({
            "estimator": est, "n_seeds": len(ms),
            "active_codes_mean": act.mean(), "active_codes_std": act.std(ddof=1),
            "active_codes_min": act.min(), "active_codes_max": act.max(),
            "test_mse_mean": mse.mean(), "test_mse_std": mse.std(ddof=1),
            "test_mse_min": mse.min(), "test_mse_max": mse.max(),
        })  # fmt: skip
    with open(out / "tables" / "exp1_toy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def figure(runs, out):
    data = make_toy_data()
    pts = data["train"][:1500].numpy()
    ring = toy_centers().numpy()
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.0), sharex=True, sharey=True)
    for ax, (est, title) in zip(axes, VARIANTS, strict=True):
        d = run_dir(runs, est, 0)
        traj = np.load(d / "codebook_traj.npz")["codebook"]  # [T, K, 2]
        act, z = active_mask(d, data)
        # espaço de entrada (cinza) e saída do encoder (laranja): os códigos vivem no 2º
        ax.scatter(*pts.T, s=3, c="#b8b8b8", lw=0, rasterized=True)
        ax.scatter(*z.T, s=3, c="#e8a33d", lw=0, alpha=0.6, rasterized=True)
        ax.scatter(*ring.T, s=90, facecolors="none", edgecolors="#888888", lw=0.8)
        for k in range(K):
            ax.plot(*traj[:, k].T, c="#4c6a8a", lw=0.8, alpha=0.8)
            ax.scatter(*traj[0, k], marker="x", s=14, c="#4c6a8a", lw=0.8)
        ax.scatter(*traj[-1, act].T, s=42, c="#c0392b", edgecolors="k", lw=0.6, zorder=3)
        ax.scatter(*traj[-1, ~act].T, s=42, facecolors="none", edgecolors="#c0392b", lw=1.3,
                   zorder=3)  # fmt: skip
        ax.set_title(f"{title}\n{int(act.sum())}/{K} codes active", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_xlabel("dim 1")
    axes[0].set_ylabel("dim 2")
    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="#c0392b", mec="k", label="final code (active)"),
        plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#c0392b", label="final code (dead)"),
        plt.Line2D([], [], marker="x", ls="", c="#4c6a8a", label="initial position"),
        plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#888888", label="cluster centres"),
        plt.Line2D([], [], marker=".", ls="", c="#b8b8b8", label="data (input space)"),
        plt.Line2D([], [], marker=".", ls="", c="#e8a33d", label="encoder output z (test)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=6,
        frameon=False,
        fontsize=8.5,
    )
    fig.suptitle("Toy 2D: codebook trajectories over 5,000 steps (seed 0; lines every 100 steps)",
                 fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0.15, 1, 0.95))
    fig.savefig(out / "figures" / "fig2_toy.pdf")
    fig.savefig(out / "figures" / "fig2_toy.png", dpi=130)  # só para conferir o layout


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/exp1_toy")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for r in table(a.runs, out):
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    figure(a.runs, out)
