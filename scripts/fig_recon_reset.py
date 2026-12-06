"""Reconstruções lado a lado, com e sem reinicialização de códigos mortos (figuras em inglês).

    uv run python scripts/fig_recon_reset.py [--runs runs] [--out results/figures] [--seed 0]

Para K = 1024 e K = 4096 gera:
  fig6_recon_reset_K<K>.{pdf,png}  linha 1: imagens 0 a 7 do teste; depois, A, B, C e D,
                                   com A, B e D também COM reinicialização (seed dada).
  fig7_error_reset_K<K>.{pdf,png}  mapa de erro |x - x_hat| das mesmas linhas, na mesma escala.
O MSE escrito em cada linha é a média de teste das 5 seeds (tabela), não só da seed mostrada.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gatevq.data import load_cifar10

# (rótulo, estimador, com reinicialização?)
ROWS = [
    ("A  STE", "ste", False),
    ("A  STE + reset", "ste", True),
    ("B  STE + EMA", "ste_ema", False),
    ("B  STE + EMA + reset", "ste_ema", True),
    ("C  MoE gate", "moe", False),
    ("D  MoE gate (codebook path)", "moe_cb", False),
    ("D  MoE gate (codebook path) + reset", "moe_cb", True),
]


def run_dir(runs, est, k, seed, reset):
    exp = "exp4_reset" if reset else ("exp2_main" if k == 1024 else "exp3_K")
    return Path(runs) / exp / f"{est}_K{k}_tau1_s{seed}"


def mean_test_mse(runs, est, k, reset):
    vals = [json.load(open(run_dir(runs, est, k, s, reset) / "test_metrics.json"))["mse"]
            for s in range(5)]  # fmt: skip
    return float(np.mean(vals))


def grids(runs, k, seed, originals):
    recs = {}
    for label, est, reset in ROWS:
        x_hat = np.load(run_dir(runs, est, k, seed, reset) / "recon_test8.npy")
        recs[label] = np.clip(x_hat.transpose(0, 2, 3, 1), 0, 1)
    return recs


def draw(rows, k, out, name, title, cmap=None):
    n = len(rows)
    fig, axes = plt.subplots(n, 8, figsize=(10.2, 1.25 * n + 0.9))
    for r, (label, imgs) in enumerate(rows):
        for c in range(8):
            ax = axes[r, c]
            ax.imshow(imgs[c], cmap=cmap, vmin=0 if cmap else None, vmax=0.25 if cmap else None,
                      interpolation="nearest")  # fmt: skip
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0.0, 0, 0.9 if cmap else 1, 0.97))
    if cmap:  # barra de cor do erro
        cax = fig.add_axes([0.92, 0.15, 0.012, 0.6])
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 0.25), cmap=cmap), cax=cax,
                     label="|x - x_hat| (pixel scale 0-1)")  # fmt: skip
    for ext in ("pdf", "png"):
        fig.savefig(Path(out) / f"{name}_K{k}.{ext}", dpi=140 if ext == "png" else None)
    plt.close(fig)


def main(runs, out, seed):
    Path(out).mkdir(parents=True, exist_ok=True)
    test = load_cifar10("data")["test"][:8].permute(0, 2, 3, 1).numpy().astype(np.float32) / 255
    for k in (1024, 4096):
        recs = grids(runs, k, seed, test)
        labelled = []
        for label, est, reset in ROWS:
            mse = mean_test_mse(runs, est, k, reset)
            labelled.append((f"{label}\nMSE {mse:.5f}", recs[label]))
        sub = f"K = {k}; images = test set 0-7, seed {seed}; MSE = test mean over 5 seeds"
        draw([("Original", test), *labelled], k, out, "fig6_recon_reset",
             f"Reconstructions with and without dead-code reset ({sub})")  # fmt: skip
        errs = [
            (lab, np.abs(recs[lbl] - test).mean(-1))
            for (lab, _), (lbl, _, _) in zip(labelled, ROWS, strict=True)
        ]
        draw(
            errs,
            k,
            out,
            "fig7_error_reset",
            f"Absolute error maps, same scale ({sub})",
            cmap="magma",
        )
        print(f"K={k}: ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.runs, a.out, a.seed)
