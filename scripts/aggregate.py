"""Agrega as execuções de runs/ em tabelas e figuras (results/). Todo número do paper vem daqui.

    uv run python scripts/aggregate.py exp2 [--runs runs] [--out results]

exp2 (Fase 5): tab1_main.{csv,tex}, tab1_tests.csv, fig3_curves.pdf, fig4_recon.pdf.
O experimento 3 (K) e a conferência completa entram nas Fases 6 e 7.

EXPECTATIVA E CRITÉRIOS DO EXPERIMENTO 2 (escritos ANTES de ver qualquer resultado das 20 execuções;
não retunar depois do dado):
- Pergunta: trocar o STE pelo gradiente do router aumenta a utilização do codebook sem piorar a
  reconstrução? Variantes A ste, B ste_ema, C moe, D moe_cb; K = 1024; tau_mult = 1 (escolhido na
  Fase 4 por validação); seeds 0 a 4; 30.000 passos.
- Expectativa, sem medida prévia em 30k passos com 5 seeds. Pistas fracas: no smoke de 300 passos
  (K = 4096) A e B ficaram com < 1% de códigos ativos e C, D com 12% e 5%; na Fase 4 (1 seed, K =
  1024) C chegou a 60% e D a 85% de ativos na validação. Espero C e D com mais códigos ativos que
  A e B. Não tenho expectativa firme sobre o MSE (B costuma reconstruir bem com poucos códigos).
- Critério (Welch, scipy ttest_ind com equal_var=False, p < 0,05), nas comparações C vs A, D vs A,
  D vs B e C vs D, para MSE de teste, % de códigos ativos e perplexidade: um efeito só é
  "significativo" se p < 0,05. São 12 testes SEM correção para múltiplas comparações (como
  pedido): sob H0 espero ~0,6 falso positivo; declarar isso. "Sem piorar a reconstrução" = nenhuma
  diferença significativa de MSE em desfavor de C ou D contra a referência; ausência de
  significância com n = 5 não prova equivalência. Desvio padrão amostral (ddof = 1). Tempo por
  passo: medida isolada (3 repetições), não a das execuções paralelas.
- Se algum resultado contrariar a expectativa, reportar como saiu.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

LETTER = {"ste": "A", "ste_ema": "B", "moe": "C", "moe_cb": "D"}
NAME = {"ste": "A  STE", "ste_ema": "B  STE + EMA", "moe": "C  MoE gate",
        "moe_cb": "D  MoE gate (codebook path)"}  # fmt: skip
EST = list(LETTER)
# paleta Okabe-Ito (distinguível em daltonismo) + estilos de linha distintos
COLOR = {"ste": "#0072B2", "ste_ema": "#E69F00", "moe": "#009E73", "moe_cb": "#D55E00"}
STYLE = {"ste": "-", "ste_ema": "--", "moe": "-", "moe_cb": "--"}
COMPARISONS = [("moe", "ste"), ("moe_cb", "ste"), ("moe_cb", "ste_ema"), ("moe", "moe_cb")]
METRICS = [("mse", "Test MSE"), ("active_pct", "Active codes (%)"), ("perplexity", "Perplexity")]
SEEDS = range(5)
K, TAU = 1024, 1


def run_dir(runs, est, seed):
    return Path(runs) / "exp2_main" / f"{est}_K{K}_tau{TAU}_s{seed}"


def load(runs):
    """{est: [(test_metrics, historico, pasta) por seed]}; falha alto se faltar execução."""
    out = {}
    for est in EST:
        out[est] = []
        for s in SEEDS:
            d = run_dir(runs, est, s)
            tm = json.load(open(d / "test_metrics.json"))
            hist = list(csv.DictReader(open(d / "metrics.csv")))
            assert int(hist[-1]["step"]) == 30000, f"{d.name} não terminou"
            out[est].append((tm, hist, d))
    return out


def col(data, est, key):
    return np.array([float(tm[key]) for tm, _, _ in data[est]])


def pm(x, nd):
    return f"{x.mean():.{nd}f} \\pm {x.std(ddof=1):.{nd}f}"


def table_main(data, timing, out):
    cols = [("mse", "MSE", 5), ("psnr", "PSNR (dB)", 2), ("active_pct", "Active (\\%)", 1),
            ("perplexity", "Perplexity", 1), ("quant_error", "Quant. error", 4)]  # fmt: skip
    rows = []
    for est in EST:
        r = {"variant": LETTER[est], "estimator": est, "n_seeds": len(SEEDS)}
        for key, _, _ in cols:
            x = col(data, est, key)
            r[f"{key}_mean"], r[f"{key}_std"] = x.mean(), x.std(ddof=1)
        r["perplexity_over_K_mean"] = col(data, est, "perplexity_over_K").mean()
        t = np.array(timing["ms_per_step"][est])
        r["step_ms_mean"], r["step_ms_std"] = t.mean(), t.std(ddof=1)  # std entre repetições
        rows.append(r)
    with open(Path(out) / "tables" / "tab1_main.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    head = " & ".join(["Variant", *[c[1] for c in cols], "ms/step"])
    tex = [
        "\\begin{tabular}{l" + "r" * (len(cols) + 1) + "}",
        "\\toprule",
        head + " \\\\",
        "\\midrule",
    ]
    for est, r in zip(EST, rows, strict=True):
        cells = [f"{pm(col(data, est, k), nd)}" for k, _, nd in cols]
        cells = [f"${c}$" for c in cells]
        ms = f"${r['step_ms_mean']:.1f} \\pm {r['step_ms_std']:.1f}$"
        tex.append(" & ".join([NAME[est], *cells, ms]) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    (Path(out) / "tables" / "tab1_main.tex").write_text("\n".join(tex))
    return rows


def table_tests(data, out):
    rows = []
    for a, b in COMPARISONS:
        for key, label in METRICS:
            xa, xb = col(data, a, key), col(data, b, key)
            t, p = stats.ttest_ind(xa, xb, equal_var=False)
            rows.append({"comparison": f"{LETTER[a]} vs {LETTER[b]}", "metric": label,
                         "mean_first": xa.mean(), "mean_second": xb.mean(),
                         "diff": xa.mean() - xb.mean(), "t": t, "p": p,
                         "significant_p<0.05": int(p < 0.05)})  # fmt: skip
    with open(Path(out) / "tables" / "tab1_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def fig_curves(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for est in EST:
        steps = np.array([int(r["step"]) for r in data[est][0][1]])
        for ax, key in zip(axes, ["val_active_pct", "val_mse"], strict=True):
            y = np.array([[float(r[key]) for r in h] for _, h, _ in data[est]])
            ax.plot(steps, y.mean(0), c=COLOR[est], ls=STYLE[est], lw=1.8, label=NAME[est])
            ax.fill_between(steps, y.min(0), y.max(0), color=COLOR[est], alpha=0.18, lw=0)
    axes[0].set_ylabel("Active codes, validation (%)")
    axes[1].set_ylabel("Validation MSE (log scale)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Mean over 5 seeds; band = min to max", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(Path(out) / "figures" / "fig3_curves.pdf")
    fig.savefig(Path(out) / "figures" / "fig3_curves.png", dpi=130)


def fig_recon(data, test_images, out):
    """Linha 1: originais (teste, índices 0..7); demais: reconstruções de cada variante (seed 0)."""
    fig, axes = plt.subplots(5, 8, figsize=(10, 6.6))
    rows = [("Original", test_images[:8].astype(np.float32) / 255)]
    for est in EST:
        d = data[est][0][2]
        rows.append((NAME[est], np.load(d / "recon_test8.npy").transpose(0, 2, 3, 1)))
    for r, (name, imgs) in enumerate(rows):
        for c in range(8):
            ax = axes[r, c]
            ax.imshow(np.clip(imgs[c], 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8.5)
    fig.suptitle("Test images 0-7: originals and reconstructions (seed 0)", fontsize=10)
    fig.tight_layout(rect=(0.0, 0, 1, 0.96))
    fig.savefig(Path(out) / "figures" / "fig4_recon.pdf")
    fig.savefig(Path(out) / "figures" / "fig4_recon.png", dpi=130)


def exp2(runs, out, test_images=None):
    (Path(out) / "tables").mkdir(parents=True, exist_ok=True)
    (Path(out) / "figures").mkdir(parents=True, exist_ok=True)
    data = load(runs)
    timing = json.load(open(Path(runs) / "exp2_main" / "timing_isolated.json"))
    if test_images is None:
        from gatevq.data import load_cifar10

        test_images = load_cifar10("data")["test"][:8].permute(0, 2, 3, 1).numpy()
    table_main(data, timing, out)
    tests = table_tests(data, out)
    fig_curves(data, out)
    fig_recon(data, test_images, out)
    return tests


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["exp2"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    for r in exp2(a.runs, a.out):
        print(f"{r['comparison']:7s} {r['metric']:17s} diff={r['diff']:+.5g}  p={r['p']:.4f}"
              + ("  *" if r["significant_p<0.05"] else ""))  # fmt: skip
