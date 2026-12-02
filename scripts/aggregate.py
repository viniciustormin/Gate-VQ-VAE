"""Agrega as execuções de runs/ em tabelas e figuras (results/). Todo número do paper vem daqui.

    uv run python scripts/aggregate.py exp2 [--runs runs] [--out results]

exp2 (Fase 5): tab1_main.{csv,tex}, tab1_tests.csv, fig3_curves.pdf, fig4_recon.pdf.
exp3 (Fase 6): exp3_K.csv, exp3_K_pairs.csv e fig5_K.pdf.
all (Fase 7): refaz TUDO a partir de runs/ (toy, tau rodadas 1 e 2, exp2, exp3 e a sensibilidade de
C e D); scripts/verify.py confere os números de forma independente.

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

EXPECTATIVA E CRITÉRIOS DO EXPERIMENTO 3 (escritos ANTES de ver as execuções de K = 256 e 4096):
- Variantes A a D com tau_mult = 1; K em {256, 1024, 4096}; 5 seeds por ponto (desvio do plano,
  que previa 3: 5 por robustez, declarado). K = 1024 vem do exp2_main (seeds 0 a 4, não rodadas de
  novo).
- Expectativa (sem medida prévia em K = 256 e 4096): a fração de códigos ativos cai quando K
  cresce, em todas as variantes (mais códigos do que o encoder precisa); espero D acima de A e B
  em % ativos em cada K, como em K = 1024; C instável (colapso estocástico, medido em 1 de 10
  execuções com K = 1024). MSE: não tenho expectativa firme sobre a tendência com K.
- Critério: descritivo (média ± desvio amostral, ddof = 1, n = 5). Uma variante só "ativa mais
  códigos" que outra num K se a diferença das médias for >= 5 pontos percentuais E os intervalos
  [mín, máx] das 5 seeds não se sobrepuserem; para o MSE vale a mesma regra de não sobreposição.
  Fora disso: "sem distinção". Colapso = < 1% de códigos ativos no teste; o número de colapsos por
  célula vai no CSV (n_collapsed) e a figura mostra a média incluindo as seeds colapsadas. O plano
  não pede testes de Welch aqui.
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


KS = [256, 1024, 4096]


def exp3_dir(runs, est, k, seed):
    if k == 1024:  # ponto de K = 1024: as seeds do exp2_main
        return run_dir(runs, est, seed)
    return Path(runs) / "exp3_K" / f"{est}_K{k}_tau{TAU}_s{seed}"


def exp3_pairs(rows, out):
    """Regra do critério do exp3, aplicada mecanicamente: 'mais' (ou 'menor', no MSE) só se as
    médias diferem >= 5 pontos (ativos) e os intervalos [mín, máx] das 5 seeds não se sobrepõem."""
    by = {(r["estimator"], r["K"]): r for r in rows}
    out_rows = []
    for k in KS:
        for i, a in enumerate(EST):
            for b in EST[i + 1 :]:
                for key, label, min_diff in [
                    ("active_pct", "Active codes (%)", 5.0),
                    ("mse", "Test MSE", 0.0),
                ]:
                    ra, rb = by[(a, k)], by[(b, k)]
                    diff = ra[f"{key}_mean"] - rb[f"{key}_mean"]
                    a_above = ra[f"{key}_min"] > rb[f"{key}_max"] and diff >= min_diff
                    b_above = rb[f"{key}_min"] > ra[f"{key}_max"] and -diff >= min_diff
                    word = "higher" if key == "active_pct" else "higher (worse)"
                    verdict = (f"{LETTER[a]} {word}" if a_above else
                               f"{LETTER[b]} {word}" if b_above else "no distinction")  # fmt: skip
                    out_rows.append({
                        "K": k, "metric": label, "first": LETTER[a], "second": LETTER[b],
                        "mean_diff": diff, "decision": verdict,
                    })  # fmt: skip
    with open(Path(out) / "tables" / "exp3_K_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    return out_rows


def exp3(runs, out):
    (Path(out) / "tables").mkdir(parents=True, exist_ok=True)
    (Path(out) / "figures").mkdir(parents=True, exist_ok=True)
    keys = ["mse", "active_pct", "perplexity", "perplexity_over_K"]
    rows = []
    for est in EST:
        for k in KS:
            tms = [json.load(open(exp3_dir(runs, est, k, s) / "test_metrics.json")) for s in SEEDS]
            r = {"estimator": est, "K": k, "n_seeds": len(tms),
                 "n_collapsed": sum(tm["active_pct"] < 1.0 for tm in tms)}  # fmt: skip
            for key in keys:
                x = np.array([tm[key] for tm in tms], dtype=float)
                r[f"{key}_mean"], r[f"{key}_std"] = x.mean(), x.std(ddof=1)
                r[f"{key}_min"], r[f"{key}_max"] = x.min(), x.max()
            rows.append(r)
    with open(Path(out) / "tables" / "exp3_K.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    exp3_pairs(rows, out)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for est in EST:
        rs = [r for r in rows if r["estimator"] == est]
        for ax, key in zip(axes, ["active_pct", "mse"], strict=True):
            ax.errorbar(KS, [r[f"{key}_mean"] for r in rs], yerr=[r[f"{key}_std"] for r in rs],
                        c=COLOR[est], ls=STYLE[est], marker="o", ms=4, lw=1.6, capsize=3,
                        label=NAME[est])  # fmt: skip
    axes[0].set_ylabel("Active codes, test (%)")
    axes[1].set_ylabel("Test MSE (log scale)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(KS, [str(k) for k in KS])
        ax.minorticks_off()
        ax.set_xlabel("Codebook size K (log scale)")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Mean over 5 seeds; bars = standard deviation", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(Path(out) / "figures" / "fig5_K.pdf")
    fig.savefig(Path(out) / "figures" / "fig5_K.png", dpi=130)
    return rows


def exp2_sensitivity(runs, out):
    """C e D têm duas rodadas de K=1024, tau_mult=1, seeds 0-4. A Fase 5 é o resultado PRINCIPAL
    (pré-registrado, rodou primeiro). A repetição (exp2a_tau) e as 10 execuções juntas são
    ANÁLISE DE SENSIBILIDADE pós-hoc, não pré-registrada. Welch de cada linha contra A (Fase 5)."""

    def vals(base, est):
        tms = [json.load(open(Path(base) / f"{est}_K{K}_tau{TAU}_s{sd}" / "test_metrics.json"))
               for sd in SEEDS]  # fmt: skip
        return {
            k: np.array([t[k] for t in tms], dtype=float)
            for k in ("mse", "active_pct", "perplexity")
        }

    a = vals(Path(runs) / "exp2_main", "ste")
    rows = []
    for est in ("moe", "moe_cb"):
        p5, rep = vals(Path(runs) / "exp2_main", est), vals(Path(runs) / "exp2a_tau", est)
        pooled = {k: np.concatenate([p5[k], rep[k]]) for k in p5}
        rounds = [("Phase 5 (primary)", p5, "primary"),
                  ("repetition (exp2a_tau)", rep, "post-hoc sensitivity"),
                  ("pooled (10 runs)", pooled, "post-hoc sensitivity")]  # fmt: skip
        for name, v, analysis in rounds:
            collapsed = int((v["active_pct"] < 1.0).sum())
            r = {"variant": LETTER[est], "round": name, "analysis": analysis,
                 "n_runs": len(v["mse"]), "n_collapsed": collapsed}  # fmt: skip
            for k, x in v.items():
                r[f"{k}_mean"], r[f"{k}_std"] = x.mean(), x.std(ddof=1)
                r[f"{k}_p_vs_A"] = stats.ttest_ind(x, a[k], equal_var=False).pvalue
            rows.append(r)
    with open(Path(out) / "tables" / "tab1_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def exp2(runs, out, test_images=None):
    (Path(out) / "tables").mkdir(parents=True, exist_ok=True)
    (Path(out) / "figures").mkdir(parents=True, exist_ok=True)
    data = load(runs)
    timing = json.load(open(Path(runs) / "exp2_main" / "timing_isolated.json"))
    if test_images is None:
        from gatevq.data import load_cifar10

        test_images = load_cifar10("data")["test"][:8].permute(0, 2, 3, 1).numpy()
    table_main(data, timing, out)
    if (Path(runs) / "exp2a_tau").exists():
        exp2_sensitivity(runs, out)
    tests = table_tests(data, out)
    fig_curves(data, out)
    fig_recon(data, test_images, out)
    return tests


def run_all(runs, out):
    """Refaz tudo a partir de runs/ (cada etapa lê só os arquivos das execuções)."""
    import subprocess
    import sys

    here = Path(__file__).parent
    steps = [("fig_toy.py", "exp1_toy"), ("tab_tau.py", "exp2a_tau"), ("tab_tau5.py", "exp2a_tau")]
    for script, sub in steps:
        cmd = [sys.executable, str(here / script), "--runs", f"{runs}/{sub}", "--out", out]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    exp2(runs, out)
    exp3(runs, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["exp2", "exp3", "all"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.which == "all":
        run_all(a.runs, a.out)
        raise SystemExit
    if a.which == "exp3":
        for r in exp3(a.runs, a.out):
            print(f"{r['estimator']:8s} K={r['K']:5d} mse={r['mse_mean']:.5f}+-{r['mse_std']:.5f} "
                  f"ativos={r['active_pct_mean']:.1f}+-{r['active_pct_std']:.1f}% "
                  f"perp/K={r['perplexity_over_K_mean']:.3f} "
                  f"colapsos={r['n_collapsed']}/5")  # fmt: skip
        raise SystemExit
    for r in exp2(a.runs, a.out):
        print(f"{r['comparison']:7s} {r['metric']:17s} diff={r['diff']:+.5g}  p={r['p']:.4f}"
              + ("  *" if r["significant_p<0.05"] else ""))  # fmt: skip
