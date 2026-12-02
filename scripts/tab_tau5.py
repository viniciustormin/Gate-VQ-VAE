"""Experimento 2a, RODADA 2: escolha de tau com 5 seeds (desvio de protocolo, declarado).

    uv run python scripts/tab_tau5.py [--runs runs/exp2a_tau] [--out results]

Gera results/tables/tabA1_tau_5seeds.{csv,tex}. A rodada 1 (1 seed, scripts/tab_tau.py, tabA1_tau.*)
e a Fase 5 com tau_mult = 1 ficam intactas como artefatos.

POR QUE EXISTE (e o viés a declarar no paper): na Fase 5 a seed 4 de moe (C) colapsou para 1 código
(visto no MSE de TESTE) com o tau escolhido pela seed 0. Esta rodada escolhe de novo, mas SÓ pela
validação; o motivo de fazê-la veio de ter visto o teste da Fase 5.

CRITÉRIO (escrito ANTES de rodar; não retunar depois do dado):
- Por variante (moe, moe_cb) e tau_mult em {0.1, 1, 10}, seeds 0 a 4, K = 1024, 30.000 passos:
  escolher o tau_mult com a MENOR MÉDIA do MSE de validação no último passo.
- Segunda leitura, sempre mostrada: a MEDIANA do MSE de validação e o número de seeds que
  colapsaram (< 1% de códigos ativos na validação). Se as duas leituras escolherem tau_mult
  diferentes, mostro as duas e peço a decisão; não escolho a que convém.
- Empate: menos de 1% (relativo) entre 1º e 2º pela média é sinalizado ("within 1%"), mas a
  escolha continua sendo o argmin da média.
- Expectativa: sem medida prévia com 5 seeds. Pistas: seed 0 deu tau_mult 1 como melhor nas duas;
  moe com tau_mult 10 colapsou na seed 0 (0,1% ativo); moe com tau_mult 1 colapsou na seed 4 da
  Fase 5. Espero tau_mult 1 ou 0,1 para moe e tau_mult 1 para moe_cb, sem certeza.
- Se o tau_mult escolhido for diferente de 1 para alguma variante, essa variante tem de rodar de
  novo na Fase 5 (a rodada atual com tau_mult 1 fica como rodada 1). Se a grade escolher uma ponta
  (0,1 ou 10), declarar que a grade não cercou o ótimo, sem estendê-la sozinho.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

VARIANTS = {"moe": "C (MoE gate)", "moe_cb": "D (MoE gate, codebook path)"}
TAUS = [0.1, 1, 10]
SEEDS = range(5)
COLLAPSE_PCT = 1.0


def load(runs, est, tau, seed):
    d = Path(runs) / f"{est}_K1024_tau{tau:g}_s{seed}"
    last = list(csv.DictReader(open(d / "metrics.csv")))[-1]
    assert int(last["step"]) == 30000, f"{d.name}: terminou em {last['step']}"
    wall = json.load(open(d / "test_metrics.json"))["wall_s"]
    return float(last["val_mse"]), float(last["val_active_pct"]), wall


def main(runs, out):
    rows = []
    for est in VARIANTS:
        for t in TAUS:
            v = np.array([load(runs, est, t, s) for s in SEEDS])
            mse, act, wall = v[:, 0], v[:, 1], v[:, 2]
            rows.append({"estimator": est, "tau_mult": t, "n_seeds": len(mse),
                         "val_mse_mean": mse.mean(), "val_mse_std": mse.std(ddof=1),
                         "val_mse_median": float(np.median(mse)),
                         "val_mse_min": mse.min(), "val_mse_max": mse.max(),
                         "val_active_pct_mean": act.mean(),
                         "n_collapsed": int((act < COLLAPSE_PCT).sum()),
                         "train_seconds_mean": wall.mean()})  # fmt: skip
    choice = {}
    for est in VARIANTS:
        r = [x for x in rows if x["estimator"] == est]
        by_mean = sorted(r, key=lambda x: x["val_mse_mean"])
        by_med = sorted(r, key=lambda x: x["val_mse_median"])
        close = (by_mean[1]["val_mse_mean"] - by_mean[0]["val_mse_mean"]) / by_mean[0][
            "val_mse_mean"
        ] < 0.01
        choice[est] = (by_mean[0]["tau_mult"], by_med[0]["tau_mult"], close)
        for x in r:
            x["selected_by_mean"] = int(x["tau_mult"] == by_mean[0]["tau_mult"])
            x["selected_by_median"] = int(x["tau_mult"] == by_med[0]["tau_mult"])
    (Path(out) / "tables").mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "tables" / "tabA1_tau_5seeds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tex = ["\\begin{tabular}{llrrrr}", "\\toprule",
           "Variant & $\\tau$ multiplier & Val. MSE (mean $\\pm$ std) & Val. MSE (median) "
           "& Active (\\%) & Collapsed seeds \\\\", "\\midrule"]  # fmt: skip
    for x in rows:
        b = (lambda s: f"\\textbf{{{s}}}") if x["selected_by_mean"] else (lambda s: s)
        tex.append(" & ".join([VARIANTS[x["estimator"]], b(f"{x['tau_mult']:g}"),
                               b(f"${x['val_mse_mean']:.5f} \\pm {x['val_mse_std']:.5f}$"),
                               b(f"{x['val_mse_median']:.5f}"),
                               b(f"{x['val_active_pct_mean']:.1f}"),
                               b(f"{x['n_collapsed']} / {x['n_seeds']}")]) + " \\\\")  # fmt: skip
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    (Path(out) / "tables" / "tabA1_tau_5seeds.tex").write_text("\n".join(tex))
    for x in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in x.items()})
    for est, (m, md, close) in choice.items():
        print(f"ESCOLHA {est}: pela MEDIA tau_mult = {m:g} | pela MEDIANA tau_mult = {md:g}"
              + ("  (within 1% pela média)" if close else "")
              + ("" if m == md else "  <-- AS DUAS LEITURAS DIFEREM"))  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/exp2a_tau")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.runs, a.out)
