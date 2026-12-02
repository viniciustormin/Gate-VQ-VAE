"""Experimento 2a: escolha de tau. Gera results/tables/tabA1_tau.{csv,tex} de runs/exp2a_tau.

    uv run python scripts/tab_tau.py [--runs runs/exp2a_tau] [--out results]

EXPECTATIVA E CRITÉRIO (escritos ANTES de rodar; não retunar depois de ver o dado):
- Critério único: para cada variante (moe, moe_cb), escolher o tau_mult com o MENOR MSE DE VALIDAÇÃO
  no último passo (30.000). O teste NÃO é lido para a escolha (este script só lê metrics.csv, e
  test_metrics.json apenas para o tempo `wall_s`).
- Empate: se o 2º colocado ficar a menos de 1% (relativo) do 1º, o script marca "within 1%" mas
  a escolha continua sendo o argmin; mostro os dois valores.
- Expectativa (sem medida prévia em 30k passos; só o smoke de 300 passos, tau_mult = 1): tau muito
  pequeno deixa p quase one-hot e o gradiente do router quase some (em moe e moe_cb); tau muito
  grande deixa p quase uniforme e o gradiente fica ~ (2/tau)(g.e)(e - ebar) pequeno. Espero um ótimo
  intermediário, sem certeza de qual. Se o melhor for uma ponta da grade (0,1 ou 10), declarar que a
  grade não cercou o ótimo (não estendo a grade sem avisar).
- Seleção por validação com 1 seed: a escolha tem ruído de seed; declarar isso no paper.
"""

import argparse
import csv
import json
from pathlib import Path

VARIANTS = ["moe", "moe_cb"]
TAUS = [0.1, 1, 10]


def load(runs, est, tau):
    d = Path(runs) / f"{est}_K1024_tau{tau:g}_s0"
    last = list(csv.DictReader(open(d / "metrics.csv")))[-1]
    assert int(last["step"]) == 30000, f"{d.name}: terminou em {last['step']}, não em 30000"
    wall = json.load(open(d / "test_metrics.json")).get("wall_s")
    return float(last["val_mse"]), float(last["val_active_pct"]), wall


def main(runs, out):
    rows, chosen = [], {}
    for est in VARIANTS:
        res = {t: load(runs, est, t) for t in TAUS}
        ranked = sorted(TAUS, key=lambda t: res[t][0])
        best, second = ranked[0], ranked[1]
        close = (res[second][0] - res[best][0]) / res[best][0] < 0.01
        chosen[est] = (best, close, second)
        for t in TAUS:
            mse, act, wall = res[t]
            rows.append({"estimator": est, "tau_mult": t, "val_mse": mse, "val_active_pct": act,
                         "train_seconds": wall, "selected": int(t == best)})  # fmt: skip
    (Path(out) / "tables").mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "tables" / "tabA1_tau.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = {"moe": "C (MoE gate)", "moe_cb": "D (MoE gate, codebook path)"}
    tex = ["\\begin{tabular}{llrrr}", "\\toprule",
           "Variant & $\\tau$ multiplier & Val. MSE & Active codes (\\%) & Train time (s) \\\\",
           "\\midrule"]  # fmt: skip
    for r in rows:
        bold = (lambda s: f"\\textbf{{{s}}}") if r["selected"] else (lambda s: s)
        tex.append(" & ".join([names[r["estimator"]], bold(f"{r['tau_mult']:g}"),
                               bold(f"{r['val_mse']:.5f}"), bold(f"{r['val_active_pct']:.1f}"),
                               bold(f"{r['train_seconds']:.0f}")]) + " \\\\")  # fmt: skip
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    (Path(out) / "tables" / "tabA1_tau.tex").write_text("\n".join(tex))
    for r in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    for est, (best, close, second) in chosen.items():
        print(
            f"ESCOLHA {est}: tau_mult = {best:g}"
            + (f"  (within 1% de tau_mult = {second:g})" if close else "")
        )
    walls = [r["train_seconds"] for r in rows if r["train_seconds"]]
    print(f"tempo médio por execução (paralelas na mesma GPU): {sum(walls) / len(walls):.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/exp2a_tau")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.runs, a.out)
