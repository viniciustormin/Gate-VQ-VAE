"""Experimentos 10 e 11 (os dois testes em aberto depois dos exps 4 a 9).

    uv run python scripts/aggregate_extra2.py {exp10,exp11,all} [--runs runs] [--out results]

PRÉ-REGISTRO (escrito e commitado ANTES de rodar qualquer execução dos exps 10 e 11; não muda
depois).
Os dois rodam no sauron (GPU B200 MIG, CUDA), num dispositivo diferente do exp. 4 (H100) e do exp. 9
(Mac/MPS); por isso cada comparação é feita DENTRO do próprio experimento, no mesmo dispositivo.

EXP 10 (o gate agrega algo por cima da reinicialização?). moe_cb_cl (D + perda de codebook, a melhor
variante com gate no exp. 5) e A (ste), AMBOS com dead_reset_every = 500, K em {1024, 4096}, seeds
0 a 4,
30.000 passos, tau_mult = 1.
- Critério (por K): o gate "agrega" se o MSE de teste de moe_cb_cl+reset for MENOR que o de
  A+reset com intervalos [mín, máx] das 5 seeds sem sobreposição. Como a reinicialização satura a
  utilização perto de 100%, códigos ativos só contam como perda: moe_cb_cl+reset "perde
  utilização" se ficar >= 5 pontos abaixo de A+reset com intervalos sem sobreposição. Reporto
  também a perplexidade (mesma regra, maior é melhor) e A+reset deste dispositivo contra A+reset
  do exp. 4 (H100), só como replicação descritiva.
- Expectativa: o gate NÃO agrega em K = 1024 (no exp. 5, sem reset, moe_cb_cl ficou bem atrás de
  A+reset); em K = 4096 também espero A+reset melhor no MSE (0,00239 contra 0,00270 sem reset),
  com menos certeza.

EXP 11 (o colapso tardio do D é do MPS?). moe_cb (D) e ste (A), K = 1024, 100.000 passos, seeds 0
a 2,
avaliação a cada 2.000 passos, em CUDA.
- Degradação tardia numa execução = MSE de validação no fim >= 1,15 x o menor MSE de validação ao
  longo do treino. "Colapso tardio do D confirmado em CUDA" se >= 2 das 3 seeds do D degradarem.
  Reporto também a razão (códigos ativos no fim) / (máximo ao longo do treino) e as mesmas medidas
  para A, que serve de controle (espera-se que A não degrade).
- Expectativa: confirmado (no Mac as curvas do D coincidiram com a H100 até 30 mil passos e
  degradaram depois de ~60 mil); A não degrada.

Tudo que sair contra a expectativa é reportado como saiu.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRICS = ["mse", "active_pct", "perplexity"]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tms(runs, exp, est, k, seeds):
    out = [
        json.load(open(Path(runs) / exp / f"{est}_K{k}_tau1_s{s}" / "test_metrics.json"))
        for s in seeds
    ]
    return {m: np.array([t[m] for t in out], dtype=float) for m in METRICS}


def wins(a, b, lower):
    """a vence b só com intervalos [mín, máx] sem sobreposição."""
    return bool(a.max() < b.min()) if lower else bool(a.min() > b.max())


def exp10(runs, out):
    rows, dec = [], []
    for k in (1024, 4096):
        f = tms(runs, "exp10_reset_cl", "moe_cb_cl", k, range(5))
        a = tms(runs, "exp10_reset_cl", "ste", k, range(5))
        a_h100 = tms(runs, "exp4_reset", "ste", k, range(5))
        for name, v in (
            ("moe_cb_cl+reset (sauron)", f),
            ("A+reset (sauron)", a),
            ("A+reset (H100, exp4)", a_h100),
        ):
            r = {"K": k, "group": name, "n": 5}
            for m, x in v.items():
                r[f"{m}_mean"], r[f"{m}_std"] = x.mean(), x.std(ddof=1)
                r[f"{m}_min"], r[f"{m}_max"] = x.min(), x.max()
            rows.append(r)
        lose_util = wins(a["active_pct"], f["active_pct"], lower=False) and (
            a["active_pct"].mean() - f["active_pct"].mean() >= 5.0
        )
        dec.append(
            {
                "K": k,
                "gate_adds_value_mse": wins(f["mse"], a["mse"], lower=True),
                "A_reset_better_mse": wins(a["mse"], f["mse"], lower=True),
                "gate_loses_utilization": lose_util,
                "gate_higher_perplexity": wins(f["perplexity"], a["perplexity"], lower=False),
                "A_reset_higher_perplexity": wins(a["perplexity"], f["perplexity"], lower=False),
            }
        )
    write_csv(Path(out) / "tables" / "exp10_reset_cl.csv", rows)
    write_csv(Path(out) / "tables" / "exp10_reset_cl_decisions.csv", dec)
    return rows, dec


def degradation(metrics_csv):
    h = list(csv.DictReader(open(metrics_csv)))
    mse = np.array([float(r["val_mse"]) for r in h])
    act = np.array([float(r["val_active_pct"]) for r in h])
    return {
        "final_val_mse": mse[-1],
        "min_val_mse": mse.min(),
        "step_of_min": int(h[int(mse.argmin())]["step"]),
        "mse_ratio_final_over_min": mse[-1] / mse.min(),
        "final_val_active": act[-1],
        "max_val_active": act.max(),
        "active_ratio_final_over_max": act[-1] / act.max() if act.max() > 0 else float("nan"),
        "degraded": bool(mse[-1] >= 1.15 * mse.min()),
    }


def exp11(runs, out):
    rows = []
    for est, letter in (("moe_cb", "D"), ("ste", "A")):
        for s in range(3):
            d = Path(runs) / "exp11_long_cuda" / f"{est}_K1024_tau1_s{s}"
            rows.append({"variant": letter, "seed": s, **degradation(d / "metrics.csv")})
    n_deg = sum(r["degraded"] for r in rows if r["variant"] == "D")
    dec = [
        {
            "D_seeds_degraded": n_deg,
            "of": 3,
            "late_collapse_confirmed_in_cuda": n_deg >= 2,
            "A_seeds_degraded": sum(r["degraded"] for r in rows if r["variant"] == "A"),
        }
    ]
    write_csv(Path(out) / "tables" / "exp11_long_cuda.csv", rows)
    write_csv(Path(out) / "tables" / "exp11_long_cuda_decisions.csv", dec)
    return rows, dec


FUNCS = {"exp10": exp10, "exp11": exp11}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=[*FUNCS, "all"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    for name in FUNCS if a.which == "all" else [a.which]:
        FUNCS[name](a.runs, a.out)
        print(f"{name}: ok")
