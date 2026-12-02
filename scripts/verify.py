"""Conferência independente (Fase 7): execuções faltando/com erro e números das tabelas.

    uv run python scripts/verify.py [--runs runs] [--results results] [--regen]

1) Enumera as 102 execuções esperadas e confere cada uma: pasta, config.yaml coerente com o nome,
   metrics.csv terminando no último passo, test_metrics.json sem NaN. Lista o que faltar ou falhar.
2) Recalcula, por um caminho SEPARADO do aggregate.py (só json/csv/numpy/scipy), as médias, desvios,
   p-valores de Welch e escolhas de tau, e compara com results/ (tolerância relativa 1e-9).
3) Com --regen, roda `aggregate.py all` do zero numa pasta temporária e compara todos os CSV/TEX
   com os de results/ (PDFs não: carregam data de criação).
Sai com código 1 se algo não bater.
"""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

EST = ["ste", "ste_ema", "moe", "moe_cb"]
LET = dict(zip(EST, "ABCD", strict=True))
problems = []


def bad(msg):
    problems.append(msg)
    print("  PROBLEMA:", msg)


def expected(runs):
    """{experimento: (passos, [pastas esperadas])} conforme o plano (e os desvios declarados)."""
    exp = {"exp1_toy": (5000, [f"{e}_K16_tau1_s{s}" for e in EST for s in range(3)])}
    exp["exp2a_tau"] = (30000, [f"{e}_K1024_tau{t}_s{s}" for e in ("moe", "moe_cb")
                                for t in ("0.1", "1", "10") for s in range(5)])  # fmt: skip
    exp["exp2_main"] = (30000, [f"{e}_K1024_tau1_s{s}" for e in EST for s in range(5)])
    exp["exp3_K"] = (30000, [f"{e}_K{k}_tau1_s{s}" for e in EST for k in (256, 4096)
                             for s in range(5)])  # fmt: skip
    return exp


def check_runs(runs):
    commits, n = {}, 0
    for name, (steps, dirs) in expected(runs).items():
        print(f"{name}: {len(dirs)} execuções esperadas")
        for d in dirs:
            p = Path(runs) / name / d
            n += 1
            if not (p / "test_metrics.json").exists():
                bad(f"{name}/{d}: sem test_metrics.json (não concluída ou não copiada)")
                continue
            try:
                cfg = yaml.safe_load(open(p / "config.yaml"))
                hist = list(csv.DictReader(open(p / "metrics.csv")))
                tm = json.load(open(p / "test_metrics.json"))
            except (OSError, ValueError) as e:
                bad(f"{name}/{d}: arquivo ilegível ({e})")
                continue
            want = f"{cfg['estimator']}_K{cfg['K']}_tau{cfg['tau_mult']:g}_s{cfg['seed']}"
            if want != d or cfg["experiment"] != name:
                bad(f"{name}/{d}: config.yaml diz {cfg['experiment']}/{want}")
            if int(hist[-1]["step"]) != steps or tm["steps"] != steps or cfg["steps"] != steps:
                bad(f"{name}/{d}: não terminou em {steps} passos")
            nums = [v for v in tm.values() if isinstance(v, (int, float))]
            if any(not np.isfinite(v) for v in nums):
                bad(f"{name}/{d}: NaN/inf em test_metrics.json")
            commits.setdefault(tm["commit"][:7], []).append(f"{name}/{d}")
    print(f"{n} execuções conferidas; commits distintos: "
          + ", ".join(f"{c} ({len(v)})" for c, v in sorted(commits.items())))  # fmt: skip


def tm(runs, exp, d):
    return json.load(open(Path(runs) / exp / d / "test_metrics.json"))


def close(a, b, what):
    if not np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12):
        bad(f"{what}: tabela {float(a):.10g} != recalculado {float(b):.10g}")


def rows(path):
    return list(csv.DictReader(open(path)))


def check_numbers(runs, res):
    t = Path(res) / "tables"

    def g(est, s, key):  # K = 1024 vem do exp2_main
        return tm(runs, "exp2_main", f"{est}_K1024_tau1_s{s}")[key]

    # tab1_main
    for r in rows(t / "tab1_main.csv"):
        for key in ("mse", "psnr", "active_pct", "perplexity", "quant_error"):
            x = np.array([g(r["estimator"], s, key) for s in range(5)])
            close(r[f"{key}_mean"], x.mean(), f"tab1_main {r['estimator']} {key} média")
            close(r[f"{key}_std"], x.std(ddof=1), f"tab1_main {r['estimator']} {key} desvio")
    # tab1_tests (Welch)
    names = {"Test MSE": "mse", "Active codes (%)": "active_pct", "Perplexity": "perplexity"}
    for r in rows(t / "tab1_tests.csv"):
        a, b = (
            next(e for e in EST if LET[e] == c) for c in (r["comparison"][0], r["comparison"][-1])
        )
        key = names[r["metric"]]
        xa = [g(a, s, key) for s in range(5)]
        xb = [g(b, s, key) for s in range(5)]
        close(
            r["p"],
            stats.ttest_ind(xa, xb, equal_var=False).pvalue,
            f"Welch {r['comparison']} {key}",
        )
    # exp3_K
    for r in rows(t / "exp3_K.csv"):
        est, k = r["estimator"], int(r["K"])
        exp = "exp2_main" if k == 1024 else "exp3_K"
        for key in ("mse", "active_pct", "perplexity"):
            x = np.array([tm(runs, exp, f"{est}_K{k}_tau1_s{s}")[key] for s in range(5)])
            close(r[f"{key}_mean"], x.mean(), f"exp3_K {est} K={k} {key} média")
            close(r[f"{key}_std"], x.std(ddof=1), f"exp3_K {est} K={k} {key} desvio")
    # exp1_toy
    for r in rows(t / "exp1_toy.csv"):
        ms = [tm(runs, "exp1_toy", f"{r['estimator']}_K16_tau1_s{s}") for s in range(3)]
        close(r["test_mse_mean"], np.mean([m["mse"] for m in ms]), f"exp1_toy {r['estimator']} mse")
        close(r["active_codes_mean"], np.mean([round(m["active_pct"] / 100 * 16) for m in ms]),
              f"exp1_toy {r['estimator']} ativos")  # fmt: skip

    # tau: escolha pela rodada 1 (1 seed) e pela rodada 2 (média e mediana de 5 seeds)
    def val(est, tau, s):
        return float(
            list(
                csv.DictReader(
                    open(Path(runs) / "exp2a_tau" / f"{est}_K1024_tau{tau}_s{s}" / "metrics.csv")
                )
            )[-1]["val_mse"]
        )

    for r in rows(t / "tabA1_tau.csv"):
        close(
            r["val_mse"],
            val(r["estimator"], r["tau_mult"], 0),
            f"tabA1_tau {r['estimator']} {r['tau_mult']}",
        )
    for r in rows(t / "tabA1_tau_5seeds.csv"):
        x = np.array([val(r["estimator"], r["tau_mult"], s) for s in range(5)])
        close(
            r["val_mse_mean"], x.mean(), f"tabA1_tau_5seeds {r['estimator']} {r['tau_mult']} média"
        )
        close(
            r["val_mse_median"],
            np.median(x),
            f"tabA1_tau_5seeds {r['estimator']} {r['tau_mult']} mediana",
        )
    for est in ("moe", "moe_cb"):
        for fname, key in (("tabA1_tau.csv", "val_mse"), ("tabA1_tau_5seeds.csv", "val_mse_mean")):
            rs = [r for r in rows(t / fname) if r["estimator"] == est]
            best = min(rs, key=lambda r: float(r[key]))["tau_mult"]
            sel = [
                r["tau_mult"]
                for r in rs
                if r.get("selected") == "1" or r.get("selected_by_mean") == "1"
            ]
            if sel != [best]:
                bad(f"{fname} {est}: selecionado {sel} != argmin {best}")
    print("números das tabelas recalculados por caminho independente")


def regen(runs, res):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(Path(__file__).parent / "aggregate.py"), "all",
                        "--runs", runs, "--out", tmp], check=True)  # fmt: skip
        n = 0
        for f in sorted((Path(tmp) / "tables").glob("*")):
            ref = Path(res) / "tables" / f.name
            if not ref.exists():
                bad(f"regenerado {f.name} não existe em results/tables")
            elif f.read_text() != ref.read_text():
                bad(f"{f.name}: regenerado do zero difere do commitado")
            n += 1
        for f in sorted((Path(tmp) / "figures").glob("*.pdf")):
            if not (Path(res) / "figures" / f.name).exists():
                bad(f"figura {f.name} regenerada não existe em results/figures")
        print(f"{n} tabelas regeneradas do zero e comparadas byte a byte com results/tables")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--regen", action="store_true")
    a = ap.parse_args()
    check_runs(a.runs)
    try:
        check_numbers(a.runs, a.results)
    except (OSError, ValueError, KeyError) as e:  # execução faltando/corrompida: já listada acima
        bad(f"não foi possível recalcular os números das tabelas: {type(e).__name__}: {e}")
    if a.regen:
        regen(a.runs, a.results)
    print("\nRESULTADO:", "TUDO CONFERE" if not problems else f"{len(problems)} PROBLEMA(S)")
    sys.exit(1 if problems else 0)
