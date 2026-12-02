"""Experimentos 4 a 9 (robustez do trabalho). Análises em results/tables e results/figures.

    uv run python scripts/aggregate_extra.py {exp4,...,exp9,all} [--runs runs] [--out results]

PRÉ-REGISTRO (escrito e commitado ANTES de rodar qualquer execução dos exps 4 a 9; os critérios
abaixo
não mudam depois de ver o dado; as funções de análise são implementadas depois, sem alterá-los).
Motivo: o plano original deixou três ameaças à conclusão do exp. 2 e 3: baselines sem
reinicialização de
códigos mortos, tau escolhido em K = 1024 e reutilizado, e ruído de execução na GPU (a mesma seed
deu
resultados diferentes). Tudo com K = 1024 ou 4096, tau_mult = 1 (salvo exp. 6), 30.000 passos (salvo
exp. 9), seeds indicadas. "Intervalos sem sobreposição" = [mín, máx] das seeds de cada grupo.

EXP 4 (reinicialização de mortos). A, B e D com dead_reset_every = 500: códigos sem nenhum uso nos
últimos 500 passos recebem saídas do encoder do batch atual; o estado do Adam dessas linhas é
zerado; nunca
no último passo. Valor 500 fixado antes (sem varredura). 3 variantes x K em {1024, 4096} x seeds 0
a 4.
- Pergunta: a vantagem de utilização do D (sem reset, exp. 2 e 3) sobrevive a baselines com reset?
- Expectativa: A e B com reset sobem muito a utilização (o smoke de 200 passos mostrou 74% e 86%
  contra
  85% do D) e a vantagem do D em utilização some ou encolhe bastante; o MSE de A e B deve melhorar
ou ficar
  igual. Chance de a vantagem do D em utilização persistir: baixa a moderada (palpite, NÃO medido).
- Critério (por K): a vantagem em utilização do D PERSISTE se a média de códigos ativos do D (sem
  reset)
  superar as de A+reset e B+reset em >= 5 pontos percentuais e os intervalos não se sobrepuserem; a
  vantagem em MSE persiste se o MSE médio do D for menor que o de A+reset e B+reset com intervalos
sem
  sobreposição. Caso contrário "não persiste". Também reporto D+reset vs A+reset e o efeito do
reset em
  cada variante (com vs sem). Se A ou B com reset empatarem ou vencerem o D, o paper reporta isso.

EXP 5 (fatorial do gradiente). Células: encoder STE + codebook por perda (A); encoder gate +
codebook por
perda (moe_enc, novo); encoder STE + codebook por gate (D); encoder gate + codebook por gate (C);
mais
moe_cb_cl (D com a perda de codebook do A). moe_enc e moe_cb_cl x K em {1024, 4096} x seeds 0 a 4;
A, C, D
vêm dos exps 2 e 3.
- Pergunta secundária do plano: o efeito vem do gradiente no encoder ou no codebook?
- Expectativa: o gate no CODEBOOK explica a utilização (D e C acima de A e moe_enc em códigos
  ativos); o
  gate no ENCODER piora o MSE (C e moe_enc piores que A e D). moe_cb_cl: sem expectativa firme
(talvez
  reduza o erro de quantização do D).
- Critério: efeito principal do gate no codebook = média(D, C) - média(A, moe_enc); do gate no
  encoder =
  média(C, moe_enc) - média(A, D); interação = (C - moe_enc) - (D - A); para códigos ativos e MSE,
por K.
  Intervalo de confiança de 95% por bootstrap (10.000 reamostragens das seeds de cada célula,
semente 0).
  Um efeito é "sustentado" só se o IC excluir 0 nos dois K.

EXP 6 (tau por K e grade fina). moe e moe_cb com tau_mult em {0,3, 3} x K em {256, 1024, 4096} x
seeds
0 a 2; juntam-se tau_mult = 1 (seeds 0 a 2 dos exps 2 e 3) e, em K = 1024, {0,1, 10} (exp. 2a).
- Critério: por (variante, K), o melhor tau_mult = menor MÉDIA do MSE de validação no último passo
  (3
  seeds). "Reajustar tau importa" se o melhor for diferente de 1 e o MSE de validação cair >= 5% em
  relação a tau_mult = 1 nas mesmas seeds. Os resultados principais seguem com tau_mult = 1; esta
tabela
  é análise de sensibilidade e não substitui nada sem decisão do Vinícius.
- Expectativa: tau_mult = 1 dentro de 5% do melhor para o D em todos os K; C talvez melhore em K =
  256.

EXP 7 (ruído da GPU). ste, moe e moe_cb, K = 1024, seed 0, repetida 5 vezes (rep 0 a 4).
- Reporta, por variante, o desvio padrão (ddof = 1) entre as repetições de cada métrica e a razão
  desvio-entre-repetições / desvio-entre-seeds (exp2_main, seeds 0 a 4). "Ruído de execução
comparável ao
  de seed" se a razão for >= 0,5; senão "menor". Conta colapsos (< 1% de códigos ativos) de moe.
- Expectativa: razão >= 0,5 para MSE e ativos (a GPU não é determinística); colapsos de moe raros.

EXP 8 (mais seeds). Seeds 5 a 9 das 4 variantes em K = 1024 e 4096; juntas às seeds 0 a 4
(exp2_main e
exp3_K) dão n = 10 por grupo. Pares: C vs A, D vs A, D vs B, C vs D; métricas: MSE de teste, % de
códigos
ativos, perplexidade; K em {1024, 4096}: 24 testes.
- Teste primário: Welch (equal_var = False); secundário: Mann-Whitney U bilateral; IC 95%
  bootstrap da
  diferença de médias (10.000 reamostragens, semente 0). Correção de Holm sobre os 24 testes de cada
  família (Welch; Mann-Whitney), além dos p-valores sem correção. Resultado "significativo" = p
ajustado
  por Holm < 0,05 nos DOIS testes. Taxa de colapso de moe (< 1% ativos) em todas as execuções com
K = 1024
  e tau_mult = 1 (exp2_main seeds 0 a 9 e a repetição do exp2a_tau).
- Expectativa: as conclusões sobre D (mais ativos, MSE pior em K = 1024; melhor em K = 4096) se
  mantêm;
  C pior que A no MSE passa a ser significativo.

EXP 9 (treino longo). ste e moe_cb x K em {1024, 4096} x 100.000 passos x seeds 0 a 2.
- Critério: a diferença de MSE de teste D vs A "fecha" se |média(D) - média(A)| / média(A) < 5% no
  treino longo (nesse K); senão "persiste". Comparo também com os 30.000 passos das mesmas seeds.
- Expectativa: A melhora pouco; D melhora mais; a diferença em K = 1024 encolhe mas não fecha
  (palpite).

Tudo que sair contra a expectativa é reportado como saiu.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

EST = ["ste", "ste_ema", "moe", "moe_cb"]
LET = {"ste": "A", "ste_ema": "B", "moe": "C", "moe_cb": "D", "moe_enc": "E", "moe_cb_cl": "F"}
METRICS = ["mse", "active_pct", "perplexity"]
NBOOT, COLLAPSE = 10_000, 1.0


def tmj(runs, exp, name):
    return json.load(open(Path(runs) / exp / name / "test_metrics.json"))


def main_dir(est, k, s, tau=1):
    """Onde moram as execuções principais (tau_mult 1) de cada K e seed."""
    if s >= 5:
        return "exp8_seeds", f"{est}_K{k}_tau{tau}_s{s}"
    return ("exp2_main" if k == 1024 else "exp3_K"), f"{est}_K{k}_tau{tau}_s{s}"


def vals(runs, est, k, seeds, metrics=METRICS + ["quant_error"]):
    tms = [tmj(runs, *main_dir(est, k, s)) for s in seeds]
    return {m: np.array([t[m] for t in tms], dtype=float) for m in metrics}


def summary(x):
    return {"mean": x.mean(), "std": x.std(ddof=1), "min": x.min(), "max": x.max()}


def rule(a, b, higher_is_better_words=("higher", "lower"), min_diff=0.0, lower=False):
    """Regra do pré-registro: 'primeiro' ganha só se as médias diferem >= min_diff e os intervalos
    [mín, máx] não se sobrepõem. lower=True: ganha quem tem o MENOR valor (MSE)."""
    d = a.mean() - b.mean()
    if lower:
        if a.max() < b.min() and -d >= min_diff:
            return "first lower"
        if b.max() < a.min() and d >= min_diff:
            return "second lower"
    else:
        if a.min() > b.max() and d >= min_diff:
            return "first higher"
        if b.min() > a.max() and -d >= min_diff:
            return "second higher"
    return "no distinction"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table_rows(groups, extra=None):
    rows = []
    for key, v in groups.items():
        r = {**(extra or {}), **dict(zip(("group", "K"), key, strict=False))}
        r["n"] = len(v["mse"])
        for m, x in v.items():
            for k2, val in summary(x).items():
                r[f"{m}_{k2}"] = val
        rows.append(r)
    return rows


# ---------------------------------------------------------------- exp4
def exp4(runs, out):
    seeds, rows, dec = range(5), [], []
    for k in (1024, 4096):
        g = {}
        for est in ("ste", "ste_ema", "moe_cb"):
            g[(est, "no reset")] = vals(runs, est, k, seeds)
            tms = [tmj(runs, "exp4_reset", f"{est}_K{k}_tau1_s{s}") for s in seeds]
            g[(est, "reset")] = {
                m: np.array([t[m] for t in tms], dtype=float) for m in METRICS + ["quant_error"]
            }
        for (est, mode), v in g.items():
            r = {"K": k, "variant": LET[est], "reset": mode, "n": len(v["mse"])}
            for m, x in v.items():
                for k2, val in summary(x).items():
                    r[f"{m}_{k2}"] = val
            r["n_collapsed"] = int((v["active_pct"] < COLLAPSE).sum())
            rows.append(r)
        d0, a1, b1, d1 = (
            g[("moe_cb", "no reset")],
            g[("ste", "reset")],
            g[("ste_ema", "reset")],
            g[("moe_cb", "reset")],
        )
        util = all(
            rule(d0["active_pct"], x["active_pct"], min_diff=5.0) == "first higher"
            for x in (a1, b1)
        )
        mse = all(rule(d0["mse"], x["mse"], lower=True) == "first lower" for x in (a1, b1))
        dec.append(
            {
                "K": k,
                "comparison": "D (no reset) vs A+reset and B+reset",
                "utilization_advantage_persists": util,
                "mse_advantage_persists": mse,
            }
        )
        for name, x, y in [
            ("D+reset vs A+reset", d1, a1),
            ("D+reset vs B+reset", d1, b1),
            ("D+reset vs D (no reset)", d1, d0),
        ]:
            dec.append(
                {
                    "K": k,
                    "comparison": name,
                    "active_pct": rule(x["active_pct"], y["active_pct"], min_diff=5.0),
                    "mse": rule(x["mse"], y["mse"], lower=True),
                }
            )
        for est in ("ste", "ste_ema", "moe_cb"):
            dec.append(
                {
                    "K": k,
                    "comparison": f"effect of reset on {LET[est]}",
                    "active_pct": rule(
                        g[(est, "reset")]["active_pct"],
                        g[(est, "no reset")]["active_pct"],
                        min_diff=5.0,
                    ),
                    "mse": rule(g[(est, "reset")]["mse"], g[(est, "no reset")]["mse"], lower=True),
                }
            )
    write_csv(Path(out) / "tables" / "exp4_reset.csv", rows)
    cols = [
        "K",
        "comparison",
        "utilization_advantage_persists",
        "mse_advantage_persists",
        "active_pct",
        "mse",
    ]
    dec = [{c: d.get(c, "") for c in cols} for d in dec]
    write_csv(Path(out) / "tables" / "exp4_reset_decisions.csv", dec)
    return rows, dec


# ---------------------------------------------------------------- exp5
def bootstrap_effect(cells, fn, rng):
    """cells: {nome: array de seeds}; fn(médias) -> efeito; IC 95% percentil reamostrando seeds."""
    est = fn({k: v.mean() for k, v in cells.items()})
    boots = [fn({k: rng.choice(v, len(v)).mean() for k, v in cells.items()}) for _ in range(NBOOT)]
    return est, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def exp5(runs, out):
    rng, seeds, rows, cells_rows = np.random.default_rng(0), range(5), [], []
    sup = {}
    for k in (1024, 4096):
        c = {n: vals(runs, e, k, seeds) for n, e in (("A", "ste"), ("C", "moe"), ("D", "moe_cb"))}
        for n, e in (("E", "moe_enc"), ("F", "moe_cb_cl")):
            tms = [tmj(runs, "exp5_factorial", f"{e}_K{k}_tau1_s{s}") for s in seeds]
            c[n] = {
                m: np.array([t[m] for t in tms], dtype=float) for m in METRICS + ["quant_error"]
            }
        for n, v in c.items():
            r = {
                "K": k,
                "cell": n,
                "estimator": {
                    "A": "ste",
                    "C": "moe",
                    "D": "moe_cb",
                    "E": "moe_enc",
                    "F": "moe_cb_cl",
                }[n],
            }
            for m, x in v.items():
                for k2, val in summary(x).items():
                    r[f"{m}_{k2}"] = val
            cells_rows.append(r)
        eff = {
            "codebook gate (mean(D,C) - mean(A,E))": lambda m: (
                (m["D"] + m["C"]) / 2 - (m["A"] + m["E"]) / 2
            ),
            "encoder gate (mean(C,E) - mean(A,D))": lambda m: (
                (m["C"] + m["E"]) / 2 - (m["A"] + m["D"]) / 2
            ),
            "interaction ((C - E) - (D - A))": lambda m: (m["C"] - m["E"]) - (m["D"] - m["A"]),
        }
        for metric in ("active_pct", "mse"):
            for name, fn in eff.items():
                e, lo, hi = bootstrap_effect({n: c[n][metric] for n in "ACDE"}, fn, rng)
                excl = bool(lo > 0 or hi < 0)
                sup.setdefault((metric, name), []).append(excl)
                rows.append(
                    {
                        "K": k,
                        "metric": metric,
                        "effect": name,
                        "estimate": e,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "ci_excludes_0": excl,
                    }
                )
    for r in rows:
        r["supported_at_both_K"] = all(sup[(r["metric"], r["effect"])])
    write_csv(Path(out) / "tables" / "exp5_effects.csv", rows)
    write_csv(Path(out) / "tables" / "exp5_cells.csv", cells_rows)
    return rows, cells_rows


# ---------------------------------------------------------------- exp6
def last_val(path):
    return float(list(csv.DictReader(open(path / "metrics.csv")))[-1]["val_mse"]), float(
        list(csv.DictReader(open(path / "metrics.csv")))[-1]["val_active_pct"]
    )


def tau_dir(runs, est, k, tau, s):
    if tau in (0.3, 3):
        return Path(runs) / "exp6_tau" / f"{est}_K{k}_tau{tau:g}_s{s}"
    if k == 1024 and tau in (0.1, 10):
        return Path(runs) / "exp2a_tau" / f"{est}_K{k}_tau{tau:g}_s{s}"
    return Path(runs) / Path(*main_dir(est, k, s, tau=f"{tau:g}"))


def exp6(runs, out):
    rows, dec = [], []
    for est in ("moe", "moe_cb"):
        for k in (256, 1024, 4096):
            taus = [0.1, 0.3, 1, 3, 10] if k == 1024 else [0.3, 1, 3]
            res = {}
            for t in taus:
                v = np.array([last_val(tau_dir(runs, est, k, t, s)) for s in range(3)])
                res[t] = v
                rows.append(
                    {
                        "variant": LET[est],
                        "K": k,
                        "tau_mult": t,
                        "n": 3,
                        "val_mse_mean": v[:, 0].mean(),
                        "val_mse_std": v[:, 0].std(ddof=1),
                        "val_active_pct_mean": v[:, 1].mean(),
                    }
                )
            best = min(res, key=lambda t: res[t][:, 0].mean())
            gain = (res[1][:, 0].mean() - res[best][:, 0].mean()) / res[1][:, 0].mean()
            dec.append(
                {
                    "variant": LET[est],
                    "K": k,
                    "best_tau_mult": best,
                    "rel_gain_vs_tau1": gain,
                    "retuning_matters": bool(best != 1 and gain >= 0.05),
                }
            )
    write_csv(Path(out) / "tables" / "exp6_tau.csv", rows)
    write_csv(Path(out) / "tables" / "exp6_tau_decisions.csv", dec)
    return rows, dec


# ---------------------------------------------------------------- exp7
def exp7(runs, out):
    rows = []
    for est in ("ste", "moe", "moe_cb"):
        reps = [
            tmj(runs, "exp7_noise", f"{est}_K1024_tau1_s0" + (f"_r{i}" if i else ""))
            for i in range(5)
        ]
        seeds = vals(runs, est, 1024, range(5))
        for m in METRICS:
            xr = np.array([t[m] for t in reps], dtype=float)
            sr, ss = xr.std(ddof=1), seeds[m].std(ddof=1)
            rows.append(
                {
                    "variant": LET[est],
                    "metric": m,
                    "std_across_reps": sr,
                    "std_across_seeds": ss,
                    "ratio": sr / ss if ss > 0 else float("nan"),
                    "comparable_to_seed_noise": bool(ss > 0 and sr / ss >= 0.5),
                    "n_collapsed_reps": int(sum(t["active_pct"] < COLLAPSE for t in reps)),
                }
            )
    write_csv(Path(out) / "tables" / "exp7_noise.csv", rows)
    return rows


# ---------------------------------------------------------------- exp8
def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for rank, idx in enumerate(order):
        run = max(run, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def exp8(runs, out):
    rng, rows = np.random.default_rng(0), []
    pairs = [("moe", "ste"), ("moe_cb", "ste"), ("moe_cb", "ste_ema"), ("moe", "moe_cb")]
    for k in (1024, 4096):
        g = {e: vals(runs, e, k, range(10)) for e in EST}
        for a, b in pairs:
            for m in METRICS:
                xa, xb = g[a][m], g[b][m]
                boots = [
                    rng.choice(xa, 10).mean() - rng.choice(xb, 10).mean() for _ in range(NBOOT)
                ]
                rows.append(
                    {
                        "K": k,
                        "comparison": f"{LET[a]} vs {LET[b]}",
                        "metric": m,
                        "n_each": 10,
                        "mean_diff": xa.mean() - xb.mean(),
                        "ci95_lo": np.percentile(boots, 2.5),
                        "ci95_hi": np.percentile(boots, 97.5),
                        "p_welch": stats.ttest_ind(xa, xb, equal_var=False).pvalue,
                        "p_mwu": stats.mannwhitneyu(xa, xb, alternative="two-sided").pvalue,
                    }
                )
    for key in ("p_welch", "p_mwu"):
        for r, adj in zip(rows, holm([r[key] for r in rows]), strict=True):
            r[key + "_holm"] = adj
    for r in rows:
        r["significant_both_holm<0.05"] = bool(r["p_welch_holm"] < 0.05 and r["p_mwu_holm"] < 0.05)
    write_csv(Path(out) / "tables" / "exp8_tests.csv", rows)
    # taxa de colapso de moe em K = 1024, tau_mult 1
    parts = {
        "exp2_main seeds 0-4": [tmj(runs, "exp2_main", f"moe_K1024_tau1_s{s}") for s in range(5)],
        "exp8_seeds seeds 5-9": [
            tmj(runs, "exp8_seeds", f"moe_K1024_tau1_s{s}") for s in range(5, 10)
        ],
        "exp2a_tau repetition seeds 0-4": [
            tmj(runs, "exp2a_tau", f"moe_K1024_tau1_s{s}") for s in range(5)
        ],
    }
    crow = [
        {"round": n, "n_runs": len(v), "n_collapsed": sum(t["active_pct"] < COLLAPSE for t in v)}
        for n, v in parts.items()
    ]
    crow.append(
        {
            "round": "all",
            "n_runs": sum(r["n_runs"] for r in crow),
            "n_collapsed": sum(r["n_collapsed"] for r in crow),
        }
    )
    write_csv(Path(out) / "tables" / "exp8_collapse.csv", crow)
    return rows, crow


# ---------------------------------------------------------------- exp9
def exp9(runs, out):
    rows, dec = [], []
    for k in (1024, 4096):
        mse = {}
        for est in ("ste", "moe_cb"):
            for steps in (100000, 30000):
                if steps == 100000:
                    tms = [tmj(runs, "exp9_long", f"{est}_K{k}_tau1_s{s}") for s in range(3)]
                else:
                    tms = [tmj(runs, *main_dir(est, k, s)) for s in range(3)]
                v = {m: np.array([t[m] for t in tms], dtype=float) for m in METRICS}
                mse[(est, steps)] = v["mse"].mean()
                r = {"K": k, "variant": LET[est], "steps": steps, "n": 3}
                for m, x in v.items():
                    r[f"{m}_mean"], r[f"{m}_std"] = x.mean(), x.std(ddof=1)
                rows.append(r)
        for steps in (100000, 30000):
            a, d = mse[("ste", steps)], mse[("moe_cb", steps)]
            dec.append(
                {
                    "K": k,
                    "steps": steps,
                    "mse_A": a,
                    "mse_D": d,
                    "rel_gap_D_vs_A": (d - a) / a,
                    "gap_closes": bool(abs(d - a) / a < 0.05),
                }
            )
    write_csv(Path(out) / "tables" / "exp9_long.csv", rows)
    write_csv(Path(out) / "tables" / "exp9_long_decisions.csv", dec)
    return rows, dec


FUNCS = {"exp4": exp4, "exp5": exp5, "exp6": exp6, "exp7": exp7, "exp8": exp8, "exp9": exp9}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=[*FUNCS, "all"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    for name in FUNCS if a.which == "all" else [a.which]:
        FUNCS[name](a.runs, a.out)
        print(f"{name}: ok")
