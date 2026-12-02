"""Treino de uma execução.

  uv run python -m gatevq.train --config <yaml> [--override k=v ...] [--resume] [--device cpu]

Saída: runs/<experimento>/<estimator>_K<K>_tau<tau_mult>_s<seed>/ com config.yaml (resolvido),
metrics.csv, test_metrics.json, checkpoint.pt e o hash do commit. Execução concluída é pulada.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from gatevq.data import Sampler, load_cifar10, to_float
from gatevq.losses import vq_loss
from gatevq.metrics import evaluate
from gatevq.models import build_model
from gatevq.quantizer import ESTIMATORS
from gatevq.toy import make_toy_data

DEFAULTS = {
    "experiment": "dev", "task": "cifar10", "estimator": None, "K": 1024, "tau_mult": 1.0,
    "seed": 0, "steps": None, "d": None, "batch": None, "lr": None, "beta": 0.25,
    "eval_every": 1000, "ema_decay": 0.99, "ema_eps": 1e-5, "codebook_init_range": None,
    "codebook_log_every": 0, "dead_reset_every": 0, "rep": 0, "timing_steps": 200,
    "timing_warmup": 50, "data_root": "data",
}  # fmt: skip
TASK_DEFAULTS = {
    "cifar10": {"steps": 30000, "d": 64, "batch": 128, "lr": 3.0e-4},
    "toy": {"steps": 5000, "d": 2, "batch": 256, "lr": 1.0e-3, "K": 16,
            "codebook_init_range": 0.1},
}  # fmt: skip


def resolve_config(path=None, overrides=()) -> dict:
    user = yaml.safe_load(open(path)) if path else {}
    for item in overrides:
        k, v = item.split("=", 1)
        try:
            user[k] = json.loads(v)  # JSON, porque o YAML 1.1 lê 3e-4 como string
        except json.JSONDecodeError:
            user[k] = v
    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"chaves desconhecidas na config: {sorted(unknown)}")
    cfg = {**DEFAULTS, **TASK_DEFAULTS[user.get("task", "cifar10")], **user}
    if cfg["estimator"] not in ESTIMATORS:
        raise ValueError(f"estimator {cfg['estimator']!r} inválido (válidos: {ESTIMATORS})")
    return cfg


def run_dir_for(cfg, runs_dir="runs") -> Path:
    name = f"{cfg['estimator']}_K{cfg['K']}_tau{cfg['tau_mult']:g}_s{cfg['seed']}"
    name += f"_r{cfg['rep']}" if cfg["rep"] else ""  # repetição da mesma seed (ruído da GPU)
    return Path(runs_dir) / cfg["experiment"] / name


def git_commit(root=None) -> str:
    """Hash do HEAD lido de .git (a imagem do sauron não tem o binário git)."""
    git = Path(root or Path(__file__).resolve().parents[2]) / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        if (git / ref).exists():
            return (git / ref).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return "desconhecido"


def pick_device(name=None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def train_step(model, opt, x, cfg):
    out = model(x)
    rec = F.mse_loss(out.x_hat, x)  # L_rec: MSE médio por pixel
    loss = rec + vq_loss(cfg["estimator"], out.z, out.e, cfg["beta"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.detach(), rec.detach()


def time_per_step(model, cfg, x_train, sampler, device) -> float:
    """ms/passo: média de `timing_steps` passos após `timing_warmup` de aquecimento, com
    sincronização da GPU. Roda numa CÓPIA (o modelo treinado não muda)."""
    m = copy.deepcopy(model).train()
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"])
    warm, n = cfg["timing_warmup"], cfg["timing_steps"]
    for t in range(warm + n):
        if t == warm:
            sync(device)
            t0 = time.perf_counter()
        train_step(m, opt, to_float(x_train[sampler.indices(t).to(device)]), cfg)
    sync(device)
    return (time.perf_counter() - t0) / n * 1000


class Run:
    def __init__(self, cfg, run_dir, data, device):
        self.cfg, self.dir, self.device = cfg, Path(run_dir), device
        self.data = {k: v.to(device) for k, v in data.items()}
        self.image = cfg["task"] == "cifar10"
        self.model = build_model(cfg).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg["lr"])  # ste_ema: sem codebook
        self.sampler = Sampler(len(self.data["train"]), cfg["batch"], cfg["seed"])
        self.step, self.history, self.traj = 0, [], []

    # ---- checkpoint -------------------------------------------------------------------------
    def save(self):
        state = {
            "model": self.model.state_dict(), "opt": self.opt.state_dict(), "step": self.step,
            "history": self.history, "traj": self.traj, "cfg": self.cfg,
            "tau": self.model.quantizer.tau.item(), "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }  # fmt: skip
        tmp = self.dir / "checkpoint.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.dir / "checkpoint.pt")

    def load(self):
        s = torch.load(self.dir / "checkpoint.pt", weights_only=True, map_location=self.device)
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["opt"])
        self.step, self.history, self.traj = s["step"], s["history"], s["traj"]
        torch.set_rng_state(s["rng"].cpu())
        if s["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([r.cpu() for r in s["cuda_rng"]])

    # ---- treino -----------------------------------------------------------------------------
    def write_csv(self):
        with open(self.dir / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.history[0]))
            w.writeheader()
            w.writerows(self.history)

    def reset_adam_rows(self, dead):
        cb = self.model.quantizer.codebook
        state = self.opt.state.get(cb) if isinstance(cb, torch.nn.Parameter) else None
        if state and len(dead):  # momento antigo de um código reiniciado não vale mais
            state["exp_avg"][dead] = 0
            state["exp_avg_sq"][dead] = 0

    def log_codebook(self):
        self.traj.append([self.step, self.model.quantizer.codebook.detach().cpu().tolist()])

    def fit(self):
        cfg, model = self.cfg, self.model
        model.train()
        log_cb = cfg["codebook_log_every"]
        tau_ready = not torch.isnan(model.quantizer.tau).item()
        if log_cb and self.step == 0:
            self.log_codebook()
        acc, n_acc = torch.zeros((), device=self.device), 0
        while self.step < cfg["steps"]:
            x = to_float(self.data["train"][self.sampler.indices(self.step).to(self.device)])
            if not tau_ready:  # tau congelado no 1º batch de treino
                model.init_tau(x, cfg["tau_mult"])
                tau_ready = True
            _, rec = train_step(model, self.opt, x, cfg)
            acc, n_acc, self.step = acc + rec, n_acc + 1, self.step + 1
            if log_cb and self.step % log_cb == 0:
                self.log_codebook()
            dr = cfg["dead_reset_every"]
            if dr and self.step % dr == 0 and self.step < cfg["steps"]:  # nunca no último passo
                self.reset_adam_rows(model.reset_dead_codes(x, self.step))
            if self.step % cfg["eval_every"] == 0 or self.step == cfg["steps"]:
                row = {"step": self.step, "train_rec": acc.item() / n_acc}
                if "val" in self.data:
                    v = evaluate(model, self.data["val"], image=self.image)
                    row.update(val_mse=v["mse"], val_active_pct=v["active_pct"])
                self.history.append(row)
                self.write_csv()
                self.save()
                acc, n_acc = torch.zeros((), device=self.device), 0
                print(f"[{self.dir.name}] " + " ".join(f"{k}={v:.5g}" for k, v in row.items()),
                      flush=True)  # fmt: skip

    def finish(self, wall_s=None):
        cfg = self.cfg
        res = evaluate(self.model, self.data["test"], image=self.image)
        if self.image:  # reconstruções das imagens 0..7 do teste (fig4), em eval: o EMA não muda
            self.model.eval()
            with torch.no_grad():
                x_hat = self.model(to_float(self.data["test"][:8])).x_hat
            self.model.train()
            np.save(self.dir / "recon_test8.npy", x_hat.cpu().numpy())
        res["step_ms"] = time_per_step(self.model, cfg, self.data["train"], self.sampler,
                                       self.device)  # fmt: skip
        res["tau"], res["steps"] = self.model.quantizer.tau.item(), self.step
        res["wall_s"] = (
            wall_s  # tempo de treino neste processo (após --resume, só o trecho retomado)
        )
        res.update(commit=git_commit(), device=str(self.device), torch=torch.__version__)
        if self.device.type == "cuda":  # dimensiona o `vram:` do job (não inclui o contexto CUDA)
            res["peak_vram_alloc_mb"] = torch.cuda.max_memory_allocated(self.device) / 2**20
            res["peak_vram_reserved_mb"] = torch.cuda.max_memory_reserved(self.device) / 2**20
        if self.traj:
            np.savez(self.dir / "codebook_traj.npz",
                     steps=np.array([s for s, _ in self.traj]),
                     codebook=np.array([c for _, c in self.traj]))  # fmt: skip
        json.dump(res, open(self.dir / "test_metrics.json", "w"), indent=2)
        return res


def load_data(cfg) -> dict:
    return load_cifar10(cfg["data_root"]) if cfg["task"] == "cifar10" else make_toy_data()


def run(cfg, runs_dir="runs", resume=False, device=None, data=None) -> Path:
    d = run_dir_for(cfg, runs_dir)
    if (d / "test_metrics.json").exists():
        print(f"[{d.name}] já concluída, pulando")
        return d
    d.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(d / "config.yaml", "w"), sort_keys=True)
    (d / "commit.txt").write_text(git_commit() + "\n")
    r = Run(cfg, d, data if data is not None else load_data(cfg), pick_device(device))
    if resume and (d / "checkpoint.pt").exists():
        r.load()
        print(f"[{d.name}] retomando do passo {r.step}")
    t0 = time.perf_counter()
    r.fit()
    print(f"[{d.name}] teste: {r.finish(time.perf_counter() - t0)}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--override", nargs="*", default=[], help="k=v (v em JSON)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--device")
    a = ap.parse_args()
    run(resolve_config(a.config, a.override), a.runs_dir, a.resume, a.device)


if __name__ == "__main__":
    main()
