"""Passa uma FOTO qualquer (não do CIFAR) pelos modelos treinados e salva as reconstruções.

    uv run python scripts/photo_recon.py <foto.jpg> [--size 512] [--out runs/photo] [--runs runs]

O encoder e o decoder são convolucionais, então aceitam imagem maior que 32x32 (lado múltiplo
de 4): cada código passa a cobrir um bloco de 4x4 pixels da foto. Os modelos foram treinados em
32x32, então isto é o codec de blocos 4x4 deles aplicado a uma foto maior, não uma reconstrução
na escala de treino. A foto é cortada em quadrado (centro) e reduzida a --size com Lanczos.
Saída: <out>/photo.npz (a foto e as reconstruções de cada modelo, seed 0) e <out>/stats.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gatevq.models import build_model

MODELS = {  # chave -> (estimador, com reinicialização?)
    "A": ("ste", False),
    "A_reset": ("ste", True),
    "B": ("ste_ema", False),
    "B_reset": ("ste_ema", True),
    "C": ("moe", False),
    "D": ("moe_cb", False),
    "D_reset": ("moe_cb", True),
}


def ckpt_path(runs, est, k, reset):
    exp = "exp4_reset" if reset else ("exp2_main" if k == 1024 else "exp3_K")
    return Path(runs) / exp / f"{est}_K{k}_tau1_s0" / "checkpoint.pt"


def load_photo(path, size):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.LANCZOS), dtype=np.float32) / 255


@torch.no_grad()
def reconstruct(photo, runs, k, device):
    x = torch.from_numpy(photo).permute(2, 0, 1)[None].to(device)
    rec, stats = {}, {}
    for key, (est, reset) in MODELS.items():
        ck = torch.load(ckpt_path(runs, est, k, reset), weights_only=True, map_location=device)
        cfg = {"dead_reset_every": 0, **ck["cfg"]}  # execuções antigas não têm essa chave (era 0)
        model = build_model(cfg).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        out = model(x)
        x_hat = out.x_hat.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        rec[key] = x_hat
        stats[key] = {
            "mse": float(((x_hat - photo) ** 2).mean()),
            "codes_used": int(out.idx.unique().numel()),
            "tokens": int(out.idx.numel()),
            "K": k,
        }
    return rec, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", default="runs/photo")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    assert a.size % 4 == 0
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    photo = load_photo(a.photo, a.size)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arrays, stats = {"photo": photo}, {}
    for k in (1024, 4096):
        rec, st = reconstruct(photo, a.runs, k, dev)
        arrays.update({f"K{k}_{key}": v for key, v in rec.items()})
        stats[str(k)] = st
        print(f"K={k}:", {key: round(v["mse"], 5) for key, v in st.items()}, flush=True)
    np.savez_compressed(out / "photo.npz", **arrays)
    json.dump(stats, open(out / "stats.json", "w"), indent=2)
    print("device:", dev, "| salvo em", out)
