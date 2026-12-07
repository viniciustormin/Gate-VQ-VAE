"""Slides (16:9, 300 dpi) e imagens soltas com a foto reconstruída pelos modelos (texto em inglês).

    uv run python scripts/fig_photo_slides.py [--src runs/photo] [--out results/figures/photo]

Lê <src>/photo.npz e <src>/stats.json (scripts/photo_recon.py). Por K = 1024 e 4096:
  slide_overview_K<K>   foto + A, A+reset, B, B+reset, C, D, D+reset
  slide_pair_A_K<K>     foto, A, A+reset, e um zoom fixo no rosto (a mesma região em todos)
  slide_pair_B_K<K>     o mesmo para B (STE + EMA)
  single/K<K>/<modelo>.png  cada imagem em 1024x1024, para montar no PowerPoint
Foto: Alvesgaspar, CC BY-SA 3.0, via Wikimedia Commons (a atribuição vai no rodapé dos slides).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

NAMES = {
    "A": "A  VQ-VAE (STE)",
    "A_reset": "A  VQ-VAE (STE) + dead-code reset",
    "B": "B  VQ-VAE-EMA",
    "B_reset": "B  VQ-VAE-EMA + dead-code reset",
    "C": "C  MoE gate",
    "D": "D  MoE gate (codebook path)",
    "D_reset": "D  MoE gate (codebook path) + reset",
}
ZOOM = (40, 168, 140, 268)  # (y0, y1, x0, x1) no quadro de 512: olhos e focinho, fixo para todos
CREDIT = "Photo: Alvesgaspar, CC BY-SA 3.0, Wikimedia Commons"


def caption(key, st):
    s = st[key]
    return f"{NAMES[key]}\nMSE {s['mse']:.5f} | codes used: {s['codes_used']} of {s['K']}"


def slide(cells, title, stem, ncols, nrows, zoom_row=False):
    fig = plt.figure(figsize=(13.33, 7.5))
    top = 0.86 if title else 0.97
    gs = fig.add_gridspec(nrows, ncols, left=0.02, right=0.98, top=top, bottom=0.07, wspace=0.03,
                          hspace=0.28 if not zoom_row else 0.12)  # fmt: skip
    for idx, (img, cap) in enumerate(cells):
        ax = fig.add_subplot(gs[idx // ncols, idx % ncols])
        ax.imshow(np.clip(img, 0, 1), interpolation="lanczos")
        ax.axis("off")
        if cap:
            ax.set_title(cap, fontsize=11 if ncols > 3 else 13, pad=6)
    if title:
        fig.suptitle(title, fontsize=19, y=0.97)
    fig.text(0.99, 0.015, CREDIT, ha="right", fontsize=9, color="gray")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def main(src, out):
    z = np.load(Path(src) / "photo.npz")
    stats = json.load(open(Path(src) / "stats.json"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    photo = z["photo"]
    y0, y1, x0, x1 = ZOOM
    Image.fromarray((photo * 255).round().astype(np.uint8)).resize(
        (1024, 1024), Image.LANCZOS
    ).save(out / "original.png")
    for k in (1024, 4096):
        st = stats[str(k)]
        rec = {key: z[f"K{k}_{key}"] for key in NAMES}
        single = out / "single" / f"K{k}"
        single.mkdir(parents=True, exist_ok=True)
        for key, arr in rec.items():
            Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8)).resize(
                (1024, 1024), Image.LANCZOS
            ).save(single / f"{key}.png")
        order = ["A", "A_reset", "B", "B_reset", "C", "D", "D_reset"]
        cells = [(photo, "Original photo")] + [(rec[key], caption(key, st)) for key in order]
        slide(
            cells,
            f"K = {k}: a real photo through each trained model",
            out / f"slide_overview_K{k}",
            4,
            2,
        )
        for m in ("A", "B"):
            keys = [m, f"{m}_reset"]
            top = [(photo, "Original photo")] + [(rec[key], caption(key, st)) for key in keys]
            zoom = [(a[y0:y1, x0:x1], "zoom (same region)" if i == 0 else "") for i, a in
                    enumerate([photo, *[rec[key] for key in keys]])]  # fmt: skip
            label = "VQ-VAE (STE)" if m == "A" else "VQ-VAE-EMA"
            slide([*top, *zoom], f"K = {k}: {label} without vs with dead-code reset",
                  out / f"slide_pair_{m}_K{k}", 3, 2, zoom_row=True)  # fmt: skip
        print(f"K={k}: ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/photo")
    ap.add_argument("--out", default="results/figures/photo")
    a = ap.parse_args()
    main(a.src, a.out)
