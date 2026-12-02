"""Baixa o CIFAR-10 para data/ (única etapa que usa internet; jobs nunca baixam).

    uv run python scripts/download_data.py [--root data]               # torchvision (toronto.edu)
    uv run --with pyarrow python scripts/download_data.py --source hf  # Hugging Face (parquet)

--source hf existe porque o toronto.edu saiu a ~11 KB/s na H100 (o HF, ~1 MB/s). Ele grava
data/cifar10_uint8.npz, que data.load_cifar10 prefere se existir. O script imprime o sha256 dos
arrays; os dois caminhos têm de dar o mesmo hash (mesmas imagens, na mesma ordem).
"""

import argparse
import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np

HF = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{}-00000-of-00001.parquet"


# sha256[:16] dos arrays do torchvision (conferido no Mac, 02/12/2026): toda fonte tem de bater
EXPECTED = {"train": "47af8b02cfcfb6cd", "test": "f9b1e2130bab680d"}
# o treino do HF é o MESMO conjunto de 50.000 imagens, em outra ordem; este arquivo (hf[perm] ==
# torchvision, verificado) recupera a ordem original, da qual depende a divisão 45k/5k (semente 0)
PERM = Path(__file__).with_name("cifar10_hf_to_tv_order.npy")


def sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def from_torchvision(root):
    from torchvision.datasets import CIFAR10

    return {s: CIFAR10(root, train=(s == "train"), download=True).data for s in ("train", "test")}


def from_hf(root):
    import pyarrow.parquet as pq
    from PIL import Image

    out = {}
    for split in ("train", "test"):
        path = Path(root) / f"hf_cifar10_{split}.parquet"
        if not path.exists():
            print(f"baixando {split} do HF...", flush=True)
            urllib.request.urlretrieve(HF.format(split), path)
        imgs = pq.read_table(path).column("img").to_pylist()
        out[split] = np.stack(
            [np.array(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in imgs]
        )
    out["train"] = out["train"][np.load(PERM)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--source", choices=["torchvision", "hf"], default="torchvision")
    a = ap.parse_args()
    Path(a.root).mkdir(exist_ok=True)
    d = (from_hf if a.source == "hf" else from_torchvision)(a.root)
    for s, x in d.items():
        assert x.shape[1:] == (32, 32, 3) and x.dtype == np.uint8, (s, x.shape, x.dtype)
        print(f"{a.source} {s}: {x.shape} sha256[:16]={sha(x)}")
        assert sha(x) == EXPECTED[s], f"{s}: hash difere do torchvision; NÃO usar este dado"
    if a.source == "hf":
        np.savez(Path(a.root) / "cifar10_uint8.npz", train=d["train"], test=d["test"])
        print(f"gravado {a.root}/cifar10_uint8.npz")
