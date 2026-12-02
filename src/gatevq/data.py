"""CIFAR-10 (pixels em [0,1], rótulos não usados) e a amostragem de batches."""

from pathlib import Path

import numpy as np
import torch


def to_float(x: torch.Tensor) -> torch.Tensor:
    return x.float() / 255 if x.dtype == torch.uint8 else x


def load_cifar10(root="data", download=False) -> dict:
    """45.000 treino, 5.000 validação (divisão fixa, semente 0) e os 10.000 de teste. uint8 NCHW."""
    npz = Path(root) / "cifar10_uint8.npz"  # gerado por scripts/download_data.py --source hf
    if npz.exists():
        arrays = np.load(npz)
        raw = {"train": arrays["train"], "test": arrays["test"]}
    else:
        from torchvision.datasets import CIFAR10

        raw = {
            s: CIFAR10(root, train=(s == "train"), download=download).data
            for s in ("train", "test")
        }

    def tensor(split):
        return torch.from_numpy(np.ascontiguousarray(raw[split])).permute(0, 3, 1, 2).contiguous()

    full = tensor("train")
    perm = torch.randperm(len(full), generator=torch.Generator().manual_seed(0))
    return {"train": full[perm[:45000]], "val": full[perm[45000:]], "test": tensor("test")}


class Sampler:
    """Batches sem reposição por época, sem estado: o batch do passo t depende só de (seed, t).
    Por isso retomar de um checkpoint reproduz o treino contínuo."""

    def __init__(self, n, batch, seed):
        self.n, self.batch, self.seed = n, batch, seed
        self.steps_per_epoch = n // batch  # descarta o resto incompleto
        self._epoch, self._perm = -1, None

    def indices(self, step) -> torch.Tensor:
        epoch, i = divmod(step, self.steps_per_epoch)
        if epoch != self._epoch:
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
            self._perm, self._epoch = torch.randperm(self.n, generator=g), epoch
        return self._perm[i * self.batch : (i + 1) * self.batch]
