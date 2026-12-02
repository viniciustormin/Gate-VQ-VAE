"""Baixa o CIFAR-10 para data/ (única etapa que usa internet; jobs nunca baixam).

uv run python scripts/download_data.py [--root data]
"""

import argparse

from torchvision.datasets import CIFAR10

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
root = ap.parse_args().root
for train in (True, False):
    CIFAR10(root, train=train, download=True)
print(f"CIFAR-10 em {root}/")
