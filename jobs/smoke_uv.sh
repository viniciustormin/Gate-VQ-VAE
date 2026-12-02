#!/usr/bin/env bash
# Corpo do smoke_uv (o guia limita o script a 4096 caracteres). Não usa segredo.
set -uo pipefail
export PYTHONNOUSERSITE=1
say() { echo "[smoke $(date +%T)] $*"; }
die() { say "ERRO: $*"; exit "${2:-1}"; }

say "python: $(command -v python3) $(python3 -V 2>&1)"
python3 - <<'EOF'
import torch
p = torch.cuda.get_device_properties(0)
print("imagem: torch", torch.__version__, torch.__file__, "| cuda", torch.cuda.is_available(),
      "|", p.name, round(p.total_memory / 2**30), "GiB")
EOF

# 1) uv no container? Sem ele, só o instalador oficial (precisa de internet): declarado como fallback
if command -v uv >/dev/null; then say "uv do container: $(command -v uv) $(uv --version)"
else
  say "uv AUSENTE; fallback: instalador oficial em .tools (NÃO é o caminho preferido)"
  curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$PWD/.tools/bin" sh \
    || die "sem uv e o instalador falhou" 2
  export PATH="$PWD/.tools/bin:$PATH"; say "uv instalado: $(uv --version)"
fi

# 2) venv com o Python da imagem + system-site-packages; torch FORA do sync
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-sauron" UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/../cache/uv}" UV_LINK_MODE=copy
# --python no sync: o .python-version (3.11) faria o uv recriar o venv e perder system-site-packages
uv venv --clear --python "$(command -v python3)" --system-site-packages "$UV_PROJECT_ENVIRONMENT" \
  || die "uv venv falhou" 3
uv sync --frozen --no-group torch --python "$(command -v python3)" || die "uv sync falhou" 3
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
grep -i system-site "$UV_PROJECT_ENVIRONMENT/pyvenv.cfg"
"$PY" - <<'EOF' || die "o torch do venv NÃO é o da imagem" 4
import numpy, scipy, torch, torchvision, yaml, gatevq
print("venv: torch", torch.__version__, torch.__file__)
print("venv: numpy", numpy.__version__, "scipy", scipy.__version__, "torchvision", torchvision.__version__)
assert ".venv-sauron" not in torch.__file__, "torch veio do venv"
assert torch.__version__.startswith("2.13"), torch.__version__
assert torch.cuda.is_available()
EOF
# toronto.edu saiu a ~11 KB/s na H100: baixa do Hugging Face (hash conferido contra o torchvision)
[ -f data/cifar10_uint8.npz ] || [ -d data/cifar-10-batches-py ] || { say "baixando CIFAR-10 (HF)"
  uv pip install -q --python "$PY" pyarrow && "$PY" scripts/download_data.py --source hf || die "download falhou" 6; }
"$PY" -m pytest -q tests/test_quantizer.py || die "testes do quantizador falharam" 5

# 3) as 4 variantes juntas na mesma GPU, K = 4096, 300 passos (limite superior de VRAM)
mkdir -p runs/smoke_job/logs; pids=()
for e in ste ste_ema moe moe_cb; do
  "$PY" -m gatevq.train --override experiment=\"smoke_job\" estimator=\"$e\" K=4096 steps=300 \
    eval_every=100 timing_steps=50 timing_warmup=10 > "runs/smoke_job/logs/$e.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for e in ste ste_ema moe moe_cb; do say "$e: $(tail -n 1 "runs/smoke_job/logs/$e.log" | cut -c1-400)"; done
"$PY" - <<'EOF'
import json, glob
for f in sorted(glob.glob("runs/smoke_job/*/test_metrics.json")):
    m = json.load(open(f)); print(f.split("/")[2], {k: round(m[k], 2) for k in
        ("step_ms", "peak_vram_alloc_mb", "peak_vram_reserved_mb", "active_pct") if k in m})
EOF
say "RAM pico (cgroup): $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo indisponível) bytes"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
exit $rc
