#!/usr/bin/env bash
# Roda configs x seeds em paralelo na MESMA GPU (dentro do container). Uso:
#   SEEDS="0 1" MAX_PAR=6 bash jobs/run_grid.sh configs/exp2a_tau/*.yaml
# Execução concluída é pulada; incompleta retoma do checkpoint (--resume). Venv idempotente.
set -uo pipefail
export PYTHONNOUSERSITE=1
say() { echo "[grade $(date +%T)] $*"; }
die() { say "ERRO: $*"; exit "${2:-1}"; }
[ "$#" -gt 0 ] || die "passe os yamls como argumentos" 2
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-sauron" UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/../cache/uv}" UV_LINK_MODE=copy
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
# --python no sync: o .python-version (3.11) faria o uv recriar o venv e perder system-site-packages
if ! "$PY" -c "import gatevq, torch, yaml" 2>/dev/null; then
  uv venv --clear --python "$(command -v python3)" --system-site-packages "$UV_PROJECT_ENVIRONMENT" \
    && uv sync --frozen --no-group torch --python "$(command -v python3)" || die "uv falhou" 3
fi
"$PY" - <<'PYEOF' || die "ambiente inválido (torch da imagem + CUDA)" 4
import torch
assert torch.cuda.is_available() and ".venv-sauron" not in torch.__file__
print("torch", torch.__version__, torch.cuda.get_device_name(0), "| CUDA_VISIBLE_DEVICES =",
      __import__("os").environ.get("CUDA_VISIBLE_DEVICES"))
PYEOF
[ -d data/cifar-10-batches-py ] || die "sem data/cifar-10-batches-py (copie do sauron, ver CLAUDE.md)" 5
mkdir -p logs
say "commit: $(cat .git/HEAD)  seeds: ${SEEDS:-0}  paralelo: ${MAX_PAR:-6}"
for cfg in "$@"; do for s in ${SEEDS:-0}; do for r in ${REPS:-0}; do echo "$cfg $s $r"; done; done; done |
  xargs -P "${MAX_PAR:-6}" -L 1 bash -c '"$0" -m gatevq.train --config "$1" --override seed="$2" rep="$3" --resume \
    > "logs/$(basename "$1" .yaml)_s$2_r$3.log" 2>&1; echo "[grade] $1 seed $2 rep $3 rc=$?"' "$PY" || true
# medida de tempo isolada, depois da grade (a GPU já não tem as nossas execuções)
if [ -n "${TIMING_EXP:-}" ]; then
  say "tempo por passo isolado -> runs/$TIMING_EXP/timing_isolated.json"
  "$PY" scripts/time_isolated.py --out "runs/$TIMING_EXP/timing_isolated.json" || say "AVISO: medida de tempo falhou"
fi
