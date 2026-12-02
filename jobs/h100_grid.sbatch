#!/bin/bash
# Grade de execuções na H100 (várias na mesma GPU), via jobs/run_grid.sh dentro do apptainer.
# Da raiz do projeto no cluster:
#   CONFIGS="configs/exp2a_tau/*.yaml" SEEDS="0" MAX_PAR=6 sbatch jobs/h100_grid.sbatch
# --mem=48G e --time=02:00:00: 1ª ESTIMATIVA (o smoke de 4 variantes usou ~13,5 GB de VRAM e não
# mediu RAM; 6 processos x ~4 GB de VRAM cabem na H100). --cpus-per-task=8, como no smoke.
#SBATCH --job-name=gatevq-grade
#SBATCH --partition=h100n3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=02:00:00
#SBATCH --output=/raid/user_viniciustormin/logs/%x_%j.log
#SBATCH --error=/raid/user_viniciustormin/logs/%x_%j.err
set -euo pipefail
R=/raid/user_viniciustormin
cd "${SLURM_SUBMIT_DIR}"
: "${CONFIGS:?defina CONFIGS (yamls, aceita glob)}"
# o glob é expandido aqui, fora do container, na pasta do projeto
# shellcheck disable=SC2086
apptainer exec --nv --bind "$R:$R" --pwd "${SLURM_SUBMIT_DIR}" \
  --env UV_CACHE_DIR="$R/cache/uv",PYTHONUNBUFFERED=1 \
  "$R/images/pytorch_2.13.0-cuda13.0-cudnn9-devel.sif" bash jobs/run_grid.sh $CONFIGS
