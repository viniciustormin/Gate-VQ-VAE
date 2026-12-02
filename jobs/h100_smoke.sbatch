#!/bin/bash
# Smoke do uv e das 4 variantes juntas na H100 (mesmo corpo do sauron: jobs/smoke_uv.sh, que roda
# dentro do container apptainer). Da raiz do projeto no cluster:
#   mkdir -p /raid/user_viniciustormin/logs && sbatch jobs/h100_smoke.sbatch
# --mem=32G e --time=00:30:00: 1ª ESTIMATIVA, sem medida (o log imprime o pico do cgroup).
#SBATCH --job-name=gatevq-smoke-uv
#SBATCH --partition=h100n3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:30:00
#SBATCH --output=/raid/user_viniciustormin/logs/%x_%j.log
#SBATCH --error=/raid/user_viniciustormin/logs/%x_%j.err
set -euo pipefail
R=/raid/user_viniciustormin
cd "${SLURM_SUBMIT_DIR}"
apptainer exec --nv --bind "$R:$R" --pwd "${SLURM_SUBMIT_DIR}" \
  --env UV_CACHE_DIR="$R/cache/uv",PYTHONUNBUFFERED=1 \
  "$R/images/pytorch_2.13.0-cuda13.0-cudnn9-devel.sif" bash jobs/smoke_uv.sh
