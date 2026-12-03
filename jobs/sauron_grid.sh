#!/usr/bin/env bash
# Corpo dos jobs do sauron: o yaml não passa argumentos ao script, então os configs vêm do `env:`
# (CONFIGS, com glob; SEEDS, REPS, MAX_PAR) e o trabalho é o mesmo jobs/run_grid.sh da H100.
set -uo pipefail
# shellcheck disable=SC2086
bash jobs/run_grid.sh $CONFIGS
echo "[sauron] RAM pico do cgroup: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo indisponivel) bytes"
