#!/bin/bash
# Probe each new S4 block's final checkpoint as soon as it exists (gait audit for review).
#
# Usage: scripts/auto_probe_blocks.sh <supervisor-pid> [run-dir]
#   PYTHON   python interpreter with the project environment (default: python)
#   run-dir  curriculum run directory (default: runs/periodic_v3_2_full_20261204)
# Writes <run-dir>/probe_S4_blockNN.txt and appends to <run-dir>/curriculum_probe.log.
# Exits when the supervisor process exits.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export MUJOCO_GL=${MUJOCO_GL:-egl} XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/jax}
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
PY=${PYTHON:-python}
SUP=$1
RUN=${2:-runs/periodic_v3_2_full_20261204}
while ps -p "$SUP" >/dev/null; do
  for d in "$RUN"/S4_block??; do
    ck=$d/train/checkpoints/000049152000; out=$RUN/probe_$(basename "$d")
    if [ -d "$ck" ] && [ ! -e "$out.txt" ] && [ -e "$ck/ppo_network_config.json" ]; then
      "$PY" -u scripts/probe_v3_policy.py --checkpoint "$ck" \
        --stage configs/stages/periodic_v3_S4.json --cases stand_l stand_r hop_l hop_r fwd0p5 run2p0 \
        --out "$out" 2>&1 | grep -A1 "^==" > "$out.txt"
      echo "PROBE $(basename "$d") done" >> "$RUN/curriculum_probe.log"
    fi
  done
  sleep 60
done
