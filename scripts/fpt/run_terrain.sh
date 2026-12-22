#!/usr/bin/env bash
# Terrain study (docs/PLAN.md section 5) on one GPU. Usage: bash scripts/fpt/run_terrain.sh pilot|main
#   pilot  M1 + M_oracle, seed 0, 6 blocks, also evaluated after block 3; 19 terrain cases each
#   main   M1, M2, M3, M_oracle x 3 seeds (SEEDS=5 for seeds 3-4), K = 25, final checkpoints only, same run dir:
#          the pilot's M1_s0 / M_oracle_s0 jobs are reused, not retrained
# Pause: touch runs/terrain_study/STOP; rerun the same command to resume (finished work is skipped).
set -u
MODE=${1:?usage: run_terrain.sh pilot|main}
export PYTHON=${PYTHON:-$HOME/.venvs/g1/bin/python} MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
cd "$(dirname "$0")/../.."
mkdir -p logs
BASE=runs/curriculum/S3_block05/train/checkpoints/000049152000
RUN=${RUN:-runs/terrain_study}
LOG=logs/terrain_console.log
COMMON=(--run-dir $RUN --base-checkpoint $BASE --stage configs/stages/periodic_v3_T_terrain.json
        --history-steps 25 --blocks 6)

case $MODE in
  pilot) ARGS=(--models M1 M_oracle --seeds 1 --eval-blocks 3) ;;
  main)  ARGS=(--models M1 M2 M3 M_oracle --seeds ${SEEDS:-3}) ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
echo "=== terrain $MODE start $(date -u)" | tee -a $LOG
$PYTHON -u scripts/run_temporal_study.py "${COMMON[@]}" "${ARGS[@]}" 2>&1 | tee -a $LOG
code=${PIPESTATUS[0]}
echo "=== terrain $MODE EXIT=$code $(date -u)" | tee -a $LOG
exit "$code"
