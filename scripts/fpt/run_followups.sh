#!/usr/bin/env bash
# Temporal-study follow-ups (docs/TEMPORAL_STUDY.md "Follow-up experiments"), run in order on one GPU:
#   A  K = 25 history (0.5 s): M2 + M3, 3 seeds (M1 is reused from runs/study)
#   B  longer fine-tuning: M1 + M3, K = 5, 8 blocks, 3 seeds, also evaluated after blocks 2 and 4
# Same num-envs / minibatches / seeds / stage as the original study, so results compare directly.
# Pause: touch runs/<run>/STOP; rerun this script to resume (finished work is skipped).
set -u
export PYTHON=${PYTHON:-$HOME/.venvs/g1/bin/python} MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
cd "$(dirname "$0")/../.."
mkdir -p logs
BASE=runs/curriculum/S3_block05/train/checkpoints/000049152000
LOG=logs/followups_console.log

# runs/study (needed for M1 K=5 comparison) was made on AWS: its state.json holds absolute paths.
OLD_ROOT=${OLD_ROOT:-/home/ubuntu/Bipedal-Locomotion}
if [ "$OLD_ROOT" != "$PWD" ] && grep -q "$OLD_ROOT" runs/study/state.json 2>/dev/null; then
  cp runs/study/state.json runs/study/state.json.aws_backup
  sed -i "s#$OLD_ROOT#$PWD#g" runs/study/state.json
  echo "rewrote $OLD_ROOT -> $PWD in runs/study/state.json" | tee -a $LOG
fi

step() {  # name, args...
  local name=$1; shift
  echo "=== $name start $(date -u)" | tee -a $LOG
  $PYTHON -u scripts/run_temporal_study.py --base-checkpoint $BASE "$@" 2>&1 | tee -a $LOG
  local code=${PIPESTATUS[0]}
  echo "=== $name EXIT=$code $(date -u)" | tee -a $LOG
  [ "$code" -eq 0 ] || exit "$code"
}

step A --run-dir runs/study_K25 --models M2 M3 --seeds 3 --history-steps 25 --no-base-eval
step B --run-dir runs/study_long --models M1 M3 --seeds 3 --blocks 8 --eval-blocks 2 4 --no-base-eval

$PYTHON scripts/compare_temporal_followups.py --out runs/followups_analysis --seeds 0 1 2 \
  --run K5=runs/study --run K25=runs/study_K25 --run long=runs/study_long 2>&1 | tee -a $LOG
echo "=== ALL DONE $(date -u)" | tee -a $LOG
