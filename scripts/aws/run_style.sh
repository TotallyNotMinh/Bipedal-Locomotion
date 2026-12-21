#!/usr/bin/env bash
# Demo-only gait-style fine-tune from the S3 base (docs/TEMPORAL_STUDY.md, "S3_style").
export PYTHON=$HOME/.venvs/g1/bin/python MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
cd ~/Bipedal-Locomotion
$PYTHON -u scripts/run_v3_curriculum.py --run-dir runs/style --start-stage S3 \
  --init-checkpoint runs/curriculum/S3_block05/train/checkpoints/000049152000 \
  --stage-file S3=configs/stages/periodic_v3_S3_style.json \
  --gamma 0.97 --seed 7 --min-blocks 2 --max-blocks 4 --patience 3 --stop-after S3 2>&1 | tee -a logs/style_console.log
echo "EXIT=${PIPESTATUS[0]} $(date)" >> logs/style_console.log
