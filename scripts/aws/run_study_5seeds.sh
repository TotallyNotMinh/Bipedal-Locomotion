#!/usr/bin/env bash
export PYTHON=$HOME/.venvs/g1/bin/python MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
cd ~/Bipedal-Locomotion
$PYTHON -u scripts/run_temporal_study.py --run-dir runs/study --seeds 5 \
  --base-checkpoint runs/curriculum/S3_block05/train/checkpoints/000049152000 2>&1 | tee -a logs/study_console.log
echo "EXIT=${PIPESTATUS[0]} $(date)" >> logs/study_console.log
