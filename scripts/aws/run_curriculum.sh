#!/usr/bin/env bash
export PYTHON=$HOME/.venvs/g1/bin/python MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
cd ~/Bipedal-Locomotion
$PYTHON -u scripts/run_v3_curriculum.py --run-dir runs/curriculum --start-stage S1 \
  --gamma 0.97 --seed 42 --max-blocks 30 --patience 8 --stop-after S3 2>&1 | tee -a logs/curriculum_console.log
echo "EXIT=${PIPESTATUS[0]} $(date)" >> logs/curriculum_console.log
