"""Run any repo command on a Modal GPU (default: 1x L40S), with runs/ kept on a Modal Volume.

Setup (once, on your laptop):
    pip install modal && modal setup
    modal volume create g1-runs --version=2

Usage (from the repo root):
    modal run --detach scripts/modal_app.py --cmd "python scripts/train_kaggle.py --smoke ..."

--detach keeps the job running after you close the terminal. Follow it with `modal app logs <app-id>`
or on the Modal dashboard; stop it with `modal app stop <app-id>`. Everything written under runs/
lands on the Volume; download with `modal volume get g1-runs <path> <local-path>`.
See docs/MODAL_SETUP.md.
"""

import os
import subprocess

import modal

GPU = os.environ.get('G1_MODAL_GPU', 'L40S')
REPO = '/root/repo'
RUNS = f'{REPO}/runs'

image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('git', 'libegl1', 'libgl1', 'ffmpeg')
    .pip_install('uv')
    .add_local_file('requirements-m1.txt', '/tmp/requirements-m1.txt', copy=True)
    .run_commands('uv pip install --system --compile-bytecode -r /tmp/requirements-m1.txt')
    # Pinned Menagerie G1 assets, baked into the image.
    .add_local_file('scripts/setup_m1_assets.py', '/tmp/setup_m1_assets.py', copy=True)
    .run_commands('python /tmp/setup_m1_assets.py')
    .env({
        'MUJOCO_GL': 'egl',
        'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
        # The compile cache lives on the Volume so later jobs skip most of the JAX compile.
        'JAX_COMPILATION_CACHE_DIR': f'{RUNS}/.jax_cache',
        'XLA_FLAGS': '--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false',
        'PYTHONUNBUFFERED': '1',
    })
    # Code is mounted at start-up (not baked in), so code edits don't rebuild the image.
    .add_local_dir('.', REPO, ignore=['runs', '.git', '**/__pycache__', '.pytest_cache', '.claude', '*.mp4'])
)

runs_volume = modal.Volume.from_name('g1-runs', create_if_missing=True, version=2)
app = modal.App('g1-locomotion', image=image)


@app.function(
    gpu=GPU,
    cpu=8,
    memory=64 * 1024,  # MiB; the JAX compile needs a lot of host RAM
    timeout=24 * 60 * 60,  # Modal's maximum; the supervisors resume from state.json
    volumes={RUNS: runs_volume},
)
def sh(cmd: str) -> int:
    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=False)
    print(f'$ {cmd}', flush=True)
    code = subprocess.call(cmd, shell=True, cwd=REPO)
    runs_volume.commit()
    print(f'exit code {code}', flush=True)
    return code


@app.local_entrypoint()
def main(cmd: str):
    code = sh.remote(cmd)
    if code:
        raise SystemExit(code)
