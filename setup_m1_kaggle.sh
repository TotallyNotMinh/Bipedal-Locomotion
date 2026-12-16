#!/usr/bin/env bash
# Isolated Python environment for the locked M1 baseline.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
VENV="${M1_VENV:-/tmp/m1-venv}"
if command -v uv >/dev/null; then
  UV=(uv)
else
  python -m pip install -q uv
  UV=(python -m uv)
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  "${UV[@]}" venv --python 3.12 "$VENV"
fi
"$VENV/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
"${UV[@]}" pip sync --python "$VENV/bin/python" requirements-m1.txt
"${UV[@]}" pip check --python "$VENV/bin/python"
"$VENV/bin/python" scripts/setup_m1_assets.py
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false "$VENV/bin/python" -c 'import jax; print(jax.devices())'
