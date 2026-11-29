"""Builds self-contained Kaggle notebook for Experiment D GPU training."""

import base64
import json
import os
from pathlib import Path
import zipfile


def build_kaggle_deployment(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zip essential files
    zip_path = output_dir / "m4_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for folder in ["src", "configs", "scripts"]:
            for root, _, files in os.walk(folder):
                for f in files:
                    if not f.endswith(".pyc") and "__pycache__" not in root:
                        p = Path(root) / f
                        zipf.write(p, p)
        ref_ckpt = Path("results/experiments/experiment_c_16k/checkpoints/checkpoint_final.pkl")
        if ref_ckpt.exists():
            zipf.write(ref_ckpt, ref_ckpt)

    print(f"[+] Zip bundle created: {zip_path} ({zip_path.stat().st_size:,} bytes)")

    # 2. Base64 encode
    with open(zip_path, "rb") as f:
        b64_str = base64.b64encode(f.read()).decode("ascii")

    # 3. Create notebook
    cells = []

    # Cell 0: Header
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Phase 4.4 — Unitree G1 Locomotion GPU Training (NVIDIA T4)\n",
            "This notebook executes Experiment D PPO training under JAX/MJX acceleration on a Kaggle NVIDIA Tesla T4 GPU."
        ]
    })

    # Cell 1: Environment & GPU verification
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "\n",
            "# Configure CUDA and XLA\n",
            "os.environ['CUDA_VISIBLE_DEVICES'] = '0'\n",
            "os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'\n",
            "os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.85'\n",
            "os.environ['MUJOCO_GL'] = 'egl'\n",
            "\n",
            "print('=' * 60)\n",
            "print('[+] GPU Hardware Verification:')\n",
            "!nvidia-smi\n",
            "print('=' * 60)\n",
            "\n",
            "import jax\n",
            "devices = jax.devices()\n",
            "print(f'[+] JAX Version: {jax.__version__}')\n",
            "print(f'[+] Default Backend: {jax.default_backend()}')\n",
            "print(f'[+] Detected Devices: {devices}')\n",
            "assert any(d.platform == 'gpu' for d in devices), 'GPU acceleration not detected by JAX!'\n",
            "print('[✓] GPU Verified Successfully!')"
        ]
    })

    # Cell 2: Dependencies installation
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Install required simulation & JAX libraries\n",
            "!pip install -q mujoco 'flax>=0.8.0' 'optax>=0.1.7' pyyaml pillow\n",
            "# Install mujoco_playground for Unitree G1 menagerie assets\n",
            "!pip install -q git+https://github.com/google-deepmind/mujoco_playground.git\n",
            "print('[✓] Dependencies installed!')"
        ]
    })

    # Cell 3: Unpack code bundle
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import base64\n",
            "import zipfile\n",
            "from pathlib import Path\n",
            "\n",
            f"bundle_b64 = '''{b64_str}'''\n",
            "\n",
            "work_dir = Path('/kaggle/working')\n",
            "zip_target = work_dir / 'm4_bundle.zip'\n",
            "with open(zip_target, 'wb') as f:\n",
            "    f.write(base64.b64decode(bundle_b64))\n",
            "\n",
            "with zipfile.ZipFile(zip_target, 'r') as zip_ref:\n",
            "    zip_ref.extractall(work_dir)\n",
            "\n",
            "print(f'[✓] Workspace extracted to {work_dir}:')\n",
            "!ls -la /kaggle/working\n"
        ]
    })

    # Cell 4: Execute Experiment D Training
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "os.chdir('/kaggle/working')\n",
            "if '/kaggle/working' not in sys.path:\n",
            "    sys.path.insert(0, '/kaggle/working')\n",
            "\n",
            "print('=' * 60)\n",
            "print('[+] Launching Experiment D GPU Training on Tesla T4...')\n",
            "print('=' * 60)\n",
            "\n",
            "!python3 scripts/train_m4_gpu.py --config configs/experiment_d_gpu.yaml\n"
        ]
    })

    # Cell 5: Render Video and Compute Evaluation Metrics
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('=' * 60)\n",
            "print('[+] Rendering Experiment D Demo Video on Best Checkpoint...')\n",
            "print('=' * 60)\n",
            "\n",
            "!python3 scripts/render_experiment_d.py \\\n",
            "    --checkpoint results/experiments/experiment_d_gpu/checkpoints/checkpoint_best.pkl \\\n",
            "    --output-video results/demo/experiment_d_g1_demo.mp4 \\\n",
            "    --output-metrics results/demo/experiment_d_metrics.json \\\n",
            "    --episodes 5 \\\n",
            "    --max-steps 250\n",
            "\n",
            "!ls -lh results/demo/\n",
            "!cat results/demo/experiment_d_metrics.json\n"
        ]
    })

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    nb_file = output_dir / "bipedal.ipynb"
    with open(nb_file, "w") as f:
        json.dump(notebook, f)
    print(f"[✓] Notebook written: {nb_file} ({nb_file.stat().st_size:,} bytes)")

    # 4. Metadata
    metadata = {
        "id": "minhtom/bipedal",
        "title": "bipedal",
        "code_file": "bipedal.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": []
    }
    meta_file = output_dir / "kernel-metadata.json"
    with open(meta_file, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[✓] Metadata written: {meta_file}")


if __name__ == "__main__":
    build_kaggle_deployment(Path("/tmp/kaggle_deploy"))
