"""Builds a SELF-CONTAINED Kaggle notebook for Experiment G (Experiment F + upper-body / gait-style rewards).

The notebook embeds the project code (src/, training + render scripts, Experiment F
configs and the G1 XMLs) as a base64 tar.gz payload, so it does NOT depend on the
Kaggle dataset bundle being up to date. Meshes are fetched from mujoco_menagerie.

Usage:
    python scripts/build_experiment_g_notebook.py [--warm-start-ckpt PATH_TO_F_checkpoint_best.pkl]
        ->  notebooks/experiment_g_kaggle.ipynb

If --warm-start-ckpt is given, the Experiment F checkpoint is embedded so GPU 0 fine-tunes from it.
Otherwise the notebook looks for it in /kaggle/input (attach the Experiment F notebook output as input).
"""

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "experiment_g_kaggle.ipynb"

FILES = sorted(
    [p for p in (ROOT / "src").rglob("*.py") if "__pycache__" not in p.parts]
) + [
    ROOT / "scripts" / "train_m4_gpu.py",
    ROOT / "scripts" / "render_experiment_e.py",
    ROOT / "configs" / "experiment_g_style.yaml",
    ROOT / "assets" / "unitree_g1" / "scene_mjx.xml",
    ROOT / "assets" / "unitree_g1" / "g1_mjx.xml",
    ROOT / "assets" / "unitree_g1" / "scene.xml",
    ROOT / "assets" / "unitree_g1" / "g1.xml",
]


def build_payload(extra=None) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for p in FILES + list(extra or []):
            arc = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else "warm_start/experiment_f_walk_best.pkl"
            info = tar.gettarinfo(str(p), arcname=arc)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 1735689600  # 2025-01-01 (zip cannot store pre-1980 timestamps)
            with open(p, "rb") as f:
                tar.addfile(info, f)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md(src: str):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src: str):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(True)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-start-ckpt", type=str, default=None)
    args = ap.parse_args()
    extra = [Path(args.warm_start_ckpt).resolve()] if args.warm_start_ckpt else []
    payload = build_payload(extra)
    chunks = [payload[i:i + 100] for i in range(0, len(payload), 100)]
    payload_src = "PAYLOAD = (\n" + "\n".join(f'    "{c}"' for c in chunks) + "\n)\n"

    cells = [
        md("""
# Unitree G1 — M4 Experiment G (Experiment F + upper-body & gait-style rewards)

**Settings:** Accelerator **GPU T4 x2**, Internet **ON**, then *Save Version → Save & Run All*.

Self-contained: writes the project code from an embedded payload, keeps Kaggle's preinstalled JAX (only installs
MuJoCo/Flax/Optax), **aborts if JAX cannot compile on the GPU**, then trains for a fixed wall-clock budget:

* **GPU 0 – `experiment_g_style_ft`**: fine-tune from the Experiment F best checkpoint (embedded, or found in `/kaggle/input`)
* **GPU 1 – `experiment_g_style_scratch`**: same rewards trained from scratch (fair-budget reference for M1–M4)

New rewards — upper body: arm swing (anti-phase), waist/arm pose, pelvis + torso upright. Gait: heading hold,
contact schedule, swing-foot height trajectory, flat stance feet, foot spacing, hip/ankle posture, less bobbing, smoothness.
Everything ends up in `/kaggle/working/experiment_g_results.zip`.
"""),
        code("""
# ======== Budget (edit before running) ========
TRAIN_MINUTES = 75      # training wall-clock per run (both runs in parallel). Total GPU time ~= TRAIN_MINUTES + ~15 min
RUN_ABLATION = True     # use the 2nd T4 for the from-scratch run
RENDER_VIDEOS = True
"""),
        code(payload_src + """
import base64, io, os, tarfile, subprocess, sys
ROOT = "/kaggle/working/m4"
os.makedirs(ROOT, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("".join(PAYLOAD))), mode="r:gz") as tar:
    tar.extractall(ROOT)
print("[✓] Project code written to", ROOT)
# G1 meshes from mujoco_menagerie (XMLs are embedded above)
if not os.path.exists(f"{ROOT}/assets/unitree_g1/assets/pelvis.STL"):
    subprocess.run("rm -rf /tmp/menagerie && git clone -q --depth 1 --filter=blob:none --sparse "
                   "https://github.com/google-deepmind/mujoco_menagerie.git /tmp/menagerie && "
                   "cd /tmp/menagerie && git sparse-checkout set unitree_g1 && "
                   f"cp -r unitree_g1/assets {ROOT}/assets/unitree_g1/", shell=True, check=True)
print("[✓] Meshes:", len(os.listdir(f"{ROOT}/assets/unitree_g1/assets")), "files")
"""),
        code("""
import subprocess, sys

def sh(cmd):
    print("$", cmd); r = subprocess.run(cmd, shell=True); return r.returncode

# A REAL GPU check: listing devices is not enough (a mismatched CUDA plugin still lists the GPUs
# but fails at the first compile, as in version 1). This compiles + runs a kernel like model.init does.
GPU_CHECK = "\\n".join([
    "import jax, jax.numpy as jnp",
    "print('JAX', jax.__version__, jax.devices())",
    "assert jax.default_backend() == 'gpu', 'NO GPU'",
    "x = jax.random.truncated_normal(jax.random.PRNGKey(0), -2.0, 2.0, (415, 256))",
    "y = jax.jit(lambda a: jnp.tanh(a @ a.T).sum())(x).block_until_ready()",
    "print('GPU compile+run OK', float(y))",
])
open("/tmp/gpu_check.py", "w").write(GPU_CHECK + "\\n")
check = lambda: sh(f"{sys.executable} /tmp/gpu_check.py") == 0

LIBS = '"mujoco==4.0.1" "mujoco-mjx==4.0.1" "flax==0.12.12" "optax==0.2.9" pyyaml imageio-ffmpeg'
# Stack A: keep Kaggle's preinstalled JAX and its matching CUDA plugin (do NOT upgrade jax).
jax_v = subprocess.run([sys.executable, "-c", "import jax; print(jax.__version__)"],
                       capture_output=True, text=True).stdout.strip().splitlines()[-1:] or [""]
jax_v = jax_v[0]
print("Preinstalled JAX:", jax_v)
ok = False
if jax_v and sh(f'pip install -q "jax=={jax_v}" "jaxlib=={jax_v}" {LIBS}') == 0:
    ok = check()
if not ok:
    # Stack B: one consistent CUDA-13 stack (jaxlib and plugin of the same version).
    print("[!] Stack A failed -> installing a consistent jax[cuda13]==0.12.1 stack")
    sh("pip uninstall -y -q jax-cuda12-plugin jax-cuda12-pjrt")
    sh(f'pip install -q -U "jax[cuda13]==0.12.1" {LIBS}')
    ok = check()
if not ok:
    raise SystemExit("JAX cannot compile on the GPU -> stopping now to avoid wasting GPU quota.")
sh(f'{sys.executable} -c "import mujoco, flax, optax; print(mujoco.__version__, flax.__version__, optax.__version__)"')
n_gpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
print("[✓] GPUs:", n_gpu)
"""),
        code("""
import os, subprocess, time, json
from pathlib import Path

assert ok, "GPU check failed in the previous cell"
ROOT = "/kaggle/working/m4"
import glob
warm = sorted(glob.glob(f"{ROOT}/warm_start/*.pkl")) + sorted(
    glob.glob("/kaggle/input/**/experiment_f_walk/checkpoints/checkpoint_best.pkl", recursive=True))
warm = warm[0] if warm else None
print("Warm-start checkpoint:", warm)
CFG = "configs/experiment_g_style.yaml"
if warm:
    runs = [("experiment_g_style_ft", CFG, "0", ["--warm-start", warm, "--seed", "42"])]
    if RUN_ABLATION and n_gpu >= 2:
        runs.append(("experiment_g_style_scratch", CFG, "1", ["--no-warm-start", "--seed", "42"]))
else:
    runs = [("experiment_g_style_s42", CFG, "0", ["--no-warm-start", "--seed", "42"])]
    if RUN_ABLATION and n_gpu >= 2:
        runs.append(("experiment_g_style_s1", CFG, "1", ["--no-warm-start", "--seed", "1"]))

procs = []
for name, cfg, gpu, extra in runs:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, XLA_PYTHON_CLIENT_PREALLOCATE="false",
               XLA_PYTHON_CLIENT_MEM_FRACTION="0.85", PYTHONPATH=ROOT, MUJOCO_GL="egl")
    log = open(f"{ROOT}/{name}.log", "w")
    p = subprocess.Popen([sys.executable, "-u", "scripts/train_m4_gpu.py", "--config", cfg, "--exp-name", name,
                          "--require-gpu", "--max-minutes", str(TRAIN_MINUTES)] + extra,
                         cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    procs.append((name, p))
    print(f"[+] Started {name} on GPU {gpu} (pid {p.pid})")

def tail(name, n=3):
    try:
        lines = Path(f"{ROOT}/{name}.log").read_text().splitlines()
        return "\\n".join(lines[-n:])
    except Exception as e:
        return str(e)

t0 = time.time()
while any(p.poll() is None for _, p in procs):
    time.sleep(120)
    print(f"----- {(time.time()-t0)/60:5.1f} min -----")
    for name, _ in procs:
        print(f"[{name}]\\n{tail(name)}")
for name, p in procs:
    print(f"[{name}] exit code {p.returncode}")
    print(tail(name, 14))
"""),
        code("""
# Learning curves
import json
import matplotlib.pyplot as plt
from pathlib import Path

fig, axes = plt.subplots(1, 6, figsize=(32, 4))
for name, *_ in runs:
    f = Path(f"{ROOT}/results/experiments/{name}/metrics.jsonl")
    if not f.exists():
        continue
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    st = [r["total_steps"] / 1e6 for r in rows]
    axes[0].plot(st, [r["rollout/reward_per_step"] for r in rows], label=name)
    axes[1].plot(st, [r["rollout/mean_ep_length"] for r in rows], label=name)
    axes[2].plot(st, [r["rollout/mean_vx"] for r in rows], label=name)
    ev = [r for r in rows if "eval" in r]
    axes[3].plot([r["total_steps"] / 1e6 for r in ev], [r["eval"]["mean_fwd_dist_m"] for r in ev], "o-", label=name)
    axes[4].plot(st, [r.get("rollout/r_style_total", 0.0) for r in rows], label=name)
    axes[5].plot([r["total_steps"] / 1e6 for r in ev], [r["eval"].get("mean_abs_lateral_drift_m", 0.0) for r in ev], "o-", label=name)
for ax, t in zip(axes, ["reward / step", "episode length (steps)", "train mean vx (m/s)", "eval forward distance in 10 s (m)",
                        "style reward / step", "eval |lateral drift| in 10 s (m)"]):
    ax.set_title(t); ax.set_xlabel("env steps (M)"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig(f"{ROOT}/experiment_g_curves.png", dpi=110); plt.show()

for name, *_ in runs:
    s = Path(f"{ROOT}/results/experiments/{name}/train_summary.json")
    if s.exists():
        d = json.loads(s.read_text())
        print(name, json.dumps({k: d.get(k) for k in ["stop_reason", "total_transitions", "mean_fps", "best_score_fwd_dist_m"]}),
              "\\n  best eval:", json.dumps({k: (d.get("best_eval") or {}).get(k) for k in
                  ["mean_fwd_dist_m", "target_dist_m", "mean_fwd_vel_mps", "fall_rate", "walking_success_rate"]}))
"""),
        code("""
# Render the best checkpoint of each run (does not stop the notebook if EGL rendering is unavailable)
import os, subprocess
if RENDER_VIDEOS:
    for name, *_ in runs:
        ck = f"results/experiments/{name}/checkpoints/checkpoint_best.pkl"
        if not os.path.exists(f"{ROOT}/{ck}"):
            continue
        env = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL="egl", CUDA_VISIBLE_DEVICES="0")
        r = subprocess.run([sys.executable, "scripts/render_experiment_e.py", "--checkpoint", ck,
                            "--output-video", f"results/demo/{name}_best.mp4",
                            "--output-metrics", f"results/demo/{name}_best_metrics.json",
                            "--episodes", "5", "--max-steps", "500"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        print(name, "render exit", r.returncode); print(r.stdout[-2500:]); print(r.stderr[-1500:])
"""),
        code("""
# Package everything the user needs into one zip (checkpoints: best/latest/final only)
import zipfile, glob, os
out = "/kaggle/working/experiment_g_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
    for pat in ["*.log", "experiment_g_curves.png", "results/demo/*", "configs/experiment_g_*.yaml",
                "results/experiments/experiment_g_*/*.json*",
                "results/experiments/experiment_g_*/checkpoints/checkpoint_best.pkl",
                "results/experiments/experiment_g_*/checkpoints/checkpoint_latest.pkl",
                "results/experiments/experiment_g_*/checkpoints/checkpoint_final.pkl"]:
        for f in glob.glob(os.path.join(ROOT, pat)):
            z.write(f, os.path.relpath(f, ROOT))
print("[✓] Saved", out, f"({os.path.getsize(out)/1e6:.1f} MB)")
"""),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1))
    print(f"[✓] Wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB, payload {len(payload)/1024:.0f} KB, {len(FILES)} files)")


if __name__ == "__main__":
    main()
