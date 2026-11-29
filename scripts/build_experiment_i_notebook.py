"""Builds the SELF-CONTAINED Kaggle notebook for Experiment I: one policy per README terrain.

    python scripts/build_experiment_i_notebook.py --warm-start-ckpt \
        results/kaggle_experiment_g/results/experiments/experiment_g_style_s1/checkpoints/checkpoint_best.pkl
    -> notebooks/experiment_i_kaggle.ipynb

Runs (all fine-tuned from the embedded Experiment G seed-1 checkpoint, heading command + mirror-symmetry loss):
    experiment_i_flat_gait               Level 0  flat ground, gait / anti-limp focus
    experiment_i_gentle_slopes           Level 1
    experiment_i_rolling_hills           Level 2
    experiment_i_rough_terrain           Level 3
    experiment_i_steep_slopes_obstacles  Level 4
The 5 jobs are queued on the available GPUs (longest first). The notebook refuses to train if the
warm-start checkpoint is missing.
"""

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "experiment_i_kaggle.ipynb"

RUNS = [  # (name, minutes)
    ("experiment_i_steep_slopes_obstacles", 70),
    ("experiment_i_rough_terrain", 50),
    ("experiment_i_gentle_slopes", 50),
    ("experiment_i_rolling_hills", 50),
    ("experiment_i_flat_gait", 40),
]

FILES = sorted(p for p in (ROOT / "src").rglob("*.py") if "__pycache__" not in p.parts) + [
    ROOT / "scripts" / "train_m4_gpu.py",
    ROOT / "scripts" / "render_experiment_e.py",
    ROOT / "scripts" / "eval_terrain_cpu.py",
    ROOT / "scripts" / "analyze_gait_symmetry.py",
    ROOT / "configs" / "terrain.yaml",
] + [ROOT / "configs" / f"{name}.yaml" for name, _ in RUNS] + [
    ROOT / "assets" / "unitree_g1" / f for f in ("scene_mjx.xml", "g1_mjx.xml", "scene.xml", "g1.xml")
]
WARM_ARC = "warm_start/experiment_g_style_s1_best.pkl"


def build_payload(extra):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for p in FILES + extra:
            arc = WARM_ARC if p in extra else str(p.relative_to(ROOT))
            info = tar.gettarinfo(str(p), arcname=arc)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 1735689600
            with open(p, "rb") as f:
                tar.addfile(info, f)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-start-ckpt", required=True,
                    help="local copy of the G s1 checkpoint (only its md5 is embedded; the file itself is read "
                         "from the attached Kaggle input because Kaggle notebooks must be < 1 MB)")
    args = ap.parse_args()
    import hashlib
    warm_md5 = hashlib.md5(Path(args.warm_start_ckpt).read_bytes()).hexdigest()
    payload = build_payload([])
    chunks = [payload[i:i + 100] for i in range(0, len(payload), 100)]
    payload_src = "PAYLOAD = (\n" + "\n".join(f'    "{c}"' for c in chunks) + "\n)\n"
    runs_src = "RUN_MINUTES = {\n" + "".join(f'    "{n}": {m},\n' for n, m in RUNS) + "}\n"

    cells = [
        md("""
# Unitree G1 — M4 Experiment I: one policy per README terrain

**Settings:** Accelerator **GPU T4 x2**, Internet **ON**, input = output of notebook *Unitree G1 M4 Experiment G Style* → *Save Version → Save & Run All*.

| Run | Terrain (README level) |
|---|---|
| `experiment_i_flat_gait` | 0 – Flat ground: gait refinement (anti-limp mirror-symmetry loss + heading command) |
| `experiment_i_gentle_slopes` | 1 – Gentle slopes, 2.3°→10.2° |
| `experiment_i_rolling_hills` | 2 – Rolling hills, amplitude 0.08→0.40 m |
| `experiment_i_rough_terrain` | 3 – Rough terrain, ±0.02→±0.10 m |
| `experiment_i_steep_slopes_obstacles` | 4 – Steep slopes 6.8°→19.3° + stairs + platforms 0.06→0.25 m |

All runs fine-tune from the Experiment G seed-1 checkpoint, read from the attached input *Unitree G1 M4 Experiment G Style* (notebook output; the notebook stops if it is missing or its md5 differs).
Terrain runs use 10 difficulty tiles with a walk-further-to-level-up curriculum. Jobs are queued on both T4s,
longest first. Afterwards: flat video + left/right step-length analysis, and a CPU-MuJoCo evaluation + video of
each terrain policy on its own terrain at d = 0 / 0.5 / 1. Everything ends up in `experiment_i_results.zip`.
"""),
        code(runs_src + """RENDER_AND_EVAL = True
"""),
        code(payload_src + """
import base64, io, os, tarfile, subprocess, sys
ROOT = "/kaggle/working/m4"
os.makedirs(ROOT, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("".join(PAYLOAD))), mode="r:gz") as tar:
    tar.extractall(ROOT, filter="data")
# Warm start = Experiment G seed-1 best checkpoint, read from the attached input
# "Unitree G1 M4 Experiment G Style" (notebook output). Kaggle notebooks must be < 1 MB, so it is not embedded.
import hashlib, shutil
WARM = f"{ROOT}/""" + WARM_ARC + """"
WARM_MD5 = "__WARM_MD5__"
found = [os.path.join(d, f) for d, _, fs in os.walk("/kaggle/input") for f in fs
         if f == "checkpoint_best.pkl" and d.replace(os.sep, "/").endswith("experiment_g_style_s1/checkpoints")]
found = [f for f in found if hashlib.md5(open(f, "rb").read()).hexdigest() == WARM_MD5]
if not found:
    raise SystemExit("Experiment G seed-1 checkpoint not found under /kaggle/input -> add the output of the notebook "
                     "'Unitree G1 M4 Experiment G Style' as an input (Add Input -> Notebooks). Refusing to train.")
os.makedirs(os.path.dirname(WARM), exist_ok=True)
shutil.copy(found[0], WARM)
print("[✓] Project code written to", ROOT, "| warm start:", found[0], "(md5 OK)")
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
jax_v = (subprocess.run([sys.executable, "-c", "import jax; print(jax.__version__)"],
                        capture_output=True, text=True).stdout.strip().splitlines() or [""])[-1]
print("Preinstalled JAX:", jax_v)
ok = False
if jax_v and sh(f'pip install -q "jax=={jax_v}" "jaxlib=={jax_v}" {LIBS}') == 0:
    ok = check()
if not ok:
    print("[!] Stack A failed -> installing a consistent jax[cuda13]==0.12.1 stack")
    sh("pip uninstall -y -q jax-cuda12-plugin jax-cuda12-pjrt")
    sh(f'pip install -q -U "jax[cuda13]==0.12.1" {LIBS}')
    ok = check()
if not ok:
    raise SystemExit("JAX cannot compile on the GPU -> stopping now to avoid wasting GPU quota.")
n_gpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
print("[✓] GPUs:", n_gpu)
"""),
        code("""
# Job queue: every GPU pulls the next run (longest first) until all 5 are done.
import os, queue, threading, time
from pathlib import Path
assert ok, "GPU check failed"
jobs = queue.Queue()
for name, minutes in sorted(RUN_MINUTES.items(), key=lambda kv: -kv[1]):
    jobs.put((name, minutes))
status = {}

def worker(gpu):
    while True:
        try:
            name, minutes = jobs.get_nowait()
        except queue.Empty:
            return
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_PREALLOCATE="false",
                   XLA_PYTHON_CLIENT_MEM_FRACTION="0.85", PYTHONPATH=ROOT, MUJOCO_GL="egl")
        status[name] = f"running on GPU {gpu}"
        with open(f"{ROOT}/{name}.log", "w") as log:
            rc = subprocess.run([sys.executable, "-u", "scripts/train_m4_gpu.py", "--config", f"configs/{name}.yaml",
                                 "--exp-name", name, "--warm-start", WARM, "--require-gpu",
                                 "--max-minutes", str(minutes)], cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        status[name] = f"exit {rc}"

threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(max(1, min(n_gpu, 2)))]
for t in threads:
    t.start()
t0 = time.time()
while any(t.is_alive() for t in threads):
    time.sleep(180)
    print(f"----- {(time.time() - t0) / 60:5.1f} min -----")
    for name in RUN_MINUTES:
        st = status.get(name, "queued")
        last = ""
        p = Path(f"{ROOT}/{name}.log")
        if p.exists():
            lines = [l for l in p.read_text().splitlines() if l.startswith(("Iter", "[Eval", "            levels"))]
            last = lines[-1][:220] if lines else ""
        print(f"[{name}] {st} | {last}")
print("All jobs finished:", status)
"""),
        code("""
# Learning curves
import json
from pathlib import Path
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 5, figsize=(30, 4.5))
for name in RUN_MINUTES:
    f = Path(f"{ROOT}/results/experiments/{name}/metrics.jsonl")
    if not f.exists():
        continue
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    st = [r["total_steps"] / 1e6 for r in rows]
    lab = name.replace("experiment_i_", "")
    axes[0].plot(st, [r["rollout/reward_per_step"] for r in rows], label=lab)
    axes[1].plot(st, [r["rollout/mean_ep_length"] for r in rows], label=lab)
    axes[2].plot(st, [r.get("rollout/terrain_level_mean", 0.0) for r in rows], label=lab)
    axes[3].plot(st, [r.get("symmetry_loss", 0.0) for r in rows], label=lab)
    ev = [r for r in rows if "eval" in r]
    axes[4].plot([r["total_steps"] / 1e6 for r in ev], [r["eval"]["mean_fwd_dist_m"] for r in ev], "o-", label=lab)
for ax, t in zip(axes, ["reward / step", "episode length", "mean terrain level (0-9)", "symmetry loss",
                        "eval forward distance (10 s, mean of eval levels)"]):
    ax.set_title(t); ax.set_xlabel("env steps (M)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{ROOT}/experiment_i_curves.png", dpi=110); plt.show()
for name in RUN_MINUTES:
    s = Path(f"{ROOT}/results/experiments/{name}/train_summary.json")
    if s.exists():
        d = json.loads(s.read_text()); b = d.get("best_eval") or {}
        print(name, {k: d.get(k) for k in ["stop_reason", "total_transitions", "mean_fps"]},
              "| best eval:", {k: b.get(k) for k in ["mean_fwd_dist_m", "fall_rate", "mean_abs_lateral_drift_m"]},
              "| per level:", [(e["level"], round(e["mean_fwd_dist_m"], 2), e["fall_count"]) for e in b.get("per_level", [])])
"""),
        code("""
# Videos + evaluations (CPU MuJoCo for terrains; MJX render for flat) + left/right gait symmetry
import subprocess, os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.makedirs(f"{ROOT}/results/demo", exist_ok=True)
envx = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL="egl", CUDA_VISIBLE_DEVICES="0",
            XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.3")

def run(cmd, log):
    with open(f"{ROOT}/{log}", "w") as f:
        return subprocess.run(cmd, cwd=ROOT, env=envx, stdout=f, stderr=subprocess.STDOUT).returncode

cmds = []
flat_ck = "results/experiments/experiment_i_flat_gait/checkpoints/checkpoint_best.pkl"
if RENDER_AND_EVAL and os.path.exists(f"{ROOT}/{flat_ck}"):
    cmds.append(([sys.executable, "scripts/render_experiment_e.py", "--checkpoint", flat_ck,
                  "--output-video", "results/demo/experiment_i_flat_gait_best.mp4",
                  "--output-metrics", "results/demo/experiment_i_flat_gait_best_metrics.json",
                  "--episodes", "3", "--max-steps", "500"], "render_flat.log"))
    cmds.append(([sys.executable, "scripts/analyze_gait_symmetry.py", WARM, flat_ck,
                  flat_ck.replace("checkpoint_best", "checkpoint_final"),
                  "--out", "results/demo/gait_symmetry_G_vs_I.json"], "gait_symmetry.log"))
for name in RUN_MINUTES:
    if name == "experiment_i_flat_gait":
        continue
    ck = f"results/experiments/{name}/checkpoints/checkpoint_best.pkl"
    cat = name.replace("experiment_i_", "")
    if RENDER_AND_EVAL and os.path.exists(f"{ROOT}/{ck}"):
        cmds.append(([sys.executable, "scripts/eval_terrain_cpu.py", "--checkpoint", ck, "--categories", cat,
                      "--difficulties", "0.0", "0.5", "1.0", "--episodes", "3", "--seconds", "20",
                      "--out", f"results/demo/{cat}_terrain_eval.json",
                      "--video", f"results/demo/{cat}_terrain.mp4", "--video-difficulties", "0.5", "1.0"],
                     f"eval_{cat}.log"))
with ThreadPoolExecutor(max_workers=3) as ex:
    rcs = list(ex.map(lambda c: run(*c), cmds))
for (c, log), rc in zip(cmds, rcs):
    print(f"[{log}] exit {rc}")
    print("\\n".join(l for l in Path(f"{ROOT}/{log}").read_text().splitlines()
                    if not any(k in l for k in ("warp", "GLFW", "warnings.warn")))[-1500:])
"""),
        code("""
import zipfile, glob, os
out = "/kaggle/working/experiment_i_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
    for pat in ["*.log", "experiment_i_curves.png", "results/demo/*", "configs/experiment_i_*.yaml",
                "results/experiments/experiment_i_*/*.json*",
                "results/experiments/experiment_i_*/checkpoints/checkpoint_best.pkl",
                "results/experiments/experiment_i_*/checkpoints/checkpoint_final.pkl"]:
        for f in glob.glob(os.path.join(ROOT, pat)):
            z.write(f, os.path.relpath(f, ROOT))
print("[✓] Saved", out, f"({os.path.getsize(out)/1e6:.1f} MB)")
"""),
    ]
    for c in cells:
        c["source"] = [l.replace("__WARM_MD5__", warm_md5) for l in c["source"]]
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"},
                     "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(nb, indent=1))
    assert OUT.stat().st_size < 1_000_000, "Kaggle rejects notebooks >= 1 MB"
    print(f"[✓] Wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB, payload {len(payload)/1024:.0f} KB, {len(FILES)} files, warm md5 {warm_md5})")


if __name__ == "__main__":
    main()
