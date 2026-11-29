"""Builds the SELF-CONTAINED Kaggle notebook for Experiment J: one policy for README terrains 1-4.

    python scripts/build_experiment_j_notebook.py            # warm start: m4/policies/i_flat_gait_final.pkl
    -> notebooks/experiment_j_kaggle.ipynb  (+ notebooks/experiment_j/ with kernel-metadata.json for `kaggle kernels push`)

Runs (one per T4, both fine-tuned from the Experiment I flat-gait FINAL checkpoint):
    experiment_j_all_terrains        gentle_slopes + rolling_hills + rough_terrain + steep_slopes_obstacles,
                                     with a 7 x 5 height scan
    experiment_j_all_terrains_blind  same, without the height scan (ablation: history encoder only)
With a single GPU only the first run is trained. The warm-start checkpoint is read from the attached output of
the Experiment I notebook (minhtom/notebookd39f77875e) and checked by md5; the notebook refuses to train without it.
"""

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "experiment_j_kaggle.ipynb"
KERNEL_DIR = ROOT / "notebooks" / "experiment_j"
EXP_I_KERNEL = "minhtom/notebookd39f77875e"
CATEGORIES = ["gentle_slopes", "rolling_hills", "rough_terrain", "steep_slopes_obstacles"]

RUNS = [  # (name, minutes) -- Kaggle sessions stop at 12 h; setup + evaluation need ~1 h
    ("experiment_j_all_terrains", 570),
    ("experiment_j_all_terrains_blind", 570),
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
WARM_ARC = "warm_start/i_flat_gait_final.pkl"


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
    ap.add_argument("--warm-start-ckpt", default=str(ROOT / "m4" / "policies" / "i_flat_gait_final.pkl"),
                    help="local copy of the I flat-gait final checkpoint (only its md5 is embedded; the file itself "
                         "is read from the attached Kaggle input because Kaggle notebooks must be < 1 MB)")
    ap.add_argument("--minutes", type=int, default=None, help="override the training minutes of every run")
    args = ap.parse_args()
    runs = [(n, args.minutes or m) for n, m in RUNS]
    import hashlib
    warm_md5 = hashlib.md5(Path(args.warm_start_ckpt).read_bytes()).hexdigest()
    payload = build_payload([])
    chunks = [payload[i:i + 100] for i in range(0, len(payload), 100)]
    payload_src = "PAYLOAD = (\n" + "\n".join(f'    "{c}"' for c in chunks) + "\n)\n"
    runs_src = "RUN_MINUTES = {\n" + "".join(f'    "{n}": {m},\n' for n, m in runs) + "}\n"
    runs_src += f"CATEGORIES = {CATEGORIES!r}\n"

    cells = [
        md("""
# Unitree G1 — M4 Experiment J: one policy for README terrains 1–4

**Settings:** Accelerator **GPU T4 x2**, Internet **ON**, input = output of the Experiment I notebook
(`minhtom/notebookd39f77875e`) → *Save Version → Save & Run All*.

| Run (one T4 each) | Observation |
|---|---|
| `experiment_j_all_terrains` | proprioception + gait clock + **7×5 height scan** (95-D) |
| `experiment_j_all_terrains_blind` | proprioception + gait clock only (60-D), ablation; skipped with one GPU |

Both runs train ONE policy on a grid of 4 terrain categories × 10 difficulty levels (gentle slopes, rolling hills,
rough terrain, steep slopes + obstacles), warm-started from the Experiment I flat-gait final checkpoint.
New in J vs I: all envs start at d = 0; demotion also when a time-out covered < 50 % of the commanded
distance; standing-compatible rewards are gated by forward progress; 2048 envs; ~9.5 h per run.
Afterwards: CPU-MuJoCo evaluation + videos of the best checkpoints on all 4 terrains at d = 0 / 0.5 / 1.
Everything ends up in `experiment_j_results.zip`.
"""),
        code(runs_src + """RENDER_AND_EVAL = True
"""),
        code(payload_src + """
import base64, io, os, tarfile, subprocess, sys
ROOT = "/kaggle/working/m4"
os.makedirs(ROOT, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("".join(PAYLOAD))), mode="r:gz") as tar:
    tar.extractall(ROOT, filter="data")
# Warm start = Experiment I flat-gait FINAL checkpoint, read from the attached output of the Experiment I
# notebook. Kaggle notebooks must be < 1 MB, so it is not embedded; any input .pkl with the right md5 is accepted.
import hashlib, shutil
WARM = f"{ROOT}/""" + WARM_ARC + """"
WARM_MD5 = "__WARM_MD5__"
found = [os.path.join(d, f) for d, _, fs in os.walk("/kaggle/input") for f in fs if f.endswith(".pkl")]
found = [f for f in found if hashlib.md5(open(f, "rb").read()).hexdigest() == WARM_MD5]
if not found:
    raise SystemExit("Experiment I flat-gait final checkpoint not found under /kaggle/input -> add the output of the "
                     "Experiment I notebook (minhtom/notebookd39f77875e) as an input. Refusing to train.")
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
# Job queue: every GPU pulls the next run until all runs are done. One GPU -> only the first (height-scan) run.
import os, queue, threading, time
from pathlib import Path
assert ok, "GPU check failed"
if n_gpu < 2:
    first = next(iter(RUN_MINUTES))
    print(f"[!] Only {n_gpu} GPU -> training only {first} (select 'GPU T4 x2' to also run the blind ablation)")
    RUN_MINUTES = {first: RUN_MINUTES[first]}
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
                                 "--exp-name", name, "--warm-start", WARM, "--require-gpu", "--require-warm-start",
                                 "--max-minutes", str(minutes)], cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        status[name] = f"exit {rc}"

threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(max(1, min(n_gpu, 2)))]
for t in threads:
    t.start()
t0 = time.time()
while any(t.is_alive() for t in threads):
    time.sleep(600)
    print(f"----- {(time.time() - t0) / 60:5.1f} min -----")
    for name in RUN_MINUTES:
        st = status.get(name, "queued")
        last = ""
        p = Path(f"{ROOT}/{name}.log")
        if p.exists():
            lines = [l for l in p.read_text().splitlines()
                     if l.startswith(("Iter", "[Eval", "            levels", "[✗]", "Traceback"))]
            last = lines[-1][:400] if lines else ""
        print(f"[{name}] {st} | {last}")
print("All jobs finished:", status)
"""),
        code("""
# Learning curves
import json
from pathlib import Path
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 3, figsize=(22, 9)); axes = axes.ravel()
for name in RUN_MINUTES:
    f = Path(f"{ROOT}/results/experiments/{name}/metrics.jsonl")
    if not f.exists():
        continue
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    st = [r["total_steps"] / 1e6 for r in rows]
    lab = name.replace("experiment_j_", "")
    axes[0].plot(st, [r["rollout/reward_per_step"] for r in rows], label=lab)
    axes[1].plot(st, [r["rollout/mean_vx"] for r in rows], label=lab)
    axes[2].plot(st, [r.get("rollout/progress_gate", 1.0) for r in rows], label=lab)
    for c in CATEGORIES:
        axes[3].plot(st, [r.get(f"rollout/level_{c}", 0.0) for r in rows], label=f"{lab}: {c}")
    ev = [r for r in rows if "eval" in r]
    axes[4].plot([r["total_steps"] / 1e6 for r in ev], [r["eval"]["mean_fwd_dist_m"] for r in ev], "o-", label=lab)
    axes[5].plot([r["total_steps"] / 1e6 for r in ev], [r["eval"]["fall_rate"] for r in ev], "o-", label=lab)
for ax, t in zip(axes, ["reward / step", "rollout vx (m/s, cmd 0.30-0.45)", "progress gate",
                        "mean level per terrain (0-9)", "eval forward distance (10 s, mean of 8 tiles)",
                        "eval fall rate"]):
    ax.set_title(t); ax.set_xlabel("env steps (M)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{ROOT}/experiment_j_curves.png", dpi=110); plt.show()
for name in RUN_MINUTES:
    s = Path(f"{ROOT}/results/experiments/{name}/train_summary.json")
    if s.exists():
        d = json.loads(s.read_text()); b = d.get("best_eval") or {}
        print(name, {k: d.get(k) for k in ["stop_reason", "total_transitions", "mean_fps"]},
              "| best eval:", {k: b.get(k) for k in ["mean_fwd_dist_m", "fall_rate"]})
        for e in b.get("per_level", []):
            print(f"    {e.get('terrain')}: {e['mean_fwd_dist_m']:.2f} m, falls {e['fall_count']}")
"""),
        code("""
# CPU-MuJoCo evaluation + videos of the best checkpoints on all 4 terrains (d = 0 / 0.5 / 1, 3 x 20 s each)
import subprocess, os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.makedirs(f"{ROOT}/results/demo", exist_ok=True)
envx = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL="egl", JAX_PLATFORMS="cpu")

def run(cmd, log):
    with open(f"{ROOT}/{log}", "w") as f:
        return subprocess.run(cmd, cwd=ROOT, env=envx, stdout=f, stderr=subprocess.STDOUT).returncode

cmds = []
for name in RUN_MINUTES:
    ck = f"results/experiments/{name}/checkpoints/checkpoint_best.pkl"
    if not (RENDER_AND_EVAL and os.path.exists(f"{ROOT}/{ck}")):
        continue
    for cat in CATEGORIES:
        cmds.append(([sys.executable, "scripts/eval_terrain_cpu.py", "--checkpoint", ck, "--categories", cat,
                      "--difficulties", "0.0", "0.5", "1.0", "--episodes", "3", "--seconds", "20",
                      "--out", f"results/demo/{name}_{cat}_eval.json",
                      "--video", f"results/demo/{name}_{cat}.mp4", "--video-difficulties", "0.5", "1.0"],
                     f"eval_{name}_{cat}.log"))
with ThreadPoolExecutor(max_workers=4) as ex:
    rcs = list(ex.map(lambda c: run(*c), cmds))
for (c, log), rc in zip(cmds, rcs):
    print(f"[{log}] exit {rc}")
    print("\\n".join(l for l in Path(f"{ROOT}/{log}").read_text().splitlines()
                    if l.strip().startswith(tuple(CATEGORIES)) or "Error" in l)[-1500:])
"""),
        code("""
import zipfile, glob, os
out = "/kaggle/working/experiment_j_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
    for pat in ["*.log", "experiment_j_curves.png", "results/demo/*", "configs/experiment_j_*.yaml",
                "results/experiments/experiment_j_*/*.json*",
                "results/experiments/experiment_j_*/checkpoints/checkpoint_best.pkl",
                "results/experiments/experiment_j_*/checkpoints/checkpoint_final.pkl"]:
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
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    (KERNEL_DIR / OUT.name).write_text(OUT.read_text())
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps({
        "id": "minhtom/unitree-g1-m4-experiment-j-all-terrains",
        "title": "Unitree G1 M4 Experiment J All Terrains",
        "code_file": OUT.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "keywords": ["gpu", "reinforcement-learning", "robotics"],
        "dataset_sources": [], "kernel_sources": [EXP_I_KERNEL], "competition_sources": [], "model_sources": [],
    }, indent=2))
    print(f"[✓] Wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB, payload {len(payload)/1024:.0f} KB, {len(FILES)} files, warm md5 {warm_md5})")


if __name__ == "__main__":
    main()
