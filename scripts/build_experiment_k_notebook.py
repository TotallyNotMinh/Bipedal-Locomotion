"""Build the Kaggle notebook of Experiment K (robust one-policy-for-all-terrains, warm start from J).

    python scripts/build_experiment_k_notebook.py  ->  notebooks/experiment_k/{ipynb, kernel-metadata.json}

Training (one run per T4), then: checkpoint selection on validation seeds (505, 606) under TWO simulator stacks, then
a final report of the selected checkpoints on test seeds (101, 202, 303) that neither training nor selection used.
"""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_experiment_j_notebook as J  # noqa: E402

RUNS = {"experiment_k_robust": 525, "experiment_k_nodr": 525}
J.FILES = [p for p in J.FILES if not p.name.startswith("experiment_j_")] + [
    ROOT / "configs" / f"{n}.yaml" for n in RUNS]
WARM_MD5 = "5b969e9cb54f856496d4612ac0775c65"     # Experiment J height-scan checkpoint_best.pkl
nbj = json.loads((ROOT / "notebooks/experiment_j_kaggle.ipynb").read_text())
cell = lambda i: "".join(nbj["cells"][i]["source"])


def sub(s, a, b):
    assert s.count(a) == 1, (s.count(a), a)
    return s.replace(a, b)


p64 = J.build_payload([])
setup = "T_START = __import__('time').time()\n" + "PAYLOAD = (\n" + "\n".join(
    f'    "{p64[i:i + 100]}"' for i in range(0, len(p64), 100)) + "\n)\n" + cell(2)[cell(2).index("import base64"):]
setup = sub(setup, "f5d4132bed57acc03d28e1d55c0f8691", WARM_MD5)
setup = setup.replace("i_flat_gait_final.pkl", "j_scan_best.pkl")
setup = sub(setup, "Experiment I flat-gait final checkpoint not found under /kaggle/input -> add the output of the ",
            "Experiment J scan checkpoint not found under /kaggle/input -> add the output of the ")
setup = sub(setup, "Experiment I notebook (minhtom/notebookd39f77875e) as an input",
            "Experiment J notebook (minhtom/unitree-g1-m4-experiment-j-all-terrains) as an input")
libs, train = cell(3), cell(4)

EVAL = r'''
import json, shutil, time
from concurrent.futures import ThreadPoolExecutor
CATS = ["gentle_slopes", "rolling_hills", "rough_terrain", "steep_slopes_obstacles"]
DEADLINE = T_START + 11.3 * 3600          # the session is killed at 12 h and would lose every output
OUT = f"{ROOT}/eval_k"; os.makedirs(OUT, exist_ok=True)
STACKS = {"A_mj401": "mujoco==4.0.1 mujoco-mjx==4.0.1 jax==0.11.1 jaxlib==0.11.1 flax==0.12.12 optax==0.2.9",
          "B_mj340": "mujoco==3.4.0 mujoco-mjx==3.4.0 jax==0.6.2 jaxlib==0.6.2 flax==0.10.7 optax numpy==2.2.6"}
PYS = {}
for arm, pkgs in STACKS.items():
    v = f"/tmp/venv_{arm}"
    r = subprocess.run(f"(python -m venv {v} || (pip install -q virtualenv && python -m virtualenv -q {v})) && "
                       f"{v}/bin/pip install -q {pkgs} pyyaml pillow imageio-ffmpeg && "
                       f"{v}/bin/python -c 'import mujoco, jax, flax; print(mujoco.__version__, jax.__version__)'",
                       shell=True, capture_output=True, text=True)
    print(arm, "exit", r.returncode, r.stdout[-200:], r.stderr[-300:] if r.returncode else "")
    if r.returncode == 0: PYS[arm] = f"{v}/bin/python"

env_cpu = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL="egl", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1")
def ev(job):
    tag, ck, arm, seed, cat, extra = job
    left = DEADLINE - time.time()
    if left < 60: return None
    n = f"{OUT}/{tag}_{arm}_s{seed}_{cat}"
    with open(n + ".log", "w") as f:
        try:
            subprocess.run([PYS[arm], "scripts/eval_terrain_cpu.py", "--checkpoint", ck, "--categories", cat,
                            "--difficulties", "0.5", "1.0", "--episodes", "3", "--seconds", "20", "--seed", str(seed),
                            "--out", n + ".json"] + extra, cwd=ROOT, env=env_cpu, stdout=f,
                           stderr=subprocess.STDOUT, timeout=left)
        except subprocess.TimeoutExpired:
            return None
    return json.load(open(n + ".json"))["results"] if os.path.exists(n + ".json") else None
def run_jobs(jobs):
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        return list(ex.map(ev, jobs))

# 1. selection on validation seeds: best / final / one mid-run snapshot of each run, hardest terrains only
sel_jobs, meta, SELECTED = [], [], {}
for name in RUN_MINUTES:
    d = f"{ROOT}/results/experiments/{name}/checkpoints"
    snaps = sorted(f for f in (os.listdir(d) if os.path.isdir(d) else []) if f[11:-4].isdigit())
    cands = [c for c in ["checkpoint_best.pkl", "checkpoint_final.pkl"] + snaps[len(snaps) // 2:][:1]
             if os.path.exists(f"{d}/{c}")]
    for c in cands:
        for arm in PYS:
            for seed in (505, 606):
                for cat in CATS[2:]:
                    sel_jobs.append((f"val_{name}_{c[:-4]}", f"{d}/{c}", arm, seed, cat, []))
                    meta.append((name, f"{d}/{c}"))
score = {}
for m, r in zip(meta, run_jobs(sel_jobs)):
    s = score.setdefault(m, [0, 0])
    for x in (r or []):
        s[0] += x["episodes"] - x["falls"]; s[1] += x["episodes"]
for (name, ck), (a, b) in score.items():
    print(f"val {name} {os.path.basename(ck)}: survived {a}/{b}")
for name in RUN_MINUTES:
    c = [(a / b, ck) for (n, ck), (a, b) in score.items() if n == name and b]
    full = max([b for (n, _), (a, b) in score.items() if n == name] or [0])
    c = [(a / b, ck) for (n, ck), (a, b) in score.items() if n == name and b == full and b]   # equal sample sizes only
    if c:
        SELECTED[name] = max(c, key=lambda t: t[0])[1]
        shutil.copy(SELECTED[name], f"{ROOT}/results/experiments/{name}/checkpoints/checkpoint_selected.pkl")
print("selected:", SELECTED)

# 2. report on test seeds (never used for training or selection)
test_jobs = [(f"test_{n}", ck, arm, s, cat, []) for s in (101, 202, 303) for n, ck in SELECTED.items()
             for arm in PYS for cat in CATS]
tab = {}
for j, r in zip(test_jobs, run_jobs(test_jobs)):
    for x in (r or []):
        t = tab.setdefault((j[0], j[2], j[4], x["difficulty"]), [0, 0, 0.0])
        t[0] += x["episodes"] - x["falls"]; t[1] += x["episodes"]; t[2] += x["mean_fwd_dist_m"] * x["episodes"]
for k, (a, b, d) in sorted(tab.items()):
    print(*k, f"survived {a}/{b}, mean {d / b:.2f} m")
json.dump([dict(run=k[0], stack=k[1], terrain=k[2], d=k[3], survived=a, n=b, mean_dist=d / b)
           for k, (a, b, d) in tab.items()], open(f"{ROOT}/test_summary.json", "w"), indent=1)

# 3. videos of the selected checkpoints (test seed 101)
run_jobs([(f"video_{n}", ck, "A_mj401", 101, cat, ["--episodes", "1", "--video", f"{OUT}/{n}_{cat}.mp4"])
          for n, ck in SELECTED.items() for cat in CATS if "A_mj401" in PYS])
'''
ZIP = r'''
import zipfile, glob
out = "/kaggle/working/experiment_k_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
    for pat in ["*.log", "*.json", "eval_k/*", "configs/experiment_k_*.yaml", "results/experiments/experiment_k_*/*.json*",
                "results/experiments/experiment_k_*/checkpoints/checkpoint_[bfs]*.pkl"]:
        for f in glob.glob(os.path.join(ROOT, pat)):
            z.write(f, os.path.relpath(f, ROOT))
subprocess.run(["rm", "-rf", f"{ROOT}/assets"])      # meshes made the J download hang
print("[✓] Saved", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")
'''
SAFE = "try:\n" + "\n".join("    " + l for l in EVAL.strip().splitlines()) + \
       "\nexcept Exception:\n    import traceback; traceback.print_exc()   # still save the checkpoints\n"
cells = [J.md("# Unitree G1 — M4 Experiment K: robust policy for README terrains 1–4\nGPU T4 x2, internet on, input = output of "
              "`minhtom/unitree-g1-m4-experiment-j-all-terrains`."),
         J.code("RUN_MINUTES = " + json.dumps(RUNS) + "\n")] + [J.code(s) for s in (setup, libs, train, SAFE, ZIP)]
for c in cells[1:]:
    ast.parse("".join(c["source"]))
nb = {"cells": cells, "metadata": nbj["metadata"], "nbformat": 4, "nbformat_minor": nbj["nbformat_minor"]}
out = ROOT / "notebooks/experiment_k"
out.mkdir(parents=True, exist_ok=True)
(out / "experiment_k_kaggle.ipynb").write_text(json.dumps(nb))
m = json.loads((ROOT / "notebooks/experiment_j/kernel-metadata.json").read_text())
m.update(id="minhtom/unitree-g1-m4-experiment-k-robust", title="Unitree G1 M4 Experiment K Robust",
         code_file="experiment_k_kaggle.ipynb", kernel_sources=["minhtom/unitree-g1-m4-experiment-j-all-terrains"])
(out / "kernel-metadata.json").write_text(json.dumps(m, indent=2))
print("notebook bytes:", (out / "experiment_k_kaggle.ipynb").stat().st_size)
