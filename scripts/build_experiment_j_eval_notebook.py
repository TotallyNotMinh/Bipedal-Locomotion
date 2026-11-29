"""Build a CPU-only Kaggle notebook that re-evaluates the Experiment J best checkpoints.

Arm A: the exact library stack of the Experiment J run. Arm B: the local (macOS) stack. Same code, same machine.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = json.loads((ROOT / "notebooks/experiment_j_kaggle.ipynb").read_text())
setup = "".join(J["cells"][2]["source"])
head, tail = setup.index("# Warm start ="), setup.index("if not os.path.exists(f\"{ROOT}/assets")
setup = setup[:head] + setup[tail:]          # same code payload and meshes as the run, no warm start
setup += "\nopen(f\"{ROOT}/scripts/eval_terrain_cpu.py\", \"w\").write(" + repr(
    (ROOT / "scripts/eval_terrain_cpu.py").read_text()) + ")\n"

RUN = r'''
import glob, hashlib, json, time, zipfile
from concurrent.futures import ThreadPoolExecutor
MD5 = {"5b969e9cb54f856496d4612ac0775c65": "scan", "b6182bd71d09437e0f8cf9aa34819ef5": "blind"}
CK = {}
for d, _, fs in os.walk("/kaggle/input"):
    for f in fs:
        if f.endswith(".pkl"):
            p = os.path.join(d, f); h = hashlib.md5(open(p, "rb").read()).hexdigest()
            if h in MD5: CK[MD5[h]] = p
        elif f == "experiment_j_results.zip":
            z = zipfile.ZipFile(os.path.join(d, f))
            for n in z.namelist():
                if n.endswith(".pkl") and hashlib.md5(z.read(n)).hexdigest() in MD5:
                    k = MD5[hashlib.md5(z.read(n)).hexdigest()]
                    open(f"/tmp/{k}.pkl", "wb").write(z.read(n)); CK.setdefault(k, f"/tmp/{k}.pkl")
assert len(CK) == 2, f"checkpoints not found: {CK}"
print(CK, "CPUs:", os.cpu_count(), sys.version)

STACKS = {
    "A_mj401": "mujoco==4.0.1 mujoco-mjx==4.0.1 jax==0.11.1 jaxlib==0.11.1 flax==0.12.12 optax==0.2.9",
    "B_mj340": "mujoco==3.4.0 mujoco-mjx==3.4.0 jax==0.6.2 jaxlib==0.6.2 flax==0.10.7 optax numpy==2.2.6",
}
PY, ARMS = {}, {}
for arm, libs in STACKS.items():
    v = f"/tmp/venv_{arm}"
    r = subprocess.run(f"(python -m venv {v} || (pip install -q virtualenv && python -m virtualenv -q {v})) && "
                       f"{v}/bin/pip install -q {libs} pyyaml pillow imageio-ffmpeg && "
                       f"{v}/bin/python -c 'import mujoco, jax, numpy; print(mujoco.__version__, jax.__version__, numpy.__version__)'",
                       shell=True, capture_output=True, text=True)
    print(arm, r.returncode, r.stdout[-300:], r.stderr[-800:])
    if r.returncode == 0: PY[arm] = f"{v}/bin/python"
assert "A_mj401" in PY, "stack A failed"

OUT = "/kaggle/working/eval_j"; os.makedirs(OUT, exist_ok=True)
CATS = ["gentle_slopes", "rolling_hills", "rough_terrain", "steep_slopes_obstacles"]
jobs = [(a, k, s, c) for s in (42, 101, 202, 303) for a in PY for k in CK for c in CATS]
env = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL="egl", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1")
def go(j):
    a, k, s, c = j; n = f"{OUT}/{a}_{k}_s{s}_{c}"
    with open(n + ".log", "w") as f:
        rc = subprocess.run([PY[a], "scripts/eval_terrain_cpu.py", "--checkpoint", CK[k], "--categories", c,
                             "--difficulties", "0.5", "1.0", "--episodes", "3", "--seconds", "20", "--seed", str(s),
                             "--out", n + ".json"], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"{time.strftime('%H:%M:%S')} {os.path.basename(n)} exit {rc}", flush=True)
    if rc: print(open(n + ".log").read()[-1500:], flush=True)
    return rc
t0 = time.time()
with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
    rcs = list(ex.map(go, jobs))
print("failed jobs:", sum(r != 0 for r in rcs), "/", len(jobs), f"| {(time.time() - t0) / 60:.0f} min")
for a in PY:
    for k in CK:
        for c in CATS:
            for d in (0, 1):
                row = []
                for s in (42, 101, 202, 303):
                    f = f"{OUT}/{a}_{k}_s{s}_{c}.json"
                    if os.path.exists(f):
                        r = json.load(open(f))["results"][d]
                        row.append(f"s{s}: {r['episodes'] - r['falls']}/{r['episodes']} {r['mean_fwd_dist_m']:.2f}m")
                print(a, k, c, "d=0.5" if d == 0 else "d=1.0", "|", "  ".join(row))
shutil_rm = subprocess.run("rm -rf /kaggle/working/m4", shell=True)  # keep the output small (no meshes)
assert not any(rcs), "some evaluations failed"
'''
ast.parse(setup); ast.parse(RUN)
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.splitlines(keepends=True)}
nb = {"cells": [code(setup), code(RUN)], "metadata": J["metadata"], "nbformat": 4, "nbformat_minor": J["nbformat_minor"]}
out = ROOT / "notebooks/experiment_j_eval"
out.mkdir(parents=True, exist_ok=True)
(out / "experiment_j_eval_kaggle.ipynb").write_text(json.dumps(nb))
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "minhtom/unitree-g1-m4-experiment-j-eval", "title": "Unitree G1 M4 Experiment J Eval",
    "code_file": "experiment_j_eval_kaggle.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
    "kernel_sources": ["minhtom/unitree-g1-m4-experiment-j-all-terrains"], "competition_sources": [], "model_sources": []}, indent=2))
print(sum(len(c) for c in (setup, RUN)), "chars")
