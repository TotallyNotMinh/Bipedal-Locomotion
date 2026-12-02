"""Build the self-contained Kaggle notebook from the current trainer sources."""

import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from textwrap import dedent, wrap
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "kaggle/m1-baseline.ipynb"
BASE_COMMIT = "482f6b669ebbfe56b00f2f87ba4dfe109e87dcfa"
SOURCE_FILES = (
    "scripts/audit_flat_task.py",
    "scripts/evaluate_walking.py",
    "scripts/kaggle_segments.py",
    "scripts/render_m3_replay.py",
    "scripts/train_kaggle.py",
    "src/training/m3_pilot.py",
    "src/training/m3_scene.py",
    "src/training/segments.py",
)


def source_archive():
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in SOURCE_FILES:
            entry = ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


def cell(kind, ident, source):
    result = dict(cell_type=kind, id=ident, metadata={}, source=dedent(source).lstrip("\n").splitlines(True))
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook():
    archive = source_archive()
    encoded = "\n".join([wrap(base64.b64encode(archive).decode(), 100)[0],
                         *("                " + line for line in wrap(base64.b64encode(archive).decode(), 100)[1:])])
    return dict(nbformat=4, nbformat_minor=5,
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        cells=[
            cell("markdown", "intro", """
                # Saved G1 walking training on Kaggle

                Select **GPU T4 x2**, turn **Internet on**, and attach the G1 robot-assets dataset.
                Run all cells from the top. The default `stage = "prepare"` audits the flat task and
                benchmarks PPO. Save that notebook run. In a fresh notebook copy, attach its output,
                set `stage = "m1"`, and run version 1. Later versions attach the previous run and
                increment `version`. Use `stage = "m3"` only after M1 passes; use `stage = "compare"`
                only after M3 passes. The preparation output is needed for the first segment of
                each model. Attach the robot-assets dataset to each training copy. The notebook
                finds unique attached outputs automatically.

                This notebook carries the current trainer source, so it works with the pinned
                repository checkout without a Git push. Outputs stay under `/kaggle/working`.
                A session may need to build the pinned training environment before the first run.
            """),
            cell("code", "configure", """
                import base64
                from hashlib import sha256
                from io import BytesIO
                import json
                import os
                from pathlib import Path
                import shutil
                import subprocess
                import sys
                from tempfile import gettempdir
                from zipfile import ZipFile

                stage = "prepare"  # prepare, m1, m3, or compare
                version = 1       # M1/M3 segment number; increment in each saved Kaggle version
                seed = 42

                # Set an explicit path only if several attached inputs match.
                audit_report_override = None
                benchmark_manifest_override = None
                previous_run_override = None
                m1_gate_override = None
                m3_gate_override = None
                training_python_override = None

                working = Path("/kaggle/working")
                inputs = Path("/kaggle/input")
                repo = working / "Bipedal-Locomotion-Segments"
                env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
                if stage not in {"prepare", "m1", "m3", "compare"}:
                    raise ValueError("stage must be prepare, m1, m3, or compare")
                if stage in {"m1", "m3"} and version < 1:
                    raise ValueError("version must be at least 1")
            """),
            cell("markdown", "source-heading", """
                ## Load the pinned trainer source

                The cell checks out the known repository revision and overlays the trainer files
                bundled with this notebook. It checks the bundle digest before writing files.
            """),
            cell("code", "source", f'''
                base_commit = "{BASE_COMMIT}"
                source_names = {SOURCE_FILES!r}
                source_digest = "{sha256(archive).hexdigest()}"
                source_bytes = base64.b64decode("""{encoded}""")
                if sha256(source_bytes).hexdigest() != source_digest:
                    raise ValueError("Notebook trainer bundle is damaged")
                if not repo.exists():
                    subprocess.run(["git", "clone", "--branch", "m3-kaggle", "--single-branch",
                                    "https://github.com/TotallyNotMinh/Bipedal-Locomotion.git", str(repo)], check=True)
                    subprocess.run(["git", "checkout", base_commit], cwd=repo, check=True)
                head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
                if head != base_commit:
                    raise RuntimeError(f"{{repo}} is at {{head}}; use a fresh Kaggle session or remove this notebook's checkout")
                with ZipFile(BytesIO(source_bytes)) as source:
                    if set(source.namelist()) != set(source_names):
                        raise ValueError("Notebook trainer bundle has unexpected files")
                    for name in source_names:
                        target = repo / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        payload = source.read(name)
                        if not target.is_file() or target.read_bytes() != payload:
                            target.write_bytes(payload)
                print("Trainer source ready:", repo)
            '''),
            cell("markdown", "inputs-heading", """
                ## Find saved inputs

                For version 1 of `m1` or `m3`, attach the saved audit and benchmark. For version
                2 or later, attach the previous segment; its manifest carries the selected PPO
                settings. M3 also needs the passed M1 run. The comparison
                needs the passed M1 and M3 runs. Set an override above if several matches exist.
            """),
            cell("code", "inputs", """
                def load_json(path):
                    return json.loads(Path(path).read_text())

                def choose_file(label, filename, override, predicate=lambda value: True):
                    if override is not None:
                        candidate = Path(override)
                        if candidate.is_dir():
                            direct = candidate / Path(filename).name
                            candidate = direct if direct.is_file() else candidate / filename
                        if not candidate.is_file() or not predicate(load_json(candidate)):
                            raise ValueError(f"{label} override is missing or incompatible: {candidate}")
                        return candidate.resolve()
                    local = working / filename
                    if local.is_file() and predicate(load_json(local)):
                        return local.resolve()
                    matches = sorted(path for path in inputs.rglob(Path(filename).name)
                                     if path.is_file() and predicate(load_json(path)))
                    if len(matches) != 1:
                        raise ValueError(f"Attach exactly one {label} or set its override. Found: {matches}")
                    return matches[0].resolve()

                def choose_run(label, model, requested_version, override=None, passed=False):
                    def matches(path):
                        if not path.is_file():
                            return False
                        value = load_json(path)
                        return (value.get("model") == model and value.get("seed") == seed and
                                (requested_version is None or value.get("version") == requested_version) and
                                (not passed or value.get("status") == "passed"))
                    if override is not None:
                        folder = Path(override).resolve()
                        if not matches(folder / "manifest.json"):
                            raise ValueError(f"{label} override is missing or incompatible: {folder}")
                        return folder
                    local = [p for p in working.glob("*_v*/manifest.json") if matches(p)]
                    attached = [p for p in inputs.rglob("manifest.json") if matches(p)]
                    candidates = local or attached
                    if passed and candidates:
                        latest = max(load_json(p)["version"] for p in candidates)
                        candidates = [p for p in candidates if load_json(p)["version"] == latest]
                    if len(candidates) != 1:
                        raise ValueError(f"Attach exactly one {label} or set its override. Found: {candidates}")
                    return candidates[0].parent.resolve()

                audit_report = benchmark_manifest = previous_run = m1_gate = m3_gate = None
                if stage in {"m1", "m3"}:
                    if version == 1:
                        audit_report = choose_file("flat audit", "g1_flat_audit/flat_task_audit.json",
                                                   audit_report_override, lambda value: value.get("passed") is True)
                        benchmark_manifest = choose_file("PPO benchmark", "g1_benchmark/benchmark.json",
                                                         benchmark_manifest_override,
                                                         lambda value: value.get("selected_profile") == "controlled")
                    else:
                        previous_run = choose_run("previous segment", stage.upper(), version - 1,
                                                  previous_run_override)
                        if load_json(previous_run / "manifest.json")["status"] != "continue":
                            raise ValueError("Previous segment stopped; inspect its saved diagnostics")
                    if stage == "m3":
                        m1_gate = choose_run("passed M1", "M1", None, m1_gate_override, passed=True)
                        if version > load_json(m1_gate / "manifest.json")["version"]:
                            raise ValueError("M3 version exceeds the passed M1 step budget")
                elif stage == "compare":
                    m1_gate = choose_run("passed M1", "M1", None, m1_gate_override, passed=True)
                    m3_gate = choose_run("passed M3", "M3", None, m3_gate_override, passed=True)
                print("Inputs:", {key: str(value) for key, value in {
                    "audit": audit_report, "benchmark": benchmark_manifest,
                    "previous": previous_run, "M1 gate": m1_gate, "M3 gate": m3_gate,
                }.items() if value is not None})
            """),
            cell("markdown", "meshes-heading", """
                ## Load the G1 meshes

                Attach the `robot-assets` dataset containing `results/m3_robot_assets`, or an
                `m3-robot-assets.zip` archive. The cell copies only missing STL files.
            """),
            cell("code", "meshes", '''
                meshes = repo / "results/m3_robot_assets"
                expected_meshes = set("""head_link.STL left_ankle_pitch_link.STL left_ankle_roll_link.STL
                    left_elbow_link.STL left_hip_pitch_link.STL left_hip_roll_link.STL left_hip_yaw_link.STL
                    left_knee_link.STL left_rubber_hand.STL left_shoulder_pitch_link.STL left_shoulder_roll_link.STL
                    left_shoulder_yaw_link.STL left_wrist_pitch_link.STL left_wrist_roll_link.STL
                    left_wrist_yaw_link.STL logo_link.STL pelvis.STL pelvis_contour_link.STL
                    right_ankle_pitch_link.STL right_ankle_roll_link.STL right_elbow_link.STL
                    right_hip_pitch_link.STL right_hip_roll_link.STL right_hip_yaw_link.STL
                    right_knee_link.STL right_rubber_hand.STL right_shoulder_pitch_link.STL
                    right_shoulder_roll_link.STL right_shoulder_yaw_link.STL right_wrist_pitch_link.STL
                    right_wrist_roll_link.STL right_wrist_yaw_link.STL torso_link_rev_1_0.STL
                    waist_roll_link_rev_1_0.STL waist_yaw_link_rev_1_0.STL""".split())
                missing = {name for name in expected_meshes
                           if not (meshes / name).is_file() or (meshes / name).stat().st_size == 0}
                if missing:
                    folders = sorted(path for path in inputs.rglob("m3_robot_assets") if path.is_dir() and
                                     all((path / name).is_file() for name in missing))
                    archives = sorted(inputs.rglob("m3-robot-assets.zip"))
                    if folders:
                        source = folders[0]
                        meshes.mkdir(parents=True, exist_ok=True)
                        for name in sorted(missing):
                            shutil.copyfile(source / name, meshes / name)
                    elif archives:
                        meshes.mkdir(parents=True, exist_ok=True)
                        with ZipFile(archives[0]) as bundle:
                            for name in sorted(missing):
                                with bundle.open(f"results/m3_robot_assets/{name}") as source:
                                    (meshes / name).write_bytes(source.read())
                    else:
                        raise FileNotFoundError("Attach the G1 robot-assets dataset or m3-robot-assets.zip")
                if any(not (meshes / name).is_file() or (meshes / name).stat().st_size == 0
                       for name in expected_meshes):
                    raise ValueError("G1 mesh set is incomplete")
                print(f"G1 meshes ready: {len(expected_meshes)} STL files")
            '''),
            cell("markdown", "runtime-heading", """
                ## Select the configured dual-T4 Python

                The cell checks the current Python and any existing training environment first.
                If this fresh Kaggle session has no working Playground/Brax runtime, it creates
                the same pinned temporary environment used by the earlier M1 notebook.
            """),
            cell("code", "runtime", '''
                expected_packages = {"jax": "0.11.1", "brax": "0.14.2",
                                     "mujoco": "4.0.1", "playground": "0.2.0"}
                reference_run = previous_run or m1_gate
                if reference_run is not None:
                    expected_packages = load_json(reference_run / "settings.json")["packages"]
                probe_code = """from importlib.metadata import version
                import json, sys
                import jax
                from src.training.m3_pilot import run
                from scripts.kaggle_segments import segment
                devices = jax.local_devices()
                if len(devices) != 2 or any(d.platform not in ('gpu', 'cuda') or 'T4' not in d.device_kind for d in devices):
                    raise SystemExit(f'Use Kaggle GPU T4 x2; JAX sees {devices}')
                versions = {name: version(name) for name in ('jax', 'brax', 'mujoco', 'playground')}
                for name, expected in json.loads(sys.argv[1]).items():
                    if versions[name] != expected:
                        raise SystemExit(f'Previous run used {name} {expected}; current runtime has {versions[name]}')
                print('JAX devices:', devices)
                print('Versions:', versions)
                """

                def probe_runtime(python):
                    return subprocess.run([str(python), "-c", probe_code, json.dumps(expected_packages)],
                                          cwd=repo, env=env, text=True, capture_output=True)

                venv_dir = Path(gettempdir()) / "bipedal-m1-training"
                venv_python = venv_dir / "bin/python"
                candidates = ([training_python_override] if training_python_override is not None else [
                    sys.executable, shutil.which("python"), "/opt/conda/bin/python", repo / ".venv/bin/python",
                    venv_python])
                failures = []
                for python in dict.fromkeys(str(path) for path in candidates if path):
                    if not Path(python).is_file() or not os.access(python, os.X_OK):
                        continue
                    result = probe_runtime(python)
                    if result.returncode == 0:
                        training_python = python
                        break
                    failures.append(f"{python}: {result.stderr.strip() or result.stdout.strip()}")
                else:
                    if training_python_override is not None:
                        raise RuntimeError(f"Selected Python failed: {failures}")
                    print("No existing training Python passed; creating the pinned temporary environment.")
                    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv_dir)], check=True)
                    subprocess.run([sys.executable, "-m", "pip", "--python", str(venv_python),
                                    "install", "--no-cache-dir", "-r", str(repo / "requirements.txt"),
                                    "jax[cuda12]==0.11.1", "brax==0.14.2", "mujoco==4.0.1",
                                    "mujoco-mjx[warp]==4.0.1"], cwd=repo, env=env, check=True)
                    result = probe_runtime(venv_python)
                    if result.returncode:
                        raise RuntimeError(f"Pinned runtime failed: {result.stderr or result.stdout}")
                    training_python = str(venv_python)
                print("Training Python:", training_python)
                print(result.stdout.strip())
            '''),
            cell("markdown", "run-heading", """
                ## Run the selected stage

                A completed output is reused. A partial output stops safely so a new version can
                use a fresh directory. Save the notebook version after this cell completes.
            """),
            cell("code", "run", """
                def run_once(output, command, completion_file):
                    if output.exists():
                        if not (output / completion_file).is_file():
                            raise FileExistsError(f"Partial output at {output}; choose a fresh Kaggle session")
                        print("Using completed output:", output)
                    else:
                        subprocess.run([training_python, "-u", "-m", *command], cwd=repo, env=env, check=True)
                    return output

                if stage == "prepare":
                    audit_out = run_once(working / "g1_flat_audit", ["scripts.audit_flat_task",
                        "--output-dir", str(working / "g1_flat_audit")], "flat_task_audit.json")
                    if load_json(audit_out / "flat_task_audit.json").get("passed") is not True:
                        raise RuntimeError("Flat task audit failed; inspect its report before training")
                    benchmark_out = run_once(working / "g1_benchmark", ["scripts.kaggle_segments",
                        "benchmark", "--output-dir", str(working / "g1_benchmark")], "benchmark.json")
                    if load_json(benchmark_out / "benchmark.json").get("selected_num_envs") is None:
                        raise RuntimeError("PPO benchmark incomplete; inspect its trials")
                    print("Preparation complete. Save this run, then attach its output to a fresh M1 notebook copy.")
                elif stage in {"m1", "m3"}:
                    model = stage.upper()
                    output = working / f"{stage}_v{version}"
                    command = ["scripts.kaggle_segments", "segment", "--model", model,
                               "--version", str(version), "--seed", str(seed),
                               "--output-dir", str(output)]
                    if audit_report is not None:
                        command += ["--audit-report", str(audit_report)]
                    if benchmark_manifest is not None:
                        command += ["--benchmark-manifest", str(benchmark_manifest)]
                    if previous_run is not None:
                        command += ["--previous-run", str(previous_run)]
                    if m1_gate is not None:
                        command += ["--m1-gate", str(m1_gate)]
                    run_once(output, command, "manifest.json")
                    result = load_json(output / "manifest.json")
                    if (result["model"], result["version"], result["seed"]) != (model, version, seed):
                        raise ValueError("Existing output belongs to another training request")
                    print(model, "status:", result["status"], "cumulative steps:", result["cumulative_steps"])
                    if result["status"] == "inspect":
                        print("Inspect contact_reward_trace before spending another segment.")
                    elif result["status"] == "continue":
                        print("Save this run. In a fresh copy, attach this output and increment version.")
                    else:
                        print("Walking gate passed. Save this version and continue to M3 or comparison.")
                else:
                    output = working / "recovery_comparison"
                    run_once(output, ["scripts.kaggle_segments", "compare", "--m1-run", str(m1_gate),
                                      "--m3-run", str(m3_gate), "--output-dir", str(output)], "comparison.json")
                    print("Paired recovery comparison:", output / "comparison.json")
            """),
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the notebook bundle is stale")
    args = parser.parse_args()
    generated = json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n"
    if args.check:
        if not NOTEBOOK.is_file() or NOTEBOOK.read_text() != generated:
            raise SystemExit("Kaggle notebook is stale; run python kaggle/build_segment_notebook.py")
    else:
        NOTEBOOK.write_text(generated)
        print(NOTEBOOK)


if __name__ == "__main__":
    main()
