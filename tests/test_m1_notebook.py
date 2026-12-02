"""Checks for the self-contained Kaggle segment notebook."""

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
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from kaggle.build_segment_notebook import SOURCE_FILES, source_archive


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "kaggle/m1-baseline.ipynb"
CELLS = {cell["id"]: "".join(cell["source"]) for cell in json.loads(NOTEBOOK.read_text())["cells"]}


def test_notebook_bundle_is_current_and_code_cells_compile():
    subprocess.run([sys.executable, "kaggle/build_segment_notebook.py", "--check"], cwd=ROOT, check=True)
    for ident, source in CELLS.items():
        if ident in {"configure", "source", "inputs", "meshes", "runtime", "run"}:
            compile(source, ident, "exec")
    assert 'stage = "prepare"' in CELLS["configure"]
    assert "run_m3_study" not in NOTEBOOK.read_text()


def test_embedded_source_matches_current_trainer(tmp_path):
    repo = tmp_path / "checkout"
    repo.mkdir()
    commands = []

    def check_output(command, **kwargs):
        commands.append(command)
        return "482f6b669ebbfe56b00f2f87ba4dfe109e87dcfa\n"

    fake_subprocess = SimpleNamespace(check_output=check_output)
    scope = dict(repo=repo, base64=base64, sha256=sha256, BytesIO=BytesIO,
                 ZipFile=ZipFile, subprocess=fake_subprocess)
    exec(CELLS["source"], scope)
    assert len(commands) == 1
    with ZipFile(BytesIO(source_archive())) as archive:
        assert set(archive.namelist()) == set(SOURCE_FILES)
        for name in SOURCE_FILES:
            assert (repo / name).read_bytes() == (ROOT / name).read_bytes()


def test_input_discovery_finds_attached_segment_and_rejects_ambiguity(tmp_path):
    working, inputs = tmp_path / "working", tmp_path / "input"
    working.mkdir()
    inputs.mkdir()
    prior = inputs / "first" / "m1_v1"
    prior.mkdir(parents=True)
    (prior / "manifest.json").write_text(json.dumps({"model": "M1", "seed": 42, "version": 1,
                                                     "status": "continue"}))
    audit = inputs / "first" / "g1_flat_audit"
    audit.mkdir()
    (audit / "flat_task_audit.json").write_text(json.dumps({"passed": True}))
    scope = dict(stage="prepare", seed=42, working=working, inputs=inputs, Path=Path, json=json,
                 audit_report_override=None, benchmark_manifest_override=None,
                 previous_run_override=None, m1_gate_override=None, m3_gate_override=None)
    exec(CELLS["inputs"], scope)
    assert scope["choose_file"]("audit", "g1_flat_audit/flat_task_audit.json", None,
                                lambda value: value.get("passed")) == (audit / "flat_task_audit.json").resolve()
    assert scope["choose_run"]("previous", "M1", 1) == prior.resolve()
    duplicate = inputs / "second" / "m1_v1"
    duplicate.mkdir(parents=True)
    shutil.copyfile(prior / "manifest.json", duplicate / "manifest.json")
    with pytest.raises(ValueError, match="exactly one previous"):
        scope["choose_run"]("previous", "M1", 1)


def test_m1_version_two_discovers_only_previous_segment(tmp_path):
    working, inputs = tmp_path / "working", tmp_path / "input"
    working.mkdir()
    prior = inputs / "notebooks/trung1311/m1-baseline/m1_v1"
    prior.mkdir(parents=True)
    (prior / "manifest.json").write_text(json.dumps({"model": "M1", "seed": 42,
                                                     "version": 1, "status": "continue"}))
    (prior / "training.json").write_text("{}")
    scope = dict(stage="m1", version=2, seed=42, working=working, inputs=inputs,
                 Path=Path, json=json, audit_report_override=None,
                 benchmark_manifest_override=None, previous_run_override=None,
                 m1_gate_override=None, m3_gate_override=None)
    exec(CELLS["inputs"], scope)
    assert scope["previous_run"] == prior.resolve()
    assert scope["audit_report"] is None
    assert scope["benchmark_manifest"] is None


def test_runtime_reuses_working_python_without_install(tmp_path):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "JAX devices: [T4, T4]", "")

    scope = dict(previous_run=None, m1_gate=None, load_json=json.loads,
                 training_python_override=sys.executable, sys=sys, shutil=shutil,
                 Path=Path, gettempdir=gettempdir, repo=tmp_path, env=os.environ.copy(),
                 os=os, json=json, subprocess=SimpleNamespace(run=run))
    exec(CELLS["runtime"], scope)
    assert scope["training_python"] == sys.executable
    assert len(commands) == 1
    assert "GPU T4 x2" in commands[0][2]


def test_runtime_builds_pinned_environment_when_missing(tmp_path):
    venv_python = tmp_path / "bipedal-m1-training/bin/python"
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[1:3] == ["-m", "venv"]:
            venv_python.parent.mkdir(parents=True)
            venv_python.write_text("python")
            venv_python.chmod(0o755)
        ready = command[0] == str(venv_python) and command[1] == "-c"
        return subprocess.CompletedProcess(command, 0 if ready or command[1] == "-m" else 1,
                                           "JAX devices: [T4, T4]" if ready else "", "missing stack")

    scope = dict(previous_run=None, m1_gate=None, load_json=json.loads,
                 training_python_override=None, sys=sys, shutil=shutil, Path=Path,
                 gettempdir=lambda: str(tmp_path), repo=tmp_path, env=os.environ.copy(),
                 os=os, json=json, subprocess=SimpleNamespace(run=run))
    exec(CELLS["runtime"], scope)
    assert scope["training_python"] == str(venv_python)
    assert any(command[1:3] == ["-m", "venv"] for command in commands)
    assert any("brax==0.14.2" in command and "jax[cuda12]==0.11.1" in command
               for command in commands)


def test_mesh_cell_copies_attached_robot_assets(tmp_path):
    repo, inputs = tmp_path / "repo", tmp_path / "input"
    repo.mkdir()
    source = inputs / "robot-assets/results/m3_robot_assets"
    source.mkdir(parents=True)
    names = set(CELLS["meshes"].split('expected_meshes = set("""', 1)[1].split('""".split())', 1)[0].split())
    for name in names:
        (source / name).write_bytes(name.encode())
    scope = dict(repo=repo, inputs=inputs, Path=Path, shutil=shutil, ZipFile=ZipFile)
    exec(CELLS["meshes"], scope)
    assert {path.name for path in (repo / "results/m3_robot_assets").glob("*.STL")} == names


def test_m1_version_two_uses_attached_checkpoint(tmp_path):
    working, repo = tmp_path / "working", tmp_path / "checkout"
    working.mkdir()
    repo.mkdir()
    previous = tmp_path / "m1_v1"
    previous.mkdir()
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        output = working / "m1_v2"
        output.mkdir()
        (output / "manifest.json").write_text(json.dumps({"model": "M1", "version": 2,
                                                           "seed": 42, "status": "continue",
                                                           "cumulative_steps": 20_000_000}))

    scope = dict(stage="m1", version=2, seed=42, working=working, repo=repo,
                 training_python=sys.executable, env=os.environ.copy(), subprocess=SimpleNamespace(run=run),
                 audit_report=None, benchmark_manifest=None, previous_run=previous,
                 m1_gate=None, m3_gate=None, load_json=lambda path: json.loads(Path(path).read_text()))
    exec(CELLS["run"], scope)
    assert len(commands) == 1
    command = commands[0]
    assert command[:4] == [sys.executable, "-u", "-m", "scripts.kaggle_segments"]
    assert command[command.index("--previous-run") + 1] == str(previous)
    assert command[command.index("--version") + 1] == "2"
    assert "--audit-report" not in command
    assert "--benchmark-manifest" not in command


def test_prepare_cells_run_in_order_with_kaggle_paths_simulated(tmp_path):
    scope = {}
    exec(CELLS["configure"], scope)
    working, inputs = tmp_path / "working", tmp_path / "input"
    working.mkdir()
    inputs.mkdir()
    repo = working / "Bipedal-Locomotion-Segments"
    repo.mkdir()
    source = inputs / "robot-assets/results/m3_robot_assets"
    source.mkdir(parents=True)
    names = set(CELLS["meshes"].split('expected_meshes = set("""', 1)[1].split('""".split())', 1)[0].split())
    for name in names:
        (source / name).write_bytes(name.encode())
    scope.update(working=working, inputs=inputs, repo=repo, training_python_override=sys.executable)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1:3] == ["-u", "-m"]:
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            if "scripts.audit_flat_task" in command:
                (output / "flat_task_audit.json").write_text(json.dumps({"passed": True}))
            else:
                (output / "benchmark.json").write_text(json.dumps({"selected_num_envs": 128}))
        return subprocess.CompletedProcess(command, 0, "JAX devices: [T4, T4]", "")

    scope["subprocess"] = SimpleNamespace(run=run, check_output=lambda *a, **k:
        "482f6b669ebbfe56b00f2f87ba4dfe109e87dcfa\n")
    for ident in ("source", "inputs", "meshes", "runtime", "run"):
        exec(CELLS[ident], scope)
    assert (working / "g1_flat_audit/flat_task_audit.json").is_file()
    assert (working / "g1_benchmark/benchmark.json").is_file()
    assert len([command for command in calls if command[1:3] == ["-u", "-m"]]) == 2
