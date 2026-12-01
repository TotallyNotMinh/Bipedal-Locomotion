"""Compare the generated flat scene with Playground's standard G1 flat task."""

import argparse
from pathlib import Path
from unittest.mock import patch
import json

import jax
import jax.numpy as jp
import numpy as np
import yaml
from mujoco_playground import registry
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import base, g1_constants, joystick

from src.envs.terrain import TerrainGenerator
from src.training.m3_env import HistoryJoystick
from src.training.m3_scene import write_scene


def max_difference(left, right):
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape:
        raise ValueError(f"Different shapes: {a.shape} and {b.shape}")
    return float(np.max(np.abs(a - b)))


def compare(output, mesh_directory):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(Path("configs/terrain.yaml").read_text())
    arena = TerrainGenerator(config).generate("flat", 0.0)
    if not np.allclose(arena.heights, arena.heights.flat[0]):
        raise ValueError("The repository flat arena has varying height")
    scene = write_scene(str(g1_constants.task_to_xml("flat_terrain")), arena, output / "terrain")
    env_config = registry.get_default_config("G1JoystickFlatTerrain")
    env_config.naconmax = 256
    env_config.push_config.enable = False
    original_assets = base.get_assets

    def assets_with_meshes():
        assets = original_assets()
        mjx_env.update_assets(assets, Path(mesh_directory), "*.STL")
        return assets

    with patch.object(base, "get_assets", assets_with_meshes):
        standard = joystick.Joystick(config=env_config)
    generated = HistoryJoystick(scene, env_config, 0, Path(mesh_directory), actor_upstream=True)
    standard_reset, generated_reset = jax.jit(standard.reset), jax.jit(generated.reset)

    @jax.jit
    def standard_rollout(key, command):
        def advance(state, _):
            state = state.replace(info=dict(state.info, command=command),
                                  obs=dict(state.obs, state=state.obs["state"].at[9:12].set(command)))
            state = standard.step(state, jp.zeros(standard.action_size))
            return state, (state.data.qpos, state.obs["state"], state.obs["privileged_state"],
                           state.reward, state.info["last_contact"], state.done)
        return jax.lax.scan(advance, standard.reset(key), None, length=75)[1]

    @jax.jit
    def generated_rollout(key, command):
        def advance(state, _):
            state = generated.with_command(state, command)
            state = generated.step(state, jp.zeros(generated.action_size))
            return state, (state.data.qpos, state.obs["state"], state.obs["privileged_state"],
                           state.reward, state.info["last_contact"], state.done)
        return jax.lax.scan(advance, generated.reset(key), None, length=75)[1]

    results = []
    for seed in (123, 10000, 10001):
        reset = jax.random.PRNGKey(seed)
        left, right = standard_reset(reset), generated_reset(reset)
        record = dict(seed=seed, reset_qpos_max_error=max_difference(left.data.qpos, right.data.qpos),
                      reset_qvel_max_error=max_difference(left.data.qvel, right.data.qvel),
                      reset_actor_max_error=max_difference(left.obs["state"], right.obs["state"]),
                      reset_critic_max_error=max_difference(left.obs["privileged_state"],
                                                            right.obs["privileged_state"]),
                      steps=[])
        for command_x in (0.0, 0.5):
            command = jp.array([command_x, 0., 0.])
            left_rollout = jax.device_get(standard_rollout(reset, command))
            right_rollout = jax.device_get(generated_rollout(reset, command))
            for step, (left, right) in enumerate(zip(zip(*left_rollout), zip(*right_rollout)), 1):
                left_qpos, left_actor, left_critic, left_reward, left_contact, left_done = left
                right_qpos, right_actor, right_critic, right_reward, right_contact, right_done = right
                row = dict(command_x=command_x, step=step,
                           qpos_max_error=max_difference(left_qpos, right_qpos),
                           actor_max_error=max_difference(left_actor, right_actor),
                           critic_max_error=max_difference(left_critic, right_critic),
                           reward_error=abs(float(left_reward - right_reward)),
                           standard_contact=np.asarray(left_contact).astype(bool).tolist(),
                           generated_contact=np.asarray(right_contact).astype(bool).tolist(),
                           standard_done=bool(left_done), generated_done=bool(right_done))
                record["steps"].append(row)
                if row["standard_done"] or row["generated_done"]:
                    break
        results.append(record)
    failures = []
    for item in results:
        for key in ("reset_qpos_max_error", "reset_qvel_max_error", "reset_actor_max_error",
                    "reset_critic_max_error"):
            if item[key] > 1e-3:
                failures.append(f"seed {item['seed']} {key}: {item[key]:.4g}")
        for row in (row for row in item["steps"] if row["step"] <= 5):
            if (row["standard_contact"] != row["generated_contact"] or
                row["standard_done"] != row["generated_done"] or
                (row["step"] == 1 and max(row[key] for key in (
                    "qpos_max_error", "actor_max_error", "critic_max_error", "reward_error")) > 1e-3)):
                failures.append(f"seed {item['seed']} command {row['command_x']} step {row['step']}: discrepancy")
        for command_x in (0.0, 0.5):
            rows = [row for row in item["steps"] if row["command_x"] == command_x]
            standard_fall = next((row["step"] for row in rows if row["standard_done"]), None)
            generated_fall = next((row["step"] for row in rows if row["generated_done"]), None)
            if (standard_fall is None) != (generated_fall is None) or (
                standard_fall is not None and abs(standard_fall - generated_fall) > 5
            ):
                failures.append(f"seed {item['seed']} command {command_x}: termination mismatch")
    report = dict(task="G1JoystickFlatTerrain", seeds=[123, 10000, 10001],
                  compared=("reset pose", "contacts", "actor/critic observations", "reward", "termination"),
                  tolerance="Reset and first step within 1e-3; first five contacts equal; terminal step within five control steps",
                  passed=not failures, failures=failures, trials=results)
    (output / "flat_task_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if failures:
        raise ValueError(f"Flat scene differs from Playground: {failures[:5]}")
    print(f"Flat task audit passed: {output / 'flat_task_audit.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="/kaggle/working/g1_flat_audit")
    parser.add_argument("--mesh-dir", default="results/m3_robot_assets")
    args = parser.parse_args()
    compare(args.output_dir, args.mesh_dir)


if __name__ == "__main__":
    main()
