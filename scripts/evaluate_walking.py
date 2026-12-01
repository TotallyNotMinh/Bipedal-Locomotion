"""Replay a saved policy on its original terrain with matched command and disturbance trials."""

import argparse
import csv
import json
from copy import copy
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jp
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
from mujoco_playground import registry

from src.training.m3_env import HistoryJoystick
from src.training.m3_pilot import check_probe_action, save_json
from src.training.walking_metrics import score_episode, summarize


def load_policy(run, settings):
    network = networks.make_ppo_networks(
        {k: tuple(v) for k, v in settings["observation_shapes"].items()}, settings["actions"],
        preprocess_observations_fn=running_statistics.normalize if settings["ppo"]["normalize_observations"]
        else lambda obs, _: obs, **settings["network"])
    verified = json.loads((run / "reload.json").read_text())
    params = checkpoint.load(run / "checkpoints" / verified["checkpoint"])
    policy = networks.make_inference_fn(network)(params, deterministic=True)
    with np.load(run / "reload_probe.npz") as probe:
        obs = {k: probe[k] for k in settings["observation_shapes"]}
        check_probe_action(policy(obs, jax.random.PRNGKey(0))[0], probe["expected_action"])
    size = sum(x.size for x in jax.tree.leaves(params[1]))
    return policy, size


def load_env(run, settings):
    config = registry.get_default_config(settings["task"])
    config.naconmax = settings["warp_contact_capacity"]
    config.push_config.enable = False
    scene = ET.parse(run / "terrain/g1.xml")
    field = scene.find(".//hfield[@name='training_surface']")
    if field is not None:
        field.set("file", str(run / "terrain/terrain.bin"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "g1.xml"
        scene.write(path)
        return HistoryJoystick(path, config, settings["history_length"], Path("results/m3_robot_assets"),
                               actor_velocity=settings.get("actor_velocity", False),
                               actor_upstream=settings.get("actor_upstream", False))


def friction_env(env, scale):
    changed = copy(env)
    ids = [env.mj_model.pair(name).id for name in ("left_foot_floor", "right_foot_floor")]
    friction = env.mjx_model.pair_friction
    changed._mjx_model = env.mjx_model.replace(pair_friction=friction.at[jp.array(ids), :2].multiply(scale))
    return changed


def verify_contacts(env, step, reset, scale):
    """Read the solver's active Warp contacts on the saved G1 collision surface."""
    state = reset(jax.random.PRNGKey(123))
    floor = env.mj_model.geom("floor").id
    expected = {}
    for side in ("left", "right"):
        foot = env.mj_model.geom(f"{side}_foot").id
        expected[foot] = env.mj_model.pair(f"{side}_foot_floor").friction[:2] * scale
    seen = set()
    for _ in range(100):
        state = step(state, jp.zeros(env.action_size))
        data = state.data._impl
        count = int(np.asarray(data.nacon).item())
        for geoms, friction in zip(np.asarray(data.contact__geom)[:count],
                                   np.asarray(data.contact__friction)[:count]):
            if floor in geoms:
                other = int(sum(geoms) - floor)
                if other in expected:
                    np.testing.assert_allclose(friction[:2], expected[other], atol=1e-6)
                    seen.add(other)
        if seen == expected.keys():
            return
        if bool(state.done):
            break
    raise ValueError("Could not verify both foot-floor friction coefficients in active contacts")


def benchmark(run, output, final=False):
    run = run.resolve()
    settings = json.loads((run / "settings.json").read_text())
    policy, params = load_policy(run, settings)
    env = load_env(run, settings)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    act = jax.jit(policy)
    command_state = jax.jit(env.with_command)
    sensors = [env.mj_model.sensor_adr[getattr(env, name)] for name in (
        "_right_foot_left_foot_found_sensor", "_left_foot_right_shin_found_sensor",
        "_right_foot_left_shin_found_sensor")]
    @jax.jit
    def readings(state):
        return jp.concatenate((env.get_local_linvel(state.data, "pelvis")[:2],
                               env.get_gravity(state.data, "torso"),
                               state.data.sensordata[jp.array(sensors)], jp.array([state.done])))
    scenarios = ["stand", "forward", "friction50", "left", "right", "friction35"] if final else ["stand", "forward"]
    seeds = range(20000, 20020) if final else range(10000, 10010)
    event_step = round(5 / env.dt)
    output.mkdir(parents=True, exist_ok=False)
    if final:
        verify_contacts(env, step, reset, 1.)
    episodes = []
    with (output / "traces.csv").open("w") as stream:
        trace = csv.writer(stream)
        trace.writerow(["scenario","policy","seed","step","target_vx","target_vy","vx","vy",
                        "gravity_x","gravity_y","gravity_z","foot_contact","left_foot_shin","right_foot_shin",
                        "reward","done"])
        for scenario in scenarios:
            disturbed = scenario not in ("stand", "forward")
            post_step = step
            if scenario.startswith("friction"):
                scale = int(scenario[8:]) / 100
                post_step = jax.jit(friction_env(env, scale).step)
                verify_contacts(env, post_step, reset, scale)
            target = 0. if scenario == "stand" else 0.5
            command = jp.array([target, 0., 0.])
            for controller in (["trained"] if final else ["trained","zero"]):
                for seed in seeds:
                    key = jax.random.PRNGKey(seed)
                    state = reset(key)
                    errors = []
                    for t in range(settings["ppo"]["episode_length"]):
                        state = command_state(state, command)
                        key, sub = jax.random.split(key)
                        action = act(state.obs, sub)[0] if controller == "trained" else jp.zeros(env.action_size)
                        if t == event_step and scenario in ("left", "right"):
                            delta = 0.3 if scenario == "left" else -0.3
                            qvel = state.data.qvel.at[1].add(delta)
                            np.testing.assert_allclose(float(qvel[1] - state.data.qvel[1]), delta, atol=1e-6)
                            state = state.replace(data=state.data.replace(qvel=qvel))
                        state = (post_step if t >= event_step else step)(state, action)
                        vx, vy, gx, gy, gz, feet, ls, rs, done = map(float, readings(state))
                        trace.writerow([scenario,controller,seed,t+1,target,0.,vx,vy,gx,gy,gz,feet,ls,rs,
                                        float(state.reward),done])
                        errors.append(np.hypot(vx-target, vy))
                        if done:
                            break
                    reasons = [name for name, active in (("torso inversion",gz<0),("foot contact",feet),
                               ("left foot/shin",ls),("right foot/shin",rs)) if active]
                    episodes.append(dict(scenario=scenario, controller=controller, seed=seed,
                                         termination=reasons if done else ["horizon"],
                                         **score_episode(errors, bool(done), env.dt, settings["ppo"]["episode_length"],
                                                         event_step if disturbed else None)))
    save_json(output / "scores.json", dict(model=settings["model"], training_seed=settings["seed"],
                                           actor_parameters=params, summary=summarize(episodes), episodes=episodes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--final", action="store_true", help="Use 20 held-out seeds and include recovery scenarios")
    args = parser.parse_args()
    benchmark(args.run, args.output, args.final)
