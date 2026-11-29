"""Exercise the saved G1 scene and the Warp stepping path when GPU assets are available."""

import json
from pathlib import Path

import numpy as np
import pytest


def test_history_fixed_command_and_floor_contacts():
    run = Path("results/m3_1p6m_env8_lr1e4")
    if not (run / "terrain/g1.xml").exists():
        pytest.skip("Requires the saved G1 collision scene")
    jax = pytest.importorskip("jax")
    if jax.default_backend() != "gpu":
        pytest.skip("Requires the configured Warp GPU backend")
    pytest.importorskip("mujoco_playground")
    import jax.numpy as jp
    from scripts.evaluate_walking import friction_env, load_env, verify_contacts

    settings = json.loads((run / "settings.json").read_text())
    env = load_env(run.resolve(), dict(settings, actor_upstream=True))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    state = reset(jax.random.PRNGKey(123))
    assert state.obs["state"].shape == (763,)
    np.testing.assert_array_equal(state.obs["state"][103:], 0)
    command = jp.array([.5, 0., 0.])
    expected = np.zeros((5, 132))
    for index in range(6):
        state = env.with_command(state, command)
        frame = np.asarray(state.obs["state"][:103])
        np.testing.assert_array_equal(frame[9:12], command)
        action = jp.zeros(29).at[0].set(.01 * index)
        expected = np.vstack((expected[1:], np.concatenate((frame, action))))
        state = step(state, action)
        assert not bool(state.done)
        velocity = np.asarray(env.get_local_linvel(state.data, "pelvis")[:2])
        np.testing.assert_allclose(state.metrics["m3_tracking"], np.linalg.norm(velocity-command[:2]), atol=1e-6)
        np.testing.assert_array_equal(state.obs["state"][103:], expected.ravel())
    for factor in (1., .5, .35):
        changed = friction_env(env, factor) if factor != 1. else env
        verify_contacts(env, jax.jit(changed.step), reset, factor)
