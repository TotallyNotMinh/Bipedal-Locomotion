"""Unit tests for procedural non-flat terrain injection & G1CustomTerrainWrapper."""

from pathlib import Path
import numpy as np
import pytest

from src.envs.g1_custom_terrain_wrapper import (
    CustomTerrainConfig,
    G1CustomTerrainWrapper,
    SUPPORTED_CUSTOM_TERRAINS,
    build_heightfield_grid_xy,
    query_ground_height_jax,
)
from src.training.m1_trainer import load_ppo_config


@pytest.mark.parametrize("category", SUPPORTED_CUSTOM_TERRAINS)
def test_build_heightfield_grid_shapes_and_bounds(category):
    cfg = CustomTerrainConfig(category=category, difficulty=0.5, arena_half_size_xy=16.0, seed=42)
    grid = build_heightfield_grid_xy(cfg, nx=256, ny=256)
    assert grid.shape == (256, 256)
    assert grid.dtype == np.float32
    assert np.isfinite(grid).all()
    assert float(np.min(grid)) == pytest.approx(0.0, abs=1e-5)
    if category != "flat":
        assert float(np.max(grid)) > 0.05


def test_bilinear_ground_query_matches_known_plane():
    import jax.numpy as jp

    nrow, ncol = 65, 65
    half_x, half_y = 10.0, 10.0
    yy = np.linspace(0.0, 2.0, nrow)[:, None]
    xx = np.linspace(0.0, 4.0, ncol)[None, :]
    heights_yx = jp.asarray((xx + yy).astype(np.float32))

    # At center (x=0, y=0) -> xx=2.0, yy=1.0 -> h=3.0
    h_center = float(query_ground_height_jax(heights_yx, 0.0, 0.0, half_x, half_y))
    assert h_center == pytest.approx(3.0, abs=1e-4)

    # At (x=5, y=-5) -> xx=3.0, yy=0.5 -> h=3.5
    h_pt = float(query_ground_height_jax(heights_yx, 5.0, -5.0, half_x, half_y))
    assert h_pt == pytest.approx(3.5, abs=1e-4)


def test_custom_terrain_wrapper_plus_multiskill_reset_and_step():
    import jax
    import jax.numpy as jp
    from mujoco_playground import registry
    from src.envs.g1_multiskill_env import G1MultiSkillFlatWrapper, MultiSkillConfig

    base_env = registry.load("G1JoystickRoughTerrain")
    ct_cfg = CustomTerrainConfig(category="mixed_terrains", difficulty=0.45, seed=42)
    terrain_env = G1CustomTerrainWrapper(base_env, config=ct_cfg)
    ms_env = G1MultiSkillFlatWrapper(terrain_env, config=MultiSkillConfig())

    rng = jax.random.PRNGKey(0)
    state = jax.jit(ms_env.reset)(rng)

    assert state.obs["state"].shape == (107,)
    assert state.obs["privileged_state"].shape == (220,)
    assert "ground_z_pelvis" in state.info
    # Robot must spawn above local ground surface
    pelvis_clearance = float(state.data.qpos[2] - state.info["ground_z_pelvis"])
    assert 0.5 < pelvis_clearance < 1.2

    action = jp.zeros(ms_env.action_size, dtype=jp.float32)
    next_state = jax.jit(ms_env.step)(state, action)
    assert np.isfinite(float(next_state.reward))
    assert next_state.obs["state"].shape == (107,)


def test_multiskill_terrains_yaml_loads_and_points_to_checkpoint():
    cfg_path = Path("configs/ppo_m1_multiskill_terrains.yaml")
    assert cfg_path.exists()
    cfg = load_ppo_config(cfg_path)
    assert cfg["custom_terrain"]["enabled"] is True
    assert cfg["custom_terrain"]["category"] == "mixed_terrains"
    assert cfg["multiskill"]["enabled"] is True
    assert cfg["warm_start"]["enabled"] is True
    assert Path(cfg["warm_start"]["params_path"]).exists()
