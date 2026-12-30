"""Pure-Python and optional JAX tests for feature/terrain-ft-v2."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_terrain_v2_stage_config():
    cfg = json.loads((ROOT / 'configs/stages/periodic_v3_S3_terrain_v2.json').read_text(encoding='utf-8'))
    assert cfg['profile'] == 'periodic_v3'
    assert cfg['push'] is True
    assert cfg['push_magnitude'] == [0.1, 1.0]
    assert cfg['gait_overrides']['walk_clearance'] == 0.12


def test_cli_exposes_m2_and_terrain_v2_flags():
    t_help = subprocess.check_output([sys.executable, str(ROOT / 'scripts/train_kaggle.py'), '--help'], text=True)
    assert 'M2' in t_help and '--no-shin-termination' in t_help and '--friction-range' in t_help
    c_help = subprocess.check_output([sys.executable, str(ROOT / 'scripts/run_v3_curriculum.py'), '--help'], text=True)
    assert 'M2' in c_help
    e_help = subprocess.check_output([sys.executable, str(ROOT / 'scripts/eval_v3_terrain.py'), '--help'], text=True)
    assert '--no-shin-termination' in e_help


def test_kaggle_launcher_parses_m2_and_ramp():
    from scripts.kaggle_train_2gpu import _model_flags, _terrain_extra_flags, parse_args, parse_terrain_ramp

    a = parse_args([
        '--model', 'M2',
        '--phase', 'terrain',
        '--no-shin-termination',
        '--friction-range', '0.4', '1.2',
        '--terrain-ramp', '0.10:51200000,0.25:102400000',
    ])
    assert a.model == 'M2'
    assert a.no_shin_termination is True
    assert a.friction_range == [0.4, 1.2]
    assert a.difficulty == 0.25
    assert parse_terrain_ramp(a.terrain_ramp) == [(0.10, 51_200_000), (0.25, 102_400_000)]
    m_flags = _model_flags(a)
    assert '--policy-hidden' in m_flags and '640' in m_flags
    t_flags = _terrain_extra_flags(a, include_friction=True)
    assert '--no-shin-termination' in t_flags and '--friction-range' in t_flags
    e_flags = _terrain_extra_flags(a, include_friction=False)
    assert '--no-shin-termination' in e_flags and '--friction-range' not in e_flags
