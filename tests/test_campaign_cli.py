"""CLI boundary tests; do not launch training or allocate a GPU."""

import json
import sys

import pytest

from scripts.train_kaggle import parse_args


def test_stage_config_selects_real_terrain_and_humanlike_profile(tmp_path, monkeypatch):
    path = tmp_path / 'stage.json'
    path.write_text(json.dumps({'id': 'T1', 'terrain': 'mixed', 'categories': ['flat', 'gentle_slopes'],
                                'command': {'zero_probability': .2, 'speed_bins': [[.2, .4]],
                                            'headings_deg': [0.], 'resample_steps': 200}}))
    monkeypatch.setattr(sys, 'argv', ['train', '--stage-config', str(path), '--smoke',
                                     '--output-dir', str(tmp_path / 'output')])
    args = parse_args()
    assert args.stage_config == path
    assert args.terrain == 'mixed'
    assert args.reward_profile == 'humanlike'


def test_stage_config_cannot_silently_use_reference_reward(tmp_path, monkeypatch):
    path = tmp_path / 'stage.json'
    path.write_text(json.dumps({'id': 'F1', 'terrain': 'flat', 'command': {}}))
    monkeypatch.setattr(sys, 'argv', ['train', '--stage-config', str(path), '--smoke',
                                     '--reward-profile', 'reference', '--output-dir', str(tmp_path / 'out')])
    with pytest.raises(SystemExit) as exc:
        parse_args()
    assert exc.value.code == 2


@pytest.mark.parametrize('contents', ['[]', '{bad', '{"id":"F1","terrain":"unknown"}'])
def test_invalid_stage_document_fails_before_training(tmp_path, monkeypatch, contents):
    path = tmp_path / 'bad.json'
    path.write_text(contents)
    monkeypatch.setattr(sys, 'argv', ['train', '--stage-config', str(path), '--smoke',
                                     '--output-dir', str(tmp_path / 'out')])
    with pytest.raises(SystemExit) as exc:
        parse_args()
    assert exc.value.code == 2
