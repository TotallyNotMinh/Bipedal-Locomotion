"""Fetch only the pinned Menagerie Unitree G1 assets into the isolated venv."""

import os
import subprocess
import tempfile

from mujoco_playground._src import mjx_env


def main():
    destination = mjx_env.MENAGERIE_PATH
    revision = mjx_env.MENAGERIE_COMMIT_SHA
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        actual = subprocess.check_output(['git', '-C', str(destination), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != revision or not (destination / 'unitree_g1' / 'assets').is_dir():
            raise SystemExit(f'Existing asset checkout is incomplete or unpinned: {destination}')
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        def git(*args):
            subprocess.run(['git', '-C', tmp, *args], check=True)
        git('init', '-q')
        git('remote', 'add', 'origin', 'https://github.com/google-deepmind/mujoco_menagerie.git')
        git('sparse-checkout', 'set', 'unitree_g1')
        git('fetch', '--depth=1', '--filter=blob:none', 'origin', revision)
        git('checkout', '--detach', 'FETCH_HEAD')
        os.rename(tmp, destination)


if __name__ == '__main__':
    main()
