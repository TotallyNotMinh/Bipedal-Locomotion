#!/usr/bin/env bash
# Waits for the 3-seed study, re-evaluates the base (its first evaluation still had random
# stage pushes, fixed in e0b70cc), then resumes the study with seeds 3 and 4 (--seeds 5).
cd ~/Bipedal-Locomotion
while tmux has-session -t study 2>/dev/null; do sleep 300; done
grep -q "Temporal study DONE" runs/study/curriculum.log || { echo "study not DONE; nothing started"; exit 1; }
[ -d runs/study/base/eval_with_random_pushes ] || mv runs/study/base/eval runs/study/base/eval_with_random_pushes
$HOME/.venvs/g1/bin/python - <<"PY"
import json; from pathlib import Path
p = Path("runs/study/state.json"); s = json.loads(p.read_text())
s["jobs"]["base"]["evaluated"] = False; s["jobs"]["base"]["results"] = {}
p.write_text(json.dumps(s, indent=2) + "\n")
PY
echo "[$(date "+%F %T")] Re-evaluating base without random pushes, then seeds 3-4" >> runs/study/curriculum.log
./run_study_5seeds.sh
