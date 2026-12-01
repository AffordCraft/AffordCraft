#!/bin/bash
# Fidelity check of the Isaac Lab port: replay the paper's recorded joint targets (trained head, all held-out episodes)
# in port_env and compare success and failure with the paper's per-episode result. 20 envs, about one minute per task.
# The recorded targets are exported to runs_replay/<task>/paper_<variant>.json; the replay writes to OUT/<task>.
# usage: nohup ./replay.sh > logs/replay.log 2>&1 &     (env: TASKS, VARIANT, GPU, OUT)
cd "$(dirname "$0")"
VARIANT=${VARIANT:-trained_vla}
TASKS=${TASKS:-"articulated_03_storage_45638 rigid_00_bottle"}
GPU=${GPU:-2}
OUT=${OUT:-runs_replay}
mkdir -p logs
for t in $TASKS; do
  python3 export_replay.py "$t" "$VARIANT" "runs_replay/$t/paper_$VARIANT.json"
  GPU=$GPU timeout 900 ./run_isaaclab.sh train_ppo.py --task_dir "baked/$t" --out "$OUT/$t" --replay "runs_replay/$t/paper_$VARIANT.json" > "logs/replay_${VARIANT}_$t.log" 2>&1
  echo "[replay] $t exit=$? $(python3 -c "import json;d=json.load(open('$OUT/$t/replay_compare_$VARIANT.json'));print({k:v for k,v in d.items() if k!='rows'})" 2>&1 | tail -1) $(date +%T)"
done
echo "[replay] done $(date +%T)"
