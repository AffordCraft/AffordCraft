#!/bin/bash
# PPO on the single-asset tasks (IT iterations each, seed SEED), then the final checkpoint on the 20 held-out initial
# states of each task. One GPU, PAR tasks at a time.
# usage: GPU=g IT=600 SEED=0 PAR=2 nohup ./train_eval.sh > logs/train_eval.log 2>&1 &     (env: OUT, TASKS, NE)
cd "$(dirname "$0")"
GPU=${GPU:?GPU}
IT=${IT:-600}
SEED=${SEED:-0}
PAR=${PAR:-2}
NE=${NE:-512}
OUT=${OUT:-runs_full/seed$SEED}
TASKS=${TASKS:-"articulated_03_storage_45638 rigid_00_bottle rigid_compact_box_cf109672 articulated_02_storage_45526 articulated_01_microwave rigid_compact_clock_ddb96318 rigid_compact_display_67ea5509 articulated_04_storage_46889 rigid_compact_camera_9f360f3c articulated_drawer_46236"}
mkdir -p logs "$OUT"
log() { echo "[full] $* $(date +%T)"; }
one() {
  t=$1
  o=$OUT/$t
  if [ ! -f "$o/train_summary.json" ]; then
    PGPU=$GPU timeout 21600 ./run_isaaclab.sh train_ppo.py --task_dir "baked/$t" --out "$o" --num_envs "$NE" --max_iterations "$IT" \
      --seed "$SEED" > "logs/full_train_seed${SEED}_$t.log" 2>&1
    log "$t train exit=$?"
  fi
  ck=$(python3 -c "import json;print(json.load(open('$o/train_summary.json'))['final_checkpoint'])" 2>/dev/null)
  [ -n "$ck" ] || { log "$t no checkpoint"; return; }
  PGPU=$GPU timeout 1800 ./run_isaaclab.sh train_ppo.py --task_dir "baked/$t" --out "$o" --eval_only "$ck" > "logs/full_eval_seed${SEED}_$t.log" 2>&1
  log "$t eval exit=$?"
}
log "start GPU=$GPU IT=$IT SEED=$SEED PAR=$PAR"
for t in $TASKS; do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 20; done
  one "$t" &
  sleep 60
done
wait
python3 - "$OUT" <<'EOF'
import glob, json, os, sys
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "eval_*_summary.json"))):
    d = json.load(open(f))
    rows.append((d["asset_id"], d["successes"], d["denominator"], (d.get("paper_v0167") or {}).get("trained"), d["outcomes"]))
for r in rows:
    print(*r)
print("total", sum(r[1] for r in rows), "/", sum(r[2] for r in rows), "paper head", sum(r[3] or 0 for r in rows))
EOF
log done
