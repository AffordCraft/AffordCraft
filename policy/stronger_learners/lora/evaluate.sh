#!/bin/bash
# Closed-loop evaluation of the LoRA learner with the paper's protocol (held-out pass of ../../scenes/eval.sh): seed 2600,
# EP episodes per scene, settle 20, budget 1000, the unchanged scene runner, four runners in the paper's scene groups
# sharing one policy service. Episode i of a scene always uses seed 2600*100000+i (scene_runner.py), so a crashed runner
# is resumed at its first unfinished episode (--start-index) instead of re-running the scene; incomplete episode dirs go
# to crashed/ and every attempt keeps its own log. Re-running the script resumes where it stopped.
# usage: GPU_SERVE=g GPU_RUN=h [MANIFEST=<checkpoint_manifest.json>] [OUT=<dir>] nohup ./evaluate.sh > evaluate.log 2>&1 &
set -uo pipefail
M=$(cd "$(dirname "$0")" && pwd)
F=$(cd "$M/../../scenes" && pwd)
L=${AFFORDCRAFT_RUNS:?set AFFORDCRAFT_RUNS to the run root}/stronger_learners/lora
PYV=${OPENVLA_OFT_PYTHON:?set OPENVLA_OFT_PYTHON to the openvla-oft environment python}
PYI=${AFFORDCRAFT_ISAAC_PYTHON:?set AFFORDCRAFT_ISAAC_PYTHON to the Isaac Sim 5.1 python}
MANIFEST=${MANIFEST:-$L/runs/lora_r32/checkpoint_manifest.json}
OUT=${OUT:-$L/eval}
EP=${EP:-10}; SEED=${SEED:-2600}; BUDGET=${BUDGET:-1000}
GS=${GPU_SERVE:?GPU_SERVE}; GR=${GPU_RUN:?GPU_RUN}
VAR=lora_vla
G1="cabinet_cup fridge_cup drawer_cup"; G2="drawer_to_cabinet laptop_cup"; G3="cabinet1_box microwave_box drawer_two"; G4="drawer_to_fridge trashcan_box"
mkdir -p "$OUT/$VAR" "$OUT/crashed/$VAR"
LOG=$OUT/runner.log
log(){ echo "$* $(date '+%F %T')" >> "$LOG"; }
SOCK=/tmp/lora_eval_$$.sock; rm -f "$SOCK"; rm -rf "$OUT/$VAR/service"
"$PYV" "$M/serve_lora.py" --manifest "$MANIFEST" --gpu "$GS" --output "$OUT/$VAR/service" --socket "$SOCK" \
  --variant "$VAR" > "$OUT/$VAR/service.log" 2>&1 &
SPID=$!
for i in $(seq 1 300); do [ -f "$OUT/$VAR/service/ready.json" ] && break; sleep 2; done
[ -f "$OUT/$VAR/service/ready.json" ] || { log "service not ready"; kill $SPID; exit 1; }
log "service ready gpu $GS pid $SPID"
first_missing(){ local i; for i in $(seq 0 $((EP - 1))); do [ -f "$1/$(printf episode_%04d $i)/episode.json" ] || { echo $i; return; }; done; echo $EP; }
run(){ local SCENE DEST ATT K i
  for SCENE in "$@"; do DEST=$OUT/$VAR/$SCENE
    for ATT in 1 2 3; do
      K=$(first_missing "$DEST")
      [ "$K" -ge "$EP" ] && break
      kill -0 $SPID 2>/dev/null || { log "service died; stop $SCENE"; return; }
      for i in $(seq $K $((EP - 1))); do
        [ -d "$DEST/$(printf episode_%04d $i)" ] && mv "$DEST/$(printf episode_%04d $i)" "$OUT/crashed/$VAR/${SCENE}_$(printf episode_%04d $i)_$(date +%H%M%S)"
      done
      env OMP_NUM_THREADS=4 "$PYI" "$F/scene_runner.py" --gpu "$GR" --scene "$SCENE" --episodes $((EP - K)) --start-index "$K" \
        --seed "$SEED" --output "$DEST" --mode policy --policy-socket "$SOCK" --variant "$VAR" --settle-ticks 20 --keep-frames true \
        --video true --budget-ticks "$BUDGET" > "$DEST.att$ATT.log" 2>&1
      log "$VAR $SCENE attempt $ATT start_index $K gpu=$GR exit=$? finished=$(first_missing "$DEST")/$EP"
    done
  done; }
PIDS=()
run $G1 & PIDS+=($!); sleep 20; run $G3 & PIDS+=($!); sleep 20; run $G2 & PIDS+=($!); sleep 20; run $G4 & PIDS+=($!)
wait "${PIDS[@]}"
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; rm -f "$SOCK"
inc=""; for s in $G1 $G2 $G3 $G4; do [ "$(first_missing "$OUT/$VAR/$s")" -ge "$EP" ] || inc="$inc $s"; done
[ -n "$inc" ] && log "INCOMPLETE:$inc (re-run this script to resume)" || log "all scenes complete"
python3 "$M/summarize_eval.py" "$OUT" | tee "$OUT/summary.txt"
log "eval done"
