#!/bin/bash
# PPO on the five push tasks, on a CPU host: every run uses CPU PhysX and CPU torch (NOGPU=1), nice 10, 4 PhysX/tasking
# threads, OMPT torch threads per process (default 6). Stages (each skips work whose output exists):
#   geometry  measure_geometry.py: tool depth / wrist offset at the initial pose (5 tasks; its hull check is not used)
#   teacher   teacher.py: scripted teacher on training-range starts (seed 555), 100 successful episodes per task
#   dev       E0-E3 x 5 tasks, seed 100, 400 iterations, training-range starts; each final checkpoint on 20 training-range
#             starts (seed 777)
#   heldout   CFG=<E0..E3> 5 tasks x seeds 0 1 2, 400 iterations; final checkpoints on the 20 held-out starts; the
#             same-host replay of the paper head's held-out episodes (runs_heldout/replay)
# configs: all  --push_rule teacher --train_max_pen 0.015
#          E0   nothing else; E1 half of the training resets from teacher states; E2 BC warm start (actor + critic) and
#          initial noise 0.3; E3 E2 + half of the resets from teacher states
# Inputs: ../door_drawer/baked (bake_tasks.py), settled/ (bake_settled.py), runs_replay/<task>/paper_trained_vla.json
# (export_replay.py).
# usage: MAXJ=<parallel runs> setsid nohup bash run_push.sh <stage> > logs/run_push_<stage>.log 2>&1 < /dev/null &
set -u
M=$(cd "$(dirname "$0")" && pwd)
B=$(cd "$M/../door_drawer/baked" && pwd)
cd "$M"
mkdir -p logs
STAGE=$1
MAXJ=${MAXJ:-16}
TASKS="rigid_00_bottle rigid_compact_box_cf109672 rigid_compact_camera_9f360f3c rigid_compact_clock_ddb96318 rigid_compact_display_67ea5509"
PHYS="--table paper --bounce 0.2 --ccd 1 --obj_tweak efei"
COMMON="--push_rule teacher --train_max_pen 0.015"
export NOGPU=1 OMP_NUM_THREADS=${OMPT:-6} KIT_EXTRA="--/plugins/carb.tasking.plugin/threadCount=4"
cfg_opts(){ local c=$1 t=$2 bank="--start_bank teacher/$2/bank.pt --start_bank_frac 0.5" bc="--bc teacher/$2/demos.pt --init_noise_std 0.3"
  case $c in E0) echo "";; E1) echo "$bank";; E2) echo "$bc";; E3) echo "$bc $bank";; *) echo "unknown config $c" >&2; exit 2;; esac; }
final_ckpt(){ ls "$1"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2; }
log(){ echo "[run_push $STAGE] $* $(date '+%F %T')"; }
throttle(){ while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 10; done; }

replay(){ t=$1 out=$2
  [ -f "$out/replay_compare_trained_vla.json" ] && return 0
  nice -n 10 timeout 2400 ./run_isaaclab.sh train_ppo.py --task_dir "$B/$t" --out "$out" --replay "runs_replay/$t/paper_trained_vla.json" $PHYS \
    --push_rule teacher > "logs/$(echo "$out" | tr / _).log" 2>&1
  log "replay $t rc=$?"
}
train_eval(){ c=$1 t=$2 seed=$3 out=$4 mode=$5
  ni=10; [ "$t" = rigid_compact_box_cf109672 ] && ni=5  # the box task is the slowest run: a little more CPU share, same work
  if [ ! -f "$out/train_summary.json" ]; then
    nice -n $ni timeout 21600 ./run_isaaclab.sh train_ppo.py --task_dir "$B/$t" --out "$out" --num_envs 512 --max_iterations 400 --seed "$seed" \
      $PHYS $COMMON $(cfg_opts "$c" "$t") > "logs/$(echo "$out" | tr / _)_train.log" 2>&1
    log "train $c $t seed $seed rc=$?"
  fi
  ck=$(final_ckpt "$out"); [ -n "$ck" ] || { log "no checkpoint in $out"; return 1; }
  if [ "$mode" = dev ]; then ev="--dev_eval 20 --dev_seed 777"; lab="dev20_seed777_$(basename "$ck" .pt)"; else ev=""; lab="$(basename "$ck" .pt)"; fi
  [ -f "$out/eval_${lab}_summary.json" ] || { nice -n 10 timeout 2400 ./run_isaaclab.sh train_ppo.py --task_dir "$B/$t" --out "$out" --eval_only "$ck" $ev \
    $PHYS $COMMON > "logs/$(echo "$out" | tr / _)_eval.log" 2>&1; log "eval $c $t seed $seed rc=$?"; }
}

case $STAGE in
  geometry)
    for t in $TASKS; do [ -f "geometry/$t.json" ] && continue; throttle
      { nice -n 10 timeout 1200 ./run_isaaclab.sh measure_geometry.py --task_dir "$B/$t" --out geometry > "logs/geometry_$t.log" 2>&1; log "geometry $t rc=$?"; } & sleep 3; done; wait
    grep -h GEOM logs/geometry_*.log ;;
  teacher)
    for t in $TASKS; do [ -f "teacher/$t/teacher_summary.json" ] && continue; throttle
      { nice -n 10 timeout 5400 ./run_isaaclab.sh teacher.py --task_dir "$B/$t" --out "teacher/$t" --seed 555 --num_envs 100 --want 100 --max_rounds 12 $PHYS \
        > "logs/teacher_$t.log" 2>&1; log "teacher $t rc=$?"; } & sleep 3; done; wait
    grep -h TEACHER logs/teacher_*.log ;;
  dev)
    for c in E0 E1 E2 E3; do for t in $TASKS; do throttle; train_eval "$c" "$t" 100 "runs_dev/$c/$t" dev & sleep 5; done; done; wait
    python3 summarize_push.py dev ;;
  heldout)
    c=${CFG:?CFG=E0..E3}
    for s in 0 1 2; do for t in $TASKS; do throttle; train_eval "$c" "$t" "$s" "runs_heldout/seed$s/$t" heldout & sleep 5; done; done
    for t in $TASKS; do throttle; replay "$t" "runs_heldout/replay/$t" & sleep 3; done; wait
    python3 summarize_push.py heldout ;;
  *) echo "stage: geometry | teacher | dev | heldout"; exit 2;;
esac
log done
