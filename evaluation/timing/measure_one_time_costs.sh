#!/usr/bin/env bash
# Timing run: the two one-time costs of AffordCraft, measured on the timing hardware (jobs 'index' and 'geocalib' of
# plan_timing_jobs.py). Output under <run root>/onetime/; summarize_timing_run.py reads it (one_time).
#   index <gpu>  rebuild the visual index (scripts/build_visual_index.py: the 11,372 library entries, DINOv2 encoder) into
#                onetime/index/visual_index on one exclusive GPU; wall.json holds the wall time, the build's own offline
#                time and whether the features equal those of the index the runs use (plan.json affordcraft.index).
#   geocalib     the library geometry pre-build on its 1 % work sample (work-list item index % 100 == 0: 8 processes, shards
#                {0,100,...,700} of 800, 6 threads each) into an empty scratch cache, as the only job on the machine;
#                summary.json compares every item's seconds with the pre-build's own log of the same (pass, candidate) and
#                gives the clean / original ratio that scales the pre-build's total process time. The pre-build script is
#                not part of this repository: AFFORDCRAFT_PREBUILD_SCRIPT (the script), AFFORDCRAFT_PREBUILD_CODE (the code
#                tree it builds with; same build module as the main campaign), AFFORDCRAFT_PREBUILD_LOGS (its per-item
#                logs shard_*.jsonl).
# usage: measure_one_time_costs.sh index <gpu> | geocalib
# environment: TIMING_ROOT, AFFORDCRAFT_SELECTOR_PYTHON (index), AFFORDCRAFT_RUNTIME_PYTHON
set -u
source "$(dirname "$0")/timing_common.sh"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUN=${TIMING_ROOT:?set TIMING_ROOT to the run root}; PY=${AFFORDCRAFT_RUNTIME_PYTHON:-python}; TIMING_PYTHON=$PY
WHAT=$1; GPU=${2:-0}
case $WHAT in
index)
  O=$RUN/onetime/index; mkdir -p $O; exec >> $O/build.log 2>&1
  [ -e $O/wall.json ] && { echo "$(date -Is) index already built"; exit 0; }
  [ -e $O/visual_index ] && mv $O/visual_index $O/visual_index.interrupted-$(date +%s)
  gpu_free_or_refuse $GPU || exit 75
  t0=$(date +%s.%N)
  env PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ${AFFORDCRAFT_SELECTOR_PYTHON:-python} $REPO/scripts/build_visual_index.py --output $O/visual_index --gpu $GPU; rc=$?
  t1=$(date +%s.%N)
  $PY - "$O" "$(plan_get affordcraft.index)/index.json" "$t0" "$t1" "$rc" "$GPU" "$(hostname)" "$(gpu_name $GPU)" <<'PY'
import json, sys, os
o, used, t0, t1, rc, gpu, host, gname = sys.argv[1:9]
fz = json.load(open(used))
new = {}
try:
    new = json.load(open(os.path.join(o, "visual_index", "index.json")))
except Exception as e:
    new = {"error": repr(e)}
rec = {"start_unix": float(t0), "end_unix": float(t1), "wall_seconds": round(float(t1) - float(t0), 1), "exit_code": int(rc),
       "gpu": int(gpu), "host": host, "gpu_name": gname,
       "used_index_offline_wall_seconds": fz.get("offline_wall_seconds"), "rebuilt_offline_wall_seconds": new.get("offline_wall_seconds"),
       "used_index_feature_sha256": fz.get("feature_sha256"), "rebuilt_feature_sha256": new.get("feature_sha256"),
       "features_identical": fz.get("feature_sha256") == new.get("feature_sha256"), "eligible_entries": new.get("eligible_entries"),
       "raw_entries": new.get("raw_entries")}
json.dump(rec, open(os.path.join(o, "wall.json"), "x"), indent=1)
print(json.dumps(rec))
PY
  ;;
geocalib)
  SCRIPT=${AFFORDCRAFT_PREBUILD_SCRIPT:?the library pre-build script}; CODE=${AFFORDCRAFT_PREBUILD_CODE:?its code tree}
  LOGS=${AFFORDCRAFT_PREBUILD_LOGS:?its per-item logs}
  O=$RUN/onetime/geocalib; mkdir -p $O; exec >> $O/run.log 2>&1
  [ -e $O/summary.json ] && { echo "$(date -Is) calibration already done"; exit 0; }
  [ -e $O/cache ] && { ts=$(date +%s); mv $O/cache $O/cache.interrupted-$ts; mv $O/out $O/out.interrupted-$ts 2>/dev/null; }
  mkdir -p $O/cache $O/out
  echo "$(date -Is) host=$(hostname) nproc=$(nproc) load $(cut -d' ' -f1-3 /proc/loadavg) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  t0=$(date +%s.%N)
  for j in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 $PY $SCRIPT \
      --code $CODE --cache $O/cache --shard $((j*100)) --shards 800 --output $O/out --tag _calib > $O/shard_$j.log 2>&1 &
  done
  wait; t1=$(date +%s.%N)
  $PY - "$O" "$LOGS" "$t0" "$t1" "$(hostname)" <<'PY'
import json, sys, glob, os, statistics as st
o, pre, t0, t1, host = sys.argv[1:6]
def recs(pattern):
    out = {}
    for f in glob.glob(pattern):
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("status") == "ok" and r.get("seconds"):
                out.setdefault((r.get("pass"), str(r.get("candidate_id"))), r["seconds"])
    return out
new = recs(os.path.join(o, "out", "*.jsonl"))
old = recs(os.path.join(pre, "shard_*.jsonl"))
pairs = [(new[k], old[k]) for k in new if k in old and old[k] > 0]
ratios = [a / b for a, b in pairs]
rec = {"host": host, "start_unix": float(t0), "end_unix": float(t1), "wall_seconds": round(float(t1) - float(t0), 1),
       "processes": 8, "threads_per_process": 6, "items_ok": len(new), "items_with_original_seconds": len(pairs),
       "clean_process_seconds": round(sum(new.values()), 1),
       "original_process_seconds_same_items": round(sum(b for _, b in pairs), 1),
       "median_clean_over_original": round(st.median(ratios), 3) if ratios else None,
       "sum_ratio_clean_over_original": round(sum(a for a, _ in pairs) / sum(b for _, b in pairs), 3) if pairs else None,
       "note": "items = pre-build work list index % 100 == 0 (its own order); CoACD realization differs between runs, seconds are comparable"}
json.dump(rec, open(os.path.join(o, "summary.json"), "x"), indent=1)
print(json.dumps(rec))
PY
  ;;
*) echo "usage: measure_one_time_costs.sh index <gpu> | geocalib"; exit 2 ;;
esac
