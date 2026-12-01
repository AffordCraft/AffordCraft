#!/usr/bin/env bash
# Timing run (200 inputs): one AffordCraft shard on one exclusive GPU. scripts/run_pipeline.py --calibration with the
# switch of the configuration (plan.json affordcraft.configurations.<configuration>.flags: none for main,
# --selection-checks, --cache-timed-out-levels) over inputs/sample.json (input i -> shard i % shards of the regime), the
# visual index of the main campaign, the main campaign's worker environment (a clean environment: OMP/MKL/OpenBLAS 2
# threads, MALLOC_ARENA_MAX 2, AFFORDCRAFT_BUILD_THREADS 8) and the physics-only Kit experience of the run
# (timing_common.sh timing_kit_experience). prepare_timing_shard.py checks the locks and the images and builds the shard's
# own geometry cache first (warm: snapshot of inputs/warm_levels.txt, plus the timeout records for cached_timeouts;
# cold: empty). Output <run root>/<label>/shard<k>/ (label = plan.json affordcraft.labels, e.g.
# affordcraft_cached_timeouts_warm_cache), shard<k>.wall.json, shard<k>.log.
# usage: run_timing_shard.sh <configuration> <warm|cold> <shard> <gpu> [inputs json: re-run of the inputs an aborted
#        shard left without a record, run as one shard under a new shard number]
# environment: TIMING_ROOT, AFFORDCRAFT_SELECTOR_PYTHON (runs run_pipeline.py), AFFORDCRAFT_RUNTIME_PYTHON (runs the
# preparation), TIMING_KITEXP; every AFFORDCRAFT_* variable is passed into the clean environment of the pipeline
set -u
source "$(dirname "$0")/timing_common.sh"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CONF=$1; REG=$2; K=$3; G=$4; RUN=${TIMING_ROOT:?set TIMING_ROOT to the run root}; INPUTS=${5:-$RUN/inputs/sample.json}
TIMING_PYTHON=${AFFORDCRAFT_RUNTIME_PYTHON:-$TIMING_PYTHON}
FLAGS=$(plan_get affordcraft.configurations.$CONF.flags) || { echo "unknown configuration $CONF"; exit 2; }
LABEL=$(plan_get affordcraft.labels.$CONF.$REG) || { echo "no regime $REG for $CONF"; exit 2; }
N=$(plan_get affordcraft.regimes.$REG.shards); IDX=$K
[ "$INPUTS" != "$RUN/inputs/sample.json" ] && { N=1; IDX=0; }
D=$RUN/$LABEL; mkdir -p $D; LOG=$D/shard$K.log
say(){ echo "$(date -Is) $*" >> $LOG; }
[ -e $D/shard$K.wall.json ] && { say "shard $K already has a wall record: nothing to do"; exit 0; }
if [ -e $D/shard$K ] || [ -e $D/cache-shard$K ]; then  # an earlier attempt died: keep its outputs apart, recompute from scratch
  ts=$(date +%s); mkdir -p $D/interrupted
  for x in shard$K cache-shard$K prep-shard$K.json; do [ -e $D/$x ] && mv $D/$x $D/interrupted/$x-$ts; done
  say "earlier attempt moved to interrupted/*-$ts"
fi
gpu_free_or_refuse $G >> $LOG || exit 75
timing_kit_experience
say "prep $CONF $REG shard $K/$N gpu $G on $(hostname)"
$TIMING_PYTHON $REPO/evaluation/timing/prepare_timing_shard.py $RUN $CONF $REG $K $G $INPUTS >> $LOG 2>&1 || { say "prep failed, not running"; exit 5; }
XDG=${XDG_RUNTIME_DIR:-/tmp/xdg-$(id -un)}; mkdir -p -m 700 $XDG
PASS=()
for v in $(compgen -e); do case $v in AFFORDCRAFT_*) PASS+=("$v=${!v}") ;; esac; done
t0=$(date +%s.%N); say "run_pipeline start ($CONF: --calibration $FLAGS)"
env -i HOME=$HOME USER=${USER:-$(id -un)} LOGNAME=${LOGNAME:-$(id -un)} LANG=C.UTF-8 XDG_RUNTIME_DIR=$XDG \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin ${EXP_PATH:+EXP_PATH=$EXP_PATH} ${PASS[@]+"${PASS[@]}"} \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MALLOC_ARENA_MAX=2 \
    TOKENIZERS_PARALLELISM=false AFFORDCRAFT_BUILD_THREADS=8 PYTHONUNBUFFERED=1 \
  ${AFFORDCRAFT_SELECTOR_PYTHON:-python} $REPO/scripts/run_pipeline.py --calibration $FLAGS \
    --inputs $INPUTS --index $(plan_get affordcraft.index) --output $D/shard$K --gpu $G \
    --shard-index $IDX --shard-count $N --geometry-cache $D/cache-shard$K >> $LOG 2>&1
rc=$?; t1=$(date +%s.%N)
echo "{\"configuration\": \"$CONF\", \"label\": \"$LABEL\", \"regime\": \"$REG\", \"shard\": $K, \"shard_count\": $N, \"gpu\": $G, \"host\": \"$(hostname)\", \"gpu_name\": \"$(gpu_name $G)\", \"exp_path\": \"${EXP_PATH:-stock}\", \"inputs\": \"$INPUTS\", \"start_unix\": $t0, \"end_unix\": $t1, \"exit_code\": $rc}" > $D/shard$K.wall.json
say "run_pipeline end rc=$rc"
exit $rc
