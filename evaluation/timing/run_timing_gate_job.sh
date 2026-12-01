#!/bin/bash
# Timing run (200 inputs): one gate job = half a generation lane (up to 4 cases: lane inputs 0-3 or 4-7) through the
# physical gate of evaluation/gate (native + adapted conditions) on this machine, after the generation job of that lane
# ended and while no generation job runs on the machine. PhysX-Omni native manifests are written here first by
# baselines/physx_omni/omni_native_manifests.py. PAct, TRELLIS.2 and PartCrafter export Y-up: their gate runs through
# evaluation/gate/regate_upright.py --track upright (the same pipeline plus the rotation of upaxis_rule.json, Rx+90, before
# the USD and the URDF are written; up_rule.json per case) into gates/<machine>/<method>-upright with its own empty cache
# gates/cache-up-<machine>; PhysX-Anything and PhysX-Omni run evaluation/gate/external_gate_pipeline.py into
# gates/<machine>/<method> with the empty cache gates/cache-<machine>. Every Isaac process uses the run's physics-only
# Kit experience. Record gates/<machine>/done/<job id>.done.
# usage: run_timing_gate_job.sh <job id> <method dir> <lane>.<half> <gpu>
# environment: TIMING_ROOT, AFFORDCRAFT_RUNTIME_PYTHON (runs the gate), GATE_MAT_SLOTS (the number of gate jobs that run at
# once on this machine: no builder waits for a slot), TIMING_MACHINE (name of the gates/ folder, default the host name)
set -u
source "$(dirname "$0")/timing_common.sh"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ID=$1; M=$2; LANE=${3%.*}; HALF=${3#*.}; GPU=$4
RUN=${TIMING_ROOT:?set TIMING_ROOT to the run root}; PY=${AFFORDCRAFT_RUNTIME_PYTHON:-python}; TIMING_PYTHON=$PY
SLOTS=${GATE_MAT_SLOTS:?set GATE_MAT_SLOTS to the number of gate jobs running at once on this machine}
MACHINE=${TIMING_MACHINE:-$(hostname)}
O=$RUN/gates/$MACHINE; mkdir -p $O/done $O/lists $RUN/gates/cache-$MACHINE
LOG=$O/$ID.log; exec >> $LOG 2>&1
[ -e $O/done/$ID.done ] && { echo "$(date -Is) $ID already done"; exit 0; }
timing_kit_experience
MID=$($PY -c "import json;d=json.load(open('$RUN/inputs/plan.json'))['externals'];print({v:k for k,v in d.items()}['$M'])")
SIDS=$($PY -c "import json;l=json.load(open('$RUN/$M/lane_assignment.json'))['lanes']['$LANE'];print(' '.join(x['source_id'] for x in l[4*$HALF:4*$HALF+4]))")
case $M in pact|trellis2|partcrafter) TRACK=upright ;; *) TRACK=as_read ;; esac
t0=$(date +%s.%N)
if [ "$M" = physx-omni ]; then
  $PY $REPO/baselines/physx_omni/omni_native_manifests.py --lanes $RUN/physx-omni/lane-$LANE --run-id timing-run --list $O/lists/$ID.omni.txt
  CASES=$(ls -d $RUN/physx-omni/lane-$LANE/native_geometry*/cases 2>/dev/null | sort | tail -1)
else
  CASES=$RUN/$M/lane-$LANE/cases
fi
t1=$(date +%s.%N)
: > $O/lists/$ID.txt; nman=0
for s in $SIDS; do [ -s $CASES/$s/native_manifest.json ] && { echo $CASES/$s/native_manifest.json >> $O/lists/$ID.txt; nman=$((nman+1)); }; done
G=$REPO/evaluation/gate
echo "$(date -Is) $ID method=$M track=$TRACK lane=$LANE half=$HALF gpu=$GPU machine=$MACHINE manifests=$nman/$(echo $SIDS | wc -w) slots=$SLOTS pipeline_sha256=$(sha256sum $G/external_gate_pipeline.py | cut -c1-64) load $(cut -d' ' -f1-3 /proc/loadavg)"
rc=0
if [ $nman -gt 0 ]; then
  if [ $TRACK = upright ]; then
    OUTM=$O/$M-upright; mkdir -p $RUN/gates/cache-up-$MACHINE; RSHA=$(sha256sum $G/regate_upright.py | cut -c1-64)
    echo "$(date -Is) $ID upright: regate_upright.py $RSHA rule $(sha256sum $G/upaxis_rule.json | cut -c1-16)"
    GATE_MAT_SLOTS=$SLOTS PYTHONUNBUFFERED=1 $PY $G/regate_upright.py run --track upright --method-id $MID --manifests $O/lists/$ID.txt --out $OUTM --gpu $GPU --cache $RUN/gates/cache-up-$MACHINE --lane $ID; rc=$?
  else
    OUTM=$O/$M
    GATE_MAT_SLOTS=$SLOTS PYTHONUNBUFFERED=1 $PY $G/external_gate_pipeline.py --manifests $O/lists/$ID.txt --method-id $MID --out $OUTM --gpu $GPU --cache $RUN/gates/cache-$MACHINE --lane $ID; rc=$?
  fi
  # a physics service of the pipeline can outlive it and hold memory on the GPU; stop whatever this job left
  left=$(pgrep -f -- "--queue $OUTM/lanes/$ID/" | xargs)
  [ -n "$left" ] && { echo "$(date -Is) $ID: stopping processes the pipeline left: $left"; kill -TERM $left 2>/dev/null; sleep 6; kill -KILL $left 2>/dev/null; }
fi
t2=$(date +%s.%N)
echo "{\"job\": \"$ID\", \"method\": \"$M\", \"track\": \"$TRACK\", \"regate_sha256\": \"${RSHA:-}\", \"out\": \"${OUTM:-}\", \"method_id\": \"$MID\", \"lane\": $LANE, \"half\": $HALF, \"cases\": $nman, \"source_ids\": \"$SIDS\", \"machine\": \"$MACHINE\", \"host\": \"$(hostname)\", \"exp_path\": \"${EXP_PATH:-stock}\", \"gpu\": $GPU, \"slots\": $SLOTS, \"exit_code\": $rc, \"prepare_start_unix\": $t0, \"start_unix\": $t1, \"end_unix\": $t2, \"loadavg_end\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"empty\": $([ $nman -eq 0 ] && echo true || echo false)}" > $O/done/$ID.done
echo "$(date -Is) $ID end rc=$rc"
exit $rc
