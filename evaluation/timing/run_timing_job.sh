#!/usr/bin/env bash
# Timing run (200 inputs) and memory run: run one job of queue/jobs.tsv (plan_timing_jobs.py) on one GPU of this
# machine. The drivers run with TIMING_GPU_RULE=allocation (timing_common.sh). Exit 75 of a driver = refused before any
# work because the GPU is not exclusive: the job waits here and retries every 60 s, so a scheduler neither records it
# as done nor starts the next job on a GPU that is not free; <run root>/queue/STOP ends the wait with 75. A job whose
# 'after' job ran on another machine needs that job's output under the same path here (one run root visible on every
# machine, or a copy).
# usage: run_timing_job.sh <id> <kind> <a1> <a2> <a3> <gpu>
# environment: TIMING_ROOT and the variables of the drivers (README.md)
set -u
T=$(cd "$(dirname "$0")" && pwd)
source $T/timing_common.sh
ID=$1; KIND=$2; A1=$3; A2=$4; A3=$5; GPU=$6
: ${TIMING_ROOT:?set TIMING_ROOT to the run root}
export TIMING_ROOT TIMING_GPU_RULE=allocation
run_job(){
  case $KIND in
    affordcraft) bash $T/run_timing_shard.sh $A1 $A2 $A3 $GPU ;;
    omnirep) bash $T/run_physx_omni_representation.sh $A1 $GPU ;;
    omnigeo) bash $T/run_physx_omni_geometry.sh $A1 $GPU ;;
    pa)      bash $T/run_physx_anything_lane.sh $A1 $GPU $(plan_get n_lanes) ;;
    pact)    TIMING_SAMPLE=$TIMING_ROOT/inputs/sample.json bash $T/run_pact_lane.sh $A1 $GPU ;;
    t2)      bash $T/run_trellis2_lane.sh $A1 $GPU ;;
    pc)      bash $T/run_partcrafter_lane.sh $A1 $GPU ;;
    index|geocalib) bash $T/measure_one_time_costs.sh $KIND $GPU ;;
    gate)    bash $T/run_timing_gate_job.sh $ID $A1 $A2 $GPU ;;
    *) echo "unknown job kind $KIND"; return 2 ;;
  esac
}
mkdir -p $TIMING_ROOT/queue/running
# running marker (read by sample_memory.py in the memory run): this runner's pid and the job kind while the job runs; the
# runner and its descendants are the job's process tree
MARK=$TIMING_ROOT/queue/running/g$GPU.$ID
echo "$$ $KIND" > $MARK; trap 'rm -f $MARK' EXIT
while true; do
  run_job; rc=$?
  [ $rc = 75 ] || exit $rc
  [ -e $TIMING_ROOT/queue/STOP ] && exit 75
  echo "$(date -Is) $ID refused on $(hostname) gpu $GPU (not exclusive), retry in 60 s" >> $TIMING_ROOT/queue/refused.log
  sleep 60
done
