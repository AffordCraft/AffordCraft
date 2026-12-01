#!/bin/bash
# External methods on the held-out photos of the first set, generation: PhysX-Anything and PAct lanes of <first set>/ext/run
# (written by external_methods.py setup) with the lane drivers of evaluation/timing, TIMING_ROOT = that run root. Jobs go
# round-robin over the GPUs, one at a time per GPU. With TIMING_GPU_RULE=allocation a driver skips a lane that already has
# its wall record and exits 75 while its GPU is not free; it is then retried after 60 s.
# usage: bash run_external_generation.sh <first set root> <gpu>[,<gpu>...]
# environment: the variables of the two lane drivers (evaluation/timing/README.md); set here: TIMING_ROOT, TIMING_GPU_RULE,
# TIMING_SAMPLE, PHYSX_ANYTHING_RUN, PHYSX_ANYTHING_INPUT_SET (inputs/plan.json), PACT_LANE_RUNNER (the run root's lane runner
# with --run-id = pact/configuration.json run_id; run_pact_lane.sh expands it unquoted)
HERE=$(cd "$(dirname "$0")" && pwd);TM=$HERE/../../evaluation/timing
RUN=$1/ext/run
PY=${AFFORDCRAFT_RUNTIME_PYTHON:-python}
N=$($PY -c "import json;print(json.load(open('$RUN/inputs/plan.json'))['n_lanes'])")
export TIMING_ROOT=$RUN TIMING_GPU_RULE=allocation TIMING_SAMPLE=$RUN/inputs/sample.json PHYSX_ANYTHING_RUN=$RUN/physx-anything
export PHYSX_ANYTHING_INPUT_SET="$($PY -c "import json;print(json.load(open('$RUN/inputs/plan.json'))['input_set'])")"
export PACT_LANE_RUNNER="$RUN/pact/code/lane_runner.py --run-id $($PY -c "import json;print(json.load(open('$RUN/pact/configuration.json'))['run_id'])")"
IFS=, read -ra G <<< "$2";J=()
for l in $(seq 0 $((N-1))); do J+=("run_physx_anything_lane.sh $l $N" "run_pact_lane.sh $l"); done
one(){ local g=$1 k rc; for ((k=$2;k<${#J[@]};k+=${#G[@]})); do set -- ${J[$k]}; while :; do bash $TM/$1 $2 $g ${3:-}; rc=$?; [ $rc = 75 ] || break; sleep 60; done; echo "$(date -Is) $1 lane $2 gpu $g rc=$rc"; done; }
for i in "${!G[@]}"; do one ${G[$i]} $i & done
wait
echo "$(date -Is) run_external_generation done"
