#!/bin/bash
# External methods on the held-out photos of the first set, gates: adapted condition of evaluation/gate/external_gate_pipeline.py
# through external_gate.py, one lane per method, physics-only Kit experience (EXP_PATH = <first set>/ext/run/kitexp, the timing
# run's experience copied by external_methods.py setup); needs ext/grounding_heldout.json and the generation outputs of ext/run.
# A case that ends infrastructure_blocked has no verdict and runs again, at most 4 rounds; each round starts only while the 1-min
# load is at most half the cores. Writes ext/status.json.
# usage: bash run_external_gates.sh <first set root> <gpu for PhysX-Anything> <gpu for PAct> [builder slots, default 4]
set -u
HERE=$(cd "$(dirname "$0")" && pwd);L=$1;X=$L/ext;RUN=$X/run;shift
GATE=$HERE/../../evaluation/gate/external_gate_pipeline.py
PY=${AFFORDCRAFT_RUNTIME_PYTHON:-python}
export PYTHONUNBUFFERED=1 GATE_MAT_SLOTS=${3:-4} EXP_PATH=$RUN/kitexp
mkdir -p $X/gates/logs;$PY $HERE/external_methods.py lists $L
for r in 1 2 3 4; do
  env -u POLICY_BUILD_PRIORITY $PY -c "import sys;sys.path.insert(0,'$HERE/../unseen_assets');import builder_runs;builder_runs.wait_calm()"
  t=r$r-$(date +%s);echo "$(date -Is) round $r load $(cut -d' ' -f1-3 /proc/loadavg) cores $(nproc)"
  $PY $HERE/external_gate.py --gate-file $GATE --grounding $X/grounding_heldout.json --up z --manifests $X/lists/physx_anything.txt --method-id physx-anything-v0.1 --out $X/gates/physx_anything --gpu $1 --cache $X/gates/cache --lane $t > $X/gates/logs/physx_anything.$t.log 2>&1 & G1=$!
  $PY $HERE/external_gate.py --gate-file $GATE --grounding $X/grounding_heldout.json --up y --manifests $X/lists/pact.txt --method-id pact-v0.1 --out $X/gates/pact --gpu $2 --cache $X/gates/cache --lane $t > $X/gates/logs/pact.$t.log 2>&1 & G2=$!
  wait $G1 $G2
  $PY $HERE/external_methods.py status $L
  $PY $HERE/external_methods.py requeue $L || break
done
$PY $HERE/external_methods.py status $L --final
echo "$(date -Is) run_external_gates done load $(cut -d' ' -f1-3 /proc/loadavg) cores $(nproc)"
