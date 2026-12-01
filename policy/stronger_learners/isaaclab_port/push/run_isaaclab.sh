#!/usr/bin/env bash
# Run an Isaac Lab script with the Isaac Sim 5.1 python (push-task copy of ../door_drawer/run_isaaclab.sh).
# usage: GPU=2 run_isaaclab.sh <script.py> [args...]   (adds --device cuda:$GPU --headless)
#        DEV=cpu GPU=2 run_isaaclab.sh ...             PhysX CPU pipeline, as the paper's runner (Isaac Sim World default);
#                                                      the Kit renderer context stays on GPU $GPU
#        NOGPU=1 run_isaaclab.sh ...                   PhysX CPU pipeline with no CUDA device visible and the physics-only
#                                                      Kit experience (no renderer): uses no GPU
#        EXP=<abs .kit> run_isaaclab.sh ...            another Kit experience
#        PGPU=1 run_isaaclab.sh ...                    only physical GPU 1 visible to CUDA
# Needs ISAACLAB_HOME (Isaac Lab checkout) and AFFORDCRAFT_ISAAC_PYTHON (Isaac Sim 5.1 python); NOGPU=1 needs
# isaaclab.python.headless.physics.kit next to this script (written from the .kit.in template, see README).
set -uo pipefail
M=$(cd "$(dirname "$0")" && pwd)
IL=${ISAACLAB_HOME:?set ISAACLAB_HOME to the Isaac Lab checkout}/source
PY=${AFFORDCRAFT_ISAAC_PYTHON:?set AFFORDCRAFT_ISAAC_PYTHON to the Isaac Sim 5.1 python}
export PYTHONPATH=$IL/isaaclab:$IL/isaaclab_rl:$IL/isaaclab_tasks:$IL/isaaclab_assets${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
# optional inotify shim next to this script (preloaded only if present)
if [ -f "$M/libnoinotify.so" ]; then export LD_PRELOAD=$M/libnoinotify.so${LD_PRELOAD:+:$LD_PRELOAD}; fi
KIT="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/maxGpuCount=1 --/validate/iommu/enabled=false"
if [ -n "${NOGPU:-}" ]; then
  export CUDA_VISIBLE_DEVICES=""
  DEV=cpu
  EXP=${EXP:-$M/isaaclab.python.headless.physics.kit}
  KIT="$KIT --/renderer/enabled=false --/app/vulkan=false"
else
  # PGPU=<physical index>: CUDA sees only that card (no idle contexts on the other cards); inside it is cuda:0
  if [ -n "${PGPU:-}" ]; then export CUDA_VISIBLE_DEVICES=$PGPU; GPU=0; fi
  GPU=${GPU:-2}
  DEV=${DEV:-cuda:$GPU}
  [ "$DEV" = cpu ] && KIT="$KIT --/renderer/activeGpu=$GPU --/physics/cudaDevice=$GPU"
fi
KIT="$KIT ${KIT_EXTRA:-}"
script=$1; shift
EXPA=(); [ -n "${EXP:-}" ] && EXPA=(--experience "$EXP")
exec "$PY" "$M/$script" "$@" "${EXPA[@]}" --device "$DEV" --headless --kit_args "$KIT"
