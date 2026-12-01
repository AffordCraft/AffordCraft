# Timing runs: shell functions sourced by the drivers of evaluation/timing (GPU exclusivity, plan lookups, Kit
# experience). TIMING_ROOT names the run root; TIMING_PYTHON (default python3) reads its inputs/plan.json.
#
# TIMING_GPU_RULE selects the exclusivity rule of a run:
#   memory      (default; 32-input clean timing run) refuse a GPU with 1 GiB or more in use, exit code 3
#   allocation  (200-input timing run, set by run_timing_job.sh) refuse a GPU on which a compute process has its main
#               allocation, or on which 1 GiB or more is in use that no process accounts for (gpu_free_or_refuse), exit
#               code 75 (the job runner then waits and retries). With this rule the lane drivers also skip a lane that
#               already has its wall record, PhysX-Omni moves a partial stage output to interrupted/ before it starts
#               again, and PAct counts the idle contexts of other processes as free memory (gpu_free_mib).
TIMING_PYTHON=${TIMING_PYTHON:-python3}

plan_get(){ # plan_get <dotted key>: one value of <run root>/inputs/plan.json
  "$TIMING_PYTHON" -c 'import json,sys
d=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): d=d[k]
print(d)' "$TIMING_ROOT/inputs/plan.json" "$1"; }

gpu_apps(){ # gpu_apps <gpu>: "pid here_MiB max_MiB" per compute process on this GPU, max_MiB = its largest allocation on
  # any GPU of the machine (nvidia-smi lists some processes twice; the largest value counts)
  local uuid; uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null | tr -d ' ') || return 1
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' \
    | awk -F, -v u="$uuid" 'NF==3 {m=$3+0; if (m > mx[$2]) mx[$2]=m; if ($1==u && m > here[$2]) here[$2]=m} END {for (p in here) print p, here[p], mx[p]}'
}

gpu_foreign_mib(){ # MiB that processes whose main allocation is on another GPU hold on this one (see gpu_free_or_refuse)
  gpu_apps $1 | awk '$2 < 0.9*$3 {s+=$2} END {print s+0}'
}

gpu_free_or_refuse(){ # timing needs an exclusive GPU: refuse (return 75) when a compute process has its main allocation on
  # this GPU (>= 512 MiB here and >= 90% of its largest allocation on any GPU), or >= 1 GiB is in use that no process accounts
  # for. Every Isaac process of a machine (AffordCraft's physics workers, gate services) also keeps an idle CUDA context of
  # 250-560 MiB on every other GPU of the machine (8 physics workers of 4 shards = 2-4 GiB on every GPU); those contexts do
  # no work there and are not counted; the log line records them. Never kill the pids this GPU's compute-process list
  # shows: it names the Isaac processes of every shard of the machine.
  local apps used big n own
  apps=$(gpu_apps $1) || { echo "$(date -Is) gpu $1: nvidia-smi failed: refused"; return 75; }
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1 | tr -d ' ')
  case $used in ''|*[!0-9]*) echo "$(date -Is) gpu $1: memory.used '$used': refused"; return 75 ;; esac
  big=$(echo "$apps" | awk 'NF==3 && $2>=512 && $2>=0.9*$3 {printf "%s:%s ", $1, $2}')
  read -r n own <<< "$(echo "$apps" | awk 'NF==3 {n++; s+=$2} END {print n+0, s+0}')"
  if [ -n "$big" ] || [ $((used - own)) -ge 1024 ]; then
    echo "$(date -Is) gpu $1 in use (${used} MiB; processes pid:MiB with their main allocation here: ${big:-none}): refused, timing needs an exclusive GPU"; return 75
  fi
  echo "$(date -Is) gpu $1 exclusive: ${used} MiB in use = $n idle context(s) of processes whose main allocation is on another GPU"
}

timing_gpu_check(){ # timing_gpu_check <gpu>: the exclusivity rule of TIMING_GPU_RULE; returns 0, or the refusal exit code
  case ${TIMING_GPU_RULE:-memory} in
    allocation) gpu_free_or_refuse $1 || return 75 ;;
    *) local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1 | tr -d ' ')
       { [ -n "$used" ] && [ "$used" -lt 1024 ]; } || { echo "$(date -Is) gpu $1 in use (${used} MiB): refused, clean timing needs an exclusive GPU"; return 3; } ;;
  esac
}

gpu_free_mib(){ # free memory of the GPU (MiB); with TIMING_GPU_RULE=allocation plus the idle contexts counted by gpu_foreign_mib
  local f; f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | head -1)
  [ "${TIMING_GPU_RULE:-memory}" = allocation ] && f=$((f + $(gpu_foreign_mib $1)))
  echo $f
}

timing_done(){ # timing_done <wall record>: true when TIMING_GPU_RULE=allocation and the job already wrote its wall record
  [ "${TIMING_GPU_RULE:-memory}" = allocation ] && [ -e "$1" ]
}

timing_set_aside(){ # timing_set_aside <dir> <path>...: with TIMING_GPU_RULE=allocation, move outputs of an earlier attempt
  # that ended without a wall record to <dir>/interrupted/<name>-<unix time>; they are in no table
  [ "${TIMING_GPU_RULE:-memory}" = allocation ] || return 0
  local d=$1 ts p; shift; ts=$(date +%s)
  for p in "$@"; do
    [ -e "$d/$p" ] || continue
    mkdir -p "$d/interrupted"; mv "$d/$p" "$d/interrupted/$p-$ts"; echo "$(date -Is) earlier attempt moved to interrupted/$p-$ts"
  done
}

gpu_name(){ nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i $1; }

timing_kit_experience(){ # every Isaac process of the timing run uses the physics-only Kit experience <run root>/kitexp
  # (written by make_timing_run.py kit); TIMING_KITEXP=0 selects the stock experience
  if [ "${TIMING_KITEXP:-1}" != 0 ] && [ -s "$TIMING_ROOT/kitexp/isaacsim.exp.base.python.kit" ]; then
    export EXP_PATH=$TIMING_ROOT/kitexp
  else
    unset EXP_PATH
  fi
}
