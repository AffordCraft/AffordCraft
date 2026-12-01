#!/usr/bin/env bash
# Memory run: check that the machine runs nothing else, record it, start the sampler. Refuses (exit 3) when a GPU compute
# process exists or a process outside this run root has RSS > 200 MB. Then writes <run root>/machine.json (host, GPUs with
# their UUIDs, driver, CPU, AVX-512, cgroup limits, load, the processes above 50 MB) and starts sample_memory.py in the
# background (log <run root>/monitor/sampler.log, pid in <run root>/monitor/sampler.pid). Start the jobs afterwards with
# run_timing_job.sh, one per GPU; stop the sampler (kill the pid) after the last job ended.
# usage: start_memory_run.sh <run root>
# environment: AFFORDCRAFT_RUNTIME_PYTHON (python with pynvml for the sampler; nvidia-smi is used without it)
set -u
RUN=$(cd "$1" && pwd); T=$(cd "$(dirname "$0")" && pwd)
PY=${AFFORDCRAFT_RUNTIME_PYTHON:-python3}
mkdir -p $RUN/monitor; LOG=$RUN/monitor/start.log
say(){ echo "$(date -Is) $*" | tee -a $LOG; }
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null)
[ -z "$apps" ] || { say "REFUSED: GPU compute processes present: $(echo "$apps" | tr '\n' ';')"; exit 3; }
big=$(ps -eo pid=,rss=,user=,args= | awk -v r="$RUN" '$2 > 204800 && index($0, r) == 0 {print $1, $2, $3, substr($0, index($0, $4), 150)}')
[ -z "$big" ] || { say "REFUSED: processes with RSS > 200 MB outside this run: $(echo "$big" | tr '\n' ';')"; exit 3; }
$PY - "$RUN/machine.json" <<'PY'
import json, socket, subprocess, sys, time
def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:
        return repr(e)
rec = {'written': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'hostname': socket.gethostname(),
       'gpus': sh('nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv,noheader'),
       'cpu_model': sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"), 'nproc': sh('nproc'),
       'avx512f_cpus': sh('grep -c avx512f /proc/cpuinfo'), 'cpu_max': sh('cat /sys/fs/cgroup/cpu.max'),
       'memory_max': sh('cat /sys/fs/cgroup/memory.max'), 'loadavg': sh('cat /proc/loadavg'),
       'gpu_compute_processes': sh('nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader'),
       'processes_over_50MB': sh("ps -eo pid=,rss=,user=,comm= | awk '$2 > 51200'")}
json.dump(rec, open(sys.argv[1], 'w'), indent=1)
print('machine', rec['hostname'], rec['cpu_model'], 'avx512f cpus', rec['avx512f_cpus'], rec['cpu_max'], rec['memory_max'])
PY
say "preflight passed; machine record machine.json"
setsid nohup $PY $T/sample_memory.py $RUN >> $RUN/monitor/sampler.log 2>&1 < /dev/null &
echo $! > $RUN/monitor/sampler.pid
say "sampler started (pid $(cat $RUN/monitor/sampler.pid))"
