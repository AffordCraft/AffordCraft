"""Isaac worker of the two policy studies: runs a job file through teacher_runner.py, restarting the Isaac process every
--max-episodes episodes (RTX descriptors run out in long-lived processes) and after a crash. A job whose episode crashes the
process twice gets a stub episode.json with status infrastructure_crash and counts as a failure. A process that dies before its
first episode (renderer start-up abort) is retried after a pause; eight such failures in a row stop the worker (a systematic
fault). An episode whose cameras gave no image during warm-up (teacher_error camera_*_activation_failed) is a renderer failure,
not a result: it is moved to _render_retry/ and run again in a later process, placed after the other remaining jobs; after two
retries the failure stays. A process whose log and episode traces stop growing for --hang-seconds is killed and handled like a
crash, and one that printed process_finished but does not exit within --exit-grace (120 s) is killed and counted as finished.
Environment: AFFORDCRAFT_ISAAC_PYTHON (Isaac Sim 5.1 python); the task table reaches the runner as POLICY_TASK_TABLE.
usage: worker.py --jobs J --tasks T --gpu G --mode teacher|policy --output DIR [--socket S] [--variant V] [--budget-ticks N] [--keep-frames true|false]
"""

import argparse, json, os, random, signal, subprocess, sys, time
from pathlib import Path

A = argparse.ArgumentParser()
A.add_argument("--hang-seconds", type=int, default=900)
A.add_argument("--exit-grace", type=int, default=120)
A.add_argument("--jobs", required=True)
A.add_argument("--tasks", required=True)
A.add_argument("--gpu", type=int, required=True)
A.add_argument("--mode", required=True)
A.add_argument("--output", required=True)
A.add_argument("--socket", default="")
A.add_argument("--variant", default="")
A.add_argument("--budget-ticks", type=int, default=300)
A.add_argument("--keep-frames", default="true")
A.add_argument("--video", default="true")
A.add_argument("--max-episodes", type=int, default=16)
A.add_argument("--cam-res", default="1280x960")
A.add_argument("--settle-ticks", type=int, default=0)
a = A.parse_args()
HERE = Path(__file__).resolve().parent
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
PY = os.environ.get("AFFORDCRAFT_ISAAC_PYTHON", "python")
jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]


def remaining():
    return [j for j in jobs if not (Path(j["out"]) / "episode.json").exists()]


crashes = {}
round_ = 0
t0 = time.time()
noprog = 0
cam_retry = {}
while True:
    rem = remaining()
    if not rem:
        break
    round_ += 1
    log = out / f"isaac_{round_:04d}.log"
    first = rem[0]
    rem = sorted(rem, key=lambda j: cam_retry.get(j["out"], 0))
    ran_now = {j["out"] for j in rem}  # render retries go last
    jf = out / "_rounds" / f"jobs_{round_:04d}.jsonl"
    jf.parent.mkdir(exist_ok=True)
    jf.write_text("".join(json.dumps(j) + chr(10) for j in rem))
    cmd = [
        PY,
        str(HERE / "teacher_runner.py"),
        "--gpu",
        str(a.gpu),
        "--jobs",
        str(jf),
        "--max-episodes",
        str(a.max_episodes),
        "--output",
        str(out),
        "--mode",
        a.mode,
        "--budget-ticks",
        str(a.budget_ticks),
        "--keep-frames",
        a.keep_frames,
        "--video",
        a.video,
        "--cam-res",
        a.cam_res,
        "--settle-ticks",
        str(a.settle_ticks),
    ]
    if a.mode == "policy":
        cmd += ["--policy-socket", a.socket, "--variant", a.variant]
    env = dict(os.environ, POLICY_TASK_TABLE=a.tasks, OMP_NUM_THREADS="4")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("EXP_PATH", None)  # stock Kit experience (cameras need RTX), also where a physics-only experience is set
    with log.open("w") as f:
        p = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        sig0 = None
        t_sig = time.time()
        t_fin = None
        hung = False
        while p.poll() is None:
            time.sleep(10)
            sig = (
                log.stat().st_size,
                sum(
                    (Path(j["out"]) / "trace.jsonl").stat().st_size
                    for j in rem
                    if (Path(j["out"]) / "trace.jsonl").exists()
                ),
            )
            if sig != sig0:
                sig0 = sig
                t_sig = time.time()
            if t_fin is None and '"process_finished"' in log.read_text(errors="replace")[-4000:]:
                t_fin = time.time()
            if (t_fin is not None and time.time() - t_fin > a.exit_grace) or time.time() - t_sig > a.hang_seconds:
                hung = t_fin is None
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                break
        rc = 0 if t_fin is not None and not hung else (-9 if hung else p.returncode)
        if hung or t_fin is not None and p.returncode not in (0, None):
            print(json.dumps(dict(round=round_, killed="hang" if hung else "exit_hang", log=str(log))), flush=True)
    after = remaining()
    progressed = len(rem) - len(after)
    left = {j["out"] for j in after}
    # the episode that was running when the process died: the last episode_start of this round that wrote no episode.json
    starts = [
        json.loads(l)["episode_start"]
        for l in log.read_text(errors="replace").splitlines()
        if l.startswith('{"episode_start"')
    ]
    crashed = starts[-1] if rc not in (0, None) and starts and starts[-1] in left else None
    print(
        json.dumps(
            dict(
                round=round_,
                rc=rc,
                done=len(jobs) - len(after),
                total=len(jobs),
                progressed=progressed,
                crashed_in=crashed,
                elapsed_s=round(time.time() - t0),
            )
        ),
        flush=True,
    )
    if crashed:
        crashes[crashed] = crashes.get(crashed, 0) + 1
        if crashes[crashed] >= 2:
            job = next(j for j in after if j["out"] == crashed)
            d = Path(crashed)
            d.mkdir(parents=True, exist_ok=True)
            (d / "episode.json").write_text(
                json.dumps(
                    dict(
                        scene=job["task"],
                        index=job.get("index", 0),
                        seed=job["seed"],
                        head=job.get("head"),
                        mode=a.mode,
                        ticks=0,
                        result=dict(status="failed", failure_reason="infrastructure_crash", goals=[]),
                        teacher_status="infrastructure_crash",
                    )
                )
            )
            with (out / "summary.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            task=job["task"],
                            head=job.get("head"),
                            episode=job.get("index", 0),
                            seed=job["seed"],
                            out=crashed,
                            status="failed",
                            reason="infrastructure_crash",
                            teacher_status="infrastructure_crash",
                            ticks=0,
                            wall_s=0,
                        )
                    )
                    + chr(10)
                )
    for j in jobs:
        p = Path(j["out"]) / "episode.json"
        if j["out"] not in ran_now or not p.exists():
            continue
        try:
            e = json.loads(p.read_text())
        except ValueError:
            continue
        err = str((e.get("result") or {}).get("teacher_error") or "")
        if "activation_failed" in err and cam_retry.get(j["out"], 0) < 2:
            cam_retry[j["out"]] = cam_retry.get(j["out"], 0) + 1
            dst = out / "_render_retry" / f"{Path(j['out']).name}.{cam_retry[j['out']]}"
            dst.parent.mkdir(exist_ok=True)
            if dst.exists():
                dst = dst.with_name(dst.name + f".{int(time.time())}")
            Path(j["out"]).rename(dst)
            print(json.dumps(dict(render_retry=j["out"], attempt=cam_retry[j["out"]], error=err[:80])), flush=True)
    # a process that died before its first episode (renderer start-up abort) is retried after a pause; eight in a row stop the worker
    startup = progressed == 0 and not starts
    noprog = noprog + 1 if startup else 0
    if noprog >= 8:
        print(json.dumps(dict(worker_stopped="eight_startup_failures_in_a_row", log=str(log))), flush=True)
        sys.exit(3)
    if startup:
        time.sleep(random.uniform(15, 45))
print(
    json.dumps(
        dict(worker_finished=True, jobs=len(jobs), remaining=len(remaining()), elapsed_s=round(time.time() - t0))
    ),
    flush=True,
)
