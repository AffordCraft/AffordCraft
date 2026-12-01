"""Independent evaluator for the single-asset tasks of the two policy studies (pure python, no Isaac). Reads the per-tick trace
written by teacher_runner.py and the task goals, never the teacher plan. Same trace format and hold rule (last 10 ticks) as
policy/scenes/scene_eval.py."""

import math

HOLD_TICKS = 10


def _tail(trace):
    return trace[-HOLD_TICKS:] if len(trace) >= HOLD_TICKS else trace


def evaluate(trace, goals, final_aabbs, joint_meta, table_z=0.9):
    result = dict(status="failed", goals=[], failure_reason=None, hold_ticks=HOLD_TICKS)
    if len(trace) < HOLD_TICKS + 2:
        result["failure_reason"] = "trace_too_short"
        return result
    tail = _tail(trace)
    for g in goals:
        kind = g["kind"]
        ok = False
        detail = {}
        if kind == "joint_near":
            # the joint stays within tol (rad or m) of the closed value during the hold window
            qs = [r["joints"][g["asset"]][g["joint"]] for r in tail]
            ok = all(abs(q - g["closed"]) <= g["tol"] for q in qs)
            q0 = trace[0]["joints"][g["asset"]][g["joint"]]
            detail = dict(
                closed=g["closed"],
                tol=g["tol"],
                initial_q=q0,
                final_q=qs[-1],
                best_q=min((r["joints"][g["asset"]][g["joint"]] for r in trace), key=lambda q: abs(q - g["closed"])),
            )
            # the joint must have started outside the closed range, else nothing was done
            if abs(q0 - g["closed"]) <= g["tol"]:
                ok = False
                detail["started_closed"] = True
        elif kind == "in_region":
            # the whole projection of the object inside the marked region, moving at most 1 cm per tick, no robot contact
            lo, hi = g["region"]
            obj = g["obj"]

            def inside(r):
                a = r["objects"][obj]["aabb"]
                return a[0][0] >= lo[0] and a[0][1] >= lo[1] and a[1][0] <= hi[0] and a[1][1] <= hi[1]

            c = [r["objects"][obj]["center"] for r in tail]
            speed = max((math.dist(c[i], c[i - 1]) for i in range(1, len(c))), default=0.0)
            moved = math.dist(trace[0]["objects"][obj]["center"][:2], c[-1][:2])
            touching = any(r["contacts"].get(obj, 0) > 0 for r in tail)
            ins = all(inside(r) for r in tail)
            ok = ins and speed <= 0.01 and moved >= g.get("min_move", 0.05) and not touching
            detail = dict(
                inside=ins,
                speed=speed,
                moved=moved,
                touching=touching,
                final_center=c[-1],
                final_aabb=tail[-1]["objects"][obj]["aabb"],
                region=g["region"],
            )
        else:
            detail = dict(error="unknown_goal_kind")
        result["goals"].append(
            dict(kind=kind, ok=bool(ok), **{k: v for k, v in g.items() if k != "kind"}, detail=detail)
        )
    for key, o in trace[-1]["objects"].items():
        if o["center"][2] < table_z - 0.05:
            result["goals"].append(dict(kind="object_on_table", ok=False, obj=key, detail=dict(center=o["center"])))
    failed = [g for g in result["goals"] if not g["ok"]]
    if failed:
        result["failure_reason"] = failed[0]["kind"] + ":" + failed[0].get("asset", failed[0].get("obj", ""))
        return result
    result["status"] = "passed"
    result["sim_task_success"] = True
    return result
