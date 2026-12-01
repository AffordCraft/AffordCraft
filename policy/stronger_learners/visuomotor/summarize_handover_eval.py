"""Read-out of the policies trained with the hand-over episodes (held-out seed 2600 and dev seed 3000). Reuses
summarize_visuomotor.py (load, McNemar, per-scene counts, the paper's failure-mode rules) and adds the pairing
with the policy of the same training seed trained without the hand-over episodes.

heldout: for each training seed s (policy dir handover_s<s>; the policy without hand-over episodes is
  V1_s<s> in <no-handover eval dir>):
  success / first sub-goal per scene and in total, failure modes, initial scenes checked against the paper head
  and the policy without hand-over episodes; paired with the paper head and with V1_s<s>: tables and exact
  two-sided McNemar p; per initial scene (success in >= 2 of the 3 seeds) paired with the paper head and with
  the policies without hand-over episodes (>= 2 of 3): tables and p.
dev: per scene and failure modes of the dev policy (report only).
Episodes held by the evaluation scheduler (held.jsonl in the evaluation dir) have no result; they count
neither as success nor as failure and are left out of every pairing (pairs use only episodes present on both
sides). An episode counts as held only if held.jsonl lists it and it has no result; each such episode once.
The output then has "incomplete" and lists them.

    python3 summarize_handover_eval.py heldout $V/handover/eval_heldout $V/eval_heldout <out json>
    python3 summarize_handover_eval.py dev $V/handover/eval_dev - <out json>
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import summarize_visuomotor as SM


def pair(a, b, keys):
    tab = Counter()
    for k in keys:
        x, y = a[k], b[k]
        tab["both" if x and y else "only_a" if x else "only_b" if y else "neither"] += 1
    return dict(tab), SM.mcnemar(tab["only_a"], tab["only_b"])


def main():
    mode, root, no_ho_dir, outp = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    pols = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("handover_"))
    res = dict(
        eval_dir=str(root),
        no_handover_dir=no_ho_dir,
        code=dict(summarize_visuomotor_sha256=hashlib.sha256(open(SM.__file__, "rb").read()).hexdigest()),
        policies={},
        note="pairs: only_a = with hand-over episodes only, only_b = the other side only",
    )
    eps_ho = {p: SM.load(root / p, modes=True) for p in pols}
    held = []
    try:
        for x in open(root / "held.jsonl"):
            h = json.loads(x)
            k = [h["policy"], h["scene"], int(h["episode"])]
            if (k[1], k[2]) not in eps_ho.get(k[0], {}) and k not in held:
                held.append(k)
    except (OSError, ValueError):
        pass
    if held:
        res["incomplete"] = f"incomplete: {len(held)} episodes without a result"
        res["held"] = held
    for p in pols:
        e = eps_ho[p]
        res["policies"][p] = dict(
            episodes=len(e),
            success=sum(v["passed"] for v in e.values()),
            stage1=sum(v["stage1"] for v in e.values()),
            per_scene=SM.per_scene(e),
            modes=dict(Counter(v["mode"] for v in e.values())),
        )
    if mode == "heldout":
        paper = SM.load(SM.PAPER, modes=True)
        res["paper_head"] = dict(
            success=sum(v["passed"] for v in paper.values()),
            stage1=sum(v["stage1"] for v in paper.values()),
            n=len(paper),
        )
        eps_noho = {}
        for p in pols:
            seed = p.split("_s")[1]
            d2 = Path(no_ho_dir) / f"V1_s{seed}"
            eps_noho[p] = SM.load(d2, modes=True)
            e, f = eps_ho[p], eps_noho[p]
            kp = sorted(set(e) & set(paper))
            k2 = sorted(set(e) & set(f))
            tp, pp = pair({k: e[k]["passed"] for k in kp}, {k: paper[k]["passed"] for k in kp}, kp)
            t2, p2 = pair({k: e[k]["passed"] for k in k2}, {k: f[k]["passed"] for k in k2}, k2)
            res["policies"][p].update(
                no_handover_policy=str(d2),
                no_handover_success=sum(v["passed"] for v in f.values()),
                no_handover_stage1=sum(v["stage1"] for v in f.values()),
                same_init_as_paper=sum(e[k]["init"] == paper[k]["init"] for k in kp),
                same_init_as_no_handover=sum(e[k]["init"] == f[k]["init"] for k in k2),
                paired_vs_paper=tp,
                mcnemar_p_vs_paper=pp,
                paired_vs_no_handover=t2,
                mcnemar_p_vs_no_handover=p2,
            )
        keys = sorted(
            set(paper).intersection(*[set(eps_ho[p]) for p in pols]).intersection(*[set(eps_noho[p]) for p in pols])
        )
        m_ho = {k: sum(eps_ho[p][k]["passed"] for p in pols) >= 2 for k in keys}
        m_noho = {k: sum(eps_noho[p][k]["passed"] for p in pols) >= 2 for k in keys}
        hp = {k: paper[k]["passed"] for k in keys}
        tp, pp = pair(m_ho, hp, keys)
        t2, p2 = pair(m_ho, m_noho, keys)
        res["pooled"] = dict(
            success=sum(res["policies"][p]["success"] for p in pols),
            episodes=sum(res["policies"][p]["episodes"] for p in pols),
            initial_scenes=len(keys),
            per_initial_scene_success=sum(m_ho.values()),
            no_handover_per_initial_scene_success=sum(m_noho.values()),
            per_initial_scene_vs_paper=tp,
            mcnemar_p_per_initial_scene_vs_paper=pp,
            per_initial_scene_vs_no_handover=t2,
            mcnemar_p_per_initial_scene_vs_no_handover=p2,
            per_scene={s: sum(res["policies"][p]["per_scene"][s]["success"] for p in pols) for s in SM.SCENES_ORDER},
        )
    outp.write_text(json.dumps(res, indent=1))
    if held:
        print(res["incomplete"], json.dumps(res["held"]))
    for p in pols:
        r = res["policies"][p]
        print(
            p,
            "success",
            r["success"],
            "stage1",
            r["stage1"],
            "episodes",
            r["episodes"],
            *(
                [
                    "vs paper",
                    r["paired_vs_paper"],
                    round(r["mcnemar_p_vs_paper"], 5),
                    "vs no hand-over",
                    r["no_handover_success"],
                    r["paired_vs_no_handover"],
                    round(r["mcnemar_p_vs_no_handover"], 5),
                ]
                if mode == "heldout"
                else []
            ),
        )
        print("  modes", r["modes"])
    if mode == "heldout":
        print("pooled", json.dumps(res["pooled"]))


if __name__ == "__main__":
    main()
