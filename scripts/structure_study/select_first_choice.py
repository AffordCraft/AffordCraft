"""First choice of the selector for the structure comparison: the method's search (affordcraft.search.
BudgetedConstruction.run) in the selection-study configuration, ConstructionPolicy(variant=..., selection_checks=True), on
each input up to its first construction attempt, with the input's heldout_exclude removed from the library (an input
without heldout_exclude keeps the whole library). Grounding, retrieval (visual index, category preference, 20
candidates), the selector (Qwen3-VL-8B, greedy decoding, prompt of vision.rank with each candidate's movable parts,
batches of 5 in retrieval order), the normalisation and eligibility of its reply and task verification are the method's
code. Nothing is built: the backend's build raises MethodFailure('stopped_at_first_construction'), so a record ends with
the attempt the pipeline would build first (first_construction); screen, repair and final validation are never reached.
The retrieval-order first choices come from the records' candidate pools (analyze.py).
Variants: full (selector and task verification), without_task_verification (selector alone; run on the part inputs for
which the full run found no pooled entry with the named part: --only-failure-reason
required_mechanism_not_in_candidate_pool --records <full run>/per_input.jsonl).
Resumable: inputs already in <output>/per_input.jsonl are skipped; each launch writes its model calls to its own runtime
folder.
usage (selector environment): select_first_choice.py --inputs J --index runs/index/dinov2 --output DIR [--gpu 0]
    [--variant full] [--only id,id] [--only-failure-reason R --records per_input.jsonl]"""

import argparse, json, os, sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordcraft import paths  # noqa: E402
from affordcraft.backend import RuntimeBackend  # noqa: E402
from affordcraft.catalog import file_sha  # noqa: E402
from affordcraft.contracts import ConstructionPolicy  # noqa: E402
from affordcraft.search import BudgetedConstruction, MethodFailure  # noqa: E402

STOP = "stopped_at_first_construction"


class FirstChoiceBackend(RuntimeBackend):
    """The method's backend; retrieval leaves out the input's heldout_exclude and the first construction ends the
    search."""

    def set_context(self, case):
        super().set_context(case)
        self.exclude = {str(x) for x in case.get("heldout_exclude", [])}
        self.first_build = None

    def _retrieval_filter(self, grounding):
        allowed = super()._retrieval_filter(grounding)
        if not self.exclude:
            return allowed
        base = set(self.index.ids) if allowed is None else set(allowed)
        kept = base - self.exclude
        self.retrieval_details = dict(
            self.retrieval_details or {},
            heldout_excluded=sorted(self.exclude),
            excluded_present=sorted(self.exclude & base),
            allowed_entries=len(kept),
        )
        return kept

    def build(self, case, grounding, candidate):
        self.first_build = candidate["candidate_id"]
        raise MethodFailure(STOP)

    def screen(self, *x):
        raise RuntimeError("the first-choice search never screens")

    def repair(self, *x):
        raise RuntimeError("the first-choice search never repairs")

    def validate_final(self, *x):
        raise RuntimeError("the first-choice search never validates")


def select_cases(cases, only="", only_failure_reason="", records=""):
    """The inputs of this launch: all, those listed in only, and/or those whose record in records ended with
    only_failure_reason."""
    if only:
        keep = set(only.split(","))
        cases = [c for c in cases if c["input_id"] in keep]
    if only_failure_reason:
        rows = [json.loads(l) for l in open(records)]
        keep = {r["input_id"] for r in rows if r.get("failure_reason") == only_failure_reason}
        cases = [c for c in cases if c["input_id"] in keep]
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--inputs", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--index", required=True, help="visual index folder")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--variant", default="full", help="study condition (the comparison uses full and without_task_verification)"
    )
    p.add_argument("--only", default="", help="comma-separated input ids")
    p.add_argument("--only-failure-reason", default="", help="only the inputs whose record in --records ended so")
    p.add_argument("--records", default="", help="per_input.jsonl read by --only-failure-reason")
    a = p.parse_args()
    if a.only_failure_reason and not a.records:
        p.error("--only-failure-reason needs --records")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    cases = json.loads(Path(a.inputs).read_text())
    cases = cases["inputs"] if isinstance(cases, dict) else cases
    cases = select_cases(cases, a.only, a.only_failure_reason, a.records)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rec = out / "per_input.jsonl"
    done = {json.loads(l)["input_id"] for l in open(rec)} if rec.exists() else set()
    todo = [c for c in cases if c["input_id"] not in done]
    policy = ConstructionPolicy(variant=a.variant, selection_checks=True)
    launch = time.strftime("%Y%m%d-%H%M%S")
    runtime = out / f"runtime_{launch}"
    (out / f"process_{launch}.json").write_text(
        json.dumps(
            dict(
                pid=os.getpid(),
                argv=sys.argv,
                gpu=a.gpu,
                inputs=a.inputs,
                input_sha256=file_sha(a.inputs),
                expected=len(cases),
                already_done=len(done),
                todo=len(todo),
                code=str(paths.repository_root()),
                policy=policy.to_dict(),
                runtime=str(runtime),
                stop="first construction attempt (nothing built)",
                retrieval_filter="library minus heldout_exclude of the input",
            ),
            indent=1,
        )
    )
    if not todo:
        print("NOTHING_TO_DO")
        sys.exit(0)
    backend = FirstChoiceBackend(
        paths.PROJECT_ROOT,
        a.index,
        runtime,
        None,
        paths.repository_root(),
        variant=policy.variant,
        selection_checks=policy.selection_checks,
    )
    method = BudgetedConstruction(backend, policy)
    t0 = time.perf_counter()
    with rec.open("a") as stream:
        for c in todo:
            calls_before = backend.vision.serial
            try:
                result = method.run(c)
            except Exception as exc:
                (out / f"failure_{launch}.json").write_text(
                    json.dumps(
                        dict(
                            input=c["input_id"],
                            type=type(exc).__name__,
                            message=str(exc),
                            traceback=traceback.format_exc(),
                        ),
                        indent=1,
                    )
                )
                print("INFRASTRUCTURE_STOP", c["input_id"], repr(exc)[:200], flush=True)
                sys.exit(3)
            if result["status"] == "infrastructure_blocked":
                (out / f"failure_{launch}.json").write_text(
                    json.dumps(dict(input=c["input_id"], result=result), indent=1)
                )
                print("INFRASTRUCTURE_STOP", c["input_id"], result.get("failure_reason"), flush=True)
                sys.exit(3)
            result.update(
                input_fingerprint=file_sha(c["image"]["path"]),
                first_construction=backend.first_build,
                selection_variant=policy.variant,
                runtime_dir=str(runtime),
                model_call_range=[calls_before + 1, backend.vision.serial],
            )
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(
                json.dumps(
                    dict(
                        input=c["input_id"],
                        reason=result.get("failure_reason"),
                        first=backend.first_build,
                        considered=result.get("considered_candidates"),
                        calls=backend.vision.serial - calls_before,
                        s=round(result.get("total_wall_seconds", 0), 1),
                    )
                ),
                flush=True,
            )
    print("SELECT_DONE", len(todo), round(time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    main()
