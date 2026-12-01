"""Held-out objects: run the method of this repository (affordcraft/, variant full) in the configuration of the selection
study (ConstructionPolicy(selection_checks=True): task verification, per-input time budget, movable parts shown to the
selector) on the held-out render inputs, with each input's own object removed from the library: HeldOutBackend._retrieval_filter
returns every indexed id except the input's heldout_exclude list. Grounding, retrieval, selection, build, repair and both PhysX
gates are the method's; this file only replaces the retrieval filter and mirrors scripts/run_pipeline.py (calibration path) for
the loop and records.
usage (selector python): run_method.py --inputs J --output DIR --gpu G [--index DIR] [--geometry-cache DIR]"""

import argparse, json, os, sys, time, traceback
from pathlib import Path

R = Path(__file__).resolve().parents[2]  # repository root (affordcraft/, scripts/)
sys.path[:0] = [str(R), str(R / "policy" / "unseen_assets")]
from study_paths import INDEX

p = argparse.ArgumentParser()
p.add_argument("--inputs", required=True)
p.add_argument("--output", required=True)
p.add_argument("--gpu", type=int, required=True)
p.add_argument("--index", default=str(INDEX))
p.add_argument("--geometry-cache", default="")
a = p.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from affordcraft.backend import RuntimeBackend, PhysicsServices
from affordcraft.search import BudgetedConstruction
from affordcraft.contracts import ConstructionPolicy
from affordcraft.catalog import file_sha
from affordcraft.execution import health_probe, save_new, atomic_status
from affordcraft import paths


class HeldOutBackend(RuntimeBackend):
    def set_context(self, case):
        super().set_context(case)
        self.exclude = {str(x) for x in case.get("heldout_exclude", [])}

    def _retrieval_filter(self, grounding):
        allowed = super()._retrieval_filter(grounding)
        base = set(self.index.ids) if allowed is None else set(allowed)
        kept = base - self.exclude
        self.retrieval_details = dict(
            self.retrieval_details or {},
            heldout_excluded=sorted(self.exclude),
            excluded_present=sorted(self.exclude & base),
            allowed_entries=len(kept),
        )
        return kept


cases = json.loads(Path(a.inputs).read_text())["inputs"]
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
policy = ConstructionPolicy(selection_checks=True)  # configuration of the selection study
(out / "process.json").write_text(
    json.dumps(
        dict(
            pid=os.getpid(),
            argv=sys.argv,
            gpu=a.gpu,
            input_sha256=file_sha(a.inputs),
            expected_inputs=len(cases),
            code=str(R),
            policy=policy.to_dict(),
            retrieval_filter="library minus heldout_exclude of the input",
        ),
        indent=1,
    )
)
services = None
records = []
t = time.perf_counter()
error = None
try:
    probe = health_probe(R, paths.RUNTIME_PYTHON, out / "coacd_start_health")
    if not probe["passed"]:
        raise RuntimeError("coacd_start_health_failed")
    services = PhysicsServices(R, out / "services", a.gpu)
    backend = HeldOutBackend(
        paths.PROJECT_ROOT,
        a.index,
        out / "runtime",
        services,
        R,
        variant=policy.variant,
        selection_checks=policy.selection_checks,
        cache_timed_out_levels=policy.cache_timed_out_levels,
    )
    if a.geometry_cache:
        backend.geometry_cache = Path(a.geometry_cache)
    method = BudgetedConstruction(backend, policy)
    with (out / "per_input.jsonl").open("x") as stream:
        for c in cases:
            result = method.run(c)
            result["input_fingerprint"] = file_sha(c["image"]["path"])
            records.append(result)
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            atomic_status(
                out / "progress.json",
                {
                    "completed": len(records),
                    "expected": len(cases),
                    "physical_passes": sum(x["physical_pass"] is True for x in records),
                    "elapsed_seconds": time.perf_counter() - t,
                },
            )
            print(
                json.dumps(
                    {
                        "input": c["input_id"],
                        "status": result["status"],
                        "selected": (result.get("selected_asset") or {}).get("candidate_id"),
                        "excluded": (result.get("retrieval_details") or {}).get("excluded_present"),
                    }
                ),
                flush=True,
            )
            if result["status"] == "infrastructure_blocked":
                break
except Exception as exc:
    error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    save_new(out / "failure.json", error)
finally:
    outcomes = services.close() if services else {}
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                expected=len(cases),
                completed=len(records),
                physical_passes=sum(x["physical_pass"] is True for x in records),
                processes=outcomes,
                seconds=time.perf_counter() - t,
                error=error,
            ),
            indent=1,
        )
    )
