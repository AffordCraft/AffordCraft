"""Shared pieces of the actuation test: the sha256 of criteria.json, the outcome of a stage-2 record and the loader of
stage-2 records."""

import glob, json, math, os

# sha256 of criteria.json: the selection and summary scripts refuse any other criteria file
CRITERIA_SHA256 = "852bfccd7edfe12eb58713f75ccc3ed2e1d79ce179125d0143c540cc34583d30"


def _nan(v):
    return v is None or (isinstance(v, float) and not math.isfinite(v))


def outcome(r):
    """Outcome of a stage-2 record (criteria.json, stage2.outcomes). Status ok means that an attempt ran; the result is
    the success field, else did_not_open / did_not_close, or sim_diverged when the result is not finite. A record with
    status stroke_too_small (opening stroke below 20 deg / 5 cm) is not tested; infrastructure errors are not counted;
    any other status (no_reachable_placement, no_valid_start, ...) is an outcome of its own."""
    s = r.get("status")
    if s in ("infrastructure_error", "process_crash"):
        return "infrastructure"
    if s == "stroke_too_small":
        return "not_tested_stroke"
    if s != "ok":
        return s
    if r.get("success"):
        return "success"
    if r.get("diverged") or _nan(r.get("open_fraction")) or _nan(r.get("remaining_after_close")):
        return "sim_diverged"
    return "did_not_open" if r["open_fraction"] < 0.8 else "did_not_close"


NOT_COUNTED = ("infrastructure", "not_tested_stroke")


def load_runs(dirs):
    """stage-2 records of output directories by (method, source_id, joint); a later directory replaces an earlier record"""
    recs = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "results_w*.jsonl"))):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    recs[(r["method"], r["source_id"], r.get("job_joint", r.get("joint")))] = r
    return recs
