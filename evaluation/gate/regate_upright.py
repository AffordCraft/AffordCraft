#!/usr/bin/env python3
"""Gate the external methods with their native up axis (upaxis_rule.json).

Runs external_gate_pipeline.py of this folder without changing it. One change comes from outside: before the native USD
(author_native_usd) and the URDF candidate (run_adapted -> write_urdf_candidate) are written, the parsed tree is turned by
the method's rotation from upaxis_rule.json: every top-level body hangs from one empty structural root by a fixed joint
that carries the rotation. AffordCraft's build removes that boundary joint and keeps the pose; the native author places
the bodies from the same forward kinematics. Both conditions.

Tracks:
  upright    the rotation of the rule for the method (Rx+90 for PAct, TRELLIS.2 and PartCrafter; identity otherwise)
  as_read    identity (reproduces the verdicts gated with the up axis as read)
  pc_merged  PartCrafter only: the delivered parts at rest concatenated into one link without joints (one rigid body),
             then the rotation of the rule; a separate condition, recorded in assembly_rule.json
A case whose export files are missing or empty gets no record (FileNotFoundError; an infrastructure failure, run it
again). Every case gets up_rule.json next to case_result.json with exactly the keys rule_sha256, method_id and rotation
(I for the as_read track), and regate_case.json (track, rotation, sha256 of the rule, of the pipeline and of this file).
Output layout read by evaluation/aggregate/regate_collect.py: one tree per method, condition, track and source of the
exports, DIR/<method>__<condition>__<track>__<source>/ (several lanes may write the same tree); the tree gets
regate_track.json (configuration, written once; a lane with another configuration stops).

usage (runtime interpreter, AFFORDCRAFT_RUNTIME_PYTHON):
  regate_upright.py run --track T --method-id M --manifests LIST --out DIR --gpu G --cache DIR --lane ID --phases P
                        [--grounding JSON] [--slots-dir D] [--no-sim]
      --no-sim: no Isaac Sim process, every job comes back unsimulated (checks of the rotation and of the authored
      files only; writes into a directory whose path contains scratch, dryrun or smoke)
  regate_upright.py requeue --out DIR [--only LIST] [--resource-ends all|SIDS_FILE --submitted SUBMITTED.jsonl]
      moves the cases (of LIST only, a job list) with an infrastructure_blocked verdict, or a blocked one whose reason is
      a host error (INFRA_LIKE), to DIR/interrupted/; with --resource-ends also the cases whose adapted build the
      submission completed (gate verdict evaluated, SUBMITTED.jsonl; a SIDS_FILE narrows that set) and whose build now
      ended on the time budget or was killed; in the moved directory case_result.json and up_rule.json become
      *.superseded.json; exit 3 if none
env: REGATE_BUILD_THREADS (decomposition threads, 8 as in the main campaign), GATE_MAT_SLOTS (builder slots of the
machine), GATE_SLOTS_DIR (lock directory of the builder slots, used when --slots-dir is not given)
"""
import argparse, hashlib, importlib.util, json, os, re, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE = HERE / "external_gate_pipeline.py"
RULE = HERE / "upaxis_rule.json"
FILES = {"external_gate_pipeline.py": GATE, "usd_post_edit.py": HERE / "usd_post_edit.py", "upaxis_rule.json": RULE}
BUDGET_REASONS = ("decomposition_cascade_budget_exhausted", "materialize_exit_-9", "materialize_process_", "timeout_")
INFRA_LIKE = (
    "FileNotFoundError",
    "No such file",
    "not a file",
    "Errno",
    "PermissionError",
    "MemoryError",
    "usd_post_edit_failed",
    "TimeoutExpired",
)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic(p, obj):
    p = Path(p)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


def pipeline():
    spec = importlib.util.spec_from_file_location("external_gate_pipeline", str(GATE))
    g = importlib.util.module_from_spec(spec)
    sys.modules["external_gate_pipeline"] = g
    spec.loader.exec_module(g)
    return g


def rotation_for(track, method_id):
    rule = json.loads(RULE.read_text())
    name = "I" if track == "as_read" else rule["methods"][method_id]
    return name, rule["rotations"][name]


def make_R(rot):
    from scipy.spatial.transform import Rotation

    if "axis" in rot:  # Rotation.from_euler('x', 90, degrees=True) for Rx+90
        return Rotation.from_euler(rot["axis"], rot["degrees"], degrees=True)
    return Rotation.identity()


def upright(g, links, joints, R):
    """every top-level body hangs from one empty root by a fixed joint that carries R x its pose"""
    from scipy.spatial.transform import Rotation

    links, joints, root = g.normalize_tree(links, joints)
    if links[root] is not None:
        links = {g.VIRTUAL_ROOT: None, **links}
        joints = [
            dict(
                name=f"fixed_structural_{root}",
                type="fixed",
                parent=g.VIRTUAL_ROOT,
                child=root,
                origin_xyz=[0.0, 0.0, 0.0],
                origin_rpy=[0.0, 0.0, 0.0],
                axis=None,
                lower=None,
                upper=None,
                boundary=True,
            )
        ] + list(joints)
        root = g.VIRTUAL_ROOT
    return links, [
        (
            dict(
                j,
                origin_xyz=R.apply(j["origin_xyz"]).tolist(),
                origin_rpy=(R * Rotation.from_euler("xyz", j["origin_rpy"])).as_euler("xyz").tolist(),
            )
            if j["parent"] == root
            else j
        )
        for j in joints
    ]


def merge_parts(g, links, joints):
    """pc_merged: the delivered parts at rest (joint positions 0) concatenated into one link without joints"""
    import trimesh

    L, J, root = g.normalize_tree(links, joints)
    T = g.forward_kinematics(L, J, root, {})
    meshes = []
    for n, rec in L.items():
        if rec is None:
            continue
        m = rec["mesh"].copy()
        m.apply_transform(T[n])
        meshes.append(m)
    merged = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    rec = {"mesh": merged, "density": [None], "mass": None, "com": None, "inertia_diag": None, "iquat": [1, 0, 0, 0]}
    return {"merged_body": rec}, [], len(meshes)


class NoSim:
    """--no-sim: no Isaac Sim process; every job comes back unsimulated"""

    def __init__(self, out, gpu):
        self.n = 0

    def evaluate(self, job):
        self.n += 1
        return {"physical_pass": None, "error": "dry_run_not_simulated", "gates": None, "measurements": None}

    def close(self):
        return {"dry_run": True, "jobs": self.n}


def mjcf_files(mjcf):
    """files an MJCF names, resolved as MuJoCo does relative to its directory (mesh, skin, hfield under meshdir, texture
    under texturedir, assetdir when either is unset, include as given)"""
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(mjcf).getroot()
    except Exception:
        return []
    base = os.path.dirname(mjcf)
    ad = md = td = ""
    for c in root.iter("compiler"):
        ad = c.get("assetdir") or ad
        md = c.get("meshdir") or md
        td = c.get("texturedir") or td
    md, td = md or ad, td or ad
    return sorted(
        {
            os.path.normpath(
                f
                if os.path.isabs(f)
                else os.path.join(
                    base, md if e.tag in ("mesh", "skin", "hfield") else (td if e.tag == "texture" else ""), f
                )
            )
            for e in root.iter()
            for f in [e.get("file")]
            if f
        }
    )


def export_files_missing(man_path):
    """files the gate reads for this export that are missing or empty: the MJCF when the manifest names one and the files
    it names (without them the gate falls back to the manifest links, or MuJoCo fails to open a mesh), and every visual
    OBJ. A missing file is an infrastructure failure (the case runs again once the files are in place), never a gate
    verdict: gated as it is, a missing OBJ would come back as native_export_not_loadable."""
    man = json.loads(Path(man_path).read_text())
    mj = man.get("mjcf")
    need = ([mj] + (mjcf_files(mj) if os.path.isfile(mj) else []) if mj else []) + [
        l["visual_obj"] for l in man.get("links") or [] if l.get("visual_obj")
    ]
    return [p for p in need if not os.path.isfile(p) or os.path.getsize(p) == 0]


def track_record(a, rot_name, rot):
    return {
        "schema": "affordcraft.upaxis_regate_track",
        "track": a.track,
        "method_id": a.method_id,
        "phases": a.phases,
        "rotation": rot_name,
        "rotation_spec": rot,
        "no_sim": bool(a.no_sim),
        "files_sha256": {k: sha(p) for k, p in FILES.items()},
        "runner_sha256": sha(Path(__file__)),
        "build_threads": int(os.environ.get("REGATE_BUILD_THREADS", "8")),
    }


def cmd_run(a):
    if a.track == "pc_merged" and a.method_id != "partcrafter-v0.1":
        raise SystemExit("pc_merged is a PartCrafter condition")
    if a.no_sim and not any(s in str(Path(a.out).resolve()) for s in ("/scratch/", "dryrun", "smoke")):
        raise SystemExit("--no-sim writes only into a scratch, dryrun or smoke directory")
    rot_name, rot = rotation_for("as_read" if a.track == "as_read" else "upright", a.method_id)
    R = make_R(rot)
    rule_sha256, pipeline_sha256 = sha(RULE), sha(GATE)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = track_record(a, rot_name, rot)
    tf = out / "regate_track.json"
    if tf.exists():
        for _ in range(5):
            try:
                old = json.loads(tf.read_text())
                break
            except ValueError:
                time.sleep(1)
        keys = ("track", "method_id", "phases", "rotation", "no_sim", "files_sha256", "runner_sha256", "build_threads")
        diff = {k: (old.get(k), tr.get(k)) for k in keys if old.get(k) != tr.get(k)}
        if diff:
            raise SystemExit(f"{tf} was written by a different configuration: {diff}")
    else:
        tmp = out / f".regate_track.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(tr, indent=1))
        os.replace(tmp, tf)
    g = pipeline()
    sn0 = g.save_new

    def save_new(p, v):  # lanes of one tree start together: the tree's configuration files are written by the first one
        try:
            return sn0(p, v)
        except FileExistsError:
            if Path(p).name.startswith("configuration"):
                return None
            raise

    g.save_new = save_new
    if a.slots_dir:
        g.acquire_materialize_slot.__defaults__ = (a.slots_dir,)
    threads = int(os.environ.get("REGATE_BUILD_THREADS", "8"))
    parts = {}

    def transform(links, joints, sid):
        if a.track == "pc_merged":
            links, joints, n = merge_parts(g, links, joints)
            parts[sid] = n
        if rot_name != "I":
            links, joints = upright(g, links, joints, R)
        return links, joints

    an0, ra0, pc0 = g.author_native_usd, g.run_adapted, g.process_case

    def author_native_usd(links, joints, out_, source_files):
        l, j = transform(links, joints, Path(out_).parent.name)
        return an0(l, j, out_, source_files)

    def run_adapted(links, joints, out_, method_id, sid, grounding, cache, threads_=8):
        l, j = transform(links, joints, sid)
        return ra0(l, j, out_, method_id, sid, grounding, cache, threads)

    def process_case(man_path, out_root, method_id, grounding_table, cache, gate, phases=("native", "adapted")):
        sid = json.loads(Path(man_path).read_text())["source_id"]
        if not (Path(out_root) / "cases" / sid / "case_result.json").exists():
            miss = export_files_missing(man_path)
            if miss:  # infrastructure, not a verdict: no record, a later round runs the case again
                raise FileNotFoundError(f"export_files_missing:{len(miss)}:{miss[:3]}")
        r = pc0(man_path, out_root, method_id, grounding_table, cache, gate, phases)
        case = Path(out_root) / "cases" / r["source_id"]
        rp = case / "up_rule.json"
        if (case / "case_result.json").is_file() and not rp.exists():
            # exactly these three keys (rotation I: up axis as read)
            atomic(rp, {"rule_sha256": rule_sha256, "method_id": method_id, "rotation": rot_name})
            atomic(
                case / "regate_case.json",
                {
                    "schema": "affordcraft.upaxis_regate_case",
                    "track": a.track,
                    "method_id": method_id,
                    "rotation": rot_name,
                    "rotation_spec": rot,
                    "rule_sha256": rule_sha256,
                    "pipeline_sha256": pipeline_sha256,
                    "runner_sha256": tr["runner_sha256"],
                    "phases": list(phases),
                    "dry_run": bool(a.no_sim),
                    "native_manifest": r.get("native_manifest"),
                },
            )
            if a.track == "pc_merged":
                (case / "assembly_rule.json").write_text(
                    json.dumps(
                        {
                            "schema": "affordcraft.pc_merged_assembly",
                            "assembly": "single_rigid_body_concatenated_parts",
                            "rule": "the delivered part meshes at rest are concatenated into one link without joints "
                            "before the rotation; they enter only the adapted condition, as a single rigid body",
                            "parts": parts.get(r["source_id"]),
                            "then_rotation": rot_name,
                        },
                        indent=1,
                    )
                )
        return r

    g.author_native_usd, g.run_adapted, g.process_case = author_native_usd, run_adapted, process_case
    if a.no_sim:
        g.GateServices = NoSim
    sys.argv = [
        str(GATE),
        "--manifests",
        a.manifests,
        "--method-id",
        a.method_id,
        "--out",
        a.out,
        "--gpu",
        str(a.gpu),
        "--cache",
        a.cache,
        "--phases",
        a.phases,
        "--lane",
        a.lane,
    ] + (["--grounding", a.grounding] if a.grounding else [])
    g.main()


def submission_built(out, submitted):
    """inputs whose adapted condition the submission built (gate verdict evaluated) for the method and source of this tree
    (<method>__<condition>__<track>__<source>, rows of SUBMITTED.jsonl): the resource rule is per method, not per input
    """
    try:
        k, cond, track, src = Path(out).name.split("__")
    except ValueError:
        return set()
    s = set()
    with open(submitted) as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                if r["method"] == k and r["src"] == src and (r.get("adapted") or {}).get("status") == "evaluated":
                    s.add(r["sid"])
    return s


def cmd_requeue(a):
    out = Path(a.out)
    moved = []
    if a.resource_ends and not a.submitted:
        raise SystemExit("--resource-ends needs --submitted")
    built = (
        (
            submission_built(out, a.submitted)
            if a.resource_ends == "all"
            else set(Path(a.resource_ends).read_text().split()) & submission_built(out, a.submitted)
        )
        if a.resource_ends
        else set()
    )
    only = set(re.findall(r"openimages_[0-9a-f]{16}", Path(a.only).read_text())) if a.only else None
    for f in sorted(out.glob("cases/*/case_result.json")):
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        sid = r.get("source_id") or f.parent.name
        if only is not None and sid not in only:
            continue
        infra = any(
            (r.get(k) or {}).get("status") == "infrastructure_blocked"
            and (r.get(k) or {}).get("error") != "dry_run_not_simulated"
            for k in ("native", "adapted")
        )
        # a 'blocked' verdict whose reason is a host error (missing file, disk, memory, the USD post-edit process) is
        # infrastructure as well
        infra = infra or any(
            (r.get(k) or {}).get("status") == "blocked"
            and any(t in str((r.get(k) or {}).get("reason")) for t in INFRA_LIKE)
            for k in ("native", "adapted")
        )
        ad = r.get("adapted") or {}
        res = (
            sid in built
            and ad.get("status") in ("construction_failed", "infrastructure_blocked")
            and any(x in str(ad.get("reason")) for x in BUDGET_REASONS)
        )
        if infra or res:
            dst = out / "interrupted" / f"{sid}-{'resource' if res and not infra else 'infra'}-{int(time.time())}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f.parent), str(dst))
            moved.append(sid)
            for nm in ("case_result.json", "up_rule.json"):  # superseded attempt: the collector reads live cases only
                if (dst / nm).exists():
                    os.replace(dst / nm, dst / nm.replace(".json", ".superseded.json"))
    print(json.dumps({"moved": len(moved), "sids": moved[:50]}))
    sys.exit(0 if moved else 3)


def main():
    A = argparse.ArgumentParser()
    S = A.add_subparsers(dest="cmd", required=True)
    r = S.add_parser("run")
    r.add_argument("--track", required=True, choices=["upright", "as_read", "pc_merged"])
    r.add_argument("--method-id", required=True)
    r.add_argument("--manifests", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gpu", type=int, default=0)
    r.add_argument("--cache", required=True)
    r.add_argument("--lane", default="lane")
    r.add_argument("--phases", default="native,adapted")
    r.add_argument("--grounding", help="grounding table (default: the gate's grounding_table.json)")
    r.add_argument("--slots-dir", help="lock directory of the builder slots (default: the gate's GATE_SLOTS_DIR)")
    r.add_argument("--no-sim", action="store_true")
    q = S.add_parser("requeue")
    q.add_argument("--out", required=True)
    q.add_argument("--resource-ends", help="all, or a file of input ids")
    q.add_argument("--submitted", help="submitted verdicts (JSONL; evaluation/aggregate/counting_rules.md)")
    q.add_argument("--only")
    a = A.parse_args()
    {"run": cmd_run, "requeue": cmd_requeue}[a.cmd](a)


if __name__ == "__main__":
    main()
