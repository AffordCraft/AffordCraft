"""External methods on the held-out photos: the adapted gate condition of the main comparison on one method's exports. The gate
file (evaluation/gate/external_gate_pipeline.py) runs unchanged, with three settings from outside:
 - GROUNDING: the size estimates of the method for the held-out photos (external_methods.py grounding: category-only run, the
   estimate rand1est gets), not the campaign's table;
 - --up y: the whole tree turned by +90 deg about X in front of the URDF candidate, for a method whose output has Y up (PAct):
   the rotation the builder gives Y-up sources, written as an empty structural root with a fixed joint, the form of
   PartNet-Mobility URDFs and of normalize_tree; the builder keeps that pose and removes the boundary joint;
 - the builder slot directory (a local temporary directory).
usage (runtime python): external_gate.py --gate-file F --grounding J --up y|z --manifests LIST --method-id M --out DIR --gpu G
       --cache DIR --lane ID   (GATE_MAT_SLOTS = builder slots of the machine)"""

import argparse, importlib.util, sys
from pathlib import Path


def pipeline(path):
    spec = importlib.util.spec_from_file_location("external_gate_pipeline", path)
    g = importlib.util.module_from_spec(spec)
    sys.modules["external_gate_pipeline"] = g
    spec.loader.exec_module(g)
    return g


def upright(g, links, joints):
    """the same tree, every top-level body hanging from one empty root by a fixed joint that carries +90 deg about X x its pose"""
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
    R = Rotation.from_euler("x", 90, degrees=True)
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


def configure(g, grounding, up, slots="/tmp/heldout_ext_matslots"):
    g.GROUNDING = Path(grounding)
    g.acquire_materialize_slot.__defaults__ = (slots,)
    if up == "y":
        run0 = g.run_adapted

        def run_adapted(links, joints, out, method_id, sid, grounding, cache, threads=8):
            links, joints = upright(g, links, joints)
            return run0(links, joints, out, method_id, sid, grounding, cache, threads)

        g.run_adapted = run_adapted


if __name__ == "__main__":
    A = argparse.ArgumentParser()
    A.add_argument("--gate-file", required=True)
    A.add_argument("--grounding", required=True)
    A.add_argument("--up", required=True, choices=["y", "z"])
    a, rest = A.parse_known_args()
    g = pipeline(a.gate_file)
    configure(g, a.grounding, a.up)
    sys.argv = [a.gate_file, "--phases", "adapted"] + rest
    g.main()
