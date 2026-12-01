"""Task rules shared by the unseen-library-asset and held-out-object studies (pure functions, no I/O): operated-part analysis
of an inventoried asset, the fixed part-choice rule, and the tabletop fit of the single-asset tasks."""

import math, re
import numpy as np

# library entries used while the single-asset tasks (policy/single_asset) and the composed scenes (policy/scenes) were developed
DEV = {
    "46889",
    "7310",
    "45526",
    "45638",
    "46236",
    "46277",
    "45623",
    "46130",
    "10849",
    "11586",
    "7290",
    "12605",
    "11124",
    "100446",
    "47632",
    "45384",
    "10489",
    "10944",
    "objaverse_03b0ac7d99c44197a09640179f360f3c",
    "objaverse_ec82ac312c014bb2bdc5f17eddb96318",
    "objaverse_e0918443eee5439d93e4e6bc67ea5509",
    "objaverse_26673839e93a412e93524be2cf109672",
    "gso_Marc_Anthony_Strictly_Curls_Curl_Envy_Perfect_Curl_Cream_6_fl_oz_bottle",
    "objaverse_59fec10a91a247118ded6e2fdb906946",
    "ycb_mustard_bottle",
    "objaverse_d78c0bfaf7e2448cbd98a485ab079ad2",
    "objaverse_885ae84e85ef401ba0f7a07a81adbb06",
    "objaverse_fae08c03cc75437c811f50426a81ac30",
    "objaverse_29119fd73cf44d70a4f038849a25dfb5",
    "objaverse_7370199a9ce64332ad9f76a0e14273ca",
    "objaverse_42e02b8cb8884ce09380943e8dd90372",
    "objaverse_43de4d030ae94667bd8b8a478dd371ac",
    "objaverse_c61227cac7224b86b43c53ac2a2b6ec7",
    "objaverse_160d40d975f94edfa5eb6e6f6a4201ee",
}
H_MAX, W_MAX, D_MAX = 0.75, 0.80, 0.70
RIGID_MIN_SCALE = 0.5
DOOR_W = (0.12, 0.36)
DOOR_H = 0.15
DRAWER_T = 0.06


def words(n):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(n)).lower()


def rot(ax, ang):
    ax = np.asarray(ax, float)
    ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def C(b):
    return (np.array(b[0]) + np.array(b[1])) / 2


def E(b):
    return np.array(b[1]) - np.array(b[0])


def union(bs):
    return [np.min([b[0] for b in bs], 0), np.max([b[1] for b in bs], 0)]


def closed_open(j):
    """closed value = the limit or zero nearest zero; open limit = the far end; degrees for revolute, metres for prismatic."""
    lo, hi = j["lower"], j["upper"]
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo <= 0:
        return None
    qc = 0.0 if lo <= 0 <= hi else (lo if abs(lo) < abs(hi) else hi)
    qo = hi if abs(hi - qc) >= abs(lo - qc) else lo
    return qc, qo


def body_bounds(r, children):
    bs = [l["collision"] for n, l in r["links"].items() if n not in children and l["collision"]]
    return union(bs) if bs else None


def yaw_for(front):
    return 180.0 - math.degrees(math.atan2(front[1], front[0]))


def rotated_extent(ext, yaw):
    c, s = abs(math.cos(math.radians(yaw))), abs(math.sin(math.radians(yaw)))
    return np.array([c * ext[0] + s * ext[1], s * ext[0] + c * ext[1], ext[2]])


def yaw_vec(v, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def analyze_articulated(r, kind):
    """candidate operated parts in the asset frame at as-built scale. An asset with PartNet semantics (every catalog entry
    with joints) goes by the part label. An asset without any semantics (external methods) goes by joint type, axis and
    link shape: door = revolute, vertical axis, range >= 60 deg, a thin panel (depth <=
    0.35 x width) hinged near one vertical edge (pivot >= 0.3 x width from the panel centre), swinging out of the body;
    drawer = prismatic, horizontal axis, travel >= 3 cm, moving out of the body, and moving along its short horizontal side
    (extent along the slide <= 2 x extent across it), which leaves out sliding doors and panels."""
    sem = {s[0]: s for s in (r.get("semantics") or [])}
    labelled = bool(sem)
    parts = []
    mov = [j for j in r["joints"] if j["type"] in ("revolute", "prismatic")]
    children = {j["body1"][0] for j in mov if j["body1"]}
    bb = body_bounds(r, children)
    if bb is None:
        return []
    for j in mov:
        if not j["body1"] or not j["frame"]:
            continue
        s = sem.get(j["body1"][0])
        lab = s[2] if s and len(s) >= 3 else ""
        link = r["links"].get(j["body1"][0])
        if not link or not link["collision"]:
            continue
        co = closed_open(j)
        if co is None:
            continue
        qc, qo = co
        sign = 1.0 if qo > qc else -1.0
        c = C(link["collision"])
        e = E(link["collision"])
        ax = np.array(j["frame"]["axis"], float)
        piv = np.array(j["frame"]["pivot"], float)
        if kind == "close_door":
            if j["type"] != "revolute" or abs(ax[2]) < 0.95 or abs(qo - qc) < 60:
                continue
            t = int(np.argmin(e[:2]))
            if labelled and lab not in ("rotation_door", "door"):
                continue
            if not labelled and not (e[t] <= 0.35 * e[1 - t] and abs(float((c - piv)[1 - t])) >= 0.3 * e[1 - t]):
                continue
            f = np.zeros(3)
            f[t] = 1.0 if (c - C(bb))[t] >= 0 else -1.0
            v = c - piv
            v[2] = 0.0
            d = rot(ax, sign * math.radians(5)) @ v - v
            if float(d @ f) <= 0:
                continue  # the door must swing out of the body
            parts.append(
                dict(
                    joint=j["name"],
                    link=j["body1"][0],
                    front=f,
                    qc=qc,
                    qo=qo,
                    sign=sign,
                    center=c,
                    width=float(e[1 - t]),
                    height=float(e[2]),
                    depth=float(e[t]),
                    pivot=piv,
                )
            )
        else:
            if j["type"] != "prismatic" or abs(ax[2]) > 0.1 or abs(qo - qc) < 0.03:
                continue
            if labelled and lab != "drawer":
                continue
            d = ax * sign
            d[2] = 0.0
            d = d / np.linalg.norm(d)
            if float(d @ (c - C(bb))) < -0.02:
                continue
            t = int(np.argmax(np.abs(d[:2])))
            if not labelled and e[t] > 2.0 * e[1 - t]:
                continue
            f = np.zeros(3)
            f[t] = np.sign(d[t])
            parts.append(
                dict(
                    joint=j["name"],
                    link=j["body1"][0],
                    front=f,
                    qc=qc,
                    qo=qo,
                    sign=sign,
                    center=c,
                    width=float(e[1 - t]),
                    height=float(e[2]),
                    depth=float(e[t]),
                    pivot=piv,
                )
            )
    return parts


def choose_part(parts, kind):
    # fixed rule, no simulation result: the largest panel (door) or front (drawer); ties by joint name
    return max(parts, key=lambda p: (round(p["width"] * p["height"], 4), p["joint"])) if parts else None


def articulated_task(cid, r, kind, fixed_scale=None):
    """fixed_scale (held-out objects): every source asset of one held-out object takes the scale fitted to that object, no fit checks."""
    parts = analyze_articulated(r, kind)
    p = choose_part(parts, kind)
    if p is None:
        return None, "no_operable_part"
    b = r["bounds_collision"]
    ext = E(b)
    yaw = yaw_for(p["front"])
    ry = rotated_extent(ext, yaw)
    s = min(1.0, H_MAX / ry[2], W_MAX / ry[1], D_MAX / ry[0])
    if fixed_scale is not None:
        return dict(part=p, scale=float(fixed_scale), yaw=yaw, ext=ext * float(fixed_scale)), None
    if kind == "close_door":
        if p["width"] * s > DOOR_W[1]:
            s = DOOR_W[1] / p["width"]
        if p["width"] * s < DOOR_W[0]:
            return None, "door_too_narrow"
        if p["height"] * s < DOOR_H:
            return None, "door_too_short"
    else:
        if abs(p["qo"] - p["qc"]) * s < DRAWER_T:
            return None, "drawer_travel_short"
        if p["width"] * s < 0.10:
            return None, "drawer_too_narrow"
    return dict(part=p, scale=s, yaw=yaw, ext=ext * s), None


def rigid_task(cid, r):
    # uniform scale <= 1 so that the object fits a tabletop push; objects that would need less than half their constructed size
    # (furniture as toy models, or a construction at an implausible size) are left out
    b = r["bounds_collision"]
    e0 = E(b)
    s = min(1.0, 0.18 / max(e0[:2]), 0.28 / e0[2])
    e = e0 * s
    h = sorted(e[:2])
    m = sum(l["mass"] or 0 for l in r["links"].values()) * s**3
    if s < RIGID_MIN_SCALE:
        return None, "rigid_needs_scale_below_0.5"
    if not (0.03 <= h[0] and 0.02 <= e[2] and e[2] / h[0] <= 3.0):
        return None, "rigid_shape"
    if not 0.005 <= m <= 3.0:
        return None, "rigid_mass"
    return dict(ext=e, mass=m, scale=s), None


def articulated_scene(tid, kind, cid, r, p, s, yaw, noun, dst):
    """task-table entries (scene, articulated asset) of one close_door / close_drawer task: operated part centred on the robot's
    y=0 line, object front at fx, initial opening sampled per episode, goal = joint within tol of its closed value."""
    c = C(r["bounds_collision"])
    off = yaw_vec((p["center"] - c) * s, yaw)
    fx = -0.04 if kind == "close_door" else -0.10
    y = float(-off[1])
    qc = float(p["qc"])
    o = abs(p["qo"] - qc)
    if kind == "close_door":
        lo, hi = 45.0, min(65.0, o)
        rng = [qc + p["sign"] * lo, qc + p["sign"] * hi]
        goal = dict(kind="joint_near", asset="asset", joint=p["joint"], closed=math.radians(qc), tol=math.radians(10))
        qcq = math.radians(qc)
        word = "door"
    else:
        q = o * s
        hi = min(0.9 * q, 0.18)
        lo = max(0.06, 0.6 * hi)
        rng = [qc * s + p["sign"] * lo, qc * s + p["sign"] * hi]
        goal = dict(kind="joint_near", asset="asset", joint=p["joint"], closed=qc * s, tol=0.02)
        qcq = qc * s
        word = "drawer"
    scene = dict(
        instruction=f"Close the open {word} of the {words(noun)}.",
        articulated=[
            dict(
                key="asset", asset=tid, front_x=fx, y=y, yaw=yaw, jitter=0.015, initial_range={p["joint"]: sorted(rng)}
            )
        ],
        rigid=[],
        distractors=0,
        plan=[[kind, "asset", p["joint"], qcq]],
        goals=[goal],
        track_joints=[],
    )
    fr = {j["name"]: 20.0 for j in r["joints"] if j["type"] in ("revolute", "prismatic") and j["name"] != p["joint"]}
    fr[p["joint"]] = 0.3
    return scene, dict(cid=cid, usd=dst, scale=s, friction=0.3, friction_by_joint=fr, facing="none")
