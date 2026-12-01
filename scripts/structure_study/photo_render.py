"""Photographs of PartNet-Mobility objects: the renderer of the held-out-object study, the same function as in
policy/heldout_objects/ (logic and constants unchanged).

Each object is rendered from its textured source meshes (URDF forward kinematics at the builder's initial joint state,
scaled by its uniform_scale) on a floor in front of a wall. The view differs from the library preview
(robot_frontview.png): azimuth 25-40 deg off the given front, side by sha256, elevation 12-24 deg, different background
and lighting. Rasterised with nvdiffrast on one CUDA device (about 1 GB), textures sampled bilinearly, Lambert shading with
two directional lights, 2x supersampling. The side, azimuth and elevation come from sha256 of the entry id with three fixed
salts ('L-photo-side:', 'L-photo-az:', 'L-photo-el:' followed by the id), so every photograph is reproducible."""

import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import hashlib, json, math, xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np, trimesh, torch
import nvdiffrast.torch as dr
from PIL import Image


def unit(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16**12


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def origin(el):
    T = np.eye(4)
    if el is None:
        return T
    xyz = [float(v) for v in el.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in el.get("rpy", "0 0 0").split()]
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def axis_motion(jt, ax, q):
    T = np.eye(4)
    ax = np.asarray(ax, float)
    ax = ax / np.linalg.norm(ax)
    if jt in ("revolute", "continuous"):
        T[:3, :3] = trimesh.transformations.rotation_matrix(q, ax)[:3, :3]
    elif jt == "prismatic":
        T[:3, 3] = ax * q
    return T


def link_poses(urdf):
    root = ET.parse(urdf).getroot()
    joints = []
    children = set()
    for j in root.findall("joint"):
        lim = j.find("limit")
        lo = float(lim.get("lower")) if lim is not None and lim.get("lower") else None
        hi = float(lim.get("upper")) if lim is not None and lim.get("upper") else None
        ax = [float(v) for v in (j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0").split()]
        # the builder's initial state
        q = (
            min(max(0.0, lo), hi)
            if lo is not None and hi is not None and j.get("type") in ("revolute", "prismatic")
            else 0.0
        )
        joints.append(
            (
                j.find("parent").get("link"),
                j.find("child").get("link"),
                origin(j.find("origin")) @ axis_motion(j.get("type"), ax, q),
            )
        )
        children.add(joints[-1][1])
    links = {l.get("name"): l for l in root.findall("link")}
    pose = {n: np.eye(4) for n in links if n not in children}
    todo = list(joints)
    while todo:
        nxt = []
        for p, c, T in todo:
            if p in pose:
                pose[c] = pose[p] @ T
            else:
                nxt.append((p, c, T))
        if len(nxt) == len(todo):
            raise ValueError("urdf_tree_unresolved")
        todo = nxt
    return links, pose


def look_at(eye, c):
    z = eye - c
    z = z / np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    V = np.eye(4)
    V[:3, :3] = np.stack([x, y, z])
    V[:3, 3] = -V[:3, :3] @ eye
    return V


def persp(fovy, aspect, n, f):
    t = 1 / math.tan(fovy / 2)
    return np.array(
        [[t / aspect, 0, 0, 0], [0, t, 0, 0], [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]]
    )


def parts_of(geom, T):
    """(world vertices, faces, uv or None, texture HxWx3 float or None, rgb) of one trimesh geometry"""
    v = trimesh.transform_points(np.asarray(geom.vertices, float), T)
    f = np.asarray(geom.faces, np.int32)
    uv = tex = None
    rgb = np.array([0.6, 0.6, 0.6])
    vis = geom.visual
    if isinstance(vis, trimesh.visual.texture.TextureVisuals):
        mat = vis.material
        img = getattr(mat, "image", None)
        if img is None:
            img = getattr(mat, "baseColorTexture", None)
        if img is not None and vis.uv is not None and len(vis.uv) == len(v):
            uv = np.asarray(vis.uv, np.float32)
            tex = np.asarray(img.convert("RGB"), np.float32) / 255.0
        col = getattr(mat, "diffuse", None)
        if col is None:
            col = getattr(mat, "baseColorFactor", None)
        if col is not None:
            col = np.asarray(col, float)
            rgb = col[:3] / (255.0 if col.max() > 1 else 1.0)
    elif getattr(vis, "kind", None) == "face":
        rgb = np.asarray(vis.face_colors, float)[:, :3].mean(0) / 255.0
    return v, f, uv, tex, rgb


def render(gts, out, dataset, size="800x600", gpu=0):
    """Renders every gt (cid, uniform_scale, front) from <dataset>/<cid> into <out>/<cid>.png; writes and returns the
    photo rows (out/photos.json)."""
    D = Path(dataset)
    W, H = [int(x) for x in size.split("x")]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    dev = torch.device("cuda", gpu)
    glctx = dr.RasterizeCudaContext(device=dev)
    SS = 2
    for g in gts:
        cid = g["cid"]
        src = D / cid
        links, pose = link_poses(src / "mobility.urdf")
        s_ = float(g["uniform_scale"])
        items = []
        for n, l in links.items():
            for vis in l.findall("visual"):
                m = vis.find("geometry/mesh")
                if m is None:
                    continue
                T = pose[n] @ origin(vis.find("origin"))
                S = np.eye(4)
                S[:3, :3] *= s_
                T = S @ T
                obj = trimesh.load(src / m.get("filename"), process=False)
                for gm in obj.geometry.values() if isinstance(obj, trimesh.Scene) else [obj]:
                    items.append(parts_of(gm, T))
        P = np.concatenate([it[0] for it in items])
        lo, hi = P.min(0), P.max(0)
        c = (lo + hi) / 2
        md = float((hi - lo).max())
        f = np.asarray(g["front"], float)
        f[2] = 0
        f = f / np.linalg.norm(f)
        az0 = math.atan2(f[1], f[0])
        side = 1.0 if unit("L-photo-side:" + cid) < 0.5 else -1.0
        az = az0 + side * math.radians(25 + 15 * unit("L-photo-az:" + cid))
        el = math.radians(12 + 12 * unit("L-photo-el:" + cid))
        fovy = math.radians(40)
        floor = trimesh.creation.box([md * 14, md * 14, 0.01])
        floor.apply_translation([c[0], c[1], lo[2] - 0.005])
        items.append(
            (np.asarray(floor.vertices), np.asarray(floor.faces, np.int32), None, None, np.array([0.59, 0.50, 0.41]))
        )
        wall = trimesh.creation.box([0.01, md * 14, md * 7])
        Rw = np.eye(4)
        Rw[:3, :3] = trimesh.transformations.rotation_matrix(az0, [0, 0, 1])[:3, :3]
        wall.apply_transform(Rw)
        wall.apply_translation(c - f * (md * 2.5) + np.array([0, 0, lo[2] + md * 3.5 - c[2]]))
        items.append(
            (np.asarray(wall.vertices), np.asarray(wall.faces, np.int32), None, None, np.array([0.84, 0.81, 0.75]))
        )
        dist = 0.85 * md / math.tan(fovy / 2)
        eye = c + dist * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        MVP = torch.tensor(persp(fovy, W / H, 0.05, dist * 10) @ look_at(eye, c), dtype=torch.float32, device=dev)
        lights = [
            (np.array([math.cos(az + 0.6) * math.cos(0.8), math.sin(az + 0.6) * math.cos(0.8), math.sin(0.8)]), 0.75),
            (np.array([math.cos(az - 1.0) * 0.5, math.sin(az - 1.0) * 0.5, 0.85]), 0.35),
        ]
        img = torch.zeros(H * SS, W * SS, 3, device=dev)
        img[:] = torch.tensor([0.80, 0.82, 0.85], device=dev)
        depth = torch.full((H * SS, W * SS), 1e9, device=dev)
        for v, fc, uv, tex, rgb in items:
            if len(fc) == 0:
                continue
            mesh = trimesh.Trimesh(v, fc, process=False)
            vn = torch.tensor(np.asarray(mesh.vertex_normals), dtype=torch.float32, device=dev)
            pos = torch.tensor(np.c_[v, np.ones(len(v))], dtype=torch.float32, device=dev) @ MVP.T
            tri = torch.tensor(fc, dtype=torch.int32, device=dev)
            rast, _ = dr.rasterize(glctx, pos[None].contiguous(), tri, (H * SS, W * SS))
            mask = rast[0, ..., 3] > 0
            zz = rast[0, ..., 2]
            nrm, _ = dr.interpolate(vn[None], rast, tri)
            nrm = torch.nn.functional.normalize(nrm[0], dim=-1)
            if tex is not None:
                uvt = torch.tensor(np.c_[uv[:, 0], 1 - uv[:, 1]], dtype=torch.float32, device=dev)
                uvp, _ = dr.interpolate(uvt[None], rast, tri)
                col = dr.texture(torch.tensor(tex, device=dev)[None].contiguous(), uvp, filter_mode="linear")[0]
            else:
                col = torch.tensor(rgb, dtype=torch.float32, device=dev).expand(H * SS, W * SS, 3)
            shade = torch.full_like(zz, 0.38)
            for d, I in lights:
                shade = shade + I * (nrm @ torch.tensor(d / np.linalg.norm(d), dtype=torch.float32, device=dev)).abs()
            win = mask & (zz < depth)
            img[win] = (col * shade[..., None]).clamp(0, 1)[win]
            depth[win] = zz[win]
        im = Image.fromarray((img.flip(0).cpu().numpy() * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
        p = out / f"{cid}.png"
        im.save(p)
        rows.append(
            dict(
                cid=cid,
                path=str(p),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                azimuth_deg_from_front=round(math.degrees(az - az0), 1),
                elevation_deg=round(math.degrees(el), 1),
                max_dim_m=round(md, 3),
            )
        )
        print(json.dumps(rows[-1]), flush=True)
    (out / "photos.json").write_text(json.dumps(rows, indent=1))
    return rows
