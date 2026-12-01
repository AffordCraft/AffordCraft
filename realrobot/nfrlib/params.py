"""Asset data files (schema affordcraft-asset-params/1), turned into an AssetModel.

Asset frame of a file: z up, metres. Each movable joint has axis, a point on the axis (origin), closed position,
opening sign and range, a handle point (with long axis when known) and the outward normal of the part when closed."""

import json
from pathlib import Path

import numpy as np

from .geometry import unit, horizontal

SCHEMA = "affordcraft-asset-params/1"


class Joint:
    def __init__(self, d):
        self.name = d["name"]
        self.type = d["type"]
        self.axis = unit(d["axis"])
        self.origin = np.asarray(d["origin"], float)
        self.open_sign = float(d.get("open_sign", 1.0))
        self.open_range = d.get("open_range")
        self.part_label = d.get("part_label")
        self.matches = d.get("matches_instruction")
        self.usable = d.get("usable_range", True)
        h = d.get("handle") or {}
        self.handle = None if h.get("point") is None else np.asarray(h["point"], float)
        self.handle_long = None if h.get("long_axis") is None else unit(h["long_axis"])
        self.handle_source = h.get("source")
        self.outward = None if d.get("outward_normal") is None else unit(d["outward_normal"])
        self.moving_links = d.get("moving_links") or []
        self.raw = d

    @property
    def open_axis(self):
        return self.axis * self.open_sign

    def to_dict(self):
        return dict(
            name=self.name,
            type=self.type,
            axis=self.axis.tolist(),
            origin=self.origin.tolist(),
            open_sign=self.open_sign,
            open_range=self.open_range,
            part_label=self.part_label,
            matches_instruction=self.matches,
            handle=None if self.handle is None else self.handle.tolist(),
            handle_long=None if self.handle_long is None else self.handle_long.tolist(),
            handle_source=self.handle_source,
            outward=None if self.outward is None else self.outward.tolist(),
        )


class AssetModel:
    def __init__(self, doc, points=None, normals=None, link=None, path=None):
        self.doc = doc
        self.path = path
        self.object_id = doc.get("object_id")
        self.condition = doc.get("condition")
        self.joints = [Joint(j) for j in doc.get("joints", [])]
        self.points = None if points is None else np.asarray(points, float)
        self.normals = None if normals is None else np.asarray(normals, float)
        self.link = link
        self.link_names = doc.get("link_names") or []
        # scale used by the asset_only protocol: 1 for the delivered asset (already at its estimated size),
        # the same photo-based size estimate for library entries (export field), 1 for measured models
        self.asset_only_scale = float(doc.get("asset_only_scale", 1.0))
        bb = doc.get("bbox")
        if bb is None and self.points is not None and len(self.points):
            bb = dict(min=self.points.min(0).tolist(), max=self.points.max(0).tolist())
        self.bbox = bb

    @classmethod
    def load(cls, json_path):
        p = Path(json_path)
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("schema") != SCHEMA:
            raise ValueError(f'{p.name}: schema {doc.get("schema")!r}, expected {SCHEMA}')
        pts = nrm = lk = None
        if doc.get("points_file"):
            z = np.load(p.parent / doc["points_file"])
            pts, nrm, lk = z["points"], z["normals"], z["link"]
        return cls(doc, pts, nrm, lk, p)

    def joint(self, name):
        for j in self.joints:
            if j.name == name:
                return j
        raise KeyError(name)

    def candidates(self, motion, part_words=()):
        """Joints the instruction can refer to: those the export marked as carrying the instructed part and motion
        (the task match); without such a mark, joints of the requested motion type."""
        typed = [j for j in self.joints if motion in (None, "any") or j.type == motion]
        marked = [j for j in typed if j.matches]
        return (
            marked
            if marked
            else ([j for j in typed if j.matches is None] if any(j.matches is None for j in typed) else [])
        )

    def front_direction(self, j):
        """Horizontal direction the operated part faces (the side the robot works from)."""
        n = j.outward
        if n is None or abs(n[2]) > 0.7:
            # lid or flap: the free edge side, from the axis towards the handle
            if j.handle is None:
                return np.array([1.0, 0, 0])
            r = j.handle - j.origin
            r = r - (r @ j.axis) * j.axis
            return horizontal(r) if np.linalg.norm(r[:2]) > 1e-4 else np.array([1.0, 0, 0])
        return horizontal(n)

    def anchor(self, j):
        """Object frame of the asset seen from the side the part faces: origin at the bottom of the front face, laterally
        centred; x = front direction (outwards), z = up, y = z x x (right of a viewer facing the front). Returns
        (T_asset_obj 4x4, width, height, depth)."""
        x = self.front_direction(j)
        z = np.array([0.0, 0, 1])
        y = np.cross(z, x)
        R = np.stack([x, y, z], 1)
        P = self.points @ R  # coordinates in (x, y, z) of the object frame, before translation
        if self.normals is not None and len(self.normals):
            facing = (self.normals @ x) > 0.9
        else:
            facing = np.zeros(len(P), bool)
        xs = P[facing, 0] if facing.sum() > 50 else P[:, 0]
        # dominant front plane: the most populated 1 cm slab among front-facing points (handles stick out of it)
        hi = np.percentile(xs, 99.5)
        bins = np.arange(np.percentile(xs, 50), hi + 0.011, 0.01)
        if len(bins) > 2:
            hist, edges = np.histogram(xs, bins=bins)
            k = int(np.argmax(hist))
            sel = xs[(xs >= edges[k]) & (xs < edges[k + 1])]
            x_front = float(np.median(sel)) if len(sel) else float(hi)
        else:
            x_front = float(hi)
        y_lo, y_hi = np.percentile(P[:, 1], [0.5, 99.5])
        z_lo, z_hi = float(P[:, 2].min()), float(np.percentile(P[:, 2], 99.7))
        x_lo = float(np.percentile(P[:, 0], 0.5))
        origin_obj = np.array([x_front, (y_lo + y_hi) / 2, z_lo])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = R @ origin_obj
        return T, float(y_hi - y_lo), float(z_hi - z_lo), float(x_front - x_lo)
