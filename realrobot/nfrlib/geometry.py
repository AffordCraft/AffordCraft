"""Rigid-body helpers of the asset model: the inverse of a 4x4 transform, applying it to points, unit vectors,
rotation about an axis and the horizontal part of a direction."""

import math

import numpy as np


def inv(T):
    """Inverse of a rigid or similarity transform (uniform scale allowed)."""
    A = T[:3, :3]
    s2 = float(np.dot(A[:, 0], A[:, 0]))
    Ai = A.T / s2
    out = np.eye(4)
    out[:3, :3] = Ai
    out[:3, 3] = -Ai @ T[:3, 3]
    return out


def apply(T, P):
    P = np.asarray(P, float)
    return P @ T[:3, :3].T + T[:3, 3]


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n


def rot_axis(axis, angle):
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def horizontal(v):
    v = np.array(v, float)
    v[2] = 0.0
    return unit(v)
