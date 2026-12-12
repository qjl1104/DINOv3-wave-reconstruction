"""Distances from requested locations to training observations at the nearest frame."""
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

SUPPORT_MM = 400.0


def payload_digest(field):
    """Fingerprint named arrays, including their shapes, units and metadata."""
    digest = hashlib.sha256()
    for key in sorted(set(field) - {"content_sha256"}):
        a = np.asarray(field[key])
        if a.dtype.hasobject:
            raise ValueError("Field payload cannot contain objects")
        digest.update(json.dumps([key, a.dtype.str, a.shape]).encode("utf-8"))
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


def frame_trees(training, fps):
    pts = np.asarray(training, dtype=float)
    if (pts.ndim != 2 or pts.shape[1] != 4 or not np.isfinite(pts).all()
            or not np.isfinite(fps) or fps <= 0):
        raise ValueError("Expected finite [x, y, elevation, time] training points and a positive FPS")
    frame = np.rint(pts[:, 3] * fps).astype(int)
    order = frame.argsort()
    frames, starts = np.unique(frame[order], return_index=True)
    return {f: cKDTree(pts[idx, :2]) for f, idx in zip(frames, np.split(order, starts[1:]))}


def grid_distances(trees, xi, zeta, times, fps):
    """An empty frame never inherits spatial support from another instant."""
    query = np.stack(np.meshgrid(xi, zeta, indexing="ij"), axis=-1)
    dist = np.full((len(xi), len(zeta), len(times)), np.inf, dtype=np.float32)
    for j, fr in enumerate(np.rint(np.asarray(times) * fps).astype(int)):
        if fr in trees:
            dist[..., j] = trees[fr].query(query)[0]
    return dist


def point_distances(trees, points, fps):
    fr = np.rint(points[:, 3] * fps).astype(int)
    dist = np.full(len(fr), np.inf)
    order = fr.argsort()
    frames, starts = np.unique(fr[order], return_index=True)
    for f, idx in zip(frames, np.split(order, starts[1:])):
        if f in trees:
            dist[idx] = trees[f].query(points[idx, :2])[0]
    return dist


def support_scores(distance, errors):
    d = np.asarray(distance)
    e = np.asarray(errors)
    if d.ndim != 1 or d.shape != e.shape or np.isnan(d).any() or (d < 0).any() or not np.isfinite(e).all():
        raise ValueError("Invalid support distances or prediction errors")
    def score(x):
        return dict(n=len(x), rmse_mm=float(np.sqrt(np.mean(x**2))) if len(x) else None)
    return dict(all=score(e), inside=score(e[d < SUPPORT_MM]), outside=score(e[d >= SUPPORT_MM]))
