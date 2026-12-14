"""SJTU 50 Hz stereo observation selection. Leave coordinates, frame and ID unchanged.

The speed envelope is a conservative screening assumption for this recording.
For a different frame rate or wave regime do not opt into this preset blindly.
The rejected observations remain indexed in the vertical-disparity sidecar.
"""
import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .detection_output import load_detections_pair
else:
    from detection_output import load_detections_pair


# The measured central step is about 4 mm. Allow 0.30 m/s at 50 Hz plus
# 6 mm endpoint uncertainty per link, including links spanning dropped frames.
STEP_MM = 6.0
LINK_PAD_MM = 6.0
# Twice the segment-median epipolar gate. A single bad pixel pair can otherwise
# survive a good median. No predicted height, period or phase is required.
DY_LIMIT_PX = 3.0
NEIGHBOR_PX = 12.0


def detection_evidence(path, frame, observed):
    """Look up the exact non-foam centroid in each source frame, without reprojection."""
    points, meta = load_detections_pair(path)
    if len(observed) != len(frame) or (len(frame) and (frame.min() < 0 or frame.max() >= len(points))):
        raise ValueError("Detection frames do not cover stereo observations")
    area = np.empty(len(frame))
    close = np.empty(len(frame), dtype=bool)
    order = np.argsort(frame)
    edges = np.r_[0, np.cumsum(np.bincount(frame, minlength=len(points)))]
    for f, (start, end) in enumerate(zip(edges, edges[1:])):
        if start == end:
            continue
        metadata = np.asarray(meta[f])
        if metadata.ndim != 2 or metadata.shape[1] < 4:
            raise ValueError(f"Missing v3 detection metadata at frame {f}")
        eligible = metadata[:, 3] < 1
        xy = np.asarray(points[f], dtype=float).reshape(-1, 2)[eligible]
        rows = order[start:end]
        distance, index = cKDTree(xy).query(observed[rows], k=2)
        if (np.any(distance[:, 0] != 0) or np.any(distance[:, 1] == 0)
                or len(np.unique(index[:, 0])) != len(rows)):
            raise ValueError(f"Missing or ambiguous non-foam centroid at frame {f}: {path}")
        area[rows] = metadata[eligible, 0][index[:, 0]]
        close[rows] = distance[:, 1] <= NEIGHBOR_PX
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("Expected positive finite detection areas")
    return area, close, len(points)


def suspect_merges(frame, area, close):
    """Reduced confidence on the larger footprint when a nearby peak disappears."""
    suspect = np.zeros(len(frame), dtype=bool)
    flip = (np.diff(frame) == 1) & (close[:-1] != close[1:])
    suspect[1:] |= flip & close[:-1] & (area[1:] >= 1.5 * area[:-1])
    suspect[:-1] |= flip & close[1:] & (area[:-1] >= 1.5 * area[1:])
    return suspect


def select_observations(track, dy, merged):
    """Maximum-confidence subsequence of feasible links, including through gaps.

    Each path ends on an original measurement. If the optimal prefix fits the
    next observation, extending it is optimal. Otherwise consider every earlier
    endpoint, so even a burst of bad observations can be skipped in one step.
    """
    if (track.shape != (len(dy), 4) or dy.shape != merged.shape or dy.ndim != 1
            or not np.all(np.isfinite(track)) or not np.all(np.isfinite(dy))
            or np.any(np.diff(track[:, 0]) <= 0) or np.any(track[:, 0] != np.rint(track[:, 0]))):
        raise ValueError("Expected finite, aligned data sorted by unique integer frame")
    mask = np.abs(dy) <= DY_LIMIT_PX
    idx = np.flatnonzero(mask)
    t, xyz = track[idx, 0], track[idx, 1:]
    if np.all(np.linalg.norm(np.diff(xyz, axis=0), axis=1) <= STEP_MM * np.diff(t) + LINK_PAD_MM):
        return mask
    weights = 1.0 / (1 + (dy[idx] / (DY_LIMIT_PX / 2)) ** 2 + 2 * merged[idx])
    score = weights.copy()
    prev = np.full(len(t), -1, dtype=int)
    best = 0
    for i in range(1, len(t)):
        j = best
        delta = xyz[i] - xyz[j]
        if delta @ delta > (STEP_MM * (t[i] - t[j]) + LINK_PAD_MM) ** 2:
            dist = np.linalg.norm(xyz[:i] - xyz[i], axis=1)
            valid = np.flatnonzero(dist <= STEP_MM * (t[i] - t[:i]) + LINK_PAD_MM)
            j = valid[np.argmax(score[valid])] if len(valid) else -1
        if j >= 0:
            prev[i] = j
            score[i] += score[j]
        if score[i] > score[best]:
            best = i
    mask[:] = False
    while best >= 0:
        mask[idx[best]] = True
        best = prev[best]
    return mask


def filter_stereo(tracks, pairs, left, right, detection_paths, residuals):
    """Bind source observations before filtering and keep all original segment indices."""
    if len(tracks) != len(pairs) or len(detection_paths) != 2:
        raise ValueError("Expected one stereo pair per segment and both detection archives")
    frame, offsets = residuals["frame"], residuals["offsets"]
    if not np.array_equal(offsets, np.cumsum([0] + list(map(len, tracks)))):
        raise ValueError("Mismatched source offsets")
    parts = list(zip(offsets, offsets[1:]))
    merged = np.zeros(len(frame), dtype=bool)
    counts = []
    for side, source in enumerate((left, right)):
        xy = np.empty((len(frame), 2))
        for track, pair, (lo, hi) in zip(tracks, pairs, parts):
            if not np.array_equal(track[:, 0], frame[lo:hi]):
                raise ValueError("Mismatched source frames")
            observations = source[pair[side]].points
            if hi > lo:
                xy[lo:hi] = [observations[f] for f in frame[lo:hi]]
        area, close, count = detection_evidence(detection_paths[side], frame, xy)
        counts.append(count)
        for lo, hi in parts:
            merged[lo:hi] |= suspect_merges(frame[lo:hi], area[lo:hi], close[lo:hi])
    if counts[0] != counts[1]:
        raise ValueError("Inconsistent detection frame counts")
    dy = residuals["dy_corrected_px"]
    keep = np.empty(len(frame), dtype=bool)
    cleaned = []
    for track, (lo, hi) in zip(tracks, parts):
        keep[lo:hi] = select_observations(track, dy[lo:hi], merged[lo:hi])
        cleaned.append(track[keep[lo:hi]])
    annotated = {name: arr[keep] for name, arr in residuals.items() if name != "offsets"}
    annotated.update(offsets=np.cumsum([0] + list(map(len, cleaned))),
                     source_offsets=offsets, source_frame=frame, source_keep=keep,
                     source_dy_corrected_px=dy, source_suspect_merge=merged)
    print(f"[stereo continuity] retained {keep.sum()}/{len(frame)}, "
          f"epipolar rejections {(np.abs(dy) > DY_LIMIT_PX).sum()}, "
          f"possible merged observations rejected {(merged & ~keep).sum()}/{merged.sum()}")
    return cleaned, annotated
