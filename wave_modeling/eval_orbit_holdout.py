"""Compare SJTU trajectory selection against untouched held-out 3D observations.

Condition on the existing stereo match, calibration, IDs and epipolar drift.
Each block is absent from the motion path and its neighbouring detections
are excluded from training. This checks internal repeatability, not truth.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from particle_processing.audit_stereo_selection import verify_selection
from particle_processing.stereo_continuity import select_observations
from .eval_c_block_bootstrap import build_pairs_from_tracks, load_tracks_with_clusters
from .run_real_pinn import FPS


def predict_errors(train, test, frequency):
    """Predict in the original 3D camera frame. No test-dependent offset."""
    def basis(frame):
        t = frame/FPS
        p = 2*np.pi*frequency*t
        return np.c_[np.ones_like(t), t, np.cos(p), np.sin(p)]
    beta, _, rank, _ = np.linalg.lstsq(basis(train[:, 0]), train[:, 1:], rcond=None)
    if rank != 4:
        raise ValueError("Insufficient orbit coverage")
    return np.linalg.norm(basis(test[:, 0])@beta-test[:, 1:], axis=1)


def summary(pair):
    return {name: dict(n=len(err), rms_3d_mm=float(np.mean(err**2)**.5),
                       median_mm=float(np.median(err)), p95_mm=float(np.percentile(err, 95)))
            for name, err in zip(("raw", "filtered"), pair)}


def compare(source, selected):
    raw, _, audit = verify_selection(source, selected)
    _, clusters = load_tracks_with_clusters(source)
    with np.load(selected.with_name(selected.stem+"_dy.npz")) as a:
        cuts = a["source_offsets"][1:-1]
        dy = np.split(a["source_dy_corrected_px"], cuts)
        suspect = np.split(a["source_suspect_merge"], cuts)
    frames = np.unique(np.concatenate([t[:, 0] for t in raw]))
    if not np.array_equal(frames, np.arange(1000)):
        raise ValueError("Expected the 1000-frame SJTU recording")
    pooled, rows = [], []
    for block in np.split(frames, 8):
        start, end = int(block[0]), int(block[-1])
        masks = [(t[:, 0] < start-1) | (t[:, 0] > end+1) for t in raw]
        train = [t[m] for t, m in zip(raw, masks)]
        est = build_pairs_from_tracks(train, cluster_ids=clusters)
        if not est["ok"]:
            raise ValueError("Unresolved shared carrier on training portion")
        f = est["f_L"]
        errors, changed, eligible = [], 0, 0
        for s, tr, m, d, near in zip(raw, train, masks, dy, suspect):
            test = s[(s[:, 0] >= start) & (s[:, 0] <= end)]
            if len(tr) < 200 or len(test) < 30:
                continue
            eligible += 1
            subset = tr[select_observations(tr, d[m], near[m])]
            if len(subset) < 200:
                continue
            changed += int(len(tr) != len(subset))
            errors.append([predict_errors(u, test, f) for u in (tr, subset)])
        pair = np.concatenate(errors, axis=1)
        pooled.append(pair)
        rows.append(dict(frames=[start, end], training_f_L_hz=f, eligible=eligible,
                         common=len(errors), changed=changed, **summary(pair)))
    return dict(source_sha256=audit["source_sha256"], selection_sidecar_sha256=audit["selection_sidecar_sha256"],
                blocks=rows, pooled=summary(np.concatenate(pooled, axis=1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("selected", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.source, args.selected)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["pooled"])
