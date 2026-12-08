"""Calibrate the 2026-11-19 SUSTech stereo pair from its original BMP captures.

Example: python camera_calibration/calibrate_sustech.py --input D:/Research/data/SUSTech/calibration --output D:/Research/data/SUSTech_calibration_20261119
Add --square-mm with the measured checker square pitch for metric geometry.
Use --pose-source burst to fit camera pose on early continuous frames and validate on late frames.
"""

import argparse
import csv
import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np

from sustech_rectification import rectify_full_view


BOARD = (8, 11)  # internal corners, width first
GRID = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2).astype(np.float32)
CAMERAS = ("169.254.165.23", "169.254.165.22")
QUALITY_RMS = 1.0
CRITERIA = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)


@dataclass
class Pair:
    source: str
    key: str
    files: tuple
    corners: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    quality: bool = False

    @property
    def complete(self):
        return all(x is not None for x in self.corners)


def indexed_files(paths, regex):
    by_key = {}
    for path in paths:
        match = regex.fullmatch(path.name)
        if match:
            key = match.group(1)
            if key in by_key:
                raise ValueError(f"Duplicate image key {key}: {path} and {by_key[key]}")
            by_key[key] = path
    return by_key


def midpoints(keys, count):
    count = min(count, len(keys))
    if count == 0:
        return []
    indices = np.floor((np.arange(count) + 0.5) * len(keys) / count).astype(int)
    return [keys[i] for i in indices]


def image_pairs(root, n_validation, pose_source="snapshot"):
    snapshots, bursts = [], []
    for side, ip in zip(("left-1", "right-2"), CAMERAS):
        snap_regex = re.compile(re.escape(ip) + r"_(\d{8}_\d{6})_\d+\.bmp", re.I)
        burst_regex = re.compile(re.escape(ip) + r"-.*?-(-?\d+)\.bmp", re.I)
        snapshots.append(indexed_files(root.glob("photo-*/*.bmp"), snap_regex))
        bursts.append(indexed_files((root / side).rglob("*.bmp"), burst_regex))
    inventory = {}
    result = []
    for name, indices in (("snapshot", snapshots), ("burst", bursts)):
        left, right = indices
        keys = sorted(left.keys() & right.keys(), key=int if name == "burst" else str)
        inventory[name] = {"left": len(left), "right": len(right), "paired": len(keys)}
        if not keys:
            raise ValueError(f"No {name} pairs in {root}. Provide the calibration folder.")
        if name == "snapshot":
            groups = [("snapshot", keys)]
        elif pose_source == "snapshot":
            groups = [("burst", midpoints(keys, n_validation))]
        else:
            # Reserve the last acquisition block for validation. The 200-frame
            # gap is four seconds at this recording's 50 Hz acquisition rate.
            first, last = int(keys[0]), int(keys[-1])
            split = first + int((last - first + 1) * 0.60)
            hold_start = split + 200
            if hold_start > last:
                raise ValueError("Burst is too short for the 60% fit block and 200-frame gap.")
            early = [k for k in keys if int(k) < split]
            # New late views exclude the diagnostic 32-frame endpoint sample and
            # the 48 full-record midpoint views already used for snapshot-pose QA.
            seen = set(midpoints(keys, 48))
            seen.update(keys[i] for i in np.linspace(0, len(keys) - 1, 32, dtype=int))
            late = [k for k in keys if int(k) >= hold_start and k not in seen]
            groups = [("burst_train", midpoints(early, 48)), ("burst", midpoints(late, n_validation))]
            inventory[name]["time_split_frame_number_inclusive"] = {
                "pose_fit": [first, split - 1], "unused_gap": [split, hold_start - 1],
                "validation": [hold_start, last], "gap_frames": 200,
                "excluded_prior_diagnostic_frames_in_validation_range": sum(int(k) >= hold_start for k in seen),
            }
        for source, sample in groups:
            result.extend(Pair(source, key, (left[key], right[key])) for key in sample)
    return result, inventory


def opposing_edges(image, initial):
    """Locate the midpoint of opposing dark-square edges in the raw image.

    A homography only seeds the search. Each corner is measured independently.
    Three parallel intensity profiles per arm give a local line intercept at
    the corner. Opposite arms flank the white gap on brightly exposed boards.
    """
    H, _ = cv.findHomography(GRID, initial)
    offsets = np.linspace(-0.43, 0.43, 75, dtype=np.float32)
    along = np.array([-0.36, -0.30, -0.24, 0.24, 0.30, 0.36], np.float32)
    tangent, normal = np.meshgrid(along, offsets, indexing="ij")
    measured = GRID.copy()
    for axis in (0, 1):
        profile = np.stack((normal, tangent) if axis == 0 else (tangent, normal), axis=-1)
        samples = GRID[:, None, None, :] + profile
        mapped = cv.perspectiveTransform(samples.reshape(-1, 1, 2), H)
        mapped = mapped.reshape(-1, len(offsets), 2)
        # All samples must come from the real sensor, including the outer cells.
        if (mapped.min() < 0 or mapped[..., 0].max() >= image.shape[1] - 1
                or mapped[..., 1].max() >= image.shape[0] - 1):
            return None
        values = cv.remap(image, mapped, None, cv.INTER_LINEAR).astype(np.float32)
        values = cv.GaussianBlur(values, (7, 1), 1.1)
        start, end = values[:, :5].mean(axis=1), values[:, -5:].mean(axis=1)
        crossing = (values - ((start + end) / 2)[:, None]) * np.sign(end - start)[:, None]
        valid = (crossing[:, :-1] <= 0) & (crossing[:, 1:] > 0)
        if np.any(abs(end - start) < 15) or not valid.any(axis=1).all():
            return None
        slopes = np.diff(crossing, axis=1)
        col = np.argmax(np.where(valid, slopes, -np.inf), axis=1)
        row = np.arange(len(col))
        frac = -crossing[row, col] / slopes[row, col]
        positions = (offsets[col] + (offsets[1] - offsets[0]) * frac).reshape(-1, 6)
        intercepts = []
        for side in (slice(0, 3), slice(3, 6)):
            design = np.column_stack((along[side], np.ones(3)))
            intercepts.append((positions[:, side] @ np.linalg.pinv(design).T)[:, 1])
        measured[:, axis] += (intercepts[0] + intercepts[1]) / 2
    return cv.perspectiveTransform(measured[:, None, :], H)


def corners(image):
    classic = cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE
    sector = cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_ACCURACY | cv.CALIB_CB_NORMALIZE_IMAGE
    for scale in (0.5, 0.33, 0.72, 1.0):
        small = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        ok, pts = cv.findChessboardCorners(small, BOARD, flags=classic)
        if not ok and scale < 1:
            ok, pts = cv.findChessboardCornersSB(small, BOARD, flags=sector)
        if not ok:
            continue
        # cv.resize uses the supplied scale for inverse pixel-center mapping.
        pts = (pts + 0.5) / scale - 0.5
        pts = cv.cornerSubPix(image, pts, (8, 8), (-1, -1), CRITERIA).reshape(-1, 1, 2)
        cells = pts.reshape(BOARD[1], BOARD[0], 2)
        centers = (cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]) / 4
        x, y = np.rint(centers).astype(int).transpose(2, 0, 1)
        parity = np.indices(x.shape).sum(axis=0) % 2
        # An 8 x 11 inner grid changes cell polarity on a 180-degree flip.
        # Canonicalizing by the image appearance preserves physical indexing
        # even when the two sensors are mounted with nearly opposite roll.
        if image[y, x][parity == 0].mean() > image[y, x][parity == 1].mean():
            pts = pts[::-1].copy()
        refined = opposing_edges(image, pts)
        if refined is not None:
            return refined, "opposing_edges"
        return pts, "cornerSubPix"
    return None, "missing"


def measure(pairs):
    size = None
    for pair in pairs:
        for side, path in zip(("left", "right"), pair.files):
            image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Unreadable BMP: {path}")
            if size is not None and size != image.shape[::-1]:
                raise ValueError(f"Image size changed in {path}")
            size = image.shape[::-1]
            pts, method = corners(image)
            pair.corners.append(pts)
            pair.stats[f"{side}_method"] = method
            if pts is not None:
                H, _ = cv.findHomography(GRID, pts)
                predicted = cv.perspectiveTransform(GRID[:, None, :], H).reshape(GRID.shape)
                residual = predicted - pts.reshape(GRID.shape)
                pair.stats[f"{side}_planar_rms_px"] = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        pair.quality = pair.complete and all(pair.stats[f"{side}_planar_rms_px"] < QUALITY_RMS
                                             for side in ("left", "right"))
    return size


def fit(train, size, scale, pose_train=None):
    board3d = np.column_stack((GRID, np.zeros(len(GRID), np.float32)))
    objects = [board3d] * len(train)
    observations = [[p.corners[i] for p in train] for i in (0, 1)]
    models = [cv.calibrateCamera(objects, obs, size, None, None, flags=cv.CALIB_FIX_K3)
              for obs in observations]
    left_rms, K1, D1 = models[0][:3]
    right_rms, K2, D2 = models[1][:3]
    pose_train = train if pose_train is None else pose_train
    pose_obs = [[p.corners[i] for p in pose_train] for i in (0, 1)]
    rms, K1, D1, K2, D2, R, T, E, F = cv.stereoCalibrate(
        [board3d] * len(pose_train), *pose_obs, K1, D1, K2, D2, size, flags=cv.CALIB_FIX_INTRINSIC)
    # The fit always uses one unit per square. Pure rescaling preserves K, D,
    # R and epipolar geometry, and scales camera translation and the essential matrix.
    T, E = T * scale, E * scale
    result = dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F)
    result.update(rectify_full_view(K1, D1, K2, D2, R, T, size))
    coverage = []
    for obs in observations:
        xy = np.concatenate(obs)
        coverage.append(cv.contourArea(cv.convexHull(xy)) / (size[0] * size[1]))
    return result, {"mono_rms_px": [left_rms, right_rms], "stereo_rms_px": rms,
                    "training_corner_hull_image_fraction": coverage}


def diagnostics(pair, model, square_size):
    raw, rect = [], []
    for i, pts in enumerate(pair.corners, 1):
        K, D = model[f"K{i}"], model[f"D{i}"]
        raw.append(cv.undistortPoints(pts, K, D, P=K)[:, 0])
        rect.append(cv.undistortPoints(pts, K, D, R=model[f"R{i}"], P=model[f"P{i}"])[:, 0])
    left, right = rect
    lh, rh = [np.column_stack((xy, np.ones(len(xy)))) for xy in raw]
    lines = lh @ model["F"].T
    epi = np.abs((lines * rh).sum(axis=1)) / np.linalg.norm(lines[:, :2], axis=1)
    inside = np.all((left >= 0) & (left < model["rectified_size"])
                    & (right >= 0) & (right < model["rectified_size"]), axis=1)
    disp = left[:, 0] - right[:, 0]
    points = cv.triangulatePoints(model["P1"], model["P2"], left.T, right.T)
    xyz = (points[:3] / points[3]).T.reshape(BOARD[1], BOARD[0], 3)
    edges = np.concatenate([np.linalg.norm(np.diff(xyz, axis=i), axis=2).ravel() for i in (0, 1)])
    # Triangulation uses both views. A separate cross-camera test estimates the
    # rigid board pose using only its left observation and predicts the right.
    board = square_size * np.column_stack((GRID, np.zeros(len(GRID), np.float32)))
    ok, bvec, bt = cv.solvePnP(board, pair.corners[0], model["K1"], model["D1"])
    if not ok:
        raise ValueError(f"Cannot measure held-board reprojection for {pair.key}")
    camera_xyz = (board @ cv.Rodrigues(bvec)[0].T + bt.ravel()) @ model["R"].T + model["T"].ravel()
    zero = np.zeros(3)
    predicted, _ = cv.projectPoints(camera_xyz, zero, zero, model["K2"], model["D2"])
    right_pred_error = np.linalg.norm(predicted.reshape(-1, 2) - pair.corners[1].reshape(-1, 2), axis=1)
    return {"right_epi_px": epi, "rect_abs_dy_px": abs(left[:, 1] - right[:, 1]),
            "both_inside": inside, "positive_disparity": disp > 0,
            "grid_edge_length": edges, "signed_square_length_error": edges - square_size,
            "left_pose_to_right_reprojection_px": right_pred_error,
            "abs_square_length_error_pct": 100 * np.abs(edges / square_size - 1)}


def summarize(groups):
    if not groups:
        return {"pairs": 0}
    summary = {"pairs": len(groups), "corners": sum(len(g["right_epi_px"]) for g in groups)}
    for k in groups[0]:
        values = np.concatenate([g[k] for g in groups])
        if values.dtype == bool:
            summary[f"{k}_count"] = int(values.sum())
        else:
            summary[f"{k}_median"], summary[f"{k}_p95"] = np.percentile(values, [50, 95]).tolist()
    return summary


def run(args):
    cv.setNumThreads(2)
    root, output = args.input.resolve(), args.output.resolve()
    if root == output or root in output.parents:
        raise ValueError("Choose an output directory outside the raw calibration image tree.")
    burst_pose = args.pose_source == "burst"
    pairs, inventory = image_pairs(root, args.holdout_pairs, args.pose_source)
    image_size = measure(pairs)
    train = [p for p in pairs if p.source == "snapshot" and p.quality]
    if len(train) < 6:
        raise ValueError(f"Only {len(train)} usable snapshot pairs for fitting.")
    pose_source = "burst_train" if burst_pose else "snapshot"
    pose_train = [p for p in pairs if p.source == pose_source and p.quality]
    if len(pose_train) < 6:
        raise ValueError(f"Only {len(pose_train)} usable {pose_source} pairs for pose fitting.")
    scale = args.square_mm if args.square_mm is not None else 1.0
    unit = "mm" if args.square_mm is not None else "board_square"
    model, fit_stats = fit(train, image_size, scale, pose_train)
    snapshot_reference = fit(train, image_size, scale)[0] if burst_pose else None
    reference_holds = []
    holds, selected = [], []
    for p in pairs:
        if p.complete:
            metrics = diagnostics(p, model, scale)
            p.stats.update({k: v for k, v in summarize([metrics]).items() if k not in ("pairs", "corners")})
            if p.source == "burst":
                holds.append(metrics)
                if p.quality:
                    selected.append(metrics)
                if snapshot_reference is not None:
                    reference_holds.append(diagnostics(p, snapshot_reference, scale))
    if not holds:
        raise ValueError("No complete burst pair for independent validation.")
    base = f"sustech_20261119_burst_pose_{unit}" if burst_pose else f"sustech_20261119_{unit}"
    sources = sorted({p.source for p in pairs})
    measured = {n: sum(p.source == n and p.complete for p in pairs) for n in sources}
    summary = {
        "dataset": "SUSTech 2026-11-19", "raw_calibration_dir": str(root),
        "opencv_version": cv.__version__, "left_ip": CAMERAS[0], "right_ip": CAMERAS[1],
        "image_size_width_height": list(image_size), "rectified_size_width_height": model["rectified_size"].tolist(),
        "inner_corners_width_height": list(BOARD), "length_unit": unit, "square_mm": args.square_mm,
        "geometry": "X_right = R @ X_left + T. P1/P2/Q reconstruct in the rectified left camera; apply R1.T to recover original left-camera coordinates.",
        "scale": "When the archive uses board_square, multiply reconstructed lengths and T by measured square pitch in mm to obtain mm. Rerun --square-mm to regenerate consistent T, E, P2, Q. Intrinsics and pixel errors do not depend on square pitch.",
        "pairing": "Snapshots joined by camera IP and capture second, burst by signed frame number within camera folders. Exposure synchronization is not established by these names.",
        "pose_source": args.pose_source, "intrinsics_source": "snapshot",
        "selection": "Intrinsics use quality-filtered snapshots, with K3 fixed at zero. Stereo fitting holds K and D fixed. Both complete inner grids must have raw-image planar homography RMS < 1 px to enter a fit. Quantiles pool corners or grid edges. The training corner hull is for intrinsic calibration.",
        "validation_scope": ("Late views of the same calibration burst; the pose fit uses the first 60% of frame numbers, followed by a 200-frame gap. The holdout excludes the prior 32 and 48 exploratory frame numbers."
                             if burst_pose else "Evenly spaced continuous-capture views held out from the snapshot pose fit."),
        "reprojection_definition": "Estimate rigid board pose at known pitch from left-image corners with solvePnP; project through the fitted stereo transform and compare to raw right-image corners. Grid edge lengths and signed errors use length_unit.",
        "inventory": inventory, "validation_sampled_pairs": sum(p.source == "burst" for p in pairs),
        "sampled_pairs": {n: sum(p.source == n for p in pairs) for n in sources},
        "complete_detected_pairs": measured, "training_pairs": len(pose_train),
        "intrinsics_training_pairs": len(train), "extrinsics_training_pairs": len(pose_train), **fit_stats,
        "baseline": float(np.linalg.norm(model["T"])), "holdout_all_complete": summarize(holds),
        "holdout_quality_filtered": summarize(selected),
    }
    if snapshot_reference is not None:
        summary["same_holdout_snapshot_pose_comparison"] = summarize(reference_holds)
    model.update(length_unit=np.array(unit), square_mm=np.array(args.square_mm if args.square_mm else np.nan),
                 board_inner_corners=np.array(BOARD), camera_left=np.array(CAMERAS[0]), camera_right=np.array(CAMERAS[1]))
    if unit == "mm":
        model.update(K_left=model["K1"], D_left=model["D1"],
                     K_right=model["K2"], D_right=model["D2"])
    # Relative filenames and ordered observations support a fit audit without
    # re-reading the BMPs. A missing view has a full row of NaNs.
    for i, name in enumerate(("left", "right")):
        model[f"{name}_files"] = np.array([str(p.files[i].relative_to(root)) for p in pairs])
        model[f"{name}_corners_px"] = np.array([p.corners[i].reshape(GRID.shape) if p.corners[i] is not None
                                               else np.full(GRID.shape, np.nan, np.float32) for p in pairs])
    model["pose_source"] = np.array(args.pose_source)
    model["sources"] = np.array([p.source for p in pairs])
    model["intrinsics_train_mask"] = np.array([p.source == "snapshot" and p.quality for p in pairs])
    model["extrinsics_train_mask"] = np.array([p.source == pose_source and p.quality for p in pairs])
    model["train_mask"] = model["extrinsics_train_mask"]
    model["validation_mask"] = np.array([p.source == "burst" for p in pairs])
    model["quality_mask"] = np.array([p.quality for p in pairs])
    records = [dict(source=p.source, key=p.key, fit=bool(model["train_mask"][i]),
                    fit_intrinsics=bool(model["intrinsics_train_mask"][i]),
                    fit_extrinsics=bool(model["extrinsics_train_mask"][i]), validation=bool(model["validation_mask"][i]), quality=p.quality,
                    left_file=str(p.files[0].relative_to(root)), right_file=str(p.files[1].relative_to(root)),
                    **p.stats) for i, p in enumerate(pairs)]
    fields = list(dict.fromkeys(k for r in records for k in r))
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        tmp = Path(staging)
        archive = tmp / (base + ".npz")
        views = tmp / (base + "_views.csv")
        report = tmp / (base + "_report.json")
        np.savez_compressed(archive, **model)
        with views.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        report.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        for path in (archive, views, report):
            path.replace(output / path.name)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw calibration directory containing photo-1, left-1 and right-2.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory separate from raw captures.")
    parser.add_argument("--square-mm", type=float, help="Measured square pitch in millimetres; omit for board-square units.")
    parser.add_argument("--pose-source", choices=("snapshot", "burst"), default="snapshot",
                        help="Use snapshot pairs, or only early burst pairs, to estimate stereo R and T with fixed snapshot intrinsics.")
    parser.add_argument("--holdout-pairs", type=int, default=48, help="Number of evenly spaced burst pairs to evaluate.")
    args = parser.parse_args()
    if args.square_mm is not None and (not np.isfinite(args.square_mm) or args.square_mm <= 0):
        parser.error("--square-mm must be finite and positive")
    if args.holdout_pairs < 1:
        parser.error("--holdout-pairs must be positive")
    run(args)
