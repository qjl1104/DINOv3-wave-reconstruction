"""One-to-one stereo association and metric triangulation of SUSTech marker runs."""
import argparse
import json
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

if __package__:
    from . import track_sustech_markers as tracking
else:
    import track_sustech_markers as tracking

CALIB, DATA, file_index = tracking.CALIB, tracking.DATA, tracking.file_index
OUTPUT = tracking.OUTPUT


@dataclass(frozen=True)
class Gates:
    layout_px: float = 24
    rect_dy_px: float = 3
    competitor_margin_px: float = 3
    reprojection_px: float = 2.5
    step_mm: float = 12
    min_frames: int = 30


def undistort(raw, camera, model, rectify=False):
    if len(raw) == 0:
        return np.empty((0, 2), dtype=float)
    K, D = model[f"K{camera}"], model[f"D{camera}"]
    rotation, P = (model[f"R{camera}"], model[f"P{camera}"]) if rectify else (None, K)
    return cv.undistortPoints(raw.reshape(-1, 1, 2), K, D, R=rotation, P=P).reshape(-1, 2)


def transform(H, xy):
    if len(xy) == 0:
        return np.empty((0, 2), dtype=float)
    return cv.perspectiveTransform(xy.reshape(-1, 1, 2), H).reshape(-1, 2)


def epipolar_lines(xy, F):
    lines = np.column_stack((xy, np.ones(len(xy)))) @ F.T
    return lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)


def triangulate(lu, ru, model):
    # lu and ru are undistorted pixel coordinates in the ORIGINAL camera views.
    P1 = model["K1"] @ np.column_stack((np.eye(3), np.zeros(3)))
    P2 = model["K2"] @ np.column_stack((model["R"], model["T"]))
    xh = cv.triangulatePoints(P1, P2, lu.T, ru.T)
    return (xh[:3] / xh[3]).T


def layout_blobs(path, camera, model):
    # Large central overlap: exclude rails and the far-field overhead reflection.
    # These blobs include both single disks and distinctive groups used ONLY for
    # layout registration. Published tracks come from the isolated disk detector.
    im = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f"Cannot read {path}")
    x0, x1 = (275, 1040) if camera == 1 else (340, 1100)
    region = im[230:1010, x0:x1]
    _, _, st, centers = cv.connectedComponentsWithStats(np.uint8(region > 110), connectivity=8)
    x, y, w, h, area = st[1:].T
    use = ((x > 0) & (y > 0) & (x + w < region.shape[1]) & (y + h < region.shape[0])
           & (area >= 70) & (np.minimum(w, h) >= 8) & (np.maximum(w, h) <= 52))
    return undistort(centers[1:][use] + [x0, 230], camera, model)


def layout_evidence(frames, files, model):
    fit_frames = [-100, -25, 50, 125, 200, 275, 350]
    check_frames = np.linspace(420, frames[-1], 12, dtype=int).tolist()
    samples = []
    records = []
    for f in fit_frames + check_frames:
        left, right = [layout_blobs(paths[f], side, model) for side, paths in enumerate(files, 1)]
        lines = epipolar_lines(left, model["F"])
        epi = np.abs(lines @ np.column_stack((right, np.ones(len(right)))).T)
        il, ir = np.where(epi < 3)
        if len(il) < 4:
            continue
        H, _ = cv.findHomography(left[il], right[ir], cv.RANSAC, 4, maxIters=10000, confidence=0.999)
        if H is None:
            continue
        d = cdist(transform(H, left), right)
        a, b = linear_sum_assignment(np.where(epi < 3, d, 1e6))
        ok = (epi[a, b] < 3) & (d[a, b] < 4)
        if ok.sum() < 6:
            continue
        a, b = a[ok], b[ok]
        samples.append((f, left[a], right[b]))
    training = [(a, b) for f, a, b in samples if f in fit_frames]
    if len(training) < 3:
        raise ValueError("Too few early frame layouts for independent registration.")
    a, b = [np.vstack(arr) for arr in zip(*training)]
    H, support = cv.findHomography(a, b, cv.RANSAC, 4, maxIters=10000, confidence=0.999)
    supported = support[:, 0].astype(bool)
    a, b = a[supported], b[supported]
    xyz = triangulate(a, b, model)
    center = xyz.mean(axis=0)
    # This fitted plane is exclusively for reporting what the admission band
    # measures in mm. No point is moved onto the plane for reconstruction.
    _, _, v = np.linalg.svd(xyz - center, full_matrices=False)
    normal = v[-1]
    if normal @ center > 0:
        normal = -normal
    for f, x, y in samples:
        error = np.linalg.norm(transform(H, x) - y, axis=1)
        for xy, uv, e in zip(x, y, error):
            records.append((f, "fit" if f in fit_frames else "holdout", *xy, *uv, e))
    evidence = pd.DataFrame(records, columns=["frame", "role", "left_u", "left_v", "right_u", "right_v", "layout_error_px"])
    if not (evidence.role == "holdout").any():
        raise ValueError("No independent late-frame layout validation.")
    widths = {}
    lines = epipolar_lines(a, model["F"])
    tangent = np.column_stack((lines[:, 1], -lines[:, 0]))
    for radius in (12, 24, 48):
        offsets = [abs((triangulate(a, b + sign * radius * tangent, model) - xyz) @ normal) for sign in (-1, 1)]
        widths[str(radius)] = np.percentile(np.concatenate(offsets), [5, 50, 95]).tolist()
    stats = {"fit_frames": fit_frames, "fit_anchors": int(len(xyz)), "holdout_frames": check_frames,
             "holdout_anchors": int((evidence.role == "holdout").sum()),
             "holdout_layout_error_px_p50_p95": np.percentile(evidence.loc[evidence.role == "holdout", "layout_error_px"], [50, 95]).tolist(),
             "H_left_undistorted_to_right_undistorted": H.tolist(),
             "reference_plane_normal_left": normal.tolist(), "reference_plane_reference_point_mm": center.tolist(),
             "normal_displacement_mm_at_layout_gate_p05_p50_p95": widths}
    return H, evidence, stats


def use_frozen_layout(path, model, local_evidence, local_stats):
    """Test independent target-run correspondences against an unmodified source H."""
    source_report = json.loads(path.read_text(encoding="utf8"))
    if source_report.get("calibration_sha256") and source_report["calibration_sha256"] != tracking.file_digest(model):
        raise ValueError("Frozen layout calibration content differs from target calibration")
    if Path(source_report["calibration"]).resolve() != model.resolve():
        raise ValueError("Frozen layout and current run must use the same calibration.")
    source = source_report["layout"]
    H = np.array(source["H_left_undistorted_to_right_undistorted"], dtype=float)
    evidence = local_evidence.rename(columns={"layout_error_px": "independent_target_fit_error_px"}).copy()
    uv = transform(H, evidence[["left_u", "left_v"]].to_numpy())
    evidence["layout_error_px"] = np.linalg.norm(uv - evidence[["right_u", "right_v"]].to_numpy(), axis=1)
    stats = {
        "frozen_source": str(path.resolve()),
        "frozen_source_sha256": tracking.file_digest(path),
        "H_left_undistorted_to_right_undistorted": H.tolist(),
        "reference_plane_normal_left": source["reference_plane_normal_left"],
        "reference_plane_reference_point_mm": source["reference_plane_reference_point_mm"],
        "source_normal_displacement_mm_at_layout_gate_p05_p50_p95": source["normal_displacement_mm_at_layout_gate_p05_p50_p95"],
        "target_layout_validation": "Target-run RANSAC correspondences and a local H were computed without the source H. All reported stereo tracks use the frozen source H; target estimates are for validation only.",
        "target_anchors": len(evidence), "target_frames": int(evidence.frame.nunique()),
        "target_frozen_layout_error_px_p50_p95_max": np.percentile(evidence.layout_error_px, [50, 95, 100]).tolist(),
        "target_inside_12px": int((evidence.layout_error_px <= 12).sum()),
        "independent_target_layout": local_stats,
    }
    return H, evidence, stats


class Tracks:
    def __init__(self, path, camera, model):
        with np.load(path, allow_pickle=False) as file:
            data = pd.DataFrame({k: file[k] for k in ("frame", "track_id", "x", "y", "area")})
        if data.duplicated(["frame", "track_id"]).any():
            raise ValueError(f"Duplicate frame in a camera track: {path}")
        data = data.sort_values(["frame", "track_id"]).reset_index(drop=True)
        self.frame = data.frame.to_numpy(dtype=int)
        self.id = data.track_id.to_numpy(dtype=int)
        self.area = data.area.to_numpy(dtype=float)
        self.unique_ids, self.code = np.unique(self.id, return_inverse=True)
        self.raw = data[["x", "y"]].to_numpy(dtype=np.float64)
        self.xy = undistort(self.raw, camera, model)
        self.rect = undistort(self.raw, camera, model, rectify=True)
        self.by_frame = data.groupby("frame", sort=False).indices


def alternatives(cost, axis):
    # Best and runner-up costs on each side, including the no-competitor case.
    if cost.shape[axis] == 1:
        return np.squeeze(cost, axis=axis), np.full(cost.shape[1 - axis], np.inf)
    top = np.partition(cost, 1, axis=axis)
    return np.take(top, 0, axis=axis), np.take(top, 1, axis=axis)


def associate(left, right, frames, H, gates, audit=False):
    projected = transform(H, left.xy)
    stages = defaultdict(list)
    kept = []
    for f in frames:
        li, ri = left.by_frame.get(f), right.by_frame.get(f)
        if li is None or ri is None:
            continue
        lateral = left.rect[li, 1, None] - right.rect[ri, 1][None, :]
        layout = cdist(projected[li], right.xy[ri])
        epi = abs(lateral) <= gates.rect_dy_px
        valid = epi & (layout <= gates.layout_px)
        if audit:
            pairs = left.code[li, None] * len(right.unique_ids) + right.code[ri][None, :]
            stages["co_visible"].append(pairs.ravel())
            stages["epipolar_pass"].append(pairs[epi])
            stages["layout_pass"].append(pairs[valid])
        if not valid.any():
            continue
        # A Hungarian pass allocates each observed centroid at most once.
        # A second independent check rejects forced or locally ambiguous allocations.
        cost = np.where(valid, np.hypot(layout, 2 * lateral), 1e6)
        a, b = linear_sum_assignment(cost)
        use = valid[a, b]
        a, b = a[use], b[use]
        best_l, alt_l = alternatives(cost, 1)
        best_r, alt_r = alternatives(cost, 0)
        score = cost[a, b]
        margin = np.minimum(alt_l[a], alt_r[b]) - score
        unique = ((score <= best_l[a] + 1e-8) & (score <= best_r[b] + 1e-8)
                  & (margin >= gates.competitor_margin_px))
        if audit:
            stages["assigned"].append(pairs[a, b])
            stages["unique_match"].append(pairs[a[unique], b[unique]])
        a, b = a[unique], b[unique]
        if len(a):
            kept.append(np.column_stack((li[a], ri[b], lateral[a, b], layout[a, b])))
    matches = np.concatenate(kept) if kept else np.empty((0, 4), dtype=float)
    if not audit:
        return matches, None
    columns = {}
    for stage in ("co_visible", "epipolar_pass", "layout_pass", "assigned", "unique_match"):
        chunks = stages[stage]
        keys, counts = np.unique(np.concatenate(chunks) if chunks else np.array([], dtype=int), return_counts=True)
        columns[stage] = pd.Series(counts, index=keys)
    table = pd.DataFrame(columns).fillna(0).astype(int)
    keys = table.index.to_numpy(dtype=int)
    stride = max(len(right.unique_ids), 1)
    table["left_track_id"] = left.unique_ids[keys // stride]
    table["right_track_id"] = right.unique_ids[keys % stride]
    return matches, table


def segments(left, right, matches, model, gates):
    li, ri = matches[:, 0].astype(int), matches[:, 1].astype(int)
    xyz = triangulate(left.xy[li], right.xy[ri], model) if len(li) else np.empty((0, 3))
    xr = xyz @ model["R"].T + model["T"].ravel()
    reproject = []
    for c, positions, pixels in ((1, xyz, left.raw[li]), (2, xr, right.raw[ri])):
        if len(positions):
            projected = cv.projectPoints(positions, np.zeros(3), np.zeros(3), model[f"K{c}"], model[f"D{c}"])[0]
            reproject.append(np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1))
        else:
            reproject.append(np.empty(0))
    points = pd.DataFrame({"frame": left.frame[li], "left_track_id": left.id[li], "right_track_id": right.id[ri],
                           "x_mm": xyz[:, 0], "y_mm": xyz[:, 1], "z_mm": xyz[:, 2],
                           "left_x_px": left.raw[li, 0], "left_y_px": left.raw[li, 1],
                           "right_x_px": right.raw[ri, 0], "right_y_px": right.raw[ri, 1],
                           "left_area_px2": left.area[li], "right_area_px2": right.area[ri], "rect_dy_px": matches[:, 2],
                           "disparity_px": left.rect[li, 0] - right.rect[ri, 0], "layout_error_px": matches[:, 3],
                           "left_reprojection_px": reproject[0], "right_reprojection_px": reproject[1]})
    depth = (xyz[:, 2] > 0) & (xr[:, 2] > 0) & (points.disparity_px > 0)
    reproj = (reproject[0] <= gates.reprojection_px) & (reproject[1] <= gates.reprojection_px)
    rejection = {"assigned_unique_points": len(points), "invalid_depth": int((~depth).sum()),
                 "reprojection_reject": int((depth & ~reproj).sum())}
    points = points.loc[depth & reproj].sort_values(["left_track_id", "right_track_id", "frame"]).reset_index(drop=True)
    ids = points[["left_track_id", "right_track_id"]].to_numpy()
    adjacent = ((np.diff(ids, axis=0) == 0).all(axis=1) & (np.diff(points.frame) == 1))
    steps = np.linalg.norm(np.diff(points[["x_mm", "y_mm", "z_mm"]].to_numpy(), axis=0), axis=1)
    jump = steps > gates.step_mm
    rejection["jump_splits"] = int((adjacent & jump).sum())
    new = np.r_[True, ~adjacent | jump][:len(points)]
    points["candidate_id"] = np.cumsum(new)
    points["step_mm"] = np.where(new, 0, np.r_[0, steps][:len(points)])
    stats = points.groupby("candidate_id").agg(left_track_id=("left_track_id", "first"), right_track_id=("right_track_id", "first"),
                frame_start=("frame", "first"), frame_end=("frame", "last"), n=("frame", "count"),
                layout_median_px=("layout_error_px", "median"), layout_max_px=("layout_error_px", "max"),
                max_step_mm=("step_mm", "max"), median_camera_z_mm=("z_mm", "median"))
    ok = stats.n >= gates.min_frames
    stats["disposition"] = np.where(ok, "accepted", "too_short")
    stats["segment_id"] = pd.array(np.where(ok, np.cumsum(ok), np.nan), dtype="Int64")
    rejection.update(candidate_segments=len(stats), short_segments=int((~ok).sum()), short_points=int(stats.loc[~ok, "n"].sum()))
    selected = points[points.candidate_id.isin(stats.index[ok])].copy()
    selected.insert(0, "segment_id", selected.candidate_id.map(stats.segment_id).astype(int))
    return selected, stats, rejection


def by_pair_and_summary(points, ranges, frames, reject):
    counts = points.groupby("frame").size().reindex(frames, fill_value=0)
    accepted = ranges[ranges.disposition == "accepted"]
    summary = dict(**reject, reliable_segments=int(len(accepted)), reliable_points=len(points),
                covered_frames=int((counts > 0).sum()), common_frames=len(frames), empty_frames=int((counts == 0).sum()),
                points_per_frame_min_p50_max=np.percentile(counts, [0, 50, 100]).tolist(),
                reliable_distinct_left_tracks=int(accepted.left_track_id.nunique()),
                reliable_distinct_right_tracks=int(accepted.right_track_id.nunique()),
                duration_frames_p50_max=np.percentile(accepted.n, [50, 100]).tolist() if len(accepted) else [],
                abs_rect_dy_p50_p95=np.percentile(abs(points.rect_dy_px), [50, 95]).tolist() if len(points) else [],
                layout_error_p50_p95_max=np.percentile(points.layout_error_px, [50, 95, 100]).tolist() if len(points) else [])
    return counts, summary


def height_gate_check(points, H, model, normal, band):
    """Post-fit projection check. No wave height or frequency enters association."""
    xyz = points[["x_mm", "y_mm", "z_mm"]].to_numpy()
    result = {}
    if len(xyz) == 0:
        return {"tested": 0}
    for distance in (-22, -11, 0, 11, 22):
        translated = xyz + distance * normal
        right = translated @ model["R"].T + model["T"].ravel()
        uv = []
        for i, camera_xyz in enumerate((translated, right), 1):
            homogeneous = camera_xyz @ model[f"K{i}"].T
            uv.append(homogeneous[:, :2] / homogeneous[:, 2:3])
        error = np.linalg.norm(transform(H, uv[0]) - uv[1], axis=1)
        result[str(distance)] = {"layout_error_px_p50_p95_max": np.percentile(error, [50, 95, 100]).tolist(),
                                 "inside_layout_band": int((error <= band).sum()), "tested": len(xyz)}
    return result


def validated_tracks(directory, raw, calib, indexes, frames, model, allow_legacy=False):
    tracking.validate_directory(directory, raw, calib)
    sides, sizes, provenance = [], set(), {}
    for i, (side, index) in enumerate(indexes.items(), 1):
        manifest = directory / f"{side}_tracking_summary.json"
        info = json.loads(manifest.read_text(encoding="utf8"))
        path = directory / f"{side}_tracks.npz"
        expected = dict(frames=len(frames), first=int(frames[0]), last=int(frames[-1]),
                        input_frame_count=index[1]["frameCount"])
        if any(info.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Frame metadata mismatch: {manifest}")
        sizes.add(info.get("size_reference_mm", 20))  # original 2026-11-19 detector
        signed = {"input_sha256", "tracks_sha256", "calibration_sha256", "side"}
        legacy = signed.isdisjoint(info)
        if legacy and not allow_legacy:
            raise ValueError(f"Unsigned legacy tracks in {manifest}. Re-track or explicitly use --allow-legacy-tracks.")
        actual = dict(side=side, tracks_sha256=tracking.file_digest(path),
                      calibration_sha256=tracking.file_digest(calib),
                      input_sha256=tracking.input_digest(index, frames))
        if not legacy and any(info.get(k) != v for k, v in actual.items()):
            raise ValueError(f"Track, calibration or input signature mismatch: {manifest}")
        if legacy:
            print(f"WARNING: unsigned legacy {side} tracks, original source binding unverified.")
        tracks = Tracks(path, i, model)
        if (len(tracks.frame) != info["observations"] or len(tracks.unique_ids) != info["tracks"]
                or not np.isin(tracks.frame, frames).all()):
            raise ValueError(f"Track counts or signed frame IDs disagree with {manifest}")
        provenance[side] = dict(actual, source_verified=not legacy)
        sides.append(tracks)
    if len(sizes) != 1:
        raise ValueError("Different detector diameters for left and right")
    return sides, sizes.pop(), provenance


def validate_layout_output(directory, frozen_layout):
    """Preserve an existing run's choice of independent or frozen geometry."""
    report = directory / "stereo_summary.json"
    if not report.exists():
        return
    previous = json.loads(report.read_text(encoding="utf8"))["layout"]
    old = previous.get("frozen_source")
    if ((Path(old).resolve() if old else None) != (frozen_layout.resolve() if frozen_layout else None)
            or (previous.get("frozen_source_sha256")
                and previous["frozen_source_sha256"] != tracking.file_digest(frozen_layout))):
        raise ValueError("Layout source changed. Use the original --frozen-layout or a separate --output.")


def run(args):
    cv.setNumThreads(2)
    cv.setRNGSeed(1119)
    calibration_hash = tracking.file_digest(args.calibration)
    with np.load(args.calibration, allow_pickle=False) as file:
        if str(file["length_unit"]) != "mm" or str(file["pose_source"]) != "burst":
            raise ValueError("Supply the metric SUSTech burst-pose calibration.")
        model = {key: file[key] for key in "K1 D1 K2 D2 R T R1 R2 P1 P2 F".split()}
    f_left, meta_left = file_index(args.raw, "left")
    f_right, meta_right = file_index(args.raw, "right")
    frames = np.array(sorted(f_left.keys() & f_right.keys()))
    if not len(frames):
        raise ValueError("No shared acquisition frames")
    for m in (meta_left, meta_right):
        if m["acquisitionPeriodNs"] != 20000000:
            raise ValueError("This tuning expects 50 Hz recordings.")
    args.output = args.output or tracking.default_output(args.raw)
    track_dir = args.tracks if args.tracks is not None else args.output
    tracking.validate_directory(args.output, args.raw, args.calibration)
    validate_layout_output(args.output, args.frozen_layout)
    indexes = {"left": (f_left, meta_left), "right": (f_right, meta_right)}
    (left, right), diameter, provenance = validated_tracks(
        track_dir, args.raw, args.calibration, indexes, frames, model, getattr(args, "allow_legacy_tracks", False))
    signatures = {side: provenance[side]["input_sha256"] for side in indexes}
    tracking.validate_directory(args.output, args.raw, args.calibration, diameter, signatures)
    for side in indexes:
        previous = args.output / f"{side}_tracks.npz"
        if previous.exists() and tracking.file_digest(previous) != provenance[side]["tracks_sha256"]:
            raise ValueError(f"Output already contains different {side} tracks. Use a separate --output.")
    H, evidence, layout_stats = layout_evidence(frames, (f_left, f_right), model)
    if args.frozen_layout is not None:
        H, evidence, layout_stats = use_frozen_layout(args.frozen_layout, args.calibration, evidence, layout_stats)
    standard = Gates()
    configs = {"main": standard, "layout12": replace(standard, layout_px=12), "layout48": replace(standard, layout_px=48),
               "strict": Gates(12, 1.8, 5, 1.5, 6, 60), "relaxed": Gates(48, 5, 2, 4, 20, 15)}
    summary = {"dataset": str(args.raw.resolve()), "calibration": str(args.calibration.resolve()),
               "tracks": str(track_dir.resolve()),
                "provenance": provenance, "size_reference_mm": diameter,
                "calibration_sha256": calibration_hash,
               "fps": 50, "frame_first": int(frames[0]), "frame_last": int(frames[-1]), "layout": layout_stats,
               "coordinate_system": "Original left camera, mm. X right, Y down, Z forward. Triangulation uses the two observed undistorted centroids. No plane constraint or height normalization.",
               "association": "Each common signed acquisition: epipolar gate in the rectified view; homography envelope in original undistorted right pixels; Hungarian allocation with hypot(layout,2*dy); mutual first choice and minimum margin on both sides. No interpolated detections. Split at frame gaps, ID changes or large 3D steps. Segment counts are not physical disk counts.",
               "sensitivity": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        staging = Path(temp)
        evidence.to_csv(staging / "stereo_layout_evidence.csv", index=False, float_format="%.5f")
        main_ids = None
        for k, g in configs.items():
            matches, audit = associate(left, right, frames, H, g, audit=(k == "main"))
            points, ranges, rejects = segments(left, right, matches, model, g)
            frame_counts, metrics = by_pair_and_summary(points, ranges, frames, rejects)
            ids = pd.MultiIndex.from_frame(points[["frame", "left_track_id", "right_track_id"]])
            if main_ids is None:
                main_ids = ids
            metrics["same_as_main_observations"] = int(len(ids.intersection(main_ids)))
            summary["sensitivity"][k] = {"gates": asdict(g), **metrics}
            if k == "main":
                if any(points.duplicated(["frame", side + "_track_id"]).any() for side in ("left", "right")):
                    raise ValueError("Duplicate assignment within a signed frame.")
                summary["normal_translation_check_mm_after_selection"] = height_gate_check(
                    points, H, model, np.array(layout_stats["reference_plane_normal_left"]), g.layout_px)
                points.to_csv(staging / "reliable_points.csv", index=False, float_format="%.6f")
                ranges.to_csv(staging / "stereo_segment_audit.csv", index=True, float_format="%.6f")
                count_by_pair = points.groupby(["left_track_id", "right_track_id"]).size()
                audit = audit.set_index(["left_track_id", "right_track_id"])
                audit["reliable_points"] = count_by_pair.reindex(audit.index, fill_value=0)
                audit.to_csv(staging / "stereo_pair_audit.csv")
                summary["all_candidate_stages"] = {col: int(audit[col].sum()) for col in audit.columns}
                frame_counts.rename("reliable_points").rename_axis("frame").to_csv(staging / "stereo_frame_coverage.csv")
            print(k, "segments", metrics["reliable_segments"], "points", metrics["reliable_points"], flush=True)
        (staging / "stereo_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
        with tracking.writer_lock(args.output):
            tracking.verify_inputs(args.raw, args.calibration, calibration_hash, signatures)
            tracking.validate_directory(args.output, args.raw, args.calibration, diameter, signatures)
            validate_layout_output(args.output, args.frozen_layout)
            if args.frozen_layout and tracking.file_digest(args.frozen_layout) != layout_stats["frozen_source_sha256"]:
                raise ValueError("Frozen layout changed during reconstruction")
            for side in indexes:
                source = track_dir / f"{side}_tracks.npz"
                if tracking.file_digest(source) != provenance[side]["tracks_sha256"]:
                    raise ValueError(f"Tracks changed during processing: {source}")
            for path in sorted(staging.iterdir()):
                path.replace(args.output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DATA)
    parser.add_argument("--calibration", type=Path, default=CALIB)
    parser.add_argument("--frozen-layout", type=Path, help="Use unmodified H from this source stereo_summary.json; independently validate on the target run.")
    parser.add_argument("--tracks", type=Path, help="Directory containing the two calibrated 2D track archives, if different from output.")
    parser.add_argument("--output", type=Path, help="Defaults to the matching 11/19 acquisition directory.")
    parser.add_argument("--allow-legacy-tracks", action="store_true",
                        help="Allow unsigned historical summaries after source, frame and count checks.")
    run(parser.parse_args())
