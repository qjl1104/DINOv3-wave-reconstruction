"""Detect and track isolated disks in the 2026-11-19 SUSTech stereo runs.

Inputs are the original monochrome BMPs and their vendor JSON sidecars. Pixel
measurements are made before rectification. Every exported row is an observed
centroid and carries the acquisition frameNO (including negative pretrigger
indices). The two raw cameras have independent track IDs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import time

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .archive_pairs import writer_lock
    from .frame_identity import frame_hashes
else:
    from archive_pairs import writer_lock
    from frame_identity import frame_hashes


DATA = Path("D:/Research/data/SUSTech/test-1b-1119")
CALIB = Path(
    "D:/Research/data/SUSTech_calibration_20261119/sustech_20261119_burst_pose_mm.npz"
)
OUTPUT = Path("D:/Research/data/SUSTech_20mm_reconstruction_20261119")
RUNS = {
    20: (DATA, OUTPUT),
    10: (DATA.parent / "test-1-1119", OUTPUT.with_name("SUSTech_10mm_reconstruction_20261119")),
}
FOLDERS = {"left": "left-1", "right": "right-2"}
# In the original 1280 x 1024 images the rails run diagonally. Move the
# centre acceptance limits inward by about one disk from the inner rail.
# Keep the right view's overhead rectangular reflection: real disks cross it.
WATER = {
    "left": [(324, 18), (1002, 18), (1076, 1008), (262, 1008)],
    "right": [(355, 18), (1040, 18), (1101, 1008), (295, 1008)],
}
CHECK = {-120, 0, 500, 1100, 1700, 2190}
COLUMNS = (
    "frame",
    "track_id",
    "x",
    "y",
    "area",
    "contrast",
    "major",
    "minor",
    "solidity",
    "peak",
    "saturated_fraction",
    "gap",
    "step",
    "appearance_ncc",
)
OPEN_KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))
MAX_GAP = 4  # missing acquisitions, not total interval


def file_index(root, side):
    sidecars = list((root / FOLDERS[side]).rglob("*.bmp.json"))
    if len(sidecars) != 1:
        raise ValueError(f"Expected one vendor JSON for {side}, got {sidecars}")
    metadata = json.loads(sidecars[0].read_text(encoding="utf8"))
    entries = metadata["frameInfoArray"]
    paths = {
        int(row["frameNO"]): sidecars[0].parent / row["frameFileName"]
        for row in entries
    }
    if len(paths) != len(entries):
        raise ValueError(f"Duplicate frameNO in {sidecars[0]}")
    return paths, metadata["recordInfo"]


def default_output(raw, diameter=None):
    for size, (source, dest) in RUNS.items():
        if raw.resolve() == source.resolve() and diameter in (None, size):
            return dest
    raise ValueError("Supply a separate --output for this acquisition or detector size.")


def validate_directory(directory, raw, calib, diameter=None, signatures=None):
    """Check every existing owner before opening any destination for writing."""
    for size, (source, dest) in RUNS.items():
        if directory.resolve() == dest.resolve() and (
            raw.resolve() != source.resolve() or diameter not in (None, size)
            or calib.resolve() != CALIB.resolve()
        ):
            raise ValueError(f"Reserved {size} mm output directory: {directory}")
    sizes = set()
    for name, key, artifacts in [
        ("stereo_summary.json", "dataset", ("reliable_points.csv", "stereo_pair_audit.csv",
         "stereo_frame_coverage.csv", "stereo_segment_audit.csv", "stereo_layout_evidence.csv")),
        *((f"{s}_tracking_summary.json", "data", (f"{s}_tracks.npz",)) for s in FOLDERS),
    ]:
        path = directory / name
        if not path.exists():
            for artifact in artifacts:
                if (directory / artifact).exists():
                    raise ValueError(f"Unidentified output {artifact}, missing {path}")
            continue
        entry = json.loads(path.read_text(encoding="utf8"))
        if (Path(entry[key]).resolve() != raw.resolve()
                or Path(entry["calibration"]).resolve() != calib.resolve()):
            raise ValueError(f"Acquisition or calibration mismatch in {path}")
        if entry.get("calibration_sha256") and entry["calibration_sha256"] != file_digest(calib):
            raise ValueError(f"Calibration content changed since {path}")
        if signatures is not None:
            sources = (entry.get("provenance", {}) if key == "dataset"
                       else {name.split("_")[0]: entry})
            for side, source in sources.items():
                if source.get("input_sha256", signatures[side]) != signatures[side]:
                    raise ValueError(f"Raw images changed since {path}. Use a new --output.")
        if entry.get("size_reference_mm") is not None:
            sizes.add(entry["size_reference_mm"])
    if diameter is not None:
        sizes.add(diameter)
    if len(sizes) > 1:
        raise ValueError(f"Conflicting marker diameters in {directory}")


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_digest(index, frames):
    paths, meta = index
    ids = [int(f) for f in frames]
    hashes = frame_hashes(paths[f] for f in ids)
    signed = [meta, list(zip(ids, hashes))]
    return hashlib.sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest()


def verify_inputs(raw, calib, calibration_sha256, expected):
    """Re-read both vendor manifests just before publishing a long-running job."""
    indexes = {s: file_index(raw, s) for s in FOLDERS}
    frames = sorted(indexes["left"][0].keys() & indexes["right"][0].keys())
    if (file_digest(calib) != calibration_sha256
            or any(input_digest(indexes[s], frames) != expected[s] for s in FOLDERS)):
        raise ValueError("Calibration or acquisition changed during processing")


@dataclass
class Spot:
    xy: np.ndarray
    area: float
    contrast: float
    major: float
    minor: float
    solidity: float
    peak: float
    saturated_fraction: float
    template: np.ndarray


@dataclass
class Track:
    ident: int
    frame: int
    spot: Spot
    velocity: np.ndarray


def water_bbox(side, width=1280, height=1024):
    """Padded crop used to estimate the local background on the raw sensor."""
    poly = np.asarray(WATER[side], dtype=np.int32)
    x, y = np.maximum(poly.min(axis=0) - 22, 0)
    stop_x, stop_y = np.minimum(poly.max(axis=0) + 24, [width, height])
    return int(x), int(y), int(stop_x - x), int(stop_y - y)


def masked_background(raw, box):
    x, y, w, h = box
    patch = raw[y : y + h, x : x + w]
    # Grayscale opening at quarter scale rejects isolated disks at 4–8 small
    # pixels in diameter. Linear upsampling recovers the smooth local baseline.
    small = cv.resize(patch, ((w + 3) // 4, (h + 3) // 4), interpolation=cv.INTER_AREA)
    low = cv.morphologyEx(small, cv.MORPH_OPEN, OPEN_KERNEL)
    return cv.resize(low, (w, h), interpolation=cv.INTER_LINEAR)


def detect(raw, poly, mask, bbox, diameter_scale=1.0):
    ox, oy, bw, bh = bbox
    patch = raw[oy : oy + bh, ox : ox + bw]
    bg = masked_background(raw, bbox)
    excess = cv.subtract(patch, bg)
    coarse = ((excess >= 22) & (patch >= 46) & mask).astype(np.uint8)
    n, labels, stats, _ = cv.connectedComponentsWithStats(coarse, connectivity=8)
    spots, rejected = [], []
    area_scale = diameter_scale**2
    # Same 16x16 descriptor on a patch spanning the same number of disks.
    patch_width = 2 * round(19 * diameter_scale) + 1
    for lab in range(1, n):
        x, y, w, h, npx = stats[lab]
        if npx < 32 * area_scale:
            continue
        xy0 = (int(ox + x + w // 2), int(oy + y + h // 2))
        reference20 = 13 + 0.013 * xy0[1]
        nominal = diameter_scale * reference20
        if (
            min(w, h) < 5 * diameter_scale
            or max(w, h) > 2.2 * nominal
            or npx > 2.5 * nominal**2
        ):
            rejected.append((xy0, "size"))
            continue
        if cv.pointPolygonTest(poly, xy0, True) < 0.5 * reference20:
            rejected.append((xy0, "edge"))
            continue
        component = labels[y : y + h, x : x + w] == lab
        raw_region = patch[y : y + h, x : x + w]
        diff = excess[y : y + h, x : x + w]
        peak = float(np.max(diff[component]))
        # A single high-contrast contour per coarse component keeps glued disks
        # together for rejection; this stage never creates daughter detections.
        core = (component & (diff >= max(23, 0.43 * peak))).astype(np.uint8)
        contours, _ = cv.findContours(core, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv.contourArea, reverse=True)
        if not contours or (
            len(contours) > 1 and cv.contourArea(contours[1]) > 9 * area_scale
        ):
            rejected.append((xy0, "split"))
            continue
        outline = contours[0]
        parea = cv.contourArea(outline)
        hullarea = cv.contourArea(cv.convexHull(outline))
        if parea < 15 * area_scale or hullarea < 1:
            rejected.append((xy0, "small"))
            continue
        silhouette = np.zeros_like(core)
        cv.drawContours(silhouette, [outline], -1, 1, cv.FILLED)
        m = cv.moments(silhouette, binaryImage=True)
        area = m["m00"]
        center = np.array([ox + x + m["m10"] / area, oy + y + m["m01"] / area])
        cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / area
        minor, major = 4 * np.sqrt(np.maximum(0, np.linalg.eigvalsh(cov)))
        solidity = parea / hullarea
        # The nominal diameter varies with image y under perspective. A broad
        # lower range permits dim/foreshortened disks; upper size plus contour
        # compactness rejects aligned touching disks and irregular reflections.
        if not (
            0.48 * nominal <= minor
            and 0.60 * nominal <= major <= 1.37 * nominal
            and minor / major >= 0.63
            and solidity >= 0.89
            and peak >= 35
        ):
            rejected.append((xy0, "shape"))
            continue
        crop = cv.getRectSubPix(
            raw, (patch_width, patch_width), tuple(center.astype(float))
        )
        template = (
            cv.resize(crop, (16, 16), interpolation=cv.INTER_AREA)
            .astype(np.float32)
            .ravel()
        )
        template -= template.mean()
        template /= max(np.linalg.norm(template), 1.0e-6)
        sat = np.count_nonzero((raw_region == 255) & (silhouette > 0)) / area
        spots.append(
            Spot(
                center,
                area,
                peak,
                major,
                minor,
                solidity,
                float(raw_region[component].max()),
                sat,
                template,
            )
        )
    return spots, rejected


def link(frame, active, spots):
    tracks = [t for t in active.values() if frame - t.frame <= MAX_GAP + 1]
    if not tracks or not spots:
        return [], tracks
    costs = np.full((len(tracks), len(spots)), 1.0e5)
    correlations = {}
    centers = np.stack([s.xy for s in spots])
    for i, t in enumerate(tracks):
        dt = frame - t.frame
        predicted = t.spot.xy + t.velocity * dt
        distances = np.linalg.norm(centers - predicted, axis=1)
        # Immediate observations have a tight gate; short re-acquisition also
        # requires similar brightness structure and plausible size evolution.
        gate = min(16, 8 + 2 * (dt - 1))
        for j in np.flatnonzero(distances <= gate):
            s = spots[j]
            if np.linalg.norm(s.xy - t.spot.xy) / dt > 9.0:
                continue
            area_change = abs(np.log(s.area / t.spot.area))
            ncc = float(t.spot.template @ s.template)
            if area_change > 0.65 or ncc < (0.60 if dt > 1 else 0.36):
                continue
            costs[i, j] = (
                distances[j] / gate
                + 0.30 * area_change
                + 0.35 * (1 - ncc)
                + 0.08 * (dt - 1)
            )
            correlations[i, j] = ncc
    ii, jj = linear_sum_assignment(costs)
    result = []
    for i, j in zip(ii, jj):
        if costs[i, j] >= 1.0e4:
            continue
        t = tracks[i]
        if frame - t.frame > 1:
            # Never bridge an ambiguous contact or cross to a competing disk.
            if (
                np.count_nonzero(costs[i] < costs[i, j] + 0.24) > 1
                or np.count_nonzero(costs[:, j] < costs[i, j] + 0.24) > 1
            ):
                continue
        result.append((t, int(j), correlations[i, j]))
    return result, tracks


def review_image(raw, poly, det_ids, rejected, frame, side):
    view = cv.cvtColor(raw, cv.COLOR_GRAY2BGR)
    cv.polylines(view, [poly], True, (30, 180, 220), 2)
    for (x, y), why in rejected:
        if why in {"shape", "split", "size"}:
            cv.drawMarker(
                view, (int(x), int(y)), (25, 70, 200), cv.MARKER_TILTED_CROSS, 8, 1
            )
    for s, ident in det_ids:
        xy = tuple(np.rint(s.xy).astype(int))
        cv.circle(view, xy, round(0.6 * s.major) + 2, (100, 240, 60), 2)
        cv.putText(
            view,
            str(ident),
            (xy[0] + 10, xy[1] - 5),
            cv.FONT_HERSHEY_SIMPLEX,
            0.42,
            (110, 245, 90),
            1,
            cv.LINE_AA,
        )
    cv.putText(
        view,
        f"{side}  frame {frame}    isolated: {len(det_ids)}",
        (24, 39),
        cv.FONT_HERSHEY_SIMPLEX,
        0.85,
        (235, 235, 235),
        2,
        cv.LINE_AA,
    )
    return view


def process_side(
    side,
    frame_ids,
    paths,
    calib,
    output,
    write_files=True,
    diameter_scale=1.0,
    check_frames=CHECK,
):
    whole_poly = np.array(WATER[side], dtype=np.int32)
    bbox = water_bbox(side)
    x, y, bw, bh = bbox
    mask = np.zeros((bh, bw), np.uint8)
    cv.fillConvexPoly(mask, whole_poly - [x, y], 1)
    mask = mask.astype(bool)
    rows = []
    active = {}
    next_id = 0
    reasons = Counter()
    counts = []
    started = time.perf_counter()
    for k, frame in enumerate(frame_ids):
        raw = cv.imread(str(paths[frame]), cv.IMREAD_GRAYSCALE)
        if raw is None or raw.shape != (1024, 1280):
            raise ValueError(f"Invalid BMP for {side}/{frame}: {paths[frame]}")
        spots, rejected = detect(raw, whole_poly, mask, bbox, diameter_scale)
        reasons.update(reason for _, reason in rejected)
        matched, keep = link(frame, active, spots)
        active = {t.ident: t for t in keep}
        assigned = {}
        gaps = {}
        steps = {}
        scores = {}
        for t, j, ncc in matched:
            dt = frame - t.frame
            v = (spots[j].xy - t.spot.xy) / dt
            t.velocity = 0.55 * v + 0.45 * t.velocity
            t.frame = frame
            t.spot = spots[j]
            assigned[j] = t.ident
            gaps[j] = dt - 1
            steps[j] = float(np.linalg.norm(v))
            scores[j] = ncc
        for j, s in enumerate(spots):
            if j not in assigned:
                active[next_id] = Track(next_id, frame, s, np.zeros(2))
                assigned[j] = next_id
                next_id += 1
            rows.append(
                (
                    frame,
                    assigned[j],
                    *s.xy,
                    s.area,
                    s.contrast,
                    s.major,
                    s.minor,
                    s.solidity,
                    s.peak,
                    s.saturated_fraction,
                    gaps.get(j, 0),
                    steps.get(j, np.nan),
                    scores.get(j, np.nan),
                )
            )
        counts.append(len(spots))
        if write_files and frame in check_frames:
            view = review_image(
                raw,
                whole_poly,
                [(s, assigned[j]) for j, s in enumerate(spots)],
                rejected,
                frame,
                side,
            )
            cv.imencode(".jpg", view, [cv.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
                output / f"{side}_frame_{frame:+05d}.jpg"
            )
        if (k + 1) % 400 == 0:
            print(
                f"{side}: {k+1}/{len(frame_ids)} ({time.perf_counter()-started:.1f} s)",
                flush=True,
            )
    values = np.asarray(rows, dtype=np.float64)
    if not len(values):
        raise RuntimeError("No detected disks")
    payload = {
        name: values[:, i].astype(
            np.int32 if name in ("track_id", "frame", "gap") else np.float32
        )
        for i, name in enumerate(COLUMNS)
    }
    idx = 1 if side == "left" else 2
    rect = cv.undistortPoints(
        values[:, 2:4].reshape(-1, 1, 2),
        calib[f"K{idx}"],
        calib[f"D{idx}"],
        R=calib[f"R{idx}"],
        P=calib[f"P{idx}"],
    ).reshape(-1, 2)
    payload.update(
        rect_x=rect[:, 0].astype(np.float32), rect_y=rect[:, 1].astype(np.float32)
    )
    if write_files:
        dest = output / f"{side}_tracks.npz"
        tmp = output / f"{side}_tracks.partial.npz"
        np.savez_compressed(tmp, **payload)
        tmp.replace(dest)
    lengths = np.bincount(payload["track_id"])
    summary = dict(
        frames=len(frame_ids),
        first=int(frame_ids[0]),
        last=int(frame_ids[-1]),
        observations=len(rows),
        tracks=len(lengths),
        min_med_max_detections=np.percentile(counts, [0, 50, 100]).tolist(),
        observations_per_track_quantiles=np.percentile(
            lengths, [0, 50, 90, 99, 100]
        ).tolist(),
        tracks_at_least={str(t): int(np.sum(lengths >= t)) for t in (10, 30, 100, 500)},
        unobserved_frames_bridged=int(np.sum(payload["gap"])),
        max_gap=int(payload["gap"].max()),
        rejection_counts=dict(reasons),
        roi_polygon=WATER[side],
        duration_seconds=round(time.perf_counter() - started, 1),
    )
    print(side, json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Input run (default chosen by disk diameter)."
    )
    parser.add_argument("--calib", type=Path, default=CALIB)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory (default chosen by disk diameter).",
    )
    parser.add_argument(
        "--diameter-mm",
        type=int,
        choices=(10, 20),
        default=20,
        help="Disk diameter used by size gates and appearance patch; default preserves the 20 mm detector.",
    )
    parser.add_argument("--side", choices=("both", "left", "right"), default="both")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Only evaluate the six QC frames; writes no track files.",
    )
    args = parser.parse_args()
    if args.data is None:
        args.data = RUNS[args.diameter_mm][0]
    if not args.sample:
        args.output = args.output or default_output(args.data, args.diameter_mm)
        validate_directory(args.output, args.data, args.calib, args.diameter_mm)
    cv.setNumThreads(2)
    indexes = {side: file_index(args.data, side) for side in FOLDERS}
    frames = sorted(set(indexes["left"][0]) & set(indexes["right"][0]))
    if not frames:
        raise ValueError("No shared acquisition frames")
    check_frames = (
        CHECK
        if args.diameter_mm == 20
        else {frames[0], 0, 500, 1147, 1700, 2190, frames[-1]}
    )
    if args.sample:
        frames = [f for f in frames if f in check_frames]
    sides = FOLDERS.keys() if args.side == "both" else [args.side]
    calib_digest = file_digest(args.calib)
    with np.load(args.calib) as calib:
        if (
            tuple(calib["image_size"]) != (1280, 1024)
            or str(calib["length_unit"]) != "mm"
        ):
            raise ValueError("A metric 1280 x 1024 stereo calibration is required.")
        if not args.sample:
            signatures = {s: input_digest(indexes[s], frames) for s in FOLDERS}
            validate_directory(args.output, args.data, args.calib, args.diameter_mm, signatures)
            args.output.mkdir(parents=True, exist_ok=True)
        stage = tempfile.TemporaryDirectory(dir=args.output) if not args.sample else nullcontext()
        with stage as tmp:
            output = Path(tmp) if tmp else None
            for side in sides:
                summary = process_side(
                    side, frames, indexes[side][0], calib, output, not args.sample,
                    args.diameter_mm / 20.0, check_frames,
                )
                if not args.sample:
                    write_summary(output, args, side, summary, signatures[side],
                                  calib_digest, indexes[side][1]["frameCount"])
            if args.sample:
                return
            with writer_lock(args.output):
                verify_inputs(args.data, args.calib, calib_digest, signatures)
                validate_directory(args.output, args.data, args.calib, args.diameter_mm, signatures)
                qc = args.output / "tracking_qc"
                qc.mkdir(exist_ok=True)
                for path in output.iterdir():
                    dest = qc if path.suffix == ".jpg" else args.output
                    path.replace(dest / path.name)


def write_summary(output, args, side, summary, signature, calib_digest, count):
    summary.update(
        calibration=str(args.calib.resolve()), data=str(args.data.resolve()), side=side,
        input_sha256=signature, calibration_sha256=calib_digest,
        tracks_sha256=file_digest(output / f"{side}_tracks.npz"),
        input_frame_count=count, size_reference_mm=args.diameter_mm,
        detector="raw BMP, quarter-size 13px opening, top-hat >=22, raw >=46, half-contrast filled silhouette",
        tracker="velocity prediction; 8px immediate gate, up to 4 missed acquisitions with NCC >=0.60 and ambiguity check",
        columns=list(COLUMNS) + ["rect_x", "rect_y"],
    )
    dest = output / f"{side}_tracking_summary.json"
    dest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
