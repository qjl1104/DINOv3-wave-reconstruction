"""Measure possible marker area on stereo SUSTech frames in fixed common-water ROIs.

Percentages are in each original sensor image. The bright-pixel mask can
include reflections. Frame IDs come from vendor metadata; an optional CSV
with a 'frame' column limits the measurement to a specified evaluation set.
"""

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "particle_processing"))
from track_sustech_markers import file_index, masked_background, water_bbox


def read_gray(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def measure(raw_dir, roi_dir, frames=None, contrast=16, brightness=46):
    sides = {}
    for side in ("left", "right"):
        paths, _ = file_index(raw_dir, side)
        roi = read_gray(roi_dir / f"roi_{side}.png") > 0
        if roi.shape != (1024, 1280):
            raise ValueError(f"Expected a native SUSTech 1280 x 1024 ROI: {side}")
        box = water_bbox(side)
        x, y, w, h = box
        crop = roi[y:y+h, x:x+w]
        if not crop.any() or crop.sum() != roi.sum():
            raise ValueError(f"{side} ROI is empty or exceeds the background measurement window")
        sides[side] = (paths, crop, box)
    if frames is None:
        frames = sorted(sides["left"][0].keys() & sides["right"][0].keys())
    if not frames or len(frames) != len(set(frames)):
        raise ValueError("Expected a nonempty list of unique stereo frames")
    for frame in frames:
        row = {"frame": frame, "min_local_contrast": contrast, "min_raw_brightness": brightness}
        for side, (paths, roi, box) in sides.items():
            raw = read_gray(paths[frame])
            if raw.shape != (1024, 1280):
                raise ValueError(f"Unexpected raw size for {side} frame {frame}: {raw.shape}")
            x, y, w, h = box
            patch = raw[y:y+h, x:x+w]
            excess = cv2.subtract(patch, masked_background(raw, box))
            area = np.count_nonzero(roi & (excess >= contrast) & (patch >= brightness))
            total = int(roi.sum())
            row.update({f"{side}_bright_px": area, f"{side}_roi_px": total,
                        f"{side}_area_pct": 100 * area / total})
        row["both_below_1pct"] = max(row["left_area_pct"], row["right_area_pct"]) < 1
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--roi-dir", type=Path, required=True, help="Contains roi_left.png and roi_right.png")
    parser.add_argument("--frames", type=Path, help="CSV with a signed frame column")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contrast", type=int, default=16, choices=range(256), metavar="0..255")
    parser.add_argument("--brightness", type=int, default=46, choices=range(256), metavar="0..255")
    args = parser.parse_args()
    frames = None
    if args.frames:
        with args.frames.open(encoding="utf-8-sig", newline="") as data:
            frames = [int(row["frame"]) for row in csv.DictReader(data)]
    rows = list(measure(args.raw, args.roi_dir, frames, args.contrast, args.brightness))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    low = sum(row["both_below_1pct"] for row in rows)
    print(f"{low}/{len(rows)} stereo frames below 1% at contrast {args.contrast}, brightness {args.brightness}")


if __name__ == "__main__":
    main()
