"""Render synchronized raw-camera observations of the accepted SUSTech disk tracks."""
import argparse
import colorsys
import math
import shutil
import subprocess
import tempfile
from collections import defaultdict, deque
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from track_sustech_markers import DATA, OUTPUT, file_index


WIDTH, HEIGHT, HEADER, DIVIDER = 920, 1024, 56, 4
ORIGIN_X = (204, 240)
VIDEO_SIZE = (2 * WIDTH + DIVIDER, HEIGHT + HEADER)
BUNDLED_ENCODER = Path("E:/Anaconda/envs/dino/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe")


def header(diameter_mm):
    bar = Image.new("RGB", (VIDEO_SIZE[0], HEADER), (19, 27, 34))
    pen = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype("msyh.ttc", 23)
        captions = ((18, "左相机   .23"), (275, "原始帧"), (530, "距首帧"), (WIDTH + 22, "右相机   .22"),
                    (WIDTH + 275, "同帧轨迹段"), (WIDTH + 540, f"{diameter_mm:g} mm    /    同编号为同一轨迹段"))
    except OSError:
        font = ImageFont.load_default(size=21)
        captions = ((18, "Left  .23"), (275, "Frame"), (530, "Elapsed"), (WIDTH + 22, "Right  .22"),
                    (WIDTH + 275, "Tracks"), (WIDTH + 540, f"{diameter_mm:g} mm    /    Shared segment IDs"))
    for x, label in captions:
        pen.text((x, 12), label, font=font, fill=(227, 235, 241))
    return cv.cvtColor(np.asarray(bar), cv.COLOR_RGB2BGR)


def colors(ids):
    palette = {}
    for i in ids:
        rgb = colorsys.hsv_to_rgb((0.51 + i * 0.61803398875) % 1, 0.70, 1.0)
        palette[i] = tuple(int(round(v * 255)) for v in reversed(rgb))
    return palette


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def panel(gray, spots, history, palette):
    view = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    disks = [(x-r, y-r, x+r, y+r) for _, x, y, r in spots]
    labels = []
    for ident, x, y, radius in spots:
        color = palette[ident]
        tail = np.asarray([(tx, ty) for _, tx, ty in history[ident]], dtype=np.int32)
        if len(tail) > 1:
            cv.polylines(view, [tail], False, (20, 21, 22), 4, cv.LINE_AA)
            cv.polylines(view, [tail], False, color, 2, cv.LINE_AA)
        cv.circle(view, (x, y), radius, (22, 23, 24), 5, cv.LINE_AA)
        cv.circle(view, (x, y), radius, color, 2, cv.LINE_AA)
    for ident, x, y, r in spots:
        color = palette[ident]
        candidates = [(x+r+2, y-r-14), (x-r-38, y-r-14), (x+r+2, y+r-2),
                      (x-r-38, y+r-2), (x-17, y-r-26), (x-17, y+r+3)]
        best, score = None, np.inf
        for xx, yy in candidates:
            xx, yy = min(max(1, xx), WIDTH-38), min(max(1, yy), HEIGHT-25)
            box = (xx, yy, xx+36, yy+23)
            total = sum(overlap(box, other) for other in disks + labels)
            if total < score:
                best, score = box, total
            if not total:
                break
        labels.append(best)
        x1, y1, x2, y2 = best
        cv.rectangle(view, (x1, y1), (x2, y2), (16, 22, 27), cv.FILLED)
        cv.line(view, (x1, y1), (x1, y2), color, 2)
        cv.putText(view, f"{ident:02d}", (x1+5, y2-5), cv.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv.LINE_AA)
    return view


def render(raw, points_csv, dest, encoder, diameter_mm=20):
    cv.setNumThreads(2)
    files = [file_index(raw, side)[0] for side in ("left", "right")]
    common = np.asarray(sorted(files[0].keys() & files[1].keys()))
    if np.any(np.diff(common) != 1):
        raise ValueError("This recording must have consecutive common signed frame numbers.")
    points = pd.read_csv(points_csv)
    if points.duplicated(["frame", "segment_id"]).any() or not np.isin(points.frame, common).all():
        raise ValueError("Track rows must map to unique common frames and segment IDs.")
    tracks = defaultdict(list)
    for p in points.itertuples(index=False):
        positions = [(p.left_x_px, p.left_y_px, p.left_area_px2), (p.right_x_px, p.right_y_px, p.right_area_px2)]
        obs = []
        for camera, (x, y, area) in enumerate(positions):
            xx, yy = round(x) - ORIGIN_X[camera], round(y)
            if not (0 <= xx < WIDTH and 0 <= yy < HEIGHT):
                raise ValueError(f"Segment {p.segment_id} outside replay crop at {p.frame}")
            obs.append((int(p.segment_id), xx, yy, int(np.clip(round(math.sqrt(area/math.pi))+4, 10, 22))))
        tracks[p.frame].append(obs)
    palette = colors(points.segment_id.unique())
    ribbon = header(diameter_mm)
    histories = [defaultdict(deque), defaultdict(deque)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "replay.mp4"
        log = Path(tmp) / "encoder.log"
        command = [str(encoder), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                   "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}",
                   "-framerate", "25", "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "19", "-pix_fmt", "yuv420p", "-g", "50", "-movflags", "+faststart", str(stage)]
        with log.open("wb") as errors, subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as proc:
            try:
                for f in common:
                    rows = tracks[f]
                    for pair in rows:
                        for side, (ident, x, y, _) in enumerate(pair):
                            tail = histories[side][ident]
                            if tail and tail[-1][0] != f-1:
                                tail.clear()
                            while tail and tail[0][0] < f-36:
                                tail.popleft()
                            tail.append((f, x, y))
                    if (f-common[0]) % 2:
                        continue
                    canvas = np.empty((VIDEO_SIZE[1], VIDEO_SIZE[0], 3), np.uint8)
                    canvas[:HEADER] = ribbon
                    cv.putText(canvas, f"{f:+d}", (365, 38), cv.FONT_HERSHEY_SIMPLEX, .76, (239, 243, 249), 2, cv.LINE_AA)
                    cv.putText(canvas, f"{(f-common[0])/50:.2f} s", (625, 38), cv.FONT_HERSHEY_SIMPLEX, .76, (239, 243, 249), 2, cv.LINE_AA)
                    cv.putText(canvas, str(len(rows)), (WIDTH+425, 38), cv.FONT_HERSHEY_SIMPLEX, .76, (239, 243, 249), 2, cv.LINE_AA)
                    canvas[HEADER:, WIDTH:WIDTH+DIVIDER] = (47, 57, 63)
                    for side, paths in enumerate(files):
                        im = cv.imread(str(paths[f]), cv.IMREAD_GRAYSCALE)
                        if im is None:
                            raise ValueError(f"Unreadable raw BMP: {paths[f]}")
                        sub = im[:, ORIGIN_X[side]:ORIGIN_X[side]+WIDTH]
                        start = side * (WIDTH+DIVIDER)
                        canvas[HEADER:, start:start+WIDTH] = panel(sub, [row[side] for row in rows], histories[side], palette)
                    proc.stdin.write(memoryview(canvas))
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(log.read_text(errors="replace")[-2000:])
        capture = cv.VideoCapture(str(stage))
        n = (len(common)+1)//2
        if not capture.isOpened() or int(capture.get(cv.CAP_PROP_FRAME_COUNT)) != n or abs(capture.get(cv.CAP_PROP_FPS)-25) > 0.01:
            raise ValueError("Encoded frame count/rate verification failed.")
        for cursor in (0, n//2, n-1):
            capture.set(cv.CAP_PROP_POS_FRAMES, cursor)
            ok, sample = capture.read()
            if not ok or tuple(sample.shape[1::-1]) != VIDEO_SIZE:
                raise ValueError(f"Cannot decode output frame {cursor}.")
        capture.release()
        stage.replace(dest)
    print(f"{dest}\n{n} frames at 25 fps; raw frames {common[0]} to {common[-1]}; {dest.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DATA)
    parser.add_argument("--points", type=Path, default=OUTPUT / "reliable_points.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT / "20mm_双目轨迹回放.mp4")
    parser.add_argument("--diameter-mm", type=float, default=20, help="Physical marker diameter for the video header.")
    parser.add_argument("--ffmpeg", type=Path, default=Path(shutil.which("ffmpeg") or BUNDLED_ENCODER))
    args = parser.parse_args()
    render(args.raw, args.points, args.out, args.ffmpeg, args.diameter_mm)
