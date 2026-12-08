# -*- coding: utf-8 -*-
"""02d 右图检测（方案A-M 配方，2026-08-08 用户视觉迭代定稿）。

与 02c 的差异只在过滤器（detect_frame 原样复用）：
  ①水沫闸：big_comp>0 删（同 02c filter_hires）
  ②对比度闸：contrast < 40 删（02c 右图为 60）
  ③面积门：盆地面积 < 150 hires px² 删（02c 无此门）
  ④暗点形状闸：contrast < 200 的点，连通域轮廓要求 circ≥0.70 且 conv≥0.85
    （02c 是对"大而亮"查 0.65/0.80，实测误伤亮盘；本版只查暗点，NaN=太小测不稳→放行）
  多峰/弥散闸：视觉迭代否决，不启用。

坐标 ÷HIRES_SCALE 回原尺度，输出 data/detections/detections_right_v3h2.pkl(+_meta)。
左图无需重跑：用户锁定的左图配方与 detections_left_v3h.pkl 完全一致。
用法：../.venv_fs/Scripts/python.exe 02d_detection_v3h2_right.py [帧数上限]
"""
import os
import sys
import glob
import pickle
import importlib.util

import cv2
import numpy as np
from scipy.ndimage import label as ndlabel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location(
    "det_v3", os.path.join(HERE, "02c_detection_v3_localmax.py"))
det = importlib.util.module_from_spec(spec)
spec.loader.exec_module(det)

# —— M 配方参数（右图）——
TAU = 40.0          # ②对比度下限
AREA_MIN = 150.0    # ③盆地面积下限（hires px²）
DIM_C = 200.0       # ④暗点形状闸的对比度窗口上限
CIRC_TH = 0.70
CONV_TH = 0.85
S = det.HIRES_SCALE

OUT = os.path.join(ROOT, "data/detections/detections_right_v3h2.pkl")


def filter_m(rect_h, pts, meta):
    """M 配方过滤，返回 (pts, meta) 子集。"""
    if len(pts) == 0:
        return pts, meta
    th = cv2.morphologyEx(rect_h, cv2.MORPH_TOPHAT, det._KERNEL).astype(np.float32)
    med = np.median(th); mad = np.median(np.abs(th - med)) * 1.4826
    thr = max(det.THR_FLOOR, med + det.THR_K * mad)
    clab, _ = ndlabel((th > thr * 0.5).astype(np.uint8))
    kp, km = [], []
    for pt, m4 in zip(pts, meta):
        area, peak, contrast, big = m4
        if big > 0:                       # ①水沫
            continue
        if contrast < TAU:                # ②暗
            continue
        if area < AREA_MIN:               # ③小面积
            continue
        if contrast < DIM_C:              # ④暗点形状
            cid = clab[int(pt[1]), int(pt[0])]
            feat = det.contour_shape(clab == cid) if cid else None
            if feat is not None and (feat[0] < CIRC_TH or feat[1] < CONV_TH):
                continue                  # NaN（太小测不稳）放行
        kp.append(pt)
        km.append(m4)
    return np.array(kp).reshape(-1, 2), np.array(km).reshape(-1, 4)


def main():
    max_frames = int(sys.argv[1]) if len(sys.argv) > 1 else None
    hires = np.load(det.HIRES_CALIB)
    map1, map2 = hires["map1_right"], hires["map2_right"]
    files = sorted(glob.glob(os.path.join(ROOT, "data/right_images/*.bmp")))
    if max_frames:
        files = files[:max_frames]
    dets, metas = [], []
    for i, f in enumerate(files):
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            dets.append([])
            metas.append(np.zeros((0, 4)))
            continue
        rect = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
        p, m = det.detect_frame(rect)
        p, m = filter_m(rect, p, m)
        p = p / S
        dets.append([tuple(q) for q in p])
        metas.append(m)
        if (i + 1) % 200 == 0:
            print(f"  right: {i + 1}/{len(files)}", flush=True)

    if det.STATIC_SUPPRESS and len(dets) > 50:
        from collections import Counter
        cnt = Counter()
        for d in dets:
            for (x, y) in set((round(x), round(y)) for x, y in d):
                cnt[(x, y)] += 1
        static_pts = {p for p, c in cnt.items() if c > 0.9 * len(dets)}
        if static_pts:
            for k in range(len(dets)):
                keep = [j for j, (x, y) in enumerate(dets[k])
                        if (round(x), round(y)) not in static_pts]
                dets[k] = [dets[k][j] for j in keep]
                metas[k] = metas[k][keep] if len(metas[k]) else metas[k]
            print(f"  right: 剔除静态点 {len(static_pts)} 个")

    counts = np.array([len(d) for d in dets])
    print(f"right: mean={counts.mean():.0f} min={counts.min()} max={counts.max()}")
    with open(OUT, "wb") as fp:
        pickle.dump(dets, fp)
    with open(OUT.replace("_v3h2.pkl", "_v3h2_meta.pkl"), "wb") as fp:
        pickle.dump(metas, fp)
    print("saved", OUT)


if __name__ == "__main__":
    main()
