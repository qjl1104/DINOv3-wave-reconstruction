# -*- coding: utf-8 -*-
"""02e 宽松臂检测（方案A-宽松配方，2026-08-08）：
hires 检测 + 只开①水沫闸（删 big_comp>0：大连通域沫团+带内GNB沫），
其余一律保留（小沫点/暗点全放——基线哲学：沫交给下游行为裁决）。
坐标 ÷HIRES_SCALE 回原尺度。输出 data/detections/detections_{side}_v3h3.pkl(+_meta)。

用法：../.venv_fs/Scripts/python.exe 02e_detection_v3h3_loose.py left|right [帧数上限]
"""
import os
import sys
import glob
import pickle
import importlib.util

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location(
    "det_v3", os.path.join(HERE, "02c_detection_v3_localmax.py"))
det = importlib.util.module_from_spec(spec)
spec.loader.exec_module(det)
S = det.HIRES_SCALE


def run(side, max_frames=None):
    hires = np.load(det.HIRES_CALIB)
    map1, map2 = hires[f"map1_{side}"], hires[f"map2_{side}"]
    files = sorted(glob.glob(os.path.join(ROOT, f"data/{side}_images/*.bmp")))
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
        if len(p):
            keep = m[:, 3] == 0                     # ①水沫闸：只删 big>0
            p, m = p[keep], m[keep]
            p = p / S
        dets.append([tuple(q) for q in p])
        metas.append(m)
        if (i + 1) % 200 == 0:
            print(f"  {side}: {i + 1}/{len(files)}", flush=True)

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
            print(f"  {side}: 剔除静态点 {len(static_pts)} 个")

    counts = np.array([len(d) for d in dets])
    print(f"{side}: mean={counts.mean():.0f} min={counts.min()} max={counts.max()}")
    out = os.path.join(ROOT, f"data/detections/detections_{side}_v3h3.pkl")
    with open(out, "wb") as fp:
        pickle.dump(dets, fp)
    with open(out.replace("_v3h3.pkl", "_v3h3_meta.pkl"), "wb") as fp:
        pickle.dump(metas, fp)
    print("saved", out)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "right",
        int(sys.argv[2]) if len(sys.argv) > 2 else None)
