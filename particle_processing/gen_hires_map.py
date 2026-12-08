# -*- coding: utf-8 -*-
"""生成高清矫正 map 缓存（方案A用）。
高清尺度 = 原尺度 × SCALE，内容随 newImageSize 放大（P 矩阵同步 ×SCALE，
保证光线几何自洽）。输出 map 坐标需在检测后 ÷SCALE 缩回原尺度。
仅用于检测器，不进入其他环节。

用法：../.venv_fs/Scripts/python.exe gen_hires_map.py
"""
import os
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB = os.path.join(ROOT, "camera_calibration/params/stereo_calib_params_from_matlab_full.npz")
OUT = os.path.join(ROOT, "camera_calibration/params/stereo_calib_hires.npz")

SCALE = 1.496           # 恢复原尺度焦距 3937/2631
W, H = 2560, 1600       # 原矫正图尺寸


def main():
    d = np.load(CALIB)
    out = {}
    for side, R, P in (("left", "R1", "P1"), ("right", "R2", "P2")):
        K, D = d[f"K_{side}"], d[f"D_{side}"].ravel()
        Ph = P_ = d[P].copy() * SCALE   # P 矩阵同步放大
        Ph[2, 2] = 1.0
        new_size = (int(W * SCALE), int(H * SCALE))
        m1, m2 = cv2.initUndistortRectifyMap(K, D, d[R], Ph, new_size, cv2.CV_32FC1)
        out[f"map1_{side}"] = m1
        out[f"map2_{side}"] = m2
        print(f"{side}: new_size={new_size} P1_fx={P_[0,0]:.1f}")
    np.savez_compressed(OUT, SCALE=SCALE, **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()