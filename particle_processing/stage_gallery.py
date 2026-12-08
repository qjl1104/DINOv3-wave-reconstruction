# particle_processing/stage_gallery.py
"""
全链路各阶段结果可视化画廊。产出（data/visualization/）：
  stage1_raw_vs_rect.png      原始左图 vs 矫正图
  stage2_detection.png        矫正图 + 检测泡沫（红圈）
  stage3_tracks2d.png         2D 轨迹叠加（跳切后，按轨迹随机着色）
  stage4_matches.png          跨相机匹配连线（左矫正图 | 右矫正图）
  stage5_pointcloud.png       3D 点云：俯视 X-Y（Z 上色）/ Z 分布 / 某时刻波剖面
用法：../.venv_fs/Scripts/python.exe stage_gallery.py
"""
import os
import pickle
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rematch_rectified as rr  # noqa: E402
import __main__  # noqa: E402
for _n in ["Track", "UltraTrack", "WaveParticleTrack", "StrictTrack",
           "SimpleKalmanFilter", "ImprovedKalmanFilter",
           "ExtendedKalmanFilter", "OptimizedExtendedKalmanFilter",
           "UltraOptimizedKalmanFilter", "WaveParticleKalmanFilter",
           "StrictWaveKalmanFilter"]:
    setattr(__main__, _n, getattr(rr, _n))
__main__.RobustKalmanFilter = type("RobustKalmanFilter", (rr.SimpleKalmanFilter,), {})

CALIB = os.path.join(ROOT, "camera_calibration/params/stereo_calib_params_from_matlab_full.npz")
OUT = os.path.join(ROOT, "data/visualization")
FRAME = 500


def rectify(img, calib, side):
    return cv2.remap(img, calib[f"map1_{side}"], calib[f"map2_{side}"], cv2.INTER_LINEAR)


def stage1(calib):
    raw = cv2.imread(os.path.join(ROOT, "data/left_images/left0001.bmp"), 0)
    if raw is None:
        raise FileNotFoundError("找不到 data/left_images/left0001.bmp")
    rect = rectify(raw, calib, "left")
    both = np.hstack([cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR),
                      cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR)])
    for txt, x in [("raw left0001", 20), ("rectified", raw.shape[1] + 20)]:
        cv2.putText(both, txt, (x, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.imwrite(os.path.join(OUT, "stage1_raw_vs_rect.png"), both)


def stage2(calib):
    raw = cv2.imread(os.path.join(ROOT, "data/left_images/left0001.bmp"), 0)
    if raw is None:
        raise FileNotFoundError("找不到 data/left_images/left0001.bmp")
    rect = rectify(raw, calib, "left")
    vis = cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR)
    det_pkl = os.path.join(ROOT, "data/detections/detections_left_v3.pkl")
    meta_pkl = os.path.join(ROOT, "data/detections/detections_left_v3_meta.pkl")
    if os.path.exists(det_pkl):
        with open(det_pkl, "rb") as f:
            dets = pickle.load(f)
        metas = pickle.load(open(meta_pkl, "rb")) if os.path.exists(meta_pkl) else None
        pts0 = dets[0] if dets else []
        mm0 = metas[0] if (metas and len(metas) > 0) else None
        n_clean, n_foam = 0, 0
        for idx_p, (x, y) in enumerate(pts0):
            big = int(mm0[idx_p][3]) if (mm0 is not None and len(mm0) > idx_p and len(mm0[idx_p]) >= 4) else 0
            if big >= 1:
                n_foam += 1
                col = (0, 0, 255) if big == 1 else (0, 128, 255)
            else:
                n_clean += 1
                col = (0, 255, 0)
            cv2.circle(vis, (int(round(x)), int(round(y))), 8, col, 2, cv2.LINE_AA)
        cv2.putText(vis, f"v3 det @f0: {n_clean} markers + {n_foam} foam", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        print(f"  stage2 (v3): {n_clean} markers + {n_foam} foam")
    else:
        _, bw = cv2.threshold(cv2.GaussianBlur(rect, (3, 3), 0), 100, 255, cv2.THRESH_BINARY)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(bw)
        k = 0
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if 30 <= a <= 5000:
                cv2.circle(vis, tuple(np.int32(cent[i])), 8, (0, 0, 255), 1, cv2.LINE_AA)
                k += 1
        cv2.putText(vis, f"fallback blobs: {k}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        print(f"  stage2 (fallback): {k} blobs")
    cv2.imwrite(os.path.join(OUT, "stage2_detection.png"), vis)


def stage3(calib):
    with open(os.path.join(ROOT, "data/trajectories/trajectories_2d_left_v3nf_jumpcut.pkl"), "rb") as f:
        tracks = pickle.load(f)
    rect = cv2.cvtColor(
        rectify(cv2.imread(os.path.join(ROOT, "data/left_images/left0001.bmp"), 0), calib, "left"),
        cv2.COLOR_GRAY2BGR)
    rng = np.random.default_rng(0)
    for t in tracks:
        fr = sorted(t.points)
        pts = np.array([t.points[k] for k in fr], np.int32)
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        cv2.polylines(rect, [pts], False, col, 1, cv2.LINE_AA)
    cv2.putText(rect, f"2D tracks (jumpcut): {len(tracks)}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.imwrite(os.path.join(OUT, "stage3_tracks2d.png"), rect)
    print(f"  stage3: {len(tracks)} tracks")


def stage4(calib):
    """取覆盖点最多的一帧，把该帧匹配点投回左右矫正图并连线。"""
    with open(os.path.join(ROOT, "data/trajectories/trajectories_3d_v3nf_hung_dino.pkl"), "rb") as f:
        trajs = pickle.load(f)
    from collections import Counter
    cnt = Counter()
    for t in trajs:
        for fr in set(t[:, 0].astype(int)):
            cnt[fr] += 1
    frame = cnt.most_common(1)[0][0]
    K_rect = calib["P1"][:, :3]
    t_rect = np.linalg.inv(calib["P2"][:, :3]) @ calib["P2"][:, 3]
    R1 = calib["R1"]
    pts = np.vstack([t[t[:, 0] == frame, 1:4] for t in trajs
                     if np.any(t[:, 0] == frame)])
    xr = pts @ R1.T
    hl = xr @ K_rect.T
    pl = hl[:, :2] / hl[:, 2:3]
    hr = (xr + t_rect) @ K_rect.T
    pr = hr[:, :2] / hr[:, 2:3]
    L = cv2.cvtColor(rectify(cv2.imread(os.path.join(ROOT, f"data/left_images/left{frame + 1:04d}.bmp"), 0), calib, "left"), cv2.COLOR_GRAY2BGR)
    R = cv2.cvtColor(rectify(cv2.imread(os.path.join(ROOT, f"data/right_images/right{frame + 1:04d}.bmp"), 0), calib, "right"), cv2.COLOR_GRAY2BGR)
    both = np.hstack([L, R])
    W = L.shape[1]
    rng = np.random.default_rng(2)
    sel = rng.choice(len(pl), min(40, len(pl)), replace=False)
    for k in sel:
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        p_l = tuple(np.int32(pl[k]))
        p_r = tuple(np.int32(pr[k] + [W, 0]))
        cv2.line(both, p_l, p_r, col, 1, cv2.LINE_AA)
        cv2.circle(both, p_l, 4, col, -1, cv2.LINE_AA)
        cv2.circle(both, p_r, 4, col, -1, cv2.LINE_AA)
    cv2.putText(both, f"matches @frame{frame}: {len(pl)} pts (40 shown)", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.imwrite(os.path.join(OUT, "stage4_matches.png"), both)
    print(f"  stage4: {len(pl)} matched pts @f{frame}")


def stage5(calib):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    with open(os.path.join(ROOT, "data/trajectories/trajectories_3d_v3nf_hung_dino.pkl"), "rb") as f:
        trajs = pickle.load(f)
    pts = np.vstack([t[:, 1:4] for t in trajs if len(t) > 0])
    fr_all = np.concatenate([t[:, 0] for t in trajs if len(t) > 0])
    fig, ax = plt.subplots(1, 3, figsize=(19, 6))
    sc = ax[0].scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=1, cmap="viridis")
    ax[0].set_title("3D 点云俯视 (X-Y, 颜色=Z mm)")
    ax[0].set_xlabel("X mm"); ax[0].set_ylabel("Y mm"); ax[0].set_aspect("equal")
    fig.colorbar(sc, ax=ax[0])
    ax[1].hist(pts[:, 2], bins=50)
    ax[1].set_title("Z 分布 mm")
    # 某时刻波剖面：取覆盖最好的一帧，PCA 面内坐标 + 逐片段去偏 + 实测传播向 ξ
    import torch
    from collections import Counter
    ck = torch.load(os.path.join(ROOT, "wave_modeling/real_run/pinn_real.pt"),
                    map_location="cpu", weights_only=False)
    cnt = Counter()
    for t in trajs:
        for fr in set(t[:, 0].astype(int)):
            cnt[fr] += 1
    frame_best = cnt.most_common(1)[0][0]
    n2 = np.asarray(ck["rot"])[0]  # 实测传播方向（run_real_pinn 训练时存）
    if "pca_vt" in ck and "plane_centroid" in ck:
        c3 = np.asarray(ck["plane_centroid"], dtype=np.float64)
        vt = np.asarray(ck["pca_vt"], dtype=np.float64)
        nvec = vt[2]
    else:
        c3 = pts.mean(0)
        # 用协方差 eigh 求基，避免对大点云做完整 SVD 的 (N,N) 内存爆炸
        cov = np.cov((pts - c3).T)
        _, ev = np.linalg.eigh(cov)  # 列向量，特征值升序
        vt = ev[:, ::-1].T           # 行基降序：[最大方差, 次大, 法向]
        nvec = vt[2] * np.sign(vt[2][2])
    xs, ys = [], []
    for t in trajs:
        sel = t[:, 0] == frame_best
        if not sel.any():
            continue
        d = t[:, 1:4] - c3
        eta_all = d @ nvec
        uv = np.c_[d @ vt[0], d @ vt[1]]
        xi_sel = (uv @ n2)[sel]
        eta_sel = eta_all[sel] - np.median(eta_all)  # 逐片段去偏
        xs += list(xi_sel); ys += list(eta_sel)
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) > 10:
        ax[2].scatter(xs, ys, s=18)
        # 叠加该帧最小二乘拟合的正弦（λ 自由；线性组合 a1*sin + a2*cos + a3）
        best = None
        denom = max(1e-9, float(((ys - ys.mean()) ** 2).sum()))
        for L in np.linspace(1500, 4000, 100):
            A_mat = np.column_stack([np.sin(2 * np.pi * xs / L),
                                     np.cos(2 * np.pi * xs / L), np.ones_like(xs)])
            a1, a2, a3 = np.linalg.lstsq(A_mat, ys, rcond=None)[0]
            pred = a1 * np.sin(2 * np.pi * xs / L) + a2 * np.cos(2 * np.pi * xs / L) + a3
            r2_cur = 1.0 - float(((ys - pred) ** 2).sum()) / denom
            if best is None or r2_cur > best[0]:
                best = (r2_cur, L, float(a1), float(a2), float(a3))
        r2, L, a1, a2, a3 = best
        import math
        A_fit = math.hypot(a1, a2)
        xx = np.linspace(xs.min(), xs.max(), 200)
        yy = a1 * np.sin(2 * np.pi * xx / L) + a2 * np.cos(2 * np.pi * xx / L) + a3
        ax[2].plot(xx, yy, "r--", lw=1.2,
                   label=f"拟合 λ={L:.0f}mm A={A_fit:.1f}mm R^2={r2:.2f}")
        ax[2].legend()
    ax[2].set_title(f"波剖面 frame{frame_best}（单帧，逐片段去偏）")
    ax[2].set_xlabel("ξ mm"); ax[2].set_ylabel("η mm")
    out = os.path.join(OUT, "stage5_pointcloud.png")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  stage5: {len(pts)} pts, snapshot {len(xs)} @f{frame_best}")


def main():
    os.makedirs(OUT, exist_ok=True)
    calib = np.load(CALIB)
    stage1(calib); stage2(calib); stage3(calib); stage4(calib); stage5(calib)
    print("done")


if __name__ == "__main__":
    main()
