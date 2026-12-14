# particle_processing/rematch_dino_v2.py
"""
v2 轨迹 × DINOv3 辅助匹配（canonical 链上的 DINO 增强实验）。

与 rematch_rectified 的几何判据相比，加两层使用描述子：
1. 几何候选对（dy/视差门全过）打 DINO 分，作为真伪复核（低分可拒）；
2. 扩展候选：视差波动放宽到 60px 的对，DINO 高分者救回。
真匹配在 v2 上应给出 >46 条且保持相位相干的 3D 片段。

用法：../.venv_fs/Scripts/python.exe rematch_dino_v2.py
输出：../data/trajectories/trajectories_3d_v2_dino.pkl + 统计打印
SJTU 50 Hz 逐点连续性筛选：traj_l traj_r out_pkl --hung-only --stereo-continuity
  --left-detections=左v3检测.pkl --right-detections=右v3检测.pkl
"""

import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from archive_pairs import save_pair, sidecar_path, writer_lock
import rematch_rectified as rr  # noqa: E402
import rematch_dino_common as dc  # noqa: E402
import __main__  # noqa: E402

for _n in ["Track", "UltraTrack", "WaveParticleTrack", "StrictTrack",
           "SimpleKalmanFilter", "ImprovedKalmanFilter", "ExtendedKalmanFilter",
           "OptimizedExtendedKalmanFilter", "UltraOptimizedKalmanFilter",
           "WaveParticleKalmanFilter", "StrictWaveKalmanFilter"]:
    setattr(__main__, _n, getattr(rr, _n))


class RobustKalmanFilter(rr.SimpleKalmanFilter):
    pass


__main__.RobustKalmanFilter = RobustKalmanFilter

CALIB = os.path.join(ROOT, "camera_calibration/params/stereo_calib_params_from_matlab_full.npz")
OUT_PKL = os.path.join(ROOT, "data/trajectories/trajectories_3d_v2_dino.pkl")
# 视差平面在 rematch_rectified 中默认零外部先验自动 RANSAC 估计（DISP_PLANE=None, DISP_PLANE_AUTO=True）；
# 命令行可传 --fixed-plane=a,b,c 或 --no-auto-plane 用于消融对照。


def main():
    # 可选路径覆盖:
    #   5 参：rematch_dino_v2.py traj_l traj_r desc_l desc_r out_pkl [--hung-only] [--no-auto-plane | --fixed-plane=a,b,c]
    #   3 参（仅 --hung-only）：rematch_dino_v2.py traj_l traj_r out_pkl --hung-only
    # --hung-only: 只做几何匈牙利一对一匹配（生产口径），不读取也不依赖 DINO 描述子
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--hung-only", action="store_true")
    parser.add_argument("--no-auto-plane", action="store_true")
    parser.add_argument("--fixed-plane")
    parser.add_argument("--plane-tol", type=float)
    parser.add_argument("--stereo-continuity", action="store_true")
    parser.add_argument("--left-detections")
    parser.add_argument("--right-detections")
    args = parser.parse_intermixed_args()
    pos, hung_only = args.paths, args.hung_only
    if len(pos) not in ((0, 3, 5) if hung_only else (0, 5)):
        parser.error("Expected both stereo paths and an output, with descriptor paths in DINO mode")
    rr.DISP_PLANE = None
    rr.DISP_PLANE_AUTO = not args.no_auto_plane
    rr.DISP_PLANE_TOL = args.plane_tol
    if args.fixed_plane is not None:
        vals = [float(x) for x in args.fixed_plane.split(",")]
        if len(vals) != 3 or not np.isfinite(vals).all():
            parser.error("--fixed-plane 需要 3 个逗号分隔的有限系数 a,b,c")
        rr.DISP_PLANE = tuple(vals)
        rr.DISP_PLANE_AUTO = False
    if args.plane_tol is not None and (args.plane_tol <= 0 or not np.isfinite(args.plane_tol)):
        parser.error("--plane-tol must be finite and positive")
    detections = None
    if args.stereo_continuity:
        if not (hung_only and args.left_detections and args.right_detections):
            parser.error("--stereo-continuity requires --hung-only and both detection files")
        detections = (args.left_detections, args.right_detections)
    elif args.left_detections or args.right_detections:
        parser.error("Detection paths require --stereo-continuity")
    if hung_only and len(pos) == 3:
        traj_l, traj_r, out_pkl = pos[0], pos[1], pos[2]
        desc_l = desc_r = None
    else:
        traj_l = pos[0] if len(pos) > 0 else rr.TRAJ_L
        traj_r = pos[1] if len(pos) > 1 else rr.TRAJ_R
        desc_l = pos[2] if len(pos) > 2 else os.path.join(ROOT, "DINOv3/desc_v2tracks_left.pkl")
        desc_r = pos[3] if len(pos) > 3 else os.path.join(ROOT, "DINOv3/desc_v2tracks_right.pkl")
        out_pkl = pos[4] if len(pos) > 4 else OUT_PKL
    def inputs():
        return rr.match_hashes(traj_l, traj_r, CALIB, hung_only=hung_only,
                               auto_plane=rr.DISP_PLANE_AUTO, plane=rr.DISP_PLANE,
                               tolerance=rr.DISP_PLANE_TOL, detections=detections,
                               descriptors=(desc_l, desc_r))

    hashes = inputs()
    with open(traj_l, "rb") as f:
        raw_left = pickle.load(f)
    with open(traj_r, "rb") as f:
        raw_right = pickle.load(f)
    calib = np.load(CALIB)
    KL, DL = calib["K_left"], calib["D_left"].ravel()
    KR, DR = calib["K_right"], calib["D_right"].ravel()
    R1, R2, P1, P2 = calib["R1"], calib["R2"], calib["P1"], calib["P2"]
    rr.KL, rr.DL, rr.KR, rr.DR = KL, DL, KR, DR
    rr.R1, rr.R2 = R1, R2  # 兼容旧调用方
    if hung_only:
        raw_left = [t for t in raw_left if len(t.points) >= rr.MIN_TRAJ_LEN]
        raw_right = [t for t in raw_right if len(t.points) >= rr.MIN_TRAJ_LEN]
        td_l = td_r = None
    else:
        sys.path.insert(0, os.path.join(ROOT, "DINOv3"))
        from track_descriptor_cache import load as load_descriptors
        td_l = load_descriptors(desc_l, "left", traj_l, raw_left, CALIB, ROOT)
        td_r = load_descriptors(desc_r, "right", traj_r, raw_right, CALIB, ROOT)
        # 轨迹与描述子按同一顺序联合过滤（MIN_TRAJ_LEN），保持索引对齐
        pl_ = [(t, d) for t, d in zip(raw_left, td_l) if len(t.points) >= rr.MIN_TRAJ_LEN]
        raw_left, td_l = [t for t, _ in pl_], [d for _, d in pl_]
        pr_ = [(t, d) for t, d in zip(raw_right, td_r) if len(t.points) >= rr.MIN_TRAJ_LEN]
        raw_right, td_r = [t for t, _ in pr_], [d for _, d in pr_]
    print(f"参与匹配：左 {len(raw_left)} 条，右 {len(raw_right)} 条")
    rect_left = [rr.rectify_traj(t, KL, DL, R1, P1) for t in raw_left]
    rect_right = [rr.rectify_traj(t, KR, DR, R2, P2) for t in raw_right]

    hungarian, candidates = rr.match_pairs(rect_left, rect_right)
    print(f"[几何] 匈牙利 {len(hungarian)} 对；硬过滤候选 {len(candidates)} 对")

    if hung_only:
        # 匈牙利一对一模式：直接用匈牙利对，不做候选扩展/DINO 门
        pairs = [(i, j, st) for (i, j, st) in hungarian]
        print(f"[匈牙利一对一] {len(pairs)} 对直接三角化")
    else:
        rows = dc.score_candidates(candidates, rect_left, rect_right, td_l, td_r)
        sims = np.array([r["sim"] for r in rows if r["nsim"] >= dc.MIN_NSIM])
        if len(sims):
            print(f"[DINO] 几何候选相似度：med {np.median(sims):.3f} "
                  f"p25 {np.percentile(sims, 25):.3f} p75 {np.percentile(sims, 75):.3f} "
                  f"min {sims.min():.3f}")

        ext = dc.extended_candidates(rect_left, rect_right, td_l, td_r)
        print(f"[放宽] 视差波动 {rr.MAX_DISP_STD:.0f}–{dc.RELAX_DISP_STD:.0f}px 扩展候选 {len(ext)} 对")

        acc, rej = dc.dino_accept(rows)
        acc_ext, _ = dc.dino_accept(ext)
        print(f"[接受] 几何候选×DINO≥{dc.DINO_GATE}: {len(acc)}/{len(rows)} 对（拒 {len(rej)} 对）；"
              f"扩展×DINO: {len(acc_ext)}/{len(ext)} 对")
        if rej:
            print(f"  被拒对相似度：{[round(r['sim'], 2) for r in rej]}")
        pairs = [(r["i"], r["j"], r["st"]) for r in acc + acc_ext]

    trajs_3d = rr.triangulate_pairs(pairs, rect_left, rect_right,
                                    raw_left, raw_right, P1, P2, R1=R1)
    kept, keep_mask = dc.quality_filter(trajs_3d, return_mask=True)
    print(f"三角化后质量过滤：{len(kept)}/{len(trajs_3d)} 条保留，"
          f"总点 {sum(len(t) for t in kept)}（基线 v2：46 条 / 9866 点）")
    # 边车文件：每条 3D 片段对应的左/右跳切前原始跟踪 ID（物理粒子聚类 bootstrap 用，
    # 跳切把同一粒子切成多段并赋新 id，按片段重采样会伪重复）
    ids = [(int(getattr(raw_left[i], "orig_id", raw_left[i].id)),
            int(getattr(raw_right[j], "orig_id", raw_right[j].id)))
           for (i, j, _st), ok in zip(pairs, keep_mask) if ok]
    ids_pkl = sidecar_path(out_pkl, "_ids")
    accepted = [pair for pair, ok in zip(pairs, keep_mask) if ok]
    residuals = rr.point_residuals(kept, accepted, raw_left, raw_right, rr.LAST_DY0_CURVE)
    if detections is not None:
        from stereo_continuity import filter_stereo
        kept, residuals = filter_stereo(kept, accepted, raw_left, raw_right, detections, residuals)
    if hashes != inputs():
        raise RuntimeError("Stereo inputs changed during matching")
    with writer_lock(out_pkl):
        save_pair(out_pkl, "_ids", kept, ids)
        rr.save_point_residuals(out_pkl, residuals, hashes)
    print(f"[输出] {out_pkl}")
    print(f"[输出] {ids_pkl}（{len(ids)} 条片段 ID，左原始轨迹 {len({a for a, _ in ids})} 条）")


if __name__ == "__main__":
    main()
