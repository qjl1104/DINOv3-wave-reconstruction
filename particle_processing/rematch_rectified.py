# particle_processing/rematch_rectified.py
"""
替代 04_trajectory_matching.py + 05_reconstruction_3d.py 的修正版立体匹配与三角测量。

修正的三个问题：
1. 旧 04 的"左右轨迹起止点像素距离 < 200px"预过滤在物理上错误——
   该双目系统基线 1413mm，矫正后视差本身就有 ~400px 量级，
   正确匹配全被该过滤误杀，只剩 19 对且多对错配（3D 深度 3–29m 发散）。
   本脚本改为：直接在矫正坐标系下匹配——正确匹配必然满足
   同行（dy≈0）、视差为正且大致恒定——用这两条做匹配。
2. 2D 轨迹本来就带绝对帧号（points dict 的 key），无需 DTW，
   直接按帧对齐逐点比较。
3. 保留每个 3D 点的绝对帧号（旧 05 丢弃了），输出 [frame, x, y, z]。

2026-07 坐标系修正（实证驱动）：
- canonical 2D 轨迹 pkl（*_optimized.pkl）的点【已经在 npz 矫正图坐标系】
  （实证：轨迹点 vs npz map 矫正图 blob 中位 1.74px、92%<3px；
  vs 原始图 blob >34px 无重合）。故 rectify_traj 直通不再 undistortPoints，
  triangulate_pairs 用矫正内参 K' 归一化、无畸变。
- 2026-12 零外部先验升级：移除硬编码的 SJTU 视差平面常数。长峰波沿波峰（≈极线）
  方向 dy≈0 与视差近恒定对错配同样成立，仅用几何硬门会混入串号假平面；但真实
  平均液面上的随机标记物点群在矫正双目像面上严格满足仿射视差平面
  d(u, v) = a·u + b·v + c，且同一刚性双目系统的真匹配共享一致的极线偏移 dy0(t)。
  默认（DISP_PLANE=None, DISP_PLANE_AUTO=True）直接从当前输入的左右 2D 轨迹
  宽窗候选中，通过极线 dy 同带条件采样 RANSAC 最大化 ±3px 紧容差下的 1-to-1
  独立轨迹数并两轮 ±5px 最小二乘精修，零外部先验（不依赖静水照、光轴交点、标定
  板深度或圆片尺寸）自动锁定真实平均液面视差平面；亦支持外部显式传入 DISP_PLANE
  或关闭自动估计用于消融对照。

输出：data/trajectories/trajectories_3d_v2.pkl
    list[np.ndarray]，每条轨迹 shape (N, 4)：frame, X, Y, Z（单位随标定，mm）
诊断图：data/trajectories/rematch_diagnostic.png
"""

import json
import os
import pickle
from pathlib import Path
import tempfile

if __package__:
    from .archive_pairs import file_sha256, sidecar_path, writer_lock
else:
    from archive_pairs import file_sha256, sidecar_path, writer_lock

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, min_weight_full_bipartite_matching

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAJ_L = os.path.join(ROOT, "data/trajectories/trajectories_2d_left_jumpcut.pkl")
TRAJ_R = os.path.join(ROOT, "data/trajectories/trajectories_2d_right_jumpcut.pkl")
# 注：*_optimized.pkl 是 03 跟踪原始输出（含跨泡沫跳号的身份污染，实测左 97%/右 88%
# 轨迹含 >12px 跳变）；*_jumpcut.pkl 是 clean_tracks_jumpcut.py 的跳切清洗产物，
# 为生产默认输入。要回到原始轨迹只需把上面两行改回 _optimized。
CALIB = os.path.join(ROOT, "camera_calibration/params/stereo_calib_params_from_matlab_full.npz")
OUT_PKL = os.path.join(ROOT, "data/trajectories/trajectories_3d_v2.pkl")
OUT_PNG = os.path.join(ROOT, "data/trajectories/rematch_diagnostic.png")

# 匹配阈值（矫正坐标系，像素）
MIN_OVERLAP = 20        # 最少共同帧数
MAX_MED_DY = 1.5        # 去极线漂移 dy0(t) 后的纵向偏差中位数上限（真匹配 σ≈0.3px，5σ 门）
COARSE_DY = 6.0         # 第一步估计极线漂移 dy0(t) 的粗纵向门 px
COARSE_PLANE_TOL = 5.0  # 估计 dy0(t) 用的高置信视差平面容差 px
DY0_BIN_FRAMES = 50     # 时变极线漂移 dy0(t) 分箱宽度（帧，50fps=1s）
DY0_ADAPTIVE = True     # True：自适应估计 dy0(t)；False：退回 dy0=0（对照用）
LAST_DY0_CURVE = None   # 最近一次 match_pairs 估计的 dy0(frame) 曲线（供 rematch_dino_common 同步去漂移）
DISP_RANGE = (300, 1100)  # 固定视差平面模式下的视差范围（兼容旧配置）
AUTO_DISP_RANGE = (50.0, 1800.0)  # 自动视差平面估计阶段的物理正视差宽窗（零场景先验）
MAX_DISP_STD = 30.0     # 视差波动上限（波幅小 → 深度近似不变 → 视差近恒定）
MIN_TRAJ_LEN = 30       # 参与匹配的最短轨迹
DEPTH_RANGE = (2500, 10000)  # 三角化后中位深度合理范围 mm（FS 实测 3.7–9m 加余量）
MAX_EXTENT_UV = 1500.0  # 单条轨迹水平跨度上限 mm（防 ID 串接）
ACCEPT_MED_DY = 1.5     # 片段级接受的去漂移 |dy| 中位数上限 px
# 视差平面（位置相关）：d_pred = a·x + b·y + c，在片段对的左图矫正坐标均值处评估。
# 默认 DISP_PLANE=None 且 DISP_PLANE_AUTO=True：零外部先验自动从当前左右 2D 轨迹 RANSAC 估计；
# 显式设为三元组 (a, b, c) 时按外部给定平面过滤；二者均关时不做视差平面过滤。
DISP_PLANE = None
DISP_PLANE_AUTO = True
DISP_PLANE_TOL = None   # None：自适应 TOL = max(5, P90(a_⊥) + 3·MAD_plane)；也可显式指定固定像素值
DISP_PLANE_TOL_MIN = 5.0  # 自适应容差下限 px（静水/微浪防过紧）
LAST_DISP_PLANE = None      # 最近一次 match_pairs 实际采用的视差平面系数（供下游共享）
LAST_DISP_PLANE_TOL = None  # 最近一次 match_pairs 实际采用的视差平面容差 px（供下游共享）


# ---------------- pickle 兼容桩类（轨迹对象的类定义在各 03 脚本里） ----------------
class Track:
    def __init__(self, track_id=None, initial_detection=None, frame_idx=None):
        self.id = track_id
        self.points = {}
        if initial_detection is not None:
            self.points = {frame_idx: initial_detection}

    def get_ordered_points(self):
        return [self.points[fi] for fi in sorted(self.points.keys())]


class UltraTrack(Track):
    pass


class WaveParticleTrack(Track):
    pass


class StrictTrack(Track):
    pass


class SimpleKalmanFilter:
    def __init__(self, initial_pos=None):
        self.x = np.zeros(4)
        self.P = np.eye(4)
        self.Q = np.eye(4)
        self.R = np.eye(2)
        self.dt = 1.0


class ImprovedKalmanFilter(SimpleKalmanFilter):
    pass


class ExtendedKalmanFilter(SimpleKalmanFilter):
    pass


class OptimizedExtendedKalmanFilter(SimpleKalmanFilter):
    pass


class UltraOptimizedKalmanFilter(SimpleKalmanFilter):
    pass


class WaveParticleKalmanFilter(SimpleKalmanFilter):
    pass


class StrictWaveKalmanFilter(SimpleKalmanFilter):
    pass


# ----------------------------------------------------------------------

def rectify_traj(traj, K, D, R_rect, P_rect):
    """轨迹 {frame: (x,y)} → 矫正坐标系下的 {frame: (x',y')}。

    canonical 2D 轨迹 pkl 的点已经在 npz 矫正图坐标系（实证见模块 docstring），
    故本函数直通——旧版在此 undistortPoints(R1/R2/P1/P2) 是重复矫正，
    导致匹配判据与三角化全部建立在错误坐标上。
    K/D/R_rect/P_rect 保留仅为兼容调用签名；
    若换成原始相机系轨迹（非 canonical），需恢复旧路径：
    cv2.undistortPoints(pts, K, D, R=R_rect, P=P_rect)。"""
    frames = sorted(traj.points.keys())
    pts = np.array([traj.points[f] for f in frames], dtype=np.float64)
    return frames, pts


def _estimate_dy0_curve(coarse_items, max_frame):
    """由粗候选中筛高置信 1-to-1 对，按时间分箱稳健估计极线垂直漂移 dy0(frame)。
    物理背景：经验性时变整体极线偏移（常值 ~1mrad 俯仰级标定残余 + 20s 内约 0.83px
    的缓变，控制 (u,v) 后斜率不变，确为时间效应；成因未定，支架蠕变/振动比热漂更可能），若门限与代价以 dy=0 为中心会截断早期真匹配并偏向
    邻近错配。稀疏工况自动退化到全局常数中位或 0。"""
    zeros = np.zeros(max_frame + 1, dtype=np.float64)
    if not DY0_ADAPTIVE or not coarse_items:
        return zeros

    # 选高置信种子对：视差紧贴平面、波动小、优先长重叠，做 1-to-1 去重
    seeds = [c for c in coarse_items
             if c["plane_err"] <= COARSE_PLANE_TOL and c["std_disp"] <= 15.0]
    long_seeds = [c for c in seeds if len(c["frames"]) >= 50]
    if len(long_seeds) >= 10:
        seeds = long_seeds
    if len(seeds) < 3:
        print(f"[极线漂移] 高置信种子不足 ({len(seeds)} 对)，dy0(t)=0")
        return zeros

    # 粗 1-to-1（按视差平面残差排序贪心去重，防同极线多候选混入）
    seeds.sort(key=lambda c: (c["plane_err"], -len(c["frames"])))
    used_l, used_r, uniq_seeds = set(), set(), []
    for c in seeds:
        if c["i"] in used_l or c["j"] in used_r:
            continue
        used_l.add(c["i"]); used_r.add(c["j"])
        uniq_seeds.append(c)

    if len(uniq_seeds) < 3:
        print(f"[极线漂移] 1-to-1 种子不足 ({len(uniq_seeds)} 对)，dy0(t)=0")
        return zeros

    all_f = np.concatenate([c["frames"] for c in uniq_seeds])
    all_dy = np.concatenate([c["dy"] for c in uniq_seeds])
    # 二次 MAD 剔除残余离群，保证 dy0 估自真匹配核
    med0 = float(np.median(all_dy))
    mad0 = max(1.4826 * float(np.median(np.abs(all_dy - med0))), 0.25)
    inlier = np.abs(all_dy - med0) <= 3.5 * mad0
    all_f, all_dy = all_f[inlier], all_dy[inlier]
    if len(all_f) < 100 or len(uniq_seeds) < 8:
        val = float(np.median(all_dy)) if len(all_dy) else med0
        print(f"[极线漂移] 稀疏模式（种子 {len(uniq_seeds)} 对 / {len(all_f)} 点）：常数 dy0 = {val:+.2f} px")
        return np.full(max_frame + 1, val, dtype=np.float64)

    # 按时间分箱求中位数，箱间线性插值 + 3 箱滑动均值轻平滑
    n_bins = max(1, (max_frame + DY0_BIN_FRAMES) // DY0_BIN_FRAMES)
    bx, by = [], []
    for b in range(n_bins):
        f0, f1 = b * DY0_BIN_FRAMES, (b + 1) * DY0_BIN_FRAMES
        m = (all_f >= f0) & (all_f < f1)
        if m.sum() >= 20:
            bx.append(float(np.median(all_f[m])))
            by.append(float(np.median(all_dy[m])))
    if len(bx) < 2:
        val = float(np.median(all_dy))
        print(f"[极线漂移] 有效时间箱不足，常数 dy0 = {val:+.2f} px")
        return np.full(max_frame + 1, val, dtype=np.float64)

    bx = np.array(bx, dtype=np.float64)
    by = np.array(by, dtype=np.float64)
    if len(by) >= 3:
        by_s = by.copy()
        by_s[1:-1] = 0.25 * by[:-2] + 0.5 * by[1:-1] + 0.25 * by[2:]
        by = by_s
    curve = np.interp(np.arange(max_frame + 1, dtype=np.float64), bx, by)
    print(f"[极线漂移] 时变 dy0(t)（种子 {len(uniq_seeds)} 对 / {len(all_f)} 点，"
          f"{len(bx)} 时间箱）：首={curve[0]:+.2f}, 中={curve[max_frame // 2]:+.2f}, "
          f"末={curve[-1]:+.2f} px（全局中位 {np.median(all_dy):+.2f} px）")
    return curve


def _support_size(left, right):
    graph = csr_matrix((np.ones(len(left), dtype=np.int8), (left, right)))
    return int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))


def _refine_plane(coef, X, disp, dy, left, right):
    """Fit maximum-cardinality, minimum-residual independent observations."""
    residual = np.abs(X @ coef - disp)
    core = residual <= 3.0
    if not core.any():
        return None
    dy_center = float(np.median(dy[core]))
    for _ in range(2):
        residual = np.abs(X @ coef - disp)
        eligible = np.flatnonzero((residual <= 5.0) & (np.abs(dy - dy_center) <= 2.5))
        if len(eligible) < 4:
            return None
        _, rows = np.unique(left[eligible], return_inverse=True)
        _, cols = np.unique(right[eligible], return_inverse=True)
        nr, nc = int(rows.max()) + 1, int(cols.max()) + 1
        # One private dummy column per left ID. A lost pair costs more than all
        # eligible residuals combined, so cardinality precedes distance.
        ix = np.arange(nr)
        graph = csr_matrix((np.r_[1.0 + residual[eligible], np.full(nr, 6.0 * nr + 1)],
                            (np.r_[rows, ix], np.r_[cols, nc + ix])), shape=(nr, nc + nr))
        a, b = min_weight_full_bipartite_matching(graph)
        observed = b < nc
        if observed.sum() < 4:
            return None
        lookup = {(r, c): k for r, c, k in zip(rows, cols, eligible)}
        keep = np.array([lookup[(r, c)] for r, c in zip(a[observed], b[observed])])
        coef, _, rank, _ = np.linalg.lstsq(X[keep], disp[keep], rcond=None)
        if rank < 3 or abs(coef[0]) > 0.7 or abs(coef[1]) > 1.5:
            return None
        dy_center = float(np.median(dy[keep]))
    return coef, keep


def _estimate_disp_plane(wide_items, seed=0):
    """零外部先验自动估计平均液面视差平面 d(u, v) = a·u + b·v + c。

    物理依据（不依赖静水照、光轴交点、标定板深度或标记物尺寸）：
    1. 随机撒布于自由面的标记物在跨多周期时间中位下退化为三维平均液面，
       投影到矫正双目像面严格服从仿射视差平面，且水平视角缩放 ∂u_R/∂u_L = 1 - a
       排除近掠射退化（|a| <= 0.7, |b| <= 1.5）；
    2. 同一刚性双目系统的真匹配共享一致的极线垂直偏移 dy，故以 |dy - dy0| <= 2.0 px
       作同带条件采样并在 ±3.0 px 紧容差下最大化 1-to-1 独立轨迹数，最后在全宽窗
       候选中做两轮 ±5.0 px 1-to-1 最小二乘精修。"""
    if len(wide_items) < 4:
        print(f"[视差平面-自动] 宽窗候选不足 ({len(wide_items)} 对)，跳过平面过滤")
        return None

    Xa = np.array([[c["mx"], c["my"], 1.0] for c in wide_items], dtype=np.float64)
    da = np.array([c["med_disp"] for c in wide_items], dtype=np.float64)
    dya = np.array([c["med_dy_raw"] for c in wide_items], dtype=np.float64)
    _, li_a = np.unique([c["i"] for c in wide_items], return_inverse=True)
    _, rj_a = np.unique([c["j"] for c in wide_items], return_inverse=True)

    # 稠密时用长重叠高纯度子集提速；稀疏（<=2000 候选）直接全集采样以防漏掉真匹配
    hi_idx = np.array(
        [k for k, c in enumerate(wide_items) if len(c["frames"]) >= 50 and c["std_disp"] <= 20.0],
        dtype=int,
    )
    use_hi = (len(wide_items) > 2000 and len(hi_idx) >= 200)
    if use_hi:
        X, d, dy_v, li, rj = Xa[hi_idx], da[hi_idx], dya[hi_idx], li_a[hi_idx], rj_a[hi_idx]
    else:
        X, d, dy_v, li, rj = Xa, da, dya, li_a, rj_a

    n = len(X)
    ord_dy = np.argsort(dy_v)
    X, d, dy_v, li, rj = X[ord_dy], d[ord_dy], dy_v[ord_dy], li[ord_dy], rj[ord_dy]
    left_b = np.searchsorted(dy_v, dy_v - 2.0, side="left")
    right_b = np.searchsorted(dy_v, dy_v + 2.0, side="right")

    rng = np.random.default_rng(seed)
    n_iter = 12000 if n <= 1000 else 4000
    batch = 512
    best_key = (-1, -1, -1e9)
    best_fit = None

    for start in range(0, n_iter, batch):
        bs = min(batch, n_iter - start)
        i0 = rng.integers(0, n, size=bs)
        lo, hi = left_b[i0], right_b[i0]
        span = hi - lo
        ok = span >= 3
        if not ok.any():
            continue
        i0, lo, span = i0[ok], lo[ok], span[ok]
        i1 = lo + rng.integers(0, span)
        i2 = lo + rng.integers(0, span)
        ok2 = (
            (i0 != i1) & (i0 != i2) & (i1 != i2)
            & (li[i0] != li[i1]) & (li[i0] != li[i2]) & (li[i1] != li[i2])
            & (rj[i0] != rj[i1]) & (rj[i0] != rj[i2]) & (rj[i1] != rj[i2])
        )
        if not ok2.any():
            continue
        idx = np.stack([i0[ok2], i1[ok2], i2[ok2]], axis=1)
        A = X[idx]
        ok3 = np.abs(np.linalg.det(A)) >= 1e-3
        if not ok3.any():
            continue
        coefs = np.linalg.solve(A[ok3], d[idx[ok3]][..., None])[..., 0]
        ok4 = (np.abs(coefs[:, 0]) <= 0.7) & (np.abs(coefs[:, 1]) <= 1.5)
        if not ok4.any():
            continue
        coefs = coefs[ok4]

        res_mat = np.abs(X @ coefs.T - d[:, None])
        in_mat = res_mat <= 3.0
        counts = in_mat.sum(axis=0)
        cand_cols = np.where(counts >= max(4, best_key[0]))[0]
        for col in cand_cols:
            m = in_mat[:, col]
            dy_med = float(np.median(dy_v[m]))
            m_dy = m & (np.abs(dy_v - dy_med) <= 2.0)
            if int(m_dy.sum()) < best_key[0]:
                continue
            left_dy, right_dy = li[m_dy], rj[m_dy]
            upper = min(np.count_nonzero(np.bincount(left_dy)), np.count_nonzero(np.bincount(right_dy)))
            if upper < max(4, best_key[0]):
                continue
            cnt_dy = _support_size(left_dy, right_dy)
            if cnt_dy < max(4, best_key[0]):
                continue
            cnt = cnt_dy if np.array_equal(m, m_dy) else _support_size(li[m], rj[m])
            key = (cnt_dy, cnt, -float(np.median(res_mat[m_dy, col])))
            if key <= best_key:
                continue
            # Only retire the prior hypothesis after the challenger passes
            # refinement. A degenerate winner cannot disable a valid plane.
            fit = _refine_plane(coefs[col], Xa, da, dya, li_a, rj_a)
            if fit is not None:
                best_key, best_fit = key, fit

    if best_fit is None:
        print("[视差平面-自动] 无可精修的 1-to-1 平面，跳过平面过滤")
        return None
    coef, keep = best_fit
    res_f = np.abs(Xa[keep] @ coef - da[keep])
    plane = (float(coef[0]), float(coef[1]), float(coef[2]))
    pool_tag = "长重叠高纯度池" if use_hi else "全宽窗池"
    print(
        f"[视差平面-自动] d = {plane[0]:.3e}·x {plane[1]:+.3e}·y {plane[2]:+.1f} "
        f"({pool_tag} {n}/{len(wide_items)}, ±3px 1-to-1={best_key[0]} 对, "
        f"±5px 精修={len(keep)} 对, 残差中位 {np.median(res_f):.2f}px)"
    )
    return plane


def _estimate_plane_tol(plane, wide_items, rect_left, rect_right, pos_l, pos_r):
    """由当前平均液面平面的 1-to-1 高置信内点自洽估计视差走廊半宽：
        TOL = max(DISP_PLANE_TOL_MIN, P90(a_⊥) + 3 * MAD_plane)
    其中 r_k(t) = d_k(t) - (a·u_k(t) + b·v_k(t) + c) 为逐帧扣去平均液面后的纯波浪
    视差高程投影，a_⊥ = 0.5 * (P95(r_k) - P5(r_k)) 为单侧视差波幅，MAD_plane 为平面
    拟合与标定残差尺度。换不同波高或相机距时自动按物理幅度缩放，无需手调像素阈值。"""
    pa, pb, pc = plane
    scored = []
    for c in wide_items:
        pe = abs(c["med_disp"] - (pa * c["mx"] + pb * c["my"] + pc))
        if pe <= COARSE_PLANE_TOL:
            scored.append((pe, c))
    scored.sort(key=lambda x: x[0])

    # 按残差升序贪心取 1-to-1 高置信内点，防同极线多候选混入
    ul, ur, inliers, res_list = set(), set(), [], []
    for pe, c in scored:
        if c["i"] in ul or c["j"] in ur:
            continue
        ul.add(c["i"])
        ur.add(c["j"])
        inliers.append(c)
        res_list.append(pe)

    if len(inliers) < 4:
        fallback = 12.0
        print(f"[视差容差-自动] 高置信内点不足 ({len(inliers)} 对)，回退 TOL = {fallback:.1f}px")
        return fallback

    mad_plane = 1.4826 * float(np.median(res_list))
    long_inliers = [c for c in inliers if len(c["frames"]) >= 50]
    amp_items = long_inliers if len(long_inliers) >= 5 else inliers

    wave_amps = []
    for c in amp_items:
        i, j, frames = c["i"], c["j"], c["frames"]
        pl, pr = rect_left[i][1], rect_right[j][1]
        il = [pos_l[i][int(f)] for f in frames]
        ir = [pos_r[j][int(f)] for f in frames]
        u, v = pl[il, 0], pl[il, 1]
        r = (u - pr[ir, 0]) - (pa * u + pb * v + pc)
        wave_amps.append(0.5 * float(np.percentile(r, 95) - np.percentile(r, 5)))

    a_p90 = float(np.percentile(wave_amps, 90))
    tol = max(DISP_PLANE_TOL_MIN, a_p90 + 3.0 * mad_plane)
    print(
        f"[视差容差-自动] TOL = {tol:.1f}px "
        f"(P90 波幅 a_⊥={a_p90:.2f}px + 3×MAD {3.0 * mad_plane:.2f}px，"
        f"内点 {len(amp_items)}/{len(inliers)} 对)"
    )
    return float(tol)


def match_pairs(rect_left, rect_right):
    """rect_*: list of (frames, pts[N,2])。返回 [(iL, jR, stats)]。
    三阶段零先验匹配（2026-12 升级）：
    1. 宽窗扫描并自动 RANSAC 估计平均液面视差平面（或采用外部给定 DISP_PLANE）；
    2. 由视差平面内高置信对自适应估计时变极线垂直偏移 dy0(t)；
    3. 按片段中位数 median(|dy − dy0(t)|) ≤ MAX_MED_DY 精筛并做匈牙利 1-to-1 指派。"""
    nL, nR = len(rect_left), len(rect_right)
    pos_l = [{f: k for k, f in enumerate(fl)} for fl, _ in rect_left]
    pos_r = [{f: k for k, f in enumerate(fr)} for fr, _ in rect_right]
    fsets_r = [set(fr) for fr, _ in rect_right]
    max_frame = 0
    for fl, _ in rect_left:
        if fl:
            max_frame = max(max_frame, int(fl[-1]))
    for fr, _ in rect_right:
        if fr:
            max_frame = max(max_frame, int(fr[-1]))

    use_auto_plane = (DISP_PLANE is None and DISP_PLANE_AUTO)
    d_lo, d_hi = AUTO_DISP_RANGE if use_auto_plane else DISP_RANGE
    coarse_gate = max(COARSE_DY, MAX_MED_DY) if DY0_ADAPTIVE else MAX_MED_DY

    # 预计算每条轨迹的时间与 x/y 包围盒，做 100% 数学等价无损剪枝
    meta_l = [
        (fl[0], fl[-1], float(pl[:, 0].min()), float(pl[:, 0].max()),
         float(pl[:, 1].min()), float(pl[:, 1].max()))
        if fl else (0, -1, 0.0, 0.0, 0.0, 0.0)
        for fl, pl in rect_left
    ]
    meta_r = [
        (fr[0], fr[-1], float(pr[:, 0].min()), float(pr[:, 0].max()),
         float(pr[:, 1].min()), float(pr[:, 1].max()))
        if fr else (0, -1, 0.0, 0.0, 0.0, 0.0)
        for fr, pr in rect_right
    ]

    wide_items = []
    for i, (fl, pl) in enumerate(rect_left):
        if not fl:
            continue
        f0l, f1l, x0l, x1l, y0l, y1l = meta_l[i]
        fset_l = set(fl)
        for j, (fr, pr) in enumerate(rect_right):
            if not fr:
                continue
            f0r, f1r, x0r, x1r, y0r, y1r = meta_r[j]
            if min(f1l, f1r) - max(f0l, f0r) + 1 < MIN_OVERLAP:
                continue
            if y0l - y1r > coarse_gate or y0r - y1l > coarse_gate:
                continue
            if x1l - x0r < d_lo or x0l - x1r > d_hi:
                continue
            inter = fset_l & fsets_r[j]
            if len(inter) < MIN_OVERLAP:
                continue
            common = sorted(inter)
            il = [pos_l[i][f] for f in common]
            ir = [pos_r[j][f] for f in common]
            dy = pl[il, 1] - pr[ir, 1]
            if float(np.median(np.abs(dy))) > coarse_gate:
                continue
            disp = pl[il, 0] - pr[ir, 0]
            med_disp, std_disp = float(np.median(disp)), float(disp.std())
            if not (d_lo <= med_disp <= d_hi):
                continue
            if std_disp > MAX_DISP_STD:
                continue
            wide_items.append({
                "i": i, "j": j,
                "frames": np.asarray(common, dtype=int),
                "dy": dy, "med_dy_raw": float(np.median(dy)),
                "med_disp": med_disp, "std_disp": std_disp,
                "mx": float(pl[il, 0].mean()), "my": float(pl[il, 1].mean()),
                "plane_err": 0.0,
            })

    global LAST_DISP_PLANE, LAST_DISP_PLANE_TOL, LAST_DY0_CURVE
    if DISP_PLANE is not None:
        active_plane = tuple(float(v) for v in DISP_PLANE)
    elif DISP_PLANE_AUTO:
        active_plane = _estimate_disp_plane(wide_items)
    else:
        active_plane = None
    LAST_DISP_PLANE = active_plane

    if active_plane is not None:
        if DISP_PLANE_TOL is not None:
            active_tol = float(DISP_PLANE_TOL)
        else:
            active_tol = _estimate_plane_tol(
                active_plane, wide_items, rect_left, rect_right, pos_l, pos_r
            )
        LAST_DISP_PLANE_TOL = active_tol
        coarse_items = []
        n_plane_rej = 0
        pa, pb, pc = active_plane
        for c in wide_items:
            d_pred = pa * c["mx"] + pb * c["my"] + pc
            pe = abs(c["med_disp"] - d_pred)
            if pe > active_tol:
                n_plane_rej += 1
                continue
            c["plane_err"] = pe
            coarse_items.append(c)
        mode_tag = "固定" if DISP_PLANE is not None else "自动"
        print(f"[视差平面-{mode_tag}] d = {pa:.3e}·x {pb:+.3e}·y "
              f"{pc:+.1f}，TOL={active_tol:.1f}px：保留 {len(coarse_items)} 对，拒绝 {n_plane_rej} 对")
    else:
        LAST_DISP_PLANE_TOL = None
        coarse_items = wide_items

    dy0_curve = _estimate_dy0_curve(coarse_items, max_frame)
    LAST_DY0_CURVE = dy0_curve

    cost = np.full((nL, nR), np.inf)
    stats_grid = {}
    for c in coarse_items:
        dy_corr = c["dy"] - dy0_curve[c["frames"]]
        med_dy = float(np.median(np.abs(dy_corr)))
        if med_dy > MAX_MED_DY:
            continue
        i, j = c["i"], c["j"]
        cost[i, j] = med_dy + 0.05 * c["std_disp"]
        stats_grid[(i, j)] = (len(c["frames"]), med_dy, c["med_disp"], c["std_disp"], c["plane_err"])

    BIG = 1e9
    ok_r = np.isfinite(cost).any(axis=1)
    ok_c = np.isfinite(cost).any(axis=0)
    hungarian = []
    if ok_r.any() and ok_c.any():
        sub = cost[np.ix_(ok_r, ok_c)]
        sub = np.where(np.isfinite(sub), sub, BIG)
        rr, cc = linear_sum_assignment(sub)
        ridx, cidx = np.where(ok_r)[0], np.where(ok_c)[0]
        for r, col in zip(rr, cc):
            if sub[r, col] < BIG:
                i, j = ridx[r], cidx[col]
                hungarian.append((i, j, stats_grid[(i, j)]))
    if hungarian:
        pe = np.array([st[4] for _, _, st in hungarian])
        md = np.array([st[1] for _, _, st in hungarian])
        print(f"[精配] 匈牙利 {len(hungarian)} 对 | 去漂移|dy| 中位 {np.median(md):.2f}px "
              f"p90 {np.percentile(md, 90):.2f}px | 视差平面残差 中位 {np.median(pe):.2f}px "
              f"p90 {np.percentile(pe, 90):.2f}px (>5px 占 {np.mean(pe > 5.0):.1%})")
    # 全部通过硬过滤的候选对（片段级，未经 1-to-1 约束）
    candidates = [(i, j, st) for (i, j), st in stats_grid.items()]
    return hungarian, candidates


def triangulate_pairs(pairs, rect_left, rect_right, raw_left, raw_right, P1, P2, R1=None):
    """对匹配对按共同帧三角化（矫正双目；输入点已在矫正图坐标系）：
    1) canonical 2D 轨迹点已是矫正像素（实证见模块 docstring），分别用 P1[:,:3]、
       P2[:,:3] 归一化即得矫正系光线——无畸变、不再旋转；
    2) 以 P1r=[I|0]、P2r=[I|t'] 三角化（t'=inv(P2[:,:3])@P2[:,3]，≈(-B,0,0)）；
    3) 结果左乘 R1.T 转回原左目坐标系输出（行向量写法 xyz @ R1）。
    R1 优先用显式传入参数；缺省时兼容旧调用方回退到模块级全局 R1。"""
    if R1 is None:
        R1 = globals().get("R1")
        if R1 is None:
            raise ValueError("triangulate_pairs 需要传入 R1（或先设置 rematch_rectified.R1）")
    K1_rect_inv = np.linalg.inv(P1[:, :3])
    K2_rect_inv = np.linalg.inv(P2[:, :3])
    t_rect = K2_rect_inv @ P2[:, 3]
    P1r = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2r = np.hstack([np.eye(3), t_rect.reshape(3, 1)])
    trajs_3d = []
    for iL, jR, _st in pairs:
        fl, _ = rect_left[iL]
        fr, _ = rect_right[jR]
        common = sorted(set(fl) & set(fr))
        pl = np.array([raw_left[iL].points[f] for f in common], dtype=np.float64)
        pr = np.array([raw_right[jR].points[f] for f in common], dtype=np.float64)
        pl_n = (K1_rect_inv @ np.c_[pl, np.ones(len(pl))].T).T[:, :2]
        pr_n = (K2_rect_inv @ np.c_[pr, np.ones(len(pr))].T).T[:, :2]
        pts4 = cv2.triangulatePoints(P1r, P2r, pl_n.T, pr_n.T)
        xyz = (pts4[:3] / pts4[3]).T
        xyz = xyz @ R1  # 行向量写法：X_cam1 = R1.T @ X_rect
        trajs_3d.append(np.c_[common, xyz])
    return trajs_3d


def point_residuals(kept, kept_pairs, left, right, curve):
    """Signed per-point vertical disparity in the original triangulation order.

    The selection gate is a segment median. Individual exceedances remain
    in the primary product. A frame mismatch is never filled by reprojection.
    """
    if len(kept) != len(kept_pairs):
        raise ValueError("Mismatched retained tracks and stereo pairs")
    raw, frame = [], []
    offsets = [0]
    for track, (i, j, _) in zip(kept, kept_pairs):
        a, b = left[i].points, right[j].points
        common = sorted(a.keys() & b.keys())
        if not np.array_equal(common, track[:, 0]):
            raise ValueError("Stereo frames do not match the 3D trajectory")
        frame.extend(common)
        raw.extend(float(a[f][1]) - float(b[f][1]) for f in common)
        offsets.append(len(frame))
    frame = np.asarray(frame, dtype=np.int64)
    if frame.size and (curve is None or frame.min() < 0 or frame.max() >= len(curve)):
        raise ValueError("Missing drift calibration for retained frames")
    dy0 = np.asarray(curve)[frame] if frame.size else np.empty(0)
    raw = np.asarray(raw, dtype=float)
    if not np.isfinite(raw - dy0).all():
        raise ValueError("Non-finite vertical residual")
    return dict(offsets=np.asarray(offsets), frame=frame, dy_raw_px=raw,
                dy0_px=dy0, dy_corrected_px=raw - dy0)


def dy_input_hashes(left, right, calibration):
    return dict(left_sha256=file_sha256(left), right_sha256=file_sha256(right),
                calibration_sha256=file_sha256(calibration))


def match_hashes(left, right, calibration, *, hung_only, auto_plane, plane, tolerance,
                 detections=None, descriptors=None):
    """Bind configured options, even when two settings happen to produce identical rows."""
    hashes = dy_input_hashes(left, right, calibration)
    config = dict(hung_only=hung_only, auto_plane=auto_plane, plane=plane, tolerance=tolerance,
                  continuity="sjtu50_v1" if detections is not None else None)
    hashes["match_config_json"] = json.dumps(config, sort_keys=True, allow_nan=False)
    modules = ["rematch_dino_v2", "rematch_rectified", "rematch_dino_common", "archive_pairs"]
    if detections is not None:
        modules.extend(["stereo_continuity", "detection_output"])
        for side, path in zip(("left", "right"), detections, strict=True):
            hashes[side + "_detections_sha256"] = file_sha256(path)
            hashes[side + "_meta_sha256"] = file_sha256(sidecar_path(path, "_meta"))
    if not hung_only:
        for side, path in zip(("left", "right"), descriptors, strict=True):
            hashes[side + "_descriptors_sha256"] = file_sha256(path)
    for module in modules:
        hashes[module + "_sha256"] = file_sha256(Path(__file__).with_name(module + ".py"))
    return hashes


def production_match_hashes(left, right, calibration, det_left, det_right):
    return match_hashes(left, right, calibration, hung_only=True, auto_plane=True,
                        plane=None, tolerance=None, detections=(det_left, det_right))


def save_point_residuals(primary, residuals, source_hashes):
    """Write an optional annotation, leaving legacy trajectory schemas intact."""
    primary = Path(primary)
    path = primary.with_name(primary.stem + "_dy.npz")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        np.savez_compressed(temp, trajectory_sha256=file_sha256(primary),
                            convention="y_left - y_right - dy0(frame), rectified pixels",
                            **source_hashes, **residuals)
        os.replace(temp, path)
    absolute = np.abs(residuals["dy_corrected_px"])
    print(f"[逐点纵差] {path} | " + " | ".join(
        f">{k:g}px: {int((absolute > k).sum())}/{len(absolute)}" for k in (1.5, 5, 10)))


def load_point_residuals(primary, *, source_hashes=None):
    """Verify alignment against the primary file and, if provided, both 2D inputs."""
    primary = Path(primary)
    with writer_lock(primary):
        with np.load(primary.with_name(primary.stem + "_dy.npz")) as audit:
            if str(audit["trajectory_sha256"]) != file_sha256(primary):
                raise ValueError("Vertical residuals belong to another trajectory archive")
            if source_hashes and any(str(audit[k]) != v for k, v in source_hashes.items()):
                raise ValueError("Vertical residuals belong to different 2D tracks or calibration")
            with primary.open("rb") as f:
                tracks = pickle.load(f)
            frame, offsets = audit["frame"], audit["offsets"]
            dy = audit["dy_corrected_px"]
            if (not np.issubdtype(offsets.dtype, np.integer)
                    or not np.array_equal(offsets, np.cumsum([0] + list(map(len, tracks))))
                    or frame.shape != (offsets[-1],) or dy.shape != frame.shape
                    or not np.isfinite(dy).all()
                    or not np.array_equal(dy, audit["dy_raw_px"] - audit["dy0_px"])):
                raise ValueError("Invalid vertical residual annotation")
            if "match_config_json" in audit and json.loads(str(audit["match_config_json"]))["continuity"]:
                keep, src_frame = audit["source_keep"], audit["source_frame"]
                src_offsets, src_dy = audit["source_offsets"], audit["source_dy_corrected_px"]
                if (keep.dtype != bool or keep.ndim != 1 or src_offsets.shape != offsets.shape
                        or not np.issubdtype(src_offsets.dtype, np.integer)
                        or src_offsets[0] != 0 or src_offsets[-1] != len(keep)
                        or np.any(np.diff(src_offsets) < 0)
                        or src_frame.shape != keep.shape or src_dy.shape != keep.shape
                        or audit["source_suspect_merge"].shape != keep.shape
                        or not np.array_equal(np.r_[0, keep.cumsum()][src_offsets], offsets)
                        or not np.array_equal(src_frame[keep], frame)
                        or not np.array_equal(src_dy[keep], dy)):
                    raise ValueError("Invalid stereo continuity provenance")
    for track, start, end in zip(tracks, offsets, offsets[1:]):
        if not np.array_equal(track[:, 0], frame[start:end]):
            raise ValueError("Vertical residual frames do not match trajectory")
    return tracks, np.split(dy, offsets[1:-1]) if tracks else []


def tracks_with_dy_limit(primary, limit_px):
    """Sensitivity analysis only. Preserve track indices and absolute frames."""
    if not np.isfinite(limit_px) or limit_px < 0:
        raise ValueError("Expected a finite, nonnegative residual limit")
    tracks, residuals = load_point_residuals(primary)
    return [track[np.abs(dy) <= limit_px] for track, dy in zip(tracks, residuals)]


if __name__ == "__main__":
    import sys
    # 可选命令行覆盖输入/输出（默认验证过的 *_optimized.pkl → trajectories_3d_v2.pkl）
    traj_l_path = sys.argv[1] if len(sys.argv) > 1 else TRAJ_L
    traj_r_path = sys.argv[2] if len(sys.argv) > 2 else TRAJ_R
    out_pkl = sys.argv[3] if len(sys.argv) > 3 else OUT_PKL
    out_png = sys.argv[4] if len(sys.argv) > 4 else OUT_PNG
    hashes = dy_input_hashes(traj_l_path, traj_r_path, CALIB)
    with open(traj_l_path, "rb") as f:
        raw_left = pickle.load(f)
    with open(traj_r_path, "rb") as f:
        raw_right = pickle.load(f)
    calib = np.load(CALIB)
    KL, DL = calib["K_left"], calib["D_left"].ravel()
    KR, DR = calib["K_right"], calib["D_right"].ravel()
    R1, R2, P1, P2 = calib["R1"], calib["R2"], calib["P1"], calib["P2"]

    raw_left = [t for t in raw_left if len(t.points) >= MIN_TRAJ_LEN]
    raw_right = [t for t in raw_right if len(t.points) >= MIN_TRAJ_LEN]
    print(f"参与匹配：左 {len(raw_left)} 条，右 {len(raw_right)} 条")

    rect_left = [rectify_traj(t, KL, DL, R1, P1) for t in raw_left]
    rect_right = [rectify_traj(t, KR, DR, R2, P2) for t in raw_right]

    hungarian, candidates = match_pairs(rect_left, rect_right)
    print(f"匈牙利 1-to-1 匹配 {len(hungarian)} 对；硬过滤全部候选 {len(candidates)} 对")
    if hungarian:
        st = np.array([p[2] for p in hungarian])
        print(f"  [匈牙利] 共同帧 med={int(np.median(st[:,0]))} | "
              f"|dy|中位 med={np.median(st[:,1]):.2f}px | 视差 med={np.median(st[:,2]):.0f}px")

    # 片段级接受：候选中 |dy| 中位数 ≤ ACCEPT_MED_DY 的全部采用。
    # 同一粒子被跟踪器断成多段时，每个片段对都给出独立的 3D 时空采样——
    # 对波场拟合而言是更多数据而非冗余（重复点随后按帧去重）。
    pairs = sorted(candidates, key=lambda p: p[2][1])
    pairs = [p for p in pairs if p[2][1] <= ACCEPT_MED_DY]
    print(f"片段级接受（|dy|中位 ≤ {ACCEPT_MED_DY}px）：{len(pairs)} 对")
    if pairs:
        st = np.array([p[2] for p in pairs])
        print(f"  [片段级] 共同帧 med={int(np.median(st[:,0]))} | "
              f"|dy|中位 med={np.median(st[:,1]):.2f}px | 视差 med={np.median(st[:,2]):.0f}px")

    trajs_3d = triangulate_pairs(pairs, rect_left, rect_right,
                                 raw_left, raw_right, P1, P2)

    # 质量过滤：深度范围 + 水平跨度
    kept, accepted = [], []
    for tr, pair in zip(trajs_3d, pairs):
        z_med = np.median(tr[:, 3])
        extent = max(np.ptp(tr[:, 1]), np.ptp(tr[:, 2])
                   )
        if DEPTH_RANGE[0] <= z_med <= DEPTH_RANGE[1] and extent <= MAX_EXTENT_UV:
            kept.append(tr)
            accepted.append(pair)
    print(f"三角化后质量过滤：{len(kept)}/{len(trajs_3d)} 条保留")
    # 注意：保持按片段分组的输出（不在此去重合并）——系统深度偏差是逐片段的，
    # 下游 run_real_pinn 的逐轨迹 debias 必须在片段粒度上做；
    # 跨片段的重复点由下游在 debias 之后按 (帧,位置) 去重。
    if kept:
        allpts = np.vstack(kept)
        print(f"  总点数 {len(allpts)}（含跨片段重复），帧范围 "
              f"{int(allpts[:,0].min())}..{int(allpts[:,0].max())}")
        print(f"  X [{allpts[:,1].min():.0f}, {allpts[:,1].max():.0f}] mm, "
              f"Y [{allpts[:,2].min():.0f}, {allpts[:,2].max():.0f}] mm, "
              f"Z med {np.median(allpts[:,3]):.0f} mm")

    residuals = point_residuals(kept, accepted, raw_left, raw_right, LAST_DY0_CURVE)
    if hashes != dy_input_hashes(traj_l_path, traj_r_path, CALIB):
        raise RuntimeError("Stereo inputs changed during matching")
    with writer_lock(out_pkl):
        with open(out_pkl, "wb") as f:
            pickle.dump(kept, f)
        save_point_residuals(out_pkl, residuals, hashes)
    print(f"已保存 {out_pkl}")

    # 诊断图：匹配对的矫正轨迹 dy/disp 随帧变化 + 3D 散点
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15, 5))
    ax0 = fig.add_subplot(131)
    for k, (iL, jR, _s) in enumerate(pairs[:20]):
        fl, pl = rect_left[iL]
        fr, pr = rect_right[jR]
        common = sorted(set(fl) & set(fr))
        dy = [pl[fl.index(f), 1] - pr[fr.index(f), 1] for f in common]
        ax0.plot(common, dy, lw=0.8)
    ax0.set_title("rectified dy vs frame (first 20 pairs)")
    ax0.set_xlabel("frame"); ax0.set_ylabel("dy (px)")
    ax1 = fig.add_subplot(132)
    for k, (iL, jR, _s) in enumerate(pairs[:20]):
        fl, pl = rect_left[iL]
        fr, pr = rect_right[jR]
        common = sorted(set(fl) & set(fr))
        dp = [pl[fl.index(f), 0] - pr[fr.index(f), 0] for f in common]
        ax1.plot(common, dp, lw=0.8)
    ax1.set_title("disparity vs frame")
    ax1.set_xlabel("frame"); ax1.set_ylabel("disp (px)")
    ax2 = fig.add_subplot(133, projection="3d")
    for tr in kept:
        ax2.plot(tr[:, 1], tr[:, 2], tr[:, 3], lw=0.6)
    ax2.set_title(f"3D trajectories (n={len(kept)})")
    ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_zlabel("Z")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    print(f"已保存 {out_png}")
