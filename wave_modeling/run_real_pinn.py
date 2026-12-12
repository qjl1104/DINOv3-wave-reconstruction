# wave_modeling/run_real_pinn.py
"""
真实数据端到端实验：生产 3D 轨迹 →
PCA 主平面坐标 → PINN v2 训练 → 留出片段评估。

输入格式（rematch_dino_v2.py 的输出）：list[np.ndarray]，每条 (N,4)：
frame（绝对帧号）, X, Y, Z（mm，相机1坐标系）。片段普遍有缺帧
（46/47 条），frame 列才是真帧号。

坐标处理：相机俯视视角下水面在相机坐标系中是倾斜平面，直接对 Z 取
残差会混入倾角放大（曾出现拟合平面"倾角 84.7°"的伪影）。改为 PCA：
SVD 求点云主平面，η 沿指向水面上方左相机的法向为正，(u,v) 为面内坐标。

时间单位：pca_plane_coords 已按 FPS=50 把帧号换算为秒，c 单位即 mm/s。
c 默认可学习（learn_c=True，初值 1500 mm/s；--c 可改为固定值）。
注意：PDE 为无色散波动方程，单色波下最优 c 即数据自身的 ω/k，
反演值（~1993 mm/s）与互谱测速同源，只说明 c 可辨识，不构成独立物理互证。
（旧注释"c≈730、深水被排除、浅水 h≈55mm"系 07-23 匹配修复前的幻影几何，已证伪。）

留出评估的泄漏防控（2026-07 评审修复）：
- train/test 按【片段】划分（整段进一侧，固定 seed），不再随机散点划分——
  同一片段 50fps 相邻样本相距 0.02s，随机划分让每个测试点都有训练点贴脸，
  留出 R² 退化为插值技能 + 直推式（transduction）泄漏；
- PCA 平面、MAD 阈值、归一化 bounds 只用训练片段拟合，再套用到测试片段；
- 逐片段 debias 用各片段自身中位数（每片段一个常数，不跨片段共享信息，
  测试片段用自身中位数不构成泄漏）；
- 跨片段去重在 train/test 内部分别进行（跨侧均值合并同样混合两侧信息）。

独立复核可指定 --split-mode cluster，用双侧源 ID 的连通分量划分。
--debias-mode harmonic 仅改变短训练段常量，主评分仍用逐段去中位数的相同标签。
"""

import argparse
import hashlib
import json
import os
import pickle
import re
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinn_v2 import PINNWaveV2, train_pinn  # noqa: E402
if __package__:
    from .production_paths import OUT, PKL
else:
    from production_paths import OUT, PKL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FPS = 50.0          # 采集帧率（刘晔恒论文：50 Hz）
C_THEORY = 1976.0   # 名义 0.79 Hz 的线性深水相速，mm/s
DEFAULT_C_INIT = 1500.0
SPLIT = dict(min_len=20, test_frac=0.2, seed=0)


def training_config(*, rotated=True, learn_c=True, c_init=DEFAULT_C_INIT,
                    split_mode="segment", debias_mode="median"):
    return dict(
        version=2, fps=FPS, split=dict(SPLIT), model_seed=0, rotated=rotated,
        split_mode=split_mode, debias_mode=debias_mode,
        learn_c=learn_c, c_init=c_init,
        arch=dict(hidden_layers=3, hidden_units=64, num_freqs=128,
                  sigmas=(0.5, 0.3 if rotated else 0.5, 8.0), learn_B=True),
        train=dict(epochs=2500, lr=1e-3, lambda_phys=1.0, n_colloc=2048,
                   mode="shallow", warmup_frac=0.4, seed=0),
    )


def validate_target(pkl, output, tag, fixed_c, initial_c, split_mode="segment", debias_mode="median"):
    if tag and not re.fullmatch(r"[A-Za-z0-9_-]+", tag.strip("_")):
        raise ValueError("Use a nonempty filename tag containing letters, digits, '-' or '_'.")
    for speed in (fixed_c, initial_c):
        if speed is not None and (not np.isfinite(speed) or speed <= 0):
            raise ValueError("Wave speed must be finite and positive")
    experiment = (fixed_c is not None or initial_c != DEFAULT_C_INIT or Path(pkl).resolve() != Path(PKL).resolve()
                  or split_mode != "segment" or debias_mode != "median")
    if experiment and not tag and Path(output).resolve() == Path(OUT).resolve():
        raise ValueError("For a non-production run specify --tag or an independent --output-dir.")


def validate_production_config(ck):
    expected = training_config()
    if (ck.get("training_config") != expected or ck.get("learn_c") is not True
            or ck.get("arch") != expected["arch"]
            or ck.get("split_mode", "segment") != "segment"
            or ck.get("debias_mode", "median") != "median"):
        raise ValueError("Missing or different PINN training configuration")
    speed = float(ck["model"]["log_c"].exp())
    if not np.isfinite(speed) or speed <= 0 or not np.isclose(speed, ck["c_rec"]):
        raise ValueError("Invalid or inconsistent checkpoint speed")


def load_trajectories(pkl_path, min_len=20):
    """v2 格式：每条 (N,4) = [frame, X, Y, Z]。"""
    with open(pkl_path, "rb") as f:
        trajs = pickle.load(f)
    return [np.asarray(t, dtype=np.float64) for t in trajs if len(t) >= min_len]


def elevation_sign(centroid, normal):
    """Convert a signed model normal to elevation toward the above-water left camera."""
    distance = float(-np.dot(centroid, normal))
    if not np.isfinite(distance) or abs(distance) < 1e-9:
        raise ValueError("Cannot orient the plane relative to the left camera at the origin")
    return 1.0 if distance > 0 else -1.0


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pca_plane_coords(trajs, basis=None):
    """PCA 拟合平均水面：返回 (series, c0, n, vt)，series 为逐片段
    [u, v, eta, t(s)]，eta 为法向残差（mm），t 由帧号换算为秒。
    basis=(c0, vt) 给定时跳过拟合直接套用——用于把训练片段上拟合的
    平面应用到留出片段（预处理不外泄测试分布）。"""
    if basis is None:
        allpts = np.vstack([t[:, 1:4] for t in trajs])
        c0 = allpts.mean(axis=0)
        _, _, vt = np.linalg.svd(allpts - c0, full_matrices=False)
        vt[2] *= elevation_sign(c0, vt[2])
    else:
        c0, vt = basis
    e_u, e_v, n = vt[0], vt[1], vt[2]  # 法向 n 是最小奇异值方向
    series = []
    for t in trajs:
        d = t[:, 1:4] - c0
        series.append(np.c_[d @ e_u, d @ e_v, d @ n, t[:, 0] / FPS])
    return series, c0, n, vt


def _mad_filter(series, ref=None):
    """稳健剔除法向离群点（跟踪噪声导致的瞬间跳点）。
    ref=(eta_med, thr) 给定时直接套用（训练片段拟合 → 留出片段）。"""
    if ref is None:
        eta = np.vstack(series)[:, 2]
        eta_med = np.median(eta)
        thr = 5 * max(1.4826 * np.median(np.abs(eta - eta_med)), 1e-6)
    else:
        eta_med, thr = ref
    series = [s[np.abs(s[:, 2] - eta_med) < thr] for s in series]
    return series, eta_med, thr


def _debias(series):
    """Each segment is centered on its own median, including held-out segments.
    Scores describe relative oscillation; short segments can lose some amplitude.
    """
    out = []
    for s in series:
        if len(s) == 0:      # MAD 后可能整段剔空，median 会 nan + RuntimeWarning
            continue
        s = s.copy()
        s[:, 2] -= np.median(s[:, 2])
        out.append(s)
    return out


def harmonic_offset(s, frequency):
    """Fit the intercept at a fixed training frequency, using actual sampling times.

    A very short arc cannot separate an offset from the oscillation reliably.
    Retain the median in that case. No amplitude or phase is borrowed across tracks.
    """
    if not np.isfinite(frequency) or not 0 < frequency < FPS / 2:
        raise ValueError("Invalid training frequency")
    phase = 2 * np.pi * frequency * (s[:, 3] - s[0, 3])
    design = np.column_stack((np.ones(len(s)), np.cos(phase), np.sin(phase)))
    coef, _, rank, sv = np.linalg.lstsq(design, s[:, 2], rcond=None)
    if rank < 3 or sv[0] > 20 * sv[-1]:
        return float(np.median(s[:, 2])), False
    return float(coef[0]), True


def adjust_short_tracks(series, frequency, threshold=63):
    """Adjust the DC level of short training tracks only, preserving every point."""
    adjusted, used, fallback = [], 0, 0
    for track in series:
        s = track.copy()
        if len(s) < threshold:
            offset, ok = harmonic_offset(s, frequency)
            s[:, 2] -= offset
            used += int(ok)
            fallback += int(not ok)
        adjusted.append(s)
    return adjusted, dict(frequency_hz=float(frequency), threshold=threshold,
                          adjusted=used, median_fallback=fallback)


def dedup_groups(allpts):
    key = np.c_[np.round(allpts[:, 3] * FPS),
                np.round(allpts[:, 0] / 10), np.round(allpts[:, 1] / 10)]
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def group_means(values, groups):
    counts = np.bincount(groups)
    return np.column_stack([np.bincount(groups, weights=column) / counts for column in values.T])


def _dedup(series):
    """跨片段重复点去重，按 (帧, u/v 10mm 网格) 分组取均值。"""
    allpts = np.vstack(series)
    return group_means(allpts, dedup_groups(allpts))


def length_metrics(series, errors, threshold=63):
    """Use post-MAD observation counts. Keep mixed dedup cells in their own group."""
    lengths = np.array([len(t) for t in series])
    groups = dedup_groups(np.vstack(series))
    short = np.repeat(lengths < threshold, lengths)
    n_short = np.bincount(groups, weights=short)
    n_long = np.bincount(groups, weights=~short)
    sq = np.square(np.asarray(errors, dtype=float).reshape(-1))
    if len(sq) != len(n_short) or not np.all(np.isfinite(sq)):
        raise ValueError("Expected one finite error per held-out cell")
    total = sq.sum()
    result = {}
    for key, mask in (("short", n_long == 0), ("long", n_short == 0),
                      ("mixed", (n_short > 0) & (n_long > 0))):
        result[key] = dict(points=int(mask.sum()),
                           rmse_mm=float(np.sqrt(sq[mask].mean())) if mask.any() else None,
                           sse_fraction=float(sq[mask].sum() / total) if total else None)
    return dict(threshold_observations=threshold, short_segments=int((lengths < threshold).sum()),
                long_segments=int((lengths >= threshold).sum()), **result)


def compute_bounds(pts):
    """归一化 bounds。留出评估时只传【训练】点：归一化也是预处理，
    不能看测试集分布（测试点略超出 [-1,1] 属正常，评估反而更诚实）。"""
    return {"x": (pts[:, 0].min(), pts[:, 0].max()),
            "y": (pts[:, 1].min(), pts[:, 1].max()),
            "t": (pts[:, 3].min(), pts[:, 3].max())}


def _regrid_uniform(fr, et, max_interp_gap=4):
    """把片段按真实帧号重采样到均匀帧时间基（缺帧不能被 FFT 当作均匀采样，
    否则频率最多偏 ~6%）：≤max_interp_gap 帧的短空洞（≤0.08s ≈ 1/10 周期）
    线性插值；更长的空洞零填充——序列已 debias/带通居中，0 ≈ 均值电平，
    且窄带单频信号在零填充下相位近似无偏，而线性插值会在 >1/4 周期的
    空洞上注入错误相位（实测最长空洞 24 帧 = 0.48s ≈ 0.37 周期）。
    无空洞时恒等。要求 fr 已排序去重。"""
    grid = np.arange(fr[0], fr[-1] + 1)
    if len(grid) == len(fr):
        return fr, et
    out = np.interp(grid, fr, et)
    long = np.flatnonzero(np.diff(fr) - 1 > max_interp_gap)
    for i in long:                       # 长空洞段改回 0（均值电平）
        out[fr[i] + 1 - fr[0]: fr[i + 1] - fr[0]] = 0.0
    return grid, out


def prepare_data(pkl_path=PKL, min_len=20, verbose=True, basis=None):
    """加载轨迹 → PCA 主平面坐标 → MAD 法向离群剔除 → 逐片段 debias → 跨片段去重。
    basis=(c0, vt) 给定时直接复用指定 PCA 基底（例如训练侧 checkpoint 的基底），
    避免全量 PCA 与训练 PCA 面内旋转 ~4° 引起的叠加错位。"""
    trajs = load_trajectories(pkl_path, min_len)
    series, c0, n, vt = pca_plane_coords(trajs, basis=basis)
    n_traj = len(series)
    n_raw = sum(len(s) for s in series)
    series, _, _ = _mad_filter(series)
    n_kept = sum(len(s) for s in series)
    eta = np.vstack(series)[:, 2]
    if verbose:
        print(f"[数据] 轨迹 {n_traj} 条，点 {n_kept} 个（剔除法向离群 {n_raw - n_kept} 个）| "
              f"η std = {eta.std():.2f} mm, "
              f"范围 [{eta.min():.1f}, {eta.max():.1f}] mm")

    offsets = np.array([np.median(s[:, 2]) for s in series if len(s)])
    series = _debias(series)
    eta = np.vstack(series)[:, 2]
    if verbose:
        print(f"[debias] 轨迹间偏移 std = {offsets.std():.1f} mm（已逐轨迹减去自身中位数）| "
              f"去偏后 η std = {eta.std():.2f} mm, "
              f"范围 [{eta.min():.1f}, {eta.max():.1f}] mm")

    dedup = _dedup(series)
    if verbose:
        print(f"[去重] {len(eta)} → {len(dedup)} 点")
    return series, dedup, (c0, n)


def split_indices(n, test_frac=0.2, seed=0):
    if n < 2 or not 0 < test_frac < 1:
        raise ValueError("Segment holdout needs at least two segments and 0 < test_frac < 1")
    perm = np.random.default_rng(seed).permutation(n)
    n_test = min(n - 1, max(1, int(round(n * test_frac))))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def split_by_cluster(groups, test_frac=0.2, seed=0):
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError("Expected one source cluster per segment")
    unique = np.unique(groups)
    _, test_groups = split_indices(len(unique), test_frac, seed)
    mask = np.isin(groups, unique[test_groups])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def split_trajectories(pkl_path, min_len, test_frac, seed, split_mode):
    from eval_c_block_bootstrap import clusters_from_ids
    from particle_processing.archive_pairs import load_pair, sidecar_path

    if split_mode not in ("segment", "cluster"):
        raise ValueError("Unknown holdout mode")
    sidecar = sidecar_path(pkl_path, "_ids")
    groups = source = None
    if split_mode == "cluster" or sidecar.exists():
        source = file_sha256(sidecar)
        raw, ids = load_pair(pkl_path, "_ids")
        idx = [i for i, t in enumerate(raw) if len(t) >= min_len]
        trajs = [np.asarray(raw[i], dtype=float) for i in idx]
        # A short excluded segment can connect two longer tracks via opposite cameras.
        groups = clusters_from_ids(ids, idx)
    else:
        trajs = load_trajectories(pkl_path, min_len)
    if split_mode == "cluster":
        tr, te = split_by_cluster(groups, test_frac, seed)
    else:
        tr, te = split_indices(len(trajs), test_frac, seed)
    info = dict(mode=split_mode, ids_sha256=source, train_segments=len(tr), test_segments=len(te))
    if groups is not None:
        common = np.intersect1d(groups[tr], groups[te])
        info.update(train_clusters=len(np.unique(groups[tr])), test_clusters=len(np.unique(groups[te])),
                    shared_clusters=len(common), shared_test_segments=int(np.isin(groups[te], common).sum()))
        if split_mode == "cluster" and len(common):
            raise ValueError("Shared train and holdout particle IDs")
    return trajs, tr, te, groups, info


def prepare_data_split(pkl_path=PKL, min_len=20, test_frac=0.2, seed=0,
                       verbose=True, basis=None, split_mode="segment"):
    """片段级 train/test 划分的数据准备（留出评估专用，防泄漏，见文件头）：
    整条片段分入一侧（固定 seed，按片段数 ~80/20）；PCA 平面与 MAD 阈值
    只在训练片段上拟合再套用到测试片段；去重在两侧内部分别进行。
    返回 dict：series_tr/series_te（未去重逐片段）、dedup_tr/dedup_te、
    tr_idx/te_idx（片段编号）、c0、n。"""
    trajs, tr_idx, te_idx, groups, info = split_trajectories(
        pkl_path, min_len, test_frac, seed, split_mode)
    result = prepare_split_tracks([trajs[i] for i in tr_idx], [trajs[i] for i in te_idx], basis)
    if verbose:
        tr, te = result["dedup_tr"], result["dedup_te"]
        print(f"[划分] seed={seed} | train {len(tr_idx)} 段 {len(tr)} 点 / "
              f"test {len(te_idx)} 段 {len(te)} 点")
        print("[留出身份] " + json.dumps(info))
    return dict(result, tr_idx=tr_idx, te_idx=te_idx, split_info=info,
                train_groups=None if groups is None else groups[tr_idx][result["kept_train"]])


def prepare_training_tracks(train, basis=None):
    series_tr, c0, n, vt = pca_plane_coords(train, basis)
    series_tr, eta_med, thr = _mad_filter(series_tr)
    kept = np.array([bool(len(t)) for t in series_tr])
    series_tr = _debias(series_tr)
    return {"series_tr": series_tr, "dedup_tr": _dedup(series_tr), "kept_train": kept,
            "mad_center": eta_med, "mad_threshold": thr, "c0": c0, "n": n, "vt": vt}


def prepare_split_tracks(train, test, basis=None):
    """Fit the selected training observations' plane and MAD, then transform both sides."""
    fit = prepare_training_tracks(train, basis)
    series, _, _, _ = pca_plane_coords(test, (fit["c0"], fit["vt"]))
    series, _, _ = _mad_filter(series, (fit["mad_center"], fit["mad_threshold"]))
    series = _debias(series)
    return dict(fit, series_te=series, dedup_te=_dedup(series))


# Only legacy weights need an external record of their training and holdout input.
_LEGACY_MANIFEST = Path(__file__).with_name("legacy_pinn_sources.json")


def _archived_source(ck, model_sources):
    digest = hashlib.sha256()
    for name, tensor in sorted(ck["model"].items()):
        digest.update(name.encode() + b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    source = model_sources.get(digest.hexdigest())
    if source is None:
        raise ValueError("Unknown legacy checkpoint: its original trajectory, including the holdout, cannot be verified")
    return source


def checkpoint_split_mode(ck):
    """The earliest registered weights used every segment, before holdouts existed."""
    if "trajectory_sha256" not in ck:
        with _LEGACY_MANIFEST.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        source = _archived_source(ck, manifest["trajectories_by_model_sha256"])
        if source == manifest["pre_holdout_trajectory_sha256"]:
            return "all"
    mode = ck.get("split_mode", "segment")
    if mode not in ("cluster", "segment") or mode != ck.get("training_config", {}).get("split_mode", mode):
        raise ValueError("Unknown or inconsistent checkpoint split mode")
    return mode


def checkpoint_basis(ck, pkl_path):
    """Verify the input pairing and return the model's original, signed XYZ basis."""
    centroid = np.asarray(ck["plane_centroid"], dtype=float)
    saved_vt = np.asarray(ck["pca_vt"], dtype=float) if "pca_vt" in ck else None
    normal = saved_vt[2] if saved_vt is not None else np.asarray(ck["plane_normal"], dtype=float)
    source = ck.get("trajectory_sha256")
    full_record_pca = False
    if source is None or saved_vt is None:
        with _LEGACY_MANIFEST.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if source is None:
            source = _archived_source(ck, manifest["trajectories_by_model_sha256"])
        full_record_pca = source == manifest["pre_holdout_trajectory_sha256"]
    if file_sha256(pkl_path) != source:
        raise ValueError("Trajectory file differs from the checkpoint input (training and holdout)")
    info = ck.get("split_info", {})
    if ck.get("split_mode") == "cluster" or info.get("ids_sha256"):
        from eval_c_block_bootstrap import sidecar_path
        if file_sha256(sidecar_path(pkl_path, "_ids")) != info.get("ids_sha256"):
            raise ValueError("Particle IDs differ from the checkpoint input")
    if saved_vt is not None and "trajectory_sha256" in ck:
        return centroid, saved_vt
    # Check archived geometry, reconstructing the in-plane axes when only a normal was saved.
    trajs = load_trajectories(pkl_path)
    # The pre-holdout archive originally fitted its PCA to all observations.
    tr, _ = split_indices(len(trajs))
    train = trajs if full_record_pca else [trajs[i] for i in tr]
    _, fitted, _, vt = pca_plane_coords(train)
    if not np.allclose(fitted, centroid, atol=1e-5, rtol=0) or abs(vt[2] @ normal) < 1 - 1e-9:
        raise ValueError("Checkpoint plane does not match this trajectory file's training split")
    if saved_vt is None:
        vt[2] = normal
    else:
        vt = saved_vt
    basis = centroid, vt
    pts = prepare_training_tracks(train, basis)["dedup_tr"]
    pts[:, :2] = pts[:, :2] @ np.asarray(ck.get("rot", np.eye(2))).T
    bounds = compute_bounds(pts)
    if not all(np.allclose(bounds[k], ck["bounds"][k], atol=1e-4, rtol=0) for k in bounds):
        raise ValueError("Checkpoint bounds do not match the projected training observations")
    return basis


def measure_direction(series, *, cluster_ids=None, return_frequency=False):
    """复用统一物理引擎 compute_cross_spectral 测传播方向与欧拉相速 c_E
    （重叠窗口内平均位置 + 拉格朗日/欧拉参考系分离）。片段对不足时返回 None。"""
    from diag_hovmoller_xcorr import compute_cross_spectral
    cs = compute_cross_spectral(series, cluster_ids=cluster_ids)
    if not cs["ok"]:
        return None
    c_e, n2 = cs["c_E"], cs["n"]
    print(f"[方向] 互谱相位法(窗口位置/欧拉): c_E = {c_e:.0f} mm/s (λ={cs['lam']:.0f}mm, "
          f"f_E={cs['euler']['f_E']:.4f}Hz), 方向 ({n2[0]:.3f}, {n2[1]:.3f}), "
          f"{len(cs['pairs']['I'])} 对")
    return (c_e, n2, cs["f_L"]) if return_frequency else (c_e, n2)


def main():
    ap = argparse.ArgumentParser(
        description="方向先验 PINN 真实数据训练 + 片段级留出评估")
    ap.add_argument("pkl", nargs="?", default=PKL,
                    help=f"轨迹 pkl（默认 canonical: {os.path.basename(PKL)}）")
    ap.add_argument("--c", type=float, default=None, metavar="MM_S",
                    help="若指定则固定相速 c（mm/s，不参与训练）；默认 learn_c=True 由 PINN 自主反演")
    ap.add_argument("--c-init", type=float, default=DEFAULT_C_INIT, metavar="MM_S",
                    help="learn_c=True 时的相速初值（默认 1500 mm/s，不依赖互谱/理论先验）")
    ap.add_argument("--tag", default="",
                    help="输出加 _xxx 后缀（field_comparison_xxx.png / pinn_real_xxx.pt），"
                         "不覆盖生产产物")
    ap.add_argument("--output-dir", default=OUT, help="Directory for the checkpoint and figure")
    ap.add_argument("--split-mode", choices=("segment", "cluster"), default="segment")
    ap.add_argument("--debias-mode", choices=("median", "harmonic"), default="median",
                    help="Training only. Holdout labels stay segment-median centered.")
    args = ap.parse_args()
    validate_target(args.pkl, args.output_dir, args.tag, args.c, args.c_init,
                    args.split_mode, args.debias_mode)
    os.makedirs(args.output_dir, exist_ok=True)
    pkl = args.pkl
    trajectory_hash = file_sha256(pkl)
    c_override = args.c
    tag = ("_" + args.tag.lstrip("_")) if args.tag else ""
    print(f"[输入] {pkl}")
    # 片段级划分 + 仅训练片段拟合预处理（防泄漏，见文件头与 prepare_data_split）
    d = prepare_data_split(pkl, **SPLIT, split_mode=args.split_mode)
    c0, n, vt = d["c0"], d["n"], d["vt"]
    # 传播方向先验：把 (u,v) 旋转到传播坐标系（x'=ξ 沿传播，y'=ζ 垂直），
    # 波场退化为准一维行波 η(ξ,t)，各向异性 Fourier 特征更好分配。
    # 方向/c 先验只用 train 片段估计（2026-12-08 去泄漏；审计显示对 R² 无影响）。
    md = measure_direction(d["series_tr"], cluster_ids=d["train_groups"], return_frequency=True)
    c_meas, n_dir, f_l = (None, None, None) if md is None else md
    debias_info = {}
    if args.debias_mode == "harmonic":
        if md is None:
            raise ValueError("Harmonic offset estimation needs an identifiable training wave")
        adjusted, debias_info = adjust_short_tracks(d["series_tr"], f_l)
        d["dedup_tr"] = _dedup(adjusted)
        print("[短段训练] " + json.dumps(debias_info))
    rotated = n_dir is not None
    R = np.eye(2)
    pts_tr, pts_te = d["dedup_tr"], d["dedup_te"]
    if rotated:
        R = np.array([[n_dir[0], n_dir[1]], [-n_dir[1], n_dir[0]]])
        pts_tr = pts_tr.copy()
        pts_tr[:, :2] = pts_tr[:, :2] @ R.T
        pts_te = pts_te.copy()
        pts_te[:, :2] = pts_te[:, :2] @ R.T
    allpts = np.vstack([pts_tr, pts_te])
    eta = allpts[:, 2]

    # bounds 只用训练点：归一化也是预处理，不能看测试集分布
    bounds = compute_bounds(pts_tr)
    xyt = torch.tensor(pts_tr[:, [0, 1, 3]], dtype=torch.float32)
    eta_t = torch.tensor(pts_tr[:, 2:3], dtype=torch.float32)
    xyt_te = torch.tensor(pts_te[:, [0, 1, 3]], dtype=torch.float32)
    eta_te = torch.tensor(pts_te[:, 2:3], dtype=torch.float32)

    # 生产默认 learn_c=True（2026-12-08 升级）：相速 c 未知，由 PINN 从通用初值
    # 自主反演，不再硬固定互谱测得值；仅当显式传 --c 时切换为固定 c 模式。
    if c_override is not None:
        c_init = c_override
        learn_c = False
        c_src = f"--c 固定 ({c_override:.0f})"
    else:
        c_init = args.c_init
        learn_c = True
        c_src = f"PINN 自主反演（初值 {c_init:.0f}）"
    print(f"[c 策略] {c_src} | 互谱欧拉参考 c_E = {c_meas:.0f} mm/s"
          if c_meas is not None else f"[c 策略] {c_src}")
    # 传播坐标系下各向异性 sigma（归一化坐标 v∈[-1,1]，全域周期数 ≈ 2σ）：
    #   σ_ξ=0.5：ξ 跨度 ~2.8m ≈ 1.1λ(λ≈2.53m)，全域约 1.1 个波动周期 → 2σ≈1；
    #   σ_ζ=0.3：ζ 向变化缓慢；
    #   σ_t=8.0：t 跨度 19.98s × 0.79Hz ≈ 15.8 周期 → 2σ≈16；B 可学习。
    # 固定模型初始化种子（确保 Fourier 特征 B 与 MLP 初始权重完全可复现）
    config = training_config(rotated=rotated, learn_c=learn_c, c_init=c_init,
                             split_mode=args.split_mode, debias_mode=args.debias_mode)
    if not rotated and not tag and Path(args.output_dir).resolve() == Path(OUT).resolve():
        raise ValueError("No identifiable training direction. Use --tag or a separate --output-dir.")
    torch.manual_seed(config["model_seed"])
    model = PINNWaveV2(bounds, c_init=c_init, learn_c=learn_c, **config["arch"])
    model = train_pinn(model, xyt, eta_t, bounds, **config["train"], log_every=500, device=DEVICE)

    # 评估：R² = 1 − MSE/Var（相对"预测均值"基线的技能分）
    model.eval()
    with torch.no_grad():
        pred_te = torch.cat([model.predict(xyt_te[i:i + 4096].to(DEVICE))
                             for i in range(0, len(xyt_te), 4096)]).cpu()
    mse = torch.mean((pred_te - eta_te) ** 2).item()
    rmse = float(np.sqrt(mse))
    r2 = 1.0 - mse / eta_te.var(unbiased=False).item()
    c_rec = model.c.item()
    by_length = length_metrics(d["series_te"], (pred_te - eta_te).numpy())
    print("[留出分层] " + json.dumps(by_length, allow_nan=False))
    print(f"\n[结果] 留出片段 R² = {r2:.4f}, RMSE = {rmse:.2f} mm"
          f"（整段留出 + 预处理仅 train 拟合；同时段时空插值技能）")
    print(f"[结果] PINN c = {c_rec:.1f} mm/s（{c_src}）")

    # 可视化：t=中值帧的预测波面 + 数据散点
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t_mid = 0.5 * sum(bounds["t"])
    gx, gy = np.meshgrid(np.linspace(*bounds["x"], 60),
                         np.linspace(*bounds["y"], 60), indexing="ij")
    grid = torch.tensor(np.c_[gx.ravel(), gy.ravel(),
                              np.full(gx.size, t_mid)], dtype=torch.float32)
    with torch.no_grad():
        zg = torch.cat([model.predict(grid[i:i + 8192].to(DEVICE))
                        for i in range(0, len(grid), 8192)]).cpu().numpy()
    fig, ax = plt.subplots(1, 3, figsize=(19, 5))
    sc0 = ax[0].scatter(allpts[:, 0], allpts[:, 1], c=eta, cmap="RdBu_r",
                        s=8, vmin=-3 * eta.std(), vmax=3 * eta.std())
    ax[0].set_title("input data (all frames, eta mm)")
    fig.colorbar(sc0, ax=ax[0])
    im = ax[1].pcolormesh(gx, gy, zg.reshape(gx.shape), cmap="RdBu_r",
                          shading="auto", vmin=-3 * eta.std(), vmax=3 * eta.std())
    ax[1].set_title(f"PINN prediction at t = {t_mid:.1f} s (eta mm)")
    fig.colorbar(im, ax=ax[1])
    for a_ in ax[:2]:
        a_.set_xlabel("u (mm)"); a_.set_ylabel("v (mm)"); a_.set_aspect("equal")

    # Hovmöller (u, t)：取 v 中位数附近 ±300mm 带，u 方向 100mm 分箱、
    # t 方向 0.1s 分箱求 η 均值。行波传播呈现对角条纹，
    # 条纹斜率 du/dt 即相速度，可与 c 反演值、理论值三方互证。
    v_med = np.median(allpts[:, 1])
    band = np.abs(allpts[:, 1] - v_med) < 300
    pb = allpts[band]
    if len(pb) > 50:
        ub = np.arange(bounds["x"][0], bounds["x"][1] + 100, 100)
        tb = np.arange(bounds["t"][0], bounds["t"][1] + 0.1, 0.1)
        iu = np.clip(np.digitize(pb[:, 0], ub) - 1, 0, len(ub) - 2)
        it = np.clip(np.digitize(pb[:, 3], tb) - 1, 0, len(tb) - 2)
        H = np.full((len(ub) - 1, len(tb) - 1), np.nan)
        Cnt = np.zeros_like(H, dtype=int)
        Sum = np.zeros_like(H)
        np.add.at(Sum, (iu, it), pb[:, 2])
        np.add.at(Cnt, (iu, it), 1)
        H[Cnt > 0] = Sum[Cnt > 0] / Cnt[Cnt > 0]
        im2 = ax[2].pcolormesh(tb, ub / 1000.0, H, cmap="RdBu_r", shading="auto",
                               vmin=-2 * eta.std(), vmax=2 * eta.std())
        ax[2].set_title(f"Hovmoller (u,t), |v-{v_med:.0f}|<300mm (eta mm)")
        ax[2].set_xlabel("t (s)"); ax[2].set_ylabel("u (m)")
        # 注意：第二个位置参数是 cax（把色条画进指定 axes），
        # 误写 colorbar(im2, ax[2]) 会让色条盖住整个面板——必须用关键字 ax=ax[2]
        fig.colorbar(im2, ax=ax[2])
    else:
        ax[2].text(0.5, 0.5, "band too sparse", ha="center", va="center")
    fig.tight_layout()
    png = os.path.join(args.output_dir, f"field_comparison{tag}.png")
    if file_sha256(pkl) != trajectory_hash:
        raise RuntimeError("Trajectory source changed during training")
    if d["split_info"]["ids_sha256"]:
        from eval_c_block_bootstrap import sidecar_path
        if file_sha256(sidecar_path(pkl, "_ids")) != d["split_info"]["ids_sha256"]:
            raise RuntimeError("Particle IDs changed during training")
    fig.savefig(png, dpi=150)
    torch.save({"model": model.state_dict(), "bounds": bounds,
                "plane_centroid": c0, "plane_normal": n, "pca_vt": vt,
                "eta_positive": "toward_camera", "trajectory_sha256": trajectory_hash,
                "learn_c": learn_c, "c_rec": c_rec, "r2_test": r2, "rmse_test": rmse,
                "arch": config["arch"], "training_config": config, "test_by_length": by_length,
                "split_mode": args.split_mode, "debias_mode": args.debias_mode,
                "split_info": d["split_info"], "debias_info": debias_info,
                "holdout_target": "segment_median", "train_f_l_hz": f_l,
                # 传播坐标系旋转矩阵（未旋转时为单位阵）：预测前需先把
                # 原始 (u,v) 右乘 rot.T 变换到 ξ-ζ 坐标
                "rot": R if rotated else np.eye(2)},
               os.path.join(args.output_dir, f"pinn_real{tag}.pt"))
    print(f"[输出] {png} 与 {args.output_dir}/pinn_real{tag}.pt 已保存")


if __name__ == "__main__":
    main()
