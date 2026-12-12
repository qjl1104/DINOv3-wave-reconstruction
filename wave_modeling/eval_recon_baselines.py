# wave_modeling/eval_recon_baselines.py
"""
波面重建公平基线与物理约束消融评估（全密度 + 稀疏训练观测）：
每档仅用选中的训练段拟合 PCA/MAD、传播方向和模型。全训练池确定统一评分平面、
留出点、去重分组与逐段相对高程标签，所有密度在同一批目标上评分。
对比四种重建方法在不同训练稀疏度（keep_frac = 1.0, 0.25, 0.0625, 0.025）下的性能：
  1. 同帧 Delaunay 线性插值，凸包外取同帧最近邻。无锚帧记缺测，所有方法另报共同可比点指标。
  2. 无物理约束纯数据 Fourier-MLP（PINNWaveV2 且 lambda_phys=0.0，与 PINN 完全同构）
  3. 物理约束 PINN（PINNWaveV2 且 lambda_phys=1.0, learn_c=True, c_init=1500）
  4. 7 参数双谐波平面波基线（二次谐波的幅相自由拟合）

同时在 keep_frac=1.0 下检验：
  - 凸包内 vs 凸包外（空间空洞外推区）分层 RMSE；
  - PINN 仅用 >=63 帧长训练段（消去短段 debias 振幅压缩）的敏感性。

产物（独立新文件，不覆写 canonical）：
  wave_modeling/real_run/recon_baselines_results.json
  wave_modeling/real_run/recon_baselines_summary.csv

用法：
  .venv_fs/Scripts/python.exe wave_modeling/eval_recon_baselines.py [--epochs 1500]
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import QhullError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_hovmoller_xcorr import compute_cross_spectral  # noqa: E402
from eval_planewave_baseline import fit_planewave  # noqa: E402
from pinn_v2 import PINNWaveV2, train_pinn  # noqa: E402
import run_real_pinn as rrp  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class FixedHoldout:
    """Fixed test footprints, segment-median heights and duplicate groups in the reference plane."""

    def __init__(self, test, test_ids, reference):
        series, center, _, axes = rrp.pca_plane_coords(test, (reference["c0"], reference["vt"]))
        kept, keys = [], []
        for seg_id, s in zip(test_ids, series):
            mask = np.abs(s[:, 2] - reference["mad_center"]) < reference["mad_threshold"]
            if not mask.any():
                continue
            s = s[mask].copy()
            s[:, 2] -= np.median(s[:, 2])
            keys.append(np.column_stack([np.full(len(s), seg_id), np.flatnonzero(mask),
                                         np.rint(s[:, 3] * rrp.FPS)]).astype("<i8"))
            kept.append(s)
        if not kept:
            raise ValueError("No test points survived the fixed reference MAD filter")
        samples = np.vstack(kept)
        self.groups = rrp.dedup_groups(samples)
        self.points = rrp.group_means(samples, self.groups)
        self.footprints = center + samples[:, :2] @ axes[:2]
        self.normal = axes[2]
        self.segment_ends = np.cumsum([len(s) for s in kept])
        digest = hashlib.sha256(np.vstack(keys).tobytes())
        digest.update(self.groups.astype("<i8").tobytes())
        digest.update(self.points.astype("<f8").tobytes())
        self.sha256 = digest.hexdigest()

    def queries(self, fit):
        """Query local tangents at fixed footprints and express relative heights on their reference verticals."""
        disp = self.footprints - fit["c0"]
        local_uv = disp @ fit["vt"][:2].T
        query = self.points.copy()
        query[:, :2] = rrp.group_means(local_uv, self.groups)
        cosine = fit["n"] @ self.normal
        if abs(cosine) < 1e-8:
            raise ValueError("The fitted plane is perpendicular to the scoring plane; height is undefined")
        # At fixed reference u,v the local normal reads h_local = disp·n_local
        # + h_ref (n_ref·n_local). Invert this equation before segment centering.
        plane_height = -(disp @ fit["n"]) / cosine
        groups = self.groups
        segment_ends = self.segment_ends

        def transform(pred):
            # Undo the change of median caused by the tilted local plane for
            # each segment. Preserve any bias in the model's native prediction.
            # Only model outputs and zero-height query footprints enter here.
            height = np.asarray(pred)[groups] / cosine
            transferred = height + plane_height
            start = 0
            for end in segment_ends:
                native, common = height[start:end], transferred[start:end]
                valid = np.isfinite(native)
                if valid.any():
                    common -= np.median(common[valid]) - np.median(native[valid])
                start = end
            return rrp.group_means(transferred[:, None], groups)[:, 0]

        return query, transform


def metrics(y_true, y_pred):
    mse = float(np.mean((y_pred - y_true) ** 2))
    var = float(np.var(y_true))
    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - mse / var) if var > 1e-12 else None,
    }


def by_support(y, pred, in_hull, anchored):
    """All methods share the same anchored mask and target for the spatial comparison."""
    def score(mask):
        if not mask.any() or not np.isfinite(pred[mask]).all():
            return None
        return metrics(y[mask], pred[mask])

    return {
        "all": metrics(y, pred) if np.isfinite(pred).all() else None,
        "anchored": score(anchored), "in_hull": score(in_hull),
        "out_hull": score(anchored & ~in_hull), "no_anchor": score(~anchored),
    }


def eval_delaunay(pts_tr, pts_te, transform=None):
    """Linear inside the hull, nearest actual observation outside, unavailable on empty frames."""
    fr_tr = np.rint(pts_tr[:, 3] * rrp.FPS).astype(int)
    fr_te = np.rint(pts_te[:, 3] * rrp.FPS).astype(int)
    tr_by_f, te_by_f = {}, {}
    for i, f in enumerate(fr_tr):
        tr_by_f.setdefault(f, []).append(i)
    for i, f in enumerate(fr_te):
        te_by_f.setdefault(f, []).append(i)
    pred = np.full(len(pts_te), np.nan)
    in_hull = np.zeros(len(pts_te), dtype=bool)
    for f, indices in te_by_f.items():
        tr_idx = tr_by_f.get(f)
        if tr_idx is None:
            continue
        xy, z = pts_tr[tr_idx, :2], pts_tr[tr_idx, 2]
        query = pts_te[indices, :2]
        values = NearestNDInterpolator(xy, z)(query)
        if len(tr_idx) >= 3:
            try:
                linear = LinearNDInterpolator(xy, z)(query)
            except QhullError:  # Collinear points still have a meaningful nearest neighbour.
                pass
            else:
                inside = np.isfinite(linear)
                values[inside] = linear[inside]
                in_hull[indices] = inside
        pred[indices] = values
    anchored = np.isfinite(pred)
    if transform is not None:
        pred = transform(pred)
    return by_support(pts_te[:, 2], pred, in_hull, anchored), in_hull, anchored


def eval_neural(pts_tr, pts_te, in_hull, anchored, rotated, lambda_phys, epochs, seed=0, transform=None):
    """训练同构 PINNWaveV2（lambda_phys=0 为纯数据 Fourier-MLP，>0 为物理约束 PINN）。"""
    bounds = rrp.compute_bounds(pts_tr)
    xyt_tr = torch.tensor(pts_tr[:, [0, 1, 3]], dtype=torch.float32)
    eta_tr = torch.tensor(pts_tr[:, 2:3], dtype=torch.float32)
    xyt_te = torch.tensor(pts_te[:, [0, 1, 3]], dtype=torch.float32)

    sigmas = (0.5, 0.3, 8.0) if rotated else (0.5, 0.5, 8.0)
    torch.manual_seed(seed)
    model = PINNWaveV2(bounds, c_init=1500.0, learn_c=(lambda_phys > 0), sigmas=sigmas)
    model = train_pinn(
        model, xyt_tr, eta_tr, bounds,
        epochs=epochs, lambda_phys=lambda_phys,
        n_colloc=2048, log_every=epochs + 1,
        device=DEVICE, seed=seed,
    )
    model.eval()
    with torch.no_grad():
        pred = torch.cat([
            model.predict(xyt_te[i:i + 8192].to(DEVICE))
            for i in range(0, len(xyt_te), 8192)
        ]).cpu().numpy().ravel()

    if transform is not None:
        pred = transform(pred)
    return dict(by_support(pts_te[:, 2], pred, in_hull, anchored),
                c_rec=float(model.c.item()) if lambda_phys > 0 else None)


def eval_two_harmonic(pts_tr, pts_te, in_hull, anchored, cs, rot, transform=None):
    if not cs["ok"]:
        return {"status": cs["status"], "reason": cs.get("reason")}
    fitted = fit_planewave(pts_tr, pts_te, cs["k"], rot @ cs["n"], cs["euler"]["f_E"],
                           order=2, test_transform=transform, return_predictions=True)
    return dict(by_support(pts_te[:, 2], fitted["predictions"], in_hull, anchored), status="ok",
                f_E=fitted["f_E"], c_E=fitted["c_E"], A1=fitted["A1"], A2=fitted["A2"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkl", default=rrp.PKL)
    ap.add_argument("--epochs", type=int, default=2000, help="0 runs only the two classical models")
    ap.add_argument("--output-dir", default=rrp.OUT)
    args = ap.parse_args()
    if args.epochs < 0:
        ap.error("epochs must be >= 0")
    t0 = time.time()
    trajectory_hash = rrp.file_sha256(args.pkl)
    raw, tr_idx, te_idx, groups, info = rrp.split_trajectories(args.pkl, **rrp.SPLIT, split_mode="segment")
    test = [raw[i] for i in te_idx]
    reference = rrp.prepare_training_tracks([raw[i] for i in tr_idx])
    cohort = FixedHoldout(test, te_idx, reference)
    specs = [
        ("full_1.00", 1., 1, 20), ("full_min63", 1., 1, 63),
        ("sparse_0.25", .25, 1, 20), ("sparse_0.0625", .0625, 3, 20),
        ("sparse_0.025", .025, 3, 20),
    ]
    records, summary = [], []
    for label, frac, n_seeds, min_len in specs:
        eligible = np.array([i for i in tr_idx if len(raw[i]) >= min_len], dtype=int)
        for sd in range(n_seeds):
            selected = eligible
            if frac < 1:
                n_keep = min(len(eligible), max(6, round(len(eligible) * frac)))
                selected = np.sort(np.random.default_rng(100 + sd).choice(eligible, n_keep, replace=False))
            d = (reference if np.array_equal(selected, tr_idx)
                 else rrp.prepare_training_tracks([raw[i] for i in selected]))
            train_groups = None if groups is None else groups[selected][d["kept_train"]]
            cs = compute_cross_spectral(d["series_tr"], cluster_ids=train_groups)
            rot = np.eye(2)
            if cs["ok"]:
                nx, ny = cs["n"]
                rot = np.array([[nx, ny], [-ny, nx]])
            train_pts = d["dedup_tr"].copy()
            test_pts, transform = cohort.queries(d)
            train_pts[:, :2] = train_pts[:, :2] @ rot.T
            test_pts[:, :2] = test_pts[:, :2] @ rot.T
            spatial, hull, anchored = eval_delaunay(train_pts, test_pts, transform)
            methods = {"delaunay": spatial,
                       "two_harmonic": eval_two_harmonic(train_pts, test_pts, hull, anchored, cs, rot, transform)}
            if args.epochs:
                for method, weight in (("mlp", 0.), ("pinn", 1.)):
                    methods[method] = eval_neural(train_pts, test_pts, hull, anchored, cs["ok"],
                                                  weight, args.epochs, sd, transform)
            meta = dict(label=label, frac=frac, seed=sd, min_tr_len=min_len, epochs=args.epochs,
                        n_tr_seg=len(d["series_tr"]), n_tr_pts=len(train_pts), n_te_pts=len(test_pts),
                        score_cohort_sha256=cohort.sha256,
                        n_no_anchor=int((~anchored).sum()), in_hull_frac=float(hull.mean()))
            records.append(dict(meta, trajectory_sha256=trajectory_hash, pkl=os.path.abspath(args.pkl),
                                ids_sha256=info["ids_sha256"], slowness_unit=cs["slowness_unit"],
                                slowness_check=cs.get("slowness_check"),
                                train_indices=selected.tolist(), test_indices=te_idx.tolist(),
                                score_plane_centroid=reference["c0"].tolist(), score_pca_vt=reference["vt"].tolist(),
                                score_mad_center=reference["mad_center"], score_mad_threshold=reference["mad_threshold"],
                                plane_centroid=d["c0"].tolist(), pca_vt=d["vt"].tolist(),
                                mad_threshold=d["mad_threshold"], rotated=bool(cs["ok"]), methods=methods))
            for method, result in methods.items():
                row = dict(meta, method=method, status=result.get("status", "ok"), c_rec=result.get("c_rec"))
                for scope in ("all", "anchored", "in_hull", "out_hull", "no_anchor"):
                    score = result.get(scope) or {}
                    for field in ("n", "rmse", "r2"):
                        row[scope + "_" + field] = score.get(field)
                summary.append(row)
                print(label, sd, method, "same-frame anchored", result.get("anchored"),
                      "all", result.get("all"), flush=True)
    if rrp.file_sha256(args.pkl) != trajectory_hash:
        raise RuntimeError("Trajectory source changed during evaluation")
    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, "recon_baselines_results.json")
    csv_path = os.path.join(args.output_dir, "recon_baselines_summary.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"[完成] 用时 {time.time() - t0:.0f}s | {json_path} | {csv_path}")


if __name__ == "__main__":
    main()
