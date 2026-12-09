# wave_modeling/visual_wave/audit_geometric_leak.py
"""
几何泄漏审计（只读，不改任何基准结果）。

问题：三个数据集的查询像素都取「测试标识物立体三角化位置投影到 η=0 平均液面」
的脚点 proj(xyz_p)，而标识物在图像里实际位于 proj(xyz)。两者偏移随 η 线性变化，
网络只要看到"查询点与邻近亮斑/掩膜的相对偏移"即可读出 η——这是隐式立体，
不是从水面外观回归高程。

本脚本不用 DINO，只用与基准完全相同的掩膜（mask_and_downscale）构造
「偏移 oracle」特征：每个查询点到同帧最近 K 个掩膜连通域质心的 (dx, dy, dist)
（原生像素），加查询点自身图像坐标，训练集拟合 HistGradientBoosting、测试集评估。
若该 oracle 的 R² 接近视觉模型，则视觉模型的分数不能归因于"外观"。
同时统计测试点到掩膜的距离分布，以 ViT patch（16/scale 原生像素）为单位。

用法：.venv_fs/Scripts/python.exe -m wave_modeling.visual_wave.audit_geometric_leak
产物：wave_modeling/visual_wave/outputs/train_pool_score/geometric_leak_audit.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
if str(HERE.parent.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent.parent))

from wave_modeling.visual_wave.datasets import (  # noqa: E402
    DEFAULT_SJTU_PKL, ForLiuAdapter, SJTURegularAdapter, SUSTech1123Adapter, benchmark_output_dir,
)
from wave_modeling.visual_wave.decoders import compute_metrics  # noqa: E402
from wave_modeling.visual_wave.preprocess import (  # noqa: E402
    FORLIU_MASK, SJTU_RIGHT_MASK, SUSTECH_1123_MASK, compute_aligned_size, mask_and_downscale,
)

K_NN = 3


def frame_centroids(ds, side, frames, cfg):
    """每帧掩膜连通域质心（原生像素）与距离变换图（原生像素单位）。"""
    nh, nw = compute_aligned_size(ds.h0, ds.w0, cfg.scale)
    sx, sy = nw / ds.w0, nh / ds.h0
    cents, dts = {}, {}
    for fr in frames:
        _, m = mask_and_downscale(ds.read_raw(side, int(fr)), cfg)
        n, _, _, c = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        cents[int(fr)] = np.c_[c[1:, 0] / sx, c[1:, 1] / sy] if n > 1 else np.zeros((0, 2))
        dts[int(fr)] = (cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) / cfg.scale, sx, sy)
    return cents, dts


def offset_features(df, side, cents, dts, w0, h0):
    u = df[f"u_{side}"].to_numpy(np.float64)
    v = df[f"v_{side}"].to_numpy(np.float64)
    frs = df["frame"].to_numpy(int)
    F = np.full((len(df), 3 * K_NN + 2), 1e4, dtype=np.float64)
    F[:, -2], F[:, -1] = u / w0, v / h0
    dist = np.zeros(len(df))
    for fr in np.unique(frs):
        rows = np.where(frs == fr)[0]
        c = cents[int(fr)]
        dt, sx, sy = dts[int(fr)]
        ui = np.clip(np.round(u[rows] * sx).astype(int), 0, dt.shape[1] - 1)
        vi = np.clip(np.round(v[rows] * sy).astype(int), 0, dt.shape[0] - 1)
        dist[rows] = dt[vi, ui]
        if len(c) == 0:
            continue
        k = min(K_NN, len(c))
        dd, ii = cKDTree(c).query(np.c_[u[rows], v[rows]], k=k)
        dd, ii = dd.reshape(len(rows), k), ii.reshape(len(rows), k)
        for j in range(k):
            F[rows, 3 * j] = c[ii[:, j], 0] - u[rows]
            F[rows, 3 * j + 1] = c[ii[:, j], 1] - v[rows]
            F[rows, 3 * j + 2] = dd[:, j]
    return F, dist


def fit_eval(Xtr, ytr, Xte, yte):
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                      l2_regularization=1.0, random_state=0)
    m.fit(Xtr, ytr)
    return compute_metrics(m.predict(Xte), yte)


def audit(name, ds, cfg, df_tr, df_te, ycol, sides, rows):
    print(f"\n=== {name} ===  train {len(df_tr)} / test {len(df_te)}", flush=True)
    patch_native = 16.0 / cfg.scale
    Ftr, Fte, d_te = [], [], None
    for side in sides:
        frames = np.union1d(df_tr["frame"].unique(), df_te["frame"].unique())
        cents, dts = frame_centroids(ds, side, frames, cfg)
        a, _ = offset_features(df_tr, side, cents, dts, ds.w0, ds.h0)
        b, d = offset_features(df_te, side, cents, dts, ds.w0, ds.h0)
        Ftr.append(a)
        Fte.append(b)
        d_te = d if d_te is None else np.minimum(d_te, d)
    Xtr, Xte = np.hstack(Ftr), np.hstack(Fte)
    ytr, yte = df_tr[ycol].to_numpy(np.float64), df_te[ycol].to_numpy(np.float64)
    uv_cols = [i for i in range(Xtr.shape[1]) if (i % (3 * K_NN + 2)) >= 3 * K_NN]

    res = {
        "TrainMean": compute_metrics(np.full_like(yte, ytr.mean()), yte),
        "QueryUV_only (no image)": fit_eval(Xtr[:, uv_cols], ytr, Xte[:, uv_cols], yte),
        "Offset_oracle (mask centroids + uv)": fit_eval(Xtr, ytr, Xte, yte),
    }
    on_mask = d_te <= 0
    print(f"  测试点距掩膜：落在掩膜上 {on_mask.mean():.1%} | ≥1 patch({patch_native:.0f}px) "
          f"{(d_te >= patch_native).mean():.2%} | ≥2 patch {(d_te >= 2 * patch_native).mean():.2%}")
    for k, mm in res.items():
        print(f"  {k:<38s} RMSE {mm['RMSE']:6.2f} mm  R² {mm['R2']:+.3f}")
        rows.append({"dataset": name, "method": k, "RMSE": mm["RMSE"], "R2": mm["R2"],
                     "N_test": len(yte), "frac_on_mask": float(on_mask.mean()),
                     "frac_ge_1patch": float((d_te >= patch_native).mean()),
                     "frac_ge_2patch": float((d_te >= 2 * patch_native).mean()),
                     "patch_native_px": patch_native})


def main():
    parser = argparse.ArgumentParser(description="Audit geometric leakage in the marker-conditioned benchmarks.")
    parser.add_argument("--sjtu-pkl", type=Path, default=DEFAULT_SJTU_PKL)
    parser.add_argument("--out-dir", type=Path, help="Override the trajectory-specific output directory.")
    args = parser.parse_args()
    out_dir = benchmark_output_dir(args.sjtu_pkl, args.out_dir)
    rows: list[dict] = []
    ds = SUSTech1123Adapter()
    audit("SUSTech_16to20", ds, SUSTECH_1123_MASK, ds.df_tr16, ds.df_primary, "eta_mm", ds.sides, rows)
    audit("SUSTech_14to20", ds, SUSTECH_1123_MASK, ds.df_tr14, ds.df_primary, "eta_mm", ds.sides, rows)
    ds = ForLiuAdapter()
    audit("ForLiu_B1toB23", ds, FORLIU_MASK, ds.df_b1, ds.df_b23, "eta_dyn", ds.sides, rows)
    ds = SJTURegularAdapter(pkl_path=args.sjtu_pkl, train_frac=0.8, train_frame_step=5, test_frame_step=2)
    audit("SJTU_Temporal80_20", ds, SJTU_RIGHT_MASK, ds.df_train, ds.df_test, "eta_mm", ds.sides, rows)
    for row in rows:
        if row["dataset"] == "SJTU_Temporal80_20":
            row.update(ds.provenance)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "geometric_leak_audit.csv", index=False)
    print(f"\n[输出] {out_dir / 'geometric_leak_audit.csv'}")


if __name__ == "__main__":
    main()
