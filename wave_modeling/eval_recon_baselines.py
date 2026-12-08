# wave_modeling/eval_recon_baselines.py
"""
波面重建公平基线与物理约束消融评估（全密度 + 稀疏训练观测）：
在完全相同的 80/20 片段级留出测试集（series_te）与预处理（PCA/MAD 仅拟合全量训练侧）下，
对比四种重建方法在不同训练稀疏度（keep_frac = 1.0, 0.25, 0.0625, 0.025）下的性能：
  1. 同帧 Delaunay 线性插值（汇报凸包内覆盖率、凸包内 RMSE/R²、全点最近邻兜底 RMSE/R²）
  2. 无物理约束纯数据 Fourier-MLP（PINNWaveV2 且 lambda_phys=0.0，与 PINN 完全同构）
  3. 物理约束 PINN（PINNWaveV2 且 lambda_phys=1.0, learn_c=True, c_init=1500）
  4. 7 参数二阶 Stokes 欧拉平面波基线（解析参考）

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
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_hovmoller_xcorr import compute_cross_spectral  # noqa: E402
from eval_planewave_baseline import fit_planewave  # noqa: E402
from pinn_v2 import PINNWaveV2, train_pinn  # noqa: E402
import run_real_pinn as rrp  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def metrics(y_true, y_pred):
    mse = float(np.mean((y_pred - y_true) ** 2))
    var = float(np.var(y_true))
    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - mse / max(var, 1e-12)),
    }


def eval_delaunay(pts_tr, pts_te):
    """同帧 2D Delaunay 线性插值；返回凸包内掩模、凸包内指标及全点（最近邻兜底）指标。"""
    fr_tr = np.round(pts_tr[:, 3] * rrp.FPS).astype(int)
    fr_te = np.round(pts_te[:, 3] * rrp.FPS).astype(int)

    # 按帧索引加速查找
    tr_by_f = {}
    for idx, f in enumerate(fr_tr):
        tr_by_f.setdefault(int(f), []).append(idx)
    te_by_f = {}
    for idx, f in enumerate(fr_te):
        te_by_f.setdefault(int(f), []).append(idx)

    pred_lin = np.full(len(pts_te), np.nan, dtype=np.float64)
    pred_nn = np.full(len(pts_te), np.nan, dtype=np.float64)

    for f, te_idx in te_by_f.items():
        tr_idx = tr_by_f.get(f)
        if not tr_idx or len(tr_idx) < 3:
            continue
        xy_tr = pts_tr[tr_idx, :2]
        z_tr = pts_tr[tr_idx, 2]
        xy_te = pts_te[te_idx, :2]
        try:
            lin = LinearNDInterpolator(xy_tr, z_tr)
            pred_lin[te_idx] = lin(xy_te)
        except Exception:
            pass
        try:
            nn = NearestNDInterpolator(xy_tr, z_tr)
            pred_nn[te_idx] = nn(xy_te)
        except Exception:
            pass

    in_hull = np.isfinite(pred_lin)
    pred_fill = np.where(in_hull, pred_lin, np.where(np.isfinite(pred_nn), pred_nn, 0.0))
    y_te = pts_te[:, 2]
    res = {
        "in_hull_frac": float(in_hull.mean()),
        "in_hull": metrics(y_te[in_hull], pred_lin[in_hull]) if in_hull.any() else None,
        "all_nn_fallback": metrics(y_te, pred_fill),
    }
    return res, in_hull


def eval_neural(pts_tr, pts_te, in_hull, rotated, lambda_phys, epochs, seed=0):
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

    y_te = pts_te[:, 2]
    out_hull = ~in_hull
    return {
        "all": metrics(y_te, pred),
        "in_hull": metrics(y_te[in_hull], pred[in_hull]) if in_hull.any() else None,
        "out_hull": metrics(y_te[out_hull], pred[out_hull]) if out_hull.any() else None,
        "c_rec": float(model.c.item()) if lambda_phys > 0 else None,
    }


def eval_stokes2(pts_tr, pts_te, in_hull, series_tr_orig, rot):
    """7 参二阶 Stokes 欧拉平面波基线（在旋转坐标系上等价评估）。"""
    cs = compute_cross_spectral(series_tr_orig)
    if cs["ok"]:
        k0 = cs["k"]
        n0_orig = np.asarray(cs["n"], dtype=np.float64)
        n0 = (rot @ n0_orig)
        f0 = cs["euler"]["f_E"]
    else:
        k0, n0, f0 = 2.0 * np.pi / 2527.0, np.array([1.0, 0.0]), 0.79
    pw = fit_planewave(pts_tr, pts_te, k0, n0, f0, order=2, seed=0)
    # 同时算凸包内/外分层指标
    u, v, t = pts_te[:, 0], pts_te[:, 1], pts_te[:, 3]
    # 复用 fit_planewave 内部参数不便，直接重算一遍很快（<0.5s）
    from scipy.optimize import least_squares
    sub = pts_tr
    if len(sub) > 80000:
        rng = np.random.default_rng(0)
        sub = sub[rng.choice(len(sub), size=80000, replace=False)]
    us, vs, es, ts = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
    kx0, ky0, w0 = k0 * n0[0], k0 * n0[1], 2.0 * np.pi * f0
    ph0 = kx0 * us + ky0 * vs - w0 * ts
    A0 = np.c_[np.cos(ph0), np.sin(ph0), np.cos(2 * ph0), np.sin(2 * ph0)]
    c0 = np.linalg.lstsq(A0, es, rcond=None)[0]
    p0 = np.r_[kx0, ky0, w0, c0]

    def res_fn(p):
        ph = p[0] * us + p[1] * vs - p[2] * ts
        return p[3] * np.cos(ph) + p[4] * np.sin(ph) + p[5] * np.cos(2 * ph) + p[6] * np.sin(2 * ph) - es

    p = least_squares(res_fn, p0, x_scale=[1e-4, 1e-4, 0.01, 10.0, 10.0, 2.0, 2.0]).x
    ph_te = p[0] * u + p[1] * v - p[2] * t
    yhat = p[3] * np.cos(ph_te) + p[4] * np.sin(ph_te) + p[5] * np.cos(2 * ph_te) + p[6] * np.sin(2 * ph_te)
    y_te = pts_te[:, 2]
    out_hull = ~in_hull
    return {
        "all": metrics(y_te, yhat),
        "in_hull": metrics(y_te[in_hull], yhat[in_hull]) if in_hull.any() else None,
        "out_hull": metrics(y_te[out_hull], yhat[out_hull]) if out_hull.any() else None,
        "f_E": pw["f_E"], "c_E": pw["c_E"], "A1": pw["A1"], "A2": pw["A2"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=rrp.PKL)
    ap.add_argument("--epochs", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[输入] {args.pkl} | device={DEVICE} | epochs={args.epochs}", flush=True)
    d = rrp.prepare_data_split(args.pkl, seed=0)
    series_tr_full = d["series_tr"]
    pts_te_orig = d["dedup_te"]

    # 传播方向仅在全量训练侧估计一次（与生产 PINN 同坐标系）
    md = rrp.measure_direction(series_tr_full)
    rotated = md is not None
    if rotated:
        _, n_dir = md
        R = np.array([[n_dir[0], n_dir[1]], [-n_dir[1], n_dir[0]]])
    else:
        R = np.eye(2)

    pts_te = pts_te_orig.copy()
    pts_te[:, :2] = pts_te[:, :2] @ R.T

    # 不同训练稀疏档（测试集固定为同一 201 段 / ~7.2 万点，保证严格可比）
    # keep=0.025 约 20 段训练轨迹，对应全双视抽稀 q=0.01（约 19 段）的实际密度
    specs = [
        ("full_1.00", 1.00, 1, 20),
        ("full_min63", 1.00, 1, 63),
        ("sparse_0.25", 0.25, 1, 20),
        ("sparse_0.0625", 0.0625, 3, 20),
        ("sparse_0.025", 0.025, 3, 20),
    ]

    all_results = []
    summary_rows = []

    for label, frac, n_seeds, min_tr_len in specs:
        for sd in range(n_seeds):
            if min_tr_len > 20:
                sub_series = [s for s in series_tr_full if len(s) >= min_tr_len]
            elif frac < 1.0:
                rng = np.random.default_rng(100 + sd)
                n_keep = max(6, int(round(len(series_tr_full) * frac)))
                pick = np.sort(rng.choice(len(series_tr_full), size=n_keep, replace=False))
                sub_series = [series_tr_full[i] for i in pick]
            else:
                sub_series = series_tr_full

            pts_tr_orig = rrp._dedup(sub_series)
            pts_tr = pts_tr_orig.copy()
            pts_tr[:, :2] = pts_tr[:, :2] @ R.T

            # 若稀疏档测向可用则用当档训练段测向（更诚实，无额外先验）
            if frac < 1.0:
                cs_sub = compute_cross_spectral(sub_series)
                if cs_sub["ok"]:
                    n_s = cs_sub["n"]
                    R_cur = np.array([[n_s[0], n_s[1]], [-n_s[1], n_s[0]]])
                    rot_cur = True
                else:
                    R_cur = np.eye(2)
                    rot_cur = False
                pts_tr_c = pts_tr_orig.copy(); pts_tr_c[:, :2] = pts_tr_c[:, :2] @ R_cur.T
                pts_te_c = pts_te_orig.copy(); pts_te_c[:, :2] = pts_te_c[:, :2] @ R_cur.T
            else:
                R_cur, rot_cur = R, rotated
                pts_tr_c, pts_te_c = pts_tr, pts_te

            print(f"\n--- [{label} | seed={sd}] train {len(sub_series)} 段 / {len(pts_tr_c)} 点 ---", flush=True)
            res_del, in_hull = eval_delaunay(pts_tr_c, pts_te_c)
            res_pw = eval_stokes2(pts_tr_c, pts_te_c, in_hull, sub_series, R_cur)
            res_mlp = eval_neural(pts_tr_c, pts_te_c, in_hull, rot_cur, lambda_phys=0.0, epochs=args.epochs, seed=sd)
            res_pinn = eval_neural(pts_tr_c, pts_te_c, in_hull, rot_cur, lambda_phys=1.0, epochs=args.epochs, seed=sd)

            rec = {
                "label": label, "frac": frac, "seed": sd, "min_tr_len": min_tr_len,
                "n_tr_seg": len(sub_series), "n_tr_pts": int(len(pts_tr_c)),
                "rotated": rot_cur,
                "delaunay": res_del,
                "stokes2": res_pw,
                "mlp_nodpe": res_mlp,
                "pinn": res_pinn,
            }
            all_results.append(rec)

            in_del_rmse = res_del["in_hull"]["rmse"] if res_del["in_hull"] else float("nan")
            print(f"  Delaunay: hull={res_del['in_hull_frac']:.1%}, in-hull RMSE={in_del_rmse:.2f} mm, "
                  f"all(NN) RMSE={res_del['all_nn_fallback']['rmse']:.2f} mm (R²={res_del['all_nn_fallback']['r2']:.4f})", flush=True)
            print(f"  Stokes-2: all RMSE={res_pw['all']['rmse']:.2f} mm (R²={res_pw['all']['r2']:.4f}) | "
                  f"in={res_pw['in_hull']['rmse'] if res_pw['in_hull'] else float('nan'):.2f} / "
                  f"out={res_pw['out_hull']['rmse'] if res_pw['out_hull'] else float('nan'):.2f} mm", flush=True)
            print(f"  Pure-MLP: all RMSE={res_mlp['all']['rmse']:.2f} mm (R²={res_mlp['all']['r2']:.4f}) | "
                  f"in={res_mlp['in_hull']['rmse'] if res_mlp['in_hull'] else float('nan'):.2f} / "
                  f"out={res_mlp['out_hull']['rmse'] if res_mlp['out_hull'] else float('nan'):.2f} mm", flush=True)
            print(f"  PINN    : all RMSE={res_pinn['all']['rmse']:.2f} mm (R²={res_pinn['all']['r2']:.4f}) | "
                  f"in={res_pinn['in_hull']['rmse'] if res_pinn['in_hull'] else float('nan'):.2f} / "
                  f"out={res_pinn['out_hull']['rmse'] if res_pinn['out_hull'] else float('nan'):.2f} mm | "
                  f"c={res_pinn['c_rec']:.1f} mm/s", flush=True)

            summary_rows.append({
                "label": label, "frac": frac, "seed": sd, "min_tr_len": min_tr_len,
                "n_tr_seg": len(sub_series), "n_tr_pts": len(pts_tr_c),
                "in_hull_frac": round(res_del["in_hull_frac"], 4),
                "del_in_rmse": round(in_del_rmse, 3) if np.isfinite(in_del_rmse) else "",
                "del_all_rmse": round(res_del["all_nn_fallback"]["rmse"], 3),
                "mlp_all_rmse": round(res_mlp["all"]["rmse"], 3),
                "mlp_all_r2": round(res_mlp["all"]["r2"], 4),
                "mlp_out_rmse": round(res_mlp["out_hull"]["rmse"], 3) if res_mlp["out_hull"] else "",
                "pinn_all_rmse": round(res_pinn["all"]["rmse"], 3),
                "pinn_all_r2": round(res_pinn["all"]["r2"], 4),
                "pinn_out_rmse": round(res_pinn["out_hull"]["rmse"], 3) if res_pinn["out_hull"] else "",
                "pinn_c": round(res_pinn["c_rec"], 1),
                "stokes2_all_rmse": round(res_pw["all"]["rmse"], 3),
                "stokes2_all_r2": round(res_pw["all"]["r2"], 4),
            })

    os.makedirs(rrp.OUT, exist_ok=True)
    json_path = os.path.join(rrp.OUT, "recon_baselines_results.json")
    csv_path = os.path.join(rrp.OUT, "recon_baselines_summary.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\n[完成] 用时 {(time.time() - t0):.0f}s | {json_path} | {csv_path}", flush=True)


if __name__ == "__main__":
    main()
