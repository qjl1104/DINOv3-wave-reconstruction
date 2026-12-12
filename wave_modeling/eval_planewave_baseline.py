# wave_modeling/eval_planewave_baseline.py
"""
欧拉平面波留出基线评估（与 run_real_pinn.py 同划分、同预处理）：
在粒子瞬时位置 (u_p(t), v_p(t), t) 上用训练片段拟合：
  1. 一阶平面波（5 参数）：η = a1·cos(θ) + b1·sin(θ), θ = kx·u + ky·v − ω·t
  2. 双谐波平面波（7 参数）：+ a2·cos(2θ) + b2·sin(2θ)，二次谐波的幅相自由拟合。

用途：
  - 对同批轨迹全局拟合 (f_E, λ, c_E, A1, A2)，互谱结果用于初始化，浪高仪用于外部频率对照；
  - 给出 PINN 留出 R² 的解析基线（防规则波上夸大神经网络增益）。

用法：.venv_fs/Scripts/python.exe wave_modeling/eval_planewave_baseline.py [pkl]
"""

import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_hovmoller_xcorr import compute_cross_spectral, stokes_deep_water  # noqa: E402
import run_real_pinn as rrp  # noqa: E402


def fit_planewave(pts_tr, pts_te, k_init, n_init, f_init, order=2, max_fit_pts=80000,
                  seed=0, test_transform=None, return_predictions=False):
    """pts_*: [N, 4] = [u, v, eta, t]。在训练集上非线性最小二乘拟合，留出集评 R²/RMSE。"""
    if len(pts_tr) > max_fit_pts:
        rng = np.random.default_rng(seed)
        sub = pts_tr[rng.choice(len(pts_tr), size=max_fit_pts, replace=False)]
    else:
        sub = pts_tr
    u, v, eta, t = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
    kx0, ky0 = k_init * n_init[0], k_init * n_init[1]
    w0 = 2.0 * np.pi * f_init

    # 给定 (kx, ky, w) 线性最小二乘求幅值作为初值
    ph0 = kx0 * u + ky0 * v - w0 * t
    if order == 1:
        A0 = np.c_[np.cos(ph0), np.sin(ph0)]
        c0 = np.linalg.lstsq(A0, eta, rcond=None)[0]
        p0 = np.r_[kx0, ky0, w0, c0]
        xscale = [1e-4, 1e-4, 0.01, 10.0, 10.0]

        def res(p):
            ph = p[0] * u + p[1] * v - p[2] * t
            return p[3] * np.cos(ph) + p[4] * np.sin(ph) - eta

        def pred(p, pts):
            ph = p[0] * pts[:, 0] + p[1] * pts[:, 1] - p[2] * pts[:, 3]
            return p[3] * np.cos(ph) + p[4] * np.sin(ph)
    else:
        A0 = np.c_[np.cos(ph0), np.sin(ph0), np.cos(2 * ph0), np.sin(2 * ph0)]
        c0 = np.linalg.lstsq(A0, eta, rcond=None)[0]
        p0 = np.r_[kx0, ky0, w0, c0]
        xscale = [1e-4, 1e-4, 0.01, 10.0, 10.0, 2.0, 2.0]

        def res(p):
            ph = p[0] * u + p[1] * v - p[2] * t
            return (p[3] * np.cos(ph) + p[4] * np.sin(ph)
                    + p[5] * np.cos(2 * ph) + p[6] * np.sin(2 * ph) - eta)

        def pred(p, pts):
            ph = p[0] * pts[:, 0] + p[1] * pts[:, 1] - p[2] * pts[:, 3]
            return (p[3] * np.cos(ph) + p[4] * np.sin(ph)
                    + p[5] * np.cos(2 * ph) + p[6] * np.sin(2 * ph))

    r = least_squares(res, p0, x_scale=xscale)
    p = r.x
    kx, ky, w = float(p[0]), float(p[1]), float(p[2])
    k = float(np.hypot(kx, ky))
    f_E = w / (2.0 * np.pi)
    lam = 2.0 * np.pi / k
    c_E = w / k
    A1 = float(np.hypot(p[3], p[4]))
    A2 = float(np.hypot(p[5], p[6])) if order == 2 else 0.0

    y_te = pts_te[:, 2]
    yhat = pred(p, pts_te)
    if test_transform is not None:
        yhat = test_transform(yhat)
    mse = float(np.mean((yhat - y_te) ** 2))
    r2 = 1.0 - mse / float(np.var(y_te))
    rmse = float(np.sqrt(mse))
    return {
        "order": order, "f_E": f_E, "lam": lam, "c_E": c_E,
        "n": (kx / k, ky / k), "A1": A1, "A2": A2,
        "parameters": p.tolist(),
        "r2": r2, "rmse": rmse,
        **({"predictions": yhat} if return_predictions else {}),
    }


def main():
    pkl = sys.argv[1] if len(sys.argv) > 1 else rrp.PKL
    print(f"[输入] {pkl}")
    d = rrp.prepare_data_split(pkl, seed=0)
    cs_tr = compute_cross_spectral(d["series_tr"], cluster_ids=d["train_groups"])
    if not cs_tr["ok"]:
        raise SystemExit(f"无法初始化平面波拟合: {cs_tr.get('reason', cs_tr['status'])}")
    k0, n0, f0 = cs_tr["k"], cs_tr["n"], cs_tr["euler"]["f_E"]
    for order in (1, 2):
        res = fit_planewave(d["dedup_tr"], d["dedup_te"], k0, n0, f0, order=order)
        ref = stokes_deep_water(res["f_E"], res["A1"])
        tag = "一阶平面波(5参)" if order == 1 else "双谐波平面波(7参)"
        print(f"[{tag}] 欧拉 f_E={res['f_E']:.4f} Hz | λ={res['lam']:.1f} mm "
              f"(Stokes {ref['lam_stokes']:.1f}) | c_E={res['c_E']:.1f} mm/s "
              f"(Stokes {ref['c_stokes']:.1f}, 线性 {ref['c_lin']:.1f}) | "
              f"A1={res['A1']:.1f} mm, A2={res['A2']:.1f} mm | "
              f"留出 R²={res['r2']:.4f}, RMSE={res['rmse']:.2f} mm")


if __name__ == "__main__":
    main()
