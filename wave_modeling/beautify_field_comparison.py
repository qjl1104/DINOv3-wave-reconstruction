# wave_modeling/beautify_field_comparison.py
"""
中期考核配图：field_comparison_c1992.png 的美化重渲染（不重训、只读既有产物）。

复用 run_real_pinn.py 的数据加载与预处理（prepare_data_split：同 seed=0
片段级划分 + 训练片段拟合 PCA 平面 + MAD + 逐片段 debias + 去重），
传播坐标旋转 rot 直接取自已保存模型 real_run/pinn_real_c1992.pt
（与训练时使用的矩阵一致，不重跑互谱测向）。中面板用 checkpoint 中的
模型在 t_mid 网格上重新预测（同数据同模型），右面板 Hovmöller 分箱逻辑
与原脚本一致。

与原版的唯一内容差异：左面板不再叠全部帧，改为与中面板同一时刻 t_mid 的
瞬时快照（|t − t_mid| ≤ 0.05s ≈ 5 帧，约千级点），vmin/vmax 与中面板一致，
构成"这些点 → 这个场"的直接对照。

输出：real_run/field_comparison_c1992_beauty.png（新文件；
不覆盖 field_comparison_c1992.png，不改任何 .pt/.npz/.pkl）。

用法：.venv_fs/Scripts/python.exe wave_modeling/beautify_field_comparison.py
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinn_v2 import PINNWaveV2  # noqa: E402
from run_real_pinn import OUT, PKL, checkpoint_basis, elevation_sign, prepare_data_split  # noqa: E402

CKPT = os.path.join(OUT, "pinn_real_c1992.pt")
PNG_OUT = os.path.join(OUT, "field_comparison_c1992_beauty.png")
T_HALF_WIN = 0.05  # 左面板快照半窗宽（s）：|t − t_mid| ≤ 0.05 ≈ 5 帧（50fps）


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CKPT)
    parser.add_argument("--pkl", default=os.path.join(os.path.dirname(PKL), "_baseline_v3", os.path.basename(PKL)))
    parser.add_argument("--output", default=PNG_OUT)
    args = parser.parse_args()
    # 已保存模型：bounds/rot 与训练时完全一致，直接复用
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    bounds, R = ck["bounds"], ck["rot"]
    rotated = not np.allclose(R, np.eye(2))

    # 数据：与 run_real_pinn.py 相同的加载/预处理链路（确定性，seed=0）
    basis = checkpoint_basis(ck, args.pkl)
    sign = elevation_sign(basis[0], basis[1][2])
    d = prepare_data_split(args.pkl, basis=basis)
    pts_tr, pts_te = d["dedup_tr"].copy(), d["dedup_te"].copy()
    if rotated:  # (u,v) → 传播坐标 (ξ,ζ)，与原逻辑一致：右乘 R.T
        pts_tr[:, :2] = pts_tr[:, :2] @ R.T
        pts_te[:, :2] = pts_te[:, :2] @ R.T
    allpts = np.vstack([pts_tr, pts_te])
    allpts[:, 2] *= sign
    eta = allpts[:, 2]

    # 中面板：加载已训练模型，在 t_mid 的 60×60 网格上重预测（同原脚本）
    model = PINNWaveV2(bounds, c_init=1992.0, learn_c=False,
                       sigmas=(0.5, 0.3, 8.0) if rotated else (0.5, 0.5, 8.0))
    model.load_state_dict(ck["model"])
    model.eval()
    t_mid = 0.5 * sum(bounds["t"])
    gx, gy = np.meshgrid(np.linspace(*bounds["x"], 60),
                         np.linspace(*bounds["y"], 60), indexing="ij")
    grid = torch.tensor(np.c_[gx.ravel(), gy.ravel(),
                              np.full(gx.size, t_mid)], dtype=torch.float32)
    with torch.no_grad():
        zg = torch.cat([model.predict(grid[i:i + 8192])
                        for i in range(0, len(grid), 8192)]).numpy() * sign

    # 左面板：t_mid 瞬时快照（核心改动，不再叠全部帧）
    snap = np.abs(allpts[:, 3] - t_mid) <= T_HALF_WIN
    pb_snap = allpts[snap]
    print(f"[左面板] 快照窗口 |t-{t_mid:.2f}|≤{T_HALF_WIN}s：{len(pb_snap)} 点")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14.5,
                         "axes.labelsize": 13.5, "xtick.labelsize": 11.5,
                         "ytick.labelsize": 11.5})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    sc0 = ax[0].scatter(pb_snap[:, 0], pb_snap[:, 1], c=pb_snap[:, 2],
                        cmap="RdBu_r", s=12,
                        vmin=-3 * eta.std(), vmax=3 * eta.std())
    ax[0].set_title(f"input data at t = {t_mid:.1f} s (eta mm)")
    cb0 = fig.colorbar(sc0, ax=ax[0])
    cb0.ax.tick_params(labelsize=11.5)
    im = ax[1].pcolormesh(gx, gy, zg.reshape(gx.shape), cmap="RdBu_r",
                          shading="auto", vmin=-3 * eta.std(), vmax=3 * eta.std())
    ax[1].set_title(f"PINN prediction at t = {t_mid:.1f} s (eta mm)")
    cb1 = fig.colorbar(im, ax=ax[1])
    cb1.ax.tick_params(labelsize=11.5)
    for a_ in ax[:2]:
        a_.set_xlabel("u (mm)")
        a_.set_ylabel("v (mm)")
        a_.set_aspect("equal")

    # Hovmöller (u, t)：v 中位数 ±300mm 带，u 向 100mm 分箱、t 向 0.1s 分箱
    # 求 η 均值——与原脚本逐行一致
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
        ax[2].set_xlabel("t (s)")
        ax[2].set_ylabel("u (m)")
        cb2 = fig.colorbar(im2, ax=ax[2])
        cb2.ax.tick_params(labelsize=11.5)
    else:
        ax[2].text(0.5, 0.5, "band too sparse", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    print(f"[输出] {args.output} 已保存")


if __name__ == "__main__":
    main()
