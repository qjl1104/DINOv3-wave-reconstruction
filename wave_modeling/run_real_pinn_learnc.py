# wave_modeling/run_real_pinn_learnc.py
"""
c 可学习的 PINN 反演实验（2026-12-08）：在 v3 canonical 数据上重测
「PINN 能否自己反演相速 c」。

背景：run_real_pinn.py 固定 c（learn_c=False），理由是「c 反演曾被噪声
宽带模态拖到 772 mm/s」——但该结论得自 07-23 匹配修复之前的幻影几何
（c≈730 时代），在 v3 数据上从未重测。本脚本只读复用 run_real_pinn /
pinn_v2，不修改生产代码与产物。

设计：
- 划分与预处理同生产（prepare_data_split, seed=0，片段级 80/20）；
- 传播方向只用 train 片段估计（去泄漏；c 不再由互谱法喂入）；
- c 可学习（log 参数化），从多个初值出发：收敛到同一值 → 可辨识；
- 对照组：c 固定 1992（生产口径）；
- 训练循环复刻 pinn_v2.train_pinn（warmup + 物理损失首值自归一化），
  唯一差异是记录 c 轨迹、可选给 log_c 单独学习率（--lr-c）。

参考值（不参与训练）：互谱相位法 c=1992（片段级 CI [1982,2002]）；
线性深水色散 @ 实测 0.7833 Hz：c=g/(2πf)=1993 mm/s。

用法：
  $env:PYTHONIOENCODING='utf-8'
  .venv_fs/Scripts/python.exe wave_modeling/run_real_pinn_learnc.py \
      --inits 1000 1500 1992 2500 3000 --epochs 2500
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_pinn as rrp                          # noqa: E402 只读复用
from diag_hovmoller_xcorr import compute_cross_spectral, stokes_deep_water  # noqa: E402
from pinn_v2 import PINNWaveV2, sample_collocation   # noqa: E402

DEVICE = rrp.DEVICE
OUT = rrp.OUT


def train_record(model, xyt, eta, bounds, epochs, lr=1e-3, lr_c=None,
                 lambda_phys=1.0, n_colloc=2048, warmup_frac=0.4,
                 rec_every=50, seed=0, device=DEVICE):
    """复刻 pinn_v2.train_pinn，额外记录 c 轨迹。"""
    torch.manual_seed(seed)
    model.to(device)
    xyt, eta = xyt.to(device), eta.to(device)
    with torch.no_grad():
        model.eta_scale.fill_(eta.std().clamp_min(1e-12))
    eta_n = eta / model.eta_scale
    others = [p for n_, p in model.named_parameters() if n_ != "log_c"]
    groups = [{"params": others, "lr": lr}]
    if model.log_c.requires_grad:
        groups.append({"params": [model.log_c], "lr": lr_c or lr})
    opt = torch.optim.Adam(groups)
    warmup = max(1, int(warmup_frac * epochs))
    lp0, hist = None, []
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        ld = torch.mean((model(xyt) - eta_n) ** 2)
        lam = lambda_phys * min(1.0, ep / warmup)
        col = sample_collocation(bounds, n_colloc, device).requires_grad_(True)
        lp = torch.mean(model.physics_residual(col) ** 2)
        if lp0 is None:
            lp0 = lp.detach().clamp_min(1e-12)
        loss = ld + lam * lp / lp0
        loss.backward()
        opt.step()
        if ep % rec_every == 0 or ep == 1:
            hist.append((ep, model.c.item(), ld.item(), lp.item()))
        if ep % 500 == 0 or ep == 1:
            print(f"  epoch {ep:5d} | data {ld.item():.3e} | phys {lp.item():.3e}"
                  f" | lam {lam:.2f} | c = {model.c.item():.1f} mm/s")
    return model, hist


@torch.no_grad()
def r2_of(model, xyt_te, eta_te):
    model.eval()
    pred = torch.cat([model.predict(xyt_te[i:i + 4096].to(DEVICE))
                      for i in range(0, len(xyt_te), 4096)]).cpu()
    mse = torch.mean((pred - eta_te) ** 2).item()
    return 1.0 - mse / eta_te.var().item(), float(np.sqrt(mse))


def main():
    ap = argparse.ArgumentParser(description="c 可学习 PINN 多初值反演实验")
    ap.add_argument("--inits", type=float, nargs="+",
                    default=[1000, 1500, 1992, 2500, 3000])
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--lr-c", type=float, default=None,
                    help="log_c 单独学习率（默认同网络 1e-3）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-control", action="store_true",
                    help="跳过 c 固定 1992 对照组")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = ("_" + args.tag.lstrip("_")) if args.tag else ""

    t0 = time.time()
    d = rrp.prepare_data_split(rrp.PKL, seed=0)
    cs_tr = compute_cross_spectral(d["series_tr"])          # 只用 train 片段
    if not cs_tr["ok"]:
        raise SystemExit("train 片段互谱对不足，无法测向")
    c_xspec = cs_tr["c_E"]
    c_stokes = cs_tr["ref"]["c_stokes"]
    c_lin = cs_tr["ref"]["c_lin"]
    n_dir = cs_tr["n"]
    R = np.array([[n_dir[0], n_dir[1]], [-n_dir[1], n_dir[0]]])
    pts_tr, pts_te = d["dedup_tr"].copy(), d["dedup_te"].copy()
    pts_tr[:, :2] = pts_tr[:, :2] @ R.T
    pts_te[:, :2] = pts_te[:, :2] @ R.T
    bounds = rrp.compute_bounds(pts_tr)
    xyt = torch.tensor(pts_tr[:, [0, 1, 3]], dtype=torch.float32)
    eta = torch.tensor(pts_tr[:, 2:3], dtype=torch.float32)
    xyt_te = torch.tensor(pts_te[:, [0, 1, 3]], dtype=torch.float32)
    eta_te = torch.tensor(pts_te[:, 2:3], dtype=torch.float32)
    print(f"[参考] 互谱欧拉 c_E={c_xspec:.1f}, 三阶Stokes={c_stokes:.1f}, "
          f"线性深水={c_lin:.1f} mm/s (f_E={cs_tr['euler']['f_E']:.4f}Hz)")

    runs = [] if args.no_control else [("fixed", c_xspec, False)]
    runs += [("learn", c0, True) for c0 in args.inits]
    results = []
    for kind, c0, learn in runs:
        print(f"\n=== {kind} | c_init = {c0:.0f} mm/s | learn_c={learn} ===")
        torch.manual_seed(args.seed)
        model = PINNWaveV2(bounds, c_init=c0, learn_c=learn,
                           sigmas=(0.5, 0.3, 8.0))
        ts = time.time()
        model, hist = train_record(model, xyt, eta, bounds, args.epochs,
                                   lr_c=args.lr_c, seed=args.seed)
        r2, rmse = r2_of(model, xyt_te, eta_te)
        c_fin = model.c.item()
        # 末 10% 记录点的 c 漂移，判断是否已收敛
        tail = [h[1] for h in hist if h[0] >= 0.9 * args.epochs]
        drift = (max(tail) - min(tail)) if tail else float("nan")
        print(f"  -> c_final={c_fin:.1f} mm/s（末10% 漂移 {drift:.1f}）"
              f" | 留出 R²={r2:.4f} RMSE={rmse:.2f} mm | {time.time() - ts:.0f}s")
        results.append({"kind": kind, "c_init": c0, "c_final": c_fin,
                        "tail_drift": drift, "r2": r2, "rmse": rmse,
                        "hist": hist})

    print("\n" + "=" * 78)
    print(f"[汇总] epochs={args.epochs}, lr_c={args.lr_c or 1e-3}, seed={args.seed}"
          f" | 参考: 欧拉互谱 {c_xspec:.0f} / 3阶Stokes {c_stokes:.0f} / 线性 {c_lin:.0f} mm/s")
    print(f"{'组别':<8}{'c_init':>8}{'c_final':>10}{'vsStokes':>9}"
          f"{'末段漂移':>10}{'R²':>9}{'RMSE':>8}")
    for r in results:
        dev = (r["c_final"] / c_stokes - 1) * 100
        print(f"{r['kind']:<8}{r['c_init']:>8.0f}{r['c_final']:>10.1f}"
              f"{dev:>8.2f}%{r['tail_drift']:>10.1f}{r['r2']:>9.4f}"
              f"{r['rmse']:>8.2f}")
    print(f"[总耗时] {time.time() - t0:.0f}s")

    js = os.path.join(OUT, f"pinn_learnc{tag}.json")
    with open(js, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "direction": list(map(float, n_dir)),
                   "c_xspec_euler": c_xspec, "c_stokes": c_stokes, "c_lin": c_lin,
                   "results": results}, f, ensure_ascii=False, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        h = np.array(r["hist"])
        ls = "--" if r["kind"] == "fixed" else "-"
        ax.plot(h[:, 0], h[:, 1], ls,
                label=f"{r['kind']} init {r['c_init']:.0f} → {r['c_final']:.0f}")
    ax.axhline(c_stokes, color="g", lw=0.9, ls="--", label=f"3rd Stokes {c_stokes:.0f}")
    ax.axhline(c_xspec, color="k", lw=0.8, label=f"Euler xspec {c_xspec:.0f}")
    ax.set_xlabel("epoch"); ax.set_ylabel("c (mm/s)")
    ax.set_title("PINN learnable c: multi-init inversion (fixed v3 data)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = os.path.join(OUT, f"pinn_learnc{tag}.png")
    fig.savefig(png, dpi=150)
    print(f"[输出] {js}\n[输出] {png}")


if __name__ == "__main__":
    main()
