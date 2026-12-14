# wave_modeling/run_real_pinn_honest.py
"""
PINN 去泄漏 + 时间外推诊断（任务 C）。

不修改 run_real_pinn.py，仅 import 复用其函数（含私有辅助 _mad_filter/
_debias/_dedup，只读调用）。三个实验共用同一份训练/评估代码
（train_eval），唯一差异在【传播方向先验的估计集合】与【划分方式】：

- control：完全复刻 run_real_pinn.main() 的原版配方——片段级 80/20 留出
  （prepare_data_split, seed=0），但传播方向/c 先验用 train+test 合并的
  series 估计（measure_direction(series_tr + series_te)，原版 :285 行，
  注释自我辩护为"全局几何先验"）。这是泄漏基线，用于对齐 R²≈0.964。
- (a) 去泄漏片段留出：同一划分（同 seed 同片段），方向/c 先验改为
  【只用 train 片段】估计。与 control 之差即方向先验泄漏的贡献。
- (b) 时间外推：按帧号排序，前 80% 时段的点训练、后 20% 时段预测。
  PCA、MAD、归一化和方向先验只用训练期。主分数只含用训练期中位数归零的轨迹。
  新出现轨迹的事后相对高度、混合单元和历史汇总单列。

模型/训练超参与原版完全一致：PINNWaveV2(sigmas=(0.5,0.3,8.0) 旋转系)、
c 固定不参与训练、epochs=2500、lambda_phys=1.0、n_colloc=2048、
train_pinn(seed=0)。注意 (b) 的 train 时段跨度为全长的 0.8 倍，理想
σ_t≈6.4，此处沿用 8.0 以保持与原版可比（B 可学习，偏差 1.25×）。
每个实验在建模前显式 torch.manual_seed(0)，保证 control/(a) 网络初始化
逐参数相同——两者差异只来自方向先验。

R² = 1 − MSE/Var(η_test)（>0 才比均值基线强）；RMSE = sqrt(MSE)（mm）。
测试点 t（及旋转后坐标）可略超出 train 拟合的归一化 bounds，属预期——
对 (b) 而言这正是外推的定义。

用法：
  PYTHONIOENCODING=utf-8 .venv_fs/Scripts/python.exe \
      wave_modeling/run_real_pinn_honest.py --exp all --epochs 2500
"""

import argparse
import json
from pathlib import Path
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_pinn as rrp              # noqa: E402  （只读复用，勿改原文件）
from pinn_v2 import PINNWaveV2, train_pinn  # noqa: E402

DEVICE = rrp.DEVICE
FPS = rrp.FPS


# ----------------------------------------------------------------------
# 固定波速的历史对照。生产入口另有自主反演波速的模型。
# ----------------------------------------------------------------------
def prediction_score(prediction, measured):
    """Population R² against the sample mean. Never estimate an offset from predictions."""
    pred, y = (np.asarray(v, dtype=float).reshape(-1) for v in (prediction, measured))
    if pred.shape != y.shape or not np.isfinite(pred).all() or not np.isfinite(y).all():
        raise ValueError("Invalid forecast comparison")
    if not len(y):
        return dict(n_te=0, r2=None, rmse=None)
    mse, var, pred_std = float(np.mean((pred-y)**2)), float(y.var()), float(pred.std())
    return dict(n_te=len(y), mse=mse, rmse=float(np.sqrt(mse)), r2=1.-mse/var if var else None,
                eta_te_std=float(np.sqrt(var)), pred_std=pred_std, pred_mean=float(pred.mean()),
                corr=float(np.corrcoef(pred, y)[0, 1]) if var and pred_std else None)


def train_eval(pts_tr, pts_te, md, epochs=2500, device=DEVICE, seed=0,
               log_every=500, *, target_group=None, prediction_path=None):
    """md = measure_direction 的返回 (c, n_dir) 或 None。
    返回 dict(r2, rmse, ...)。"""
    c_meas, n_dir = (None, None) if md is None else md
    rotated = n_dir is not None
    R = np.eye(2)
    pts_tr = pts_tr.copy()
    test = pts_te
    pts_te = test.copy()
    if rotated:
        R = np.array([[n_dir[0], n_dir[1]], [-n_dir[1], n_dir[0]]])
        pts_tr[:, :2] = pts_tr[:, :2] @ R.T
        pts_te[:, :2] = pts_te[:, :2] @ R.T

    c_prior = c_meas if c_meas is not None else rrp.C_THEORY
    # bounds 只用训练点（同原版；测试点略超出 [-1,1] 属正常）
    bounds = rrp.compute_bounds(pts_tr)
    xyt = torch.tensor(pts_tr[:, [0, 1, 3]], dtype=torch.float32)
    eta_t = torch.tensor(pts_tr[:, 2:3], dtype=torch.float32)
    xyt_te = torch.tensor(pts_te[:, [0, 1, 3]], dtype=torch.float32)

    sigmas = (0.5, 0.3, 8.0) if rotated else (0.5, 0.5, 8.0)
    torch.manual_seed(seed)   # 固定网络初始化，保证 control/(a) 同初始权重
    model = PINNWaveV2(bounds, c_init=c_prior, learn_c=False, sigmas=sigmas)
    model = train_pinn(model, xyt, eta_t, bounds, epochs=epochs,
                       lambda_phys=1.0, n_colloc=2048, log_every=log_every,
                       device=device, seed=seed)

    model.eval()

    # Predict exactly once. The legacy pooled score and all strata reuse the same rows.
    with torch.no_grad():
        pred = torch.cat([model.predict(x.to(device)) for x in xyt_te.split(4096)]).cpu().numpy().ravel()
    primary = slice(None) if target_group is None else target_group == "training_median"
    result = prediction_score(pred[primary], test[primary, 2])
    if result["r2"] is None:
        raise ValueError("Primary holdout needs nonconstant observed heights")
    result.update(c_prior=float(c_prior), n_dir=None if n_dir is None else tuple(map(float, n_dir)),
                  rotated=rotated, n_tr=len(pts_tr))
    if target_group is not None:
        result["diagnostic_scores"] = {"legacy_pooled": prediction_score(pred, test[:, 2])}
        for name in ("posthoc_relative", "mixed"):
            use = target_group == name
            result["diagnostic_scores"][name] = prediction_score(pred[use], test[use, 2])
        if prediction_path is not None:
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            with prediction_path.open("xb") as stream:
                np.savez_compressed(stream, test=test, pred=pred, target_group=target_group)
            result["predictions_sha256"] = rrp.file_sha256(prediction_path)
    return result


# ----------------------------------------------------------------------
# control / (a)：片段级留出（与原版同一 prepare_data_split, seed=0）
# ----------------------------------------------------------------------
def exp_segment_holdout(pkl, epochs, leak_direction):
    tag = "control(方向先验 train+test 泄漏)" if leak_direction \
        else "(a) 方向先验仅 train"
    print(f"\n{'=' * 72}\n[实验] 片段级留出 seed=0 | {tag}\n{'=' * 72}",
          flush=True)
    d = rrp.prepare_data_split(pkl)
    if leak_direction:
        md = rrp.measure_direction(d["series_tr"] + d["series_te"])  # 原版做法
    else:
        md = rrp.measure_direction(d["series_tr"])                   # 去泄漏
    return train_eval(d["dedup_tr"], d["dedup_te"], md, epochs=epochs)


# ----------------------------------------------------------------------
# (b)：时间外推——前 80% 时段训练，后 20% 时段预测
# ----------------------------------------------------------------------
def prepare_temporal_split(pkl, train_frac=0.8, min_len=20, verbose=True):
    """Use only training medians for the primary evaluation.

    Condition on the existing reconstruction and segment selection. Cells
    sharing a historical and a new track are isolated after deduplication.
    Preserve the old pooled target only for explicitly named diagnostics.
    """
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0, 1)")
    trajs = rrp.load_trajectories(pkl, min_len)
    if not trajs:
        raise ValueError("No eligible segments")
    f_min = min(t[:, 0].min() for t in trajs)
    f_max = max(t[:, 0].max() for t in trajs)
    f_split = f_min + train_frac * (f_max - f_min)
    early = [t[t[:, 0] <= f_split] for t in trajs]
    tr_nonempty = [part for part in early if len(part) >= 2]
    if not tr_nonempty or sum(map(len, tr_nonempty)) < 3:
        raise ValueError("No usable training history")
    series, c0, _, vt = rrp.pca_plane_coords(tr_nonempty)
    _, eta_med, thr = rrp._mad_filter(series)

    def project(part):
        if len(part) < 2:
            return np.empty((0, 4))
        xyz = part[:, 1:4] - c0
        pts = np.c_[xyz @ vt[0], xyz @ vt[1], xyz @ vt[2], part[:, 0] / FPS]
        return pts[np.abs(pts[:, 2] - eta_med) < thr]

    series_tr, series_te, relative = [], [], []
    for tr_p, track in zip(early, trajs):
        tr = project(tr_p)
        te = project(track[track[:, 0] > f_split])
        if len(tr):
            offset = np.median(tr[:, 2])
            tr[:, 2] -= offset
            series_tr.append(tr)
        if not len(te):
            continue
        if not len(tr):
            if len(te) < 2:
                continue  # centering a singleton would manufacture a zero label
            offset = np.median(te[:, 2])
        te[:, 2] -= offset
        series_te.append(te)
        relative.append(not len(tr))
    if not series_tr or not series_te:
        raise ValueError("No measurements remaining in one of the temporal partitions")
    dedup_tr = rrp._dedup(series_tr)
    all_te = np.vstack(series_te)
    groups = rrp.dedup_groups(all_te)
    pooled = rrp.group_means(all_te, groups)
    posthoc = np.repeat(relative, list(map(len, series_te)))
    count = np.bincount(groups, weights=posthoc)
    known = count == 0
    unknown = count == np.bincount(groups)
    mixed = ~(known | unknown)
    target_group = np.where(known, "training_median", np.where(unknown, "posthoc_relative", "mixed"))
    counts = dict(history_segments=len(relative)-sum(relative), relative_segments=sum(relative),
                  history_points=int((~posthoc).sum()), relative_points=int(posthoc.sum()),
                  history_cells=int(known.sum()), relative_cells=int(unknown.sum()),
                  mixed_cells=int(mixed.sum()), all_cells=len(pooled))
    if verbose:
        print(f"[时间划分] 分界 {f_split:.2f} 帧，训练 {len(dedup_tr)} 点，"
              f"测试分组 {json.dumps(counts)}")
    return dict(series_tr=series_tr, dedup_tr=dedup_tr, dedup_te=pooled[known],
                dedup_te_relative=pooled[unknown], dedup_te_mixed=pooled[mixed], dedup_te_all=pooled,
                target_group=target_group, f_split=f_split, n_fallback=sum(relative),
                temporal_counts=counts, c0=c0, vt=vt)


def exp_temporal_extrapolation(pkl, epochs, train_frac=0.8, prediction_path=None):
    d = prepare_temporal_split(pkl, train_frac=train_frac)
    if not len(d["dedup_te"]):
        raise ValueError("No held-out cell has an exclusively training-period reference")
    md = rrp.measure_direction(d["series_tr"])
    res = train_eval(d["dedup_tr"], d["dedup_te_all"], md, epochs=epochs,
                     target_group=d["target_group"], prediction_path=prediction_path)
    res.update(f_split=d["f_split"], n_fallback=d["n_fallback"],
               temporal_counts=d["temporal_counts"], primary_target="training_median_only")
    print("[外推] 仅历史零位为主分数，测试期去中心和旧混合口径另列")
    print(json.dumps(res, allow_nan=False), flush=True)
    return res


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="PINN 去泄漏 + 时间外推诊断（不改 run_real_pinn.py）")
    ap.add_argument("pkl", nargs="?", default=rrp.PKL)
    ap.add_argument("--exp", default="all",
                    choices=["all", "control", "a", "b"],
                    help="control=原版泄漏基线；a=方向先验仅train的片段留出；"
                         "b=时间外推")
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--output", type=Path,
                    help="New score JSON. Temporal runs also save NAME_points.npz for independent verification.")
    args = ap.parse_args()
    prediction_path = (args.output.with_name(args.output.stem+"_points.npz")
                       if args.output and args.exp in ("all", "b") else None)
    if (args.output and args.output.exists()) or (prediction_path and prediction_path.exists()):
        ap.error("Choose a new output file")
    source = rrp.file_sha256(args.pkl)
    print(f"[输入] {args.pkl} | device={DEVICE} | epochs={args.epochs}",
          flush=True)

    results = {}
    t0 = time.time()
    if args.exp in ("all", "control"):
        results["control"] = exp_segment_holdout(args.pkl, args.epochs,
                                                 leak_direction=True)
        print(f"[control] R²={results['control']['r2']:.4f} "
              f"RMSE={results['control']['rmse']:.2f}mm "
              f"({time.time() - t0:.0f}s)", flush=True)
    if args.exp in ("all", "a"):
        t1 = time.time()
        results["a"] = exp_segment_holdout(args.pkl, args.epochs,
                                           leak_direction=False)
        print(f"[(a)] R²={results['a']['r2']:.4f} "
              f"RMSE={results['a']['rmse']:.2f}mm "
              f"({time.time() - t1:.0f}s)", flush=True)
    if args.exp in ("all", "b"):
        t2 = time.time()
        results["b"] = exp_temporal_extrapolation(args.pkl, args.epochs, args.train_frac, prediction_path)
        print(f"[(b)] R²={results['b']['r2']:.4f} "
              f"RMSE={results['b']['rmse']:.2f}mm "
              f"({time.time() - t2:.0f}s)", flush=True)

    # ---------------- 对比表 ----------------
    print(f"\n{'=' * 92}\n[对比表] PINN 留出/外推评估（epochs={args.epochs}, "
          f"train_pinn seed=0）\n{'=' * 92}")
    head = (f"{'实验':<44} {'R²':>8} {'RMSE(mm)':>9} {'η_te std':>9} "
            f"{'c先验':>7} {'方向':>18} {'n_tr':>8} {'n_te':>8}")
    print(head)
    print("-" * len(head))
    labels = {
        "control": "原版(方向先验 train+test, 泄漏)",
        "a": "(a) 片段留出, 方向先验仅 train",
        "b": f"(b) 时间外推 前{args.train_frac:.0%}→后{1 - args.train_frac:.0%}, 先验仅 train",
    }
    for k in ("control", "a", "b"):
        if k not in results:
            continue
        r = results[k]
        nd = "None" if r["n_dir"] is None else \
            f"({r['n_dir'][0]:.3f},{r['n_dir'][1]:.3f})"
        print(f"{labels[k]:<44} {r['r2']:>8.4f} {r['rmse']:>9.2f} "
              f"{r['eta_te_std']:>9.2f} {r['c_prior']:>7.0f} {nd:>18} "
              f"{r['n_tr']:>8} {r['n_te']:>8}")
    if "control" in results and "a" in results:
        d_r2 = results["control"]["r2"] - results["a"]["r2"]
        d_rmse = results["a"]["rmse"] - results["control"]["rmse"]
        print(f"\n[泄漏量] control − (a): ΔR² = {d_r2:+.4f}, "
              f"ΔRMSE = {d_rmse:+.2f} mm（方向先验泄漏的贡献）")
    if "b" in results:
        print(f"[外推] (b) R²={results['b']['r2']:.4f}：>0 才优于均值基线；"
              f"与 (a) 的差距 = 插值技能 → 外推技能的落差")
    if args.output:
        if rrp.file_sha256(args.pkl) != source:
            raise ValueError("Trajectory file changed during evaluation")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        payload = dict(trajectory_sha256=source, epochs=args.epochs, train_frac=args.train_frac,
                       scores=results)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, allow_nan=False, indent=2)
    print(f"[总耗时] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
