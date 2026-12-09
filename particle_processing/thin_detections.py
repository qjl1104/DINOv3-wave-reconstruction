# particle_processing/thin_detections.py
"""
粒子密度抽稀（开题"极端稀疏工况性能边界"实验的输入生成器）。

从 canonical v3 检测结果（data/detections/detections_{side}_v3.pkl）中按保留
概率 p 随机剔除【非水沫标识物】检测点；水沫点（meta big_comp=1）原样保留
——模拟"减少投放粒子"而非"改变水情"。每帧独立均匀随机剔除，seed 固定
可复现；左右两侧用同一个 seed 但独立随机流（SeedSequence([seed, side])）。

输出结构与 canonical 完全一致（det pkl 保留水沫点、配对的 _meta.pkl 同步
抽稀），因此下游 03b --no-foam 的泡沫过滤行为与生产链逐点一致。

输入（只读，绝不修改）：
  data/detections/detections_{side}_v3.pkl
  data/detections/detections_{side}_v3_meta.pkl
输出：
  data/detections/thin/detections_{side}_v3_thin{pct}_s{seed}.pkl
  data/detections/thin/detections_{side}_v3_thin{pct}_s{seed}_meta.pkl

用法：../.venv_fs/Scripts/python.exe thin_detections.py <p> <seed> [left|right|both]
  例：thin_detections.py 0.5 1        # p=0.5, seed=1, 双侧
"""

import argparse
import os

import numpy as np

if __package__:
    from .detection_output import load_detections_pair, save_detections_pair
else:
    from detection_output import load_detections_pair, save_detections_pair

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC_DIR = os.path.join(ROOT, "data", "detections")
OUT_DIR = os.path.join(SRC_DIR, "thin")


def pct_str(p):
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p must be finite and in [0, 1]")
    percent = round(p * 100)
    return str(percent) if p == percent / 100 else "p" + repr(float(p))


def thin_side(side, p, seed, output_dir=OUT_DIR):
    det_pkl = os.path.join(SRC_DIR, f"detections_{side}_v3.pkl")
    dets, metas = load_detections_pair(det_pkl)

    # 同 seed、两侧独立随机流（side 编码进 entropy，左右不共享序列）
    rng = np.random.default_rng([seed, 0 if side == "left" else 1])
    tag = f"thin{pct_str(p)}_s{seed}"
    out_det = os.path.join(output_dir, f"detections_{side}_v3_{tag}.pkl")

    dets_out, metas_out = [], []
    n_tot = n_foam = n_keep = n_keep_nonfoam = 0
    for fi, (d, mm) in enumerate(zip(dets, metas)):
        mm = np.asarray(mm)
        assert mm.shape[0] == len(d), f"{side} 帧{fi}: 检测{len(d)}点 vs meta{mm.shape[0]}行不对齐"
        # 与 03b --no-foam 同判据：meta 行不足 4 列视为非水沫
        foam = np.array([len(m) >= 4 and m[3] >= 1 for m in mm], dtype=bool)
        keep = foam | (rng.random(len(d)) < p)
        dets_out.append([pt for pt, k in zip(d, keep) if k])
        metas_out.append(mm[keep])
        n_tot += len(d)
        n_foam += int(foam.sum())
        n_keep += int(keep.sum())
        n_keep_nonfoam += int((keep & ~foam).sum())

    save_detections_pair(out_det, dets_out, metas_out)
    print(f"[thin] {side}: p={p} seed={seed} | 总检测 {n_tot} → 保留 {n_keep}"
          f"（非水沫 {n_keep_nonfoam}/{n_tot - n_foam} ≈ "
          f"{n_keep_nonfoam / max(n_tot - n_foam, 1):.3f}，水沫 {n_foam} 全保留）"
          f" → {out_det}")
    return n_keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p", type=float)
    parser.add_argument("seed", type=int)
    parser.add_argument("sides", nargs="*", default=["both"])
    parser.add_argument("--output-dir", default=OUT_DIR)
    args = parser.parse_args()
    sides = ["left", "right"] if not args.sides or args.sides == ["both"] else args.sides
    if args.seed < 0 or any(side not in ("left", "right") for side in sides):
        parser.error("Expected a nonnegative seed and left, right, or both")
    for side in sides:
        thin_side(side, args.p, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
