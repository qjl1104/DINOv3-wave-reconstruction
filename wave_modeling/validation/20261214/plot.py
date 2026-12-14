"""Render the comparison from the small tables, without trajectories or GPU."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GREY, GRID = "#142E41", "#476075", "#D9E4EA"
TEAL, ORANGE, BLUE = "#007B76", "#BB4D2B", "#2F6496"


def read(name):
    return json.loads((HERE/(name+".json")).read_text(encoding="utf8"))


def render(output, visual):
    p = read("sjtu_physics")
    g = json.loads(visual.read_text(encoding="utf8"))
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Source Han Sans SC", "Noto Sans CJK SC",
                                              "SimHei", "DejaVu Sans"],
                         "text.color": INK, "xtick.color": GREY, "ytick.color": INK, "font.size": 12,
                         "axes.unicode_minus": False})
    fig, axs = plt.subplots(2, 2, figsize=(14.6, 8.6))
    fig.subplots_adjust(left=.115, right=.964, bottom=.143, top=.778, hspace=.86, wspace=.38)
    fig.text(.04, .925, "波浪三维重建   /   真实数据修复前后对照", size=23, weight="bold")
    fig.text(.04, .87, "上交大  ·  50 Hz 双目规则波                                      南科大  ·  有标记水面，26.0–36.2 s", color=GREY, size=13)
    for ax, title in zip(axs.flat, ["01   上交大短窗相速   (mm/s)", "02   上交大相位残差 RMS   (ms)",
                                     "03   固定测试点的 PINN 误差变化   (mm)", "04   南科大二维表观相速   (m/s)"]):
        ax.set_title(title, loc="left", color=INK, pad=14, size=15, weight="bold")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelsize=11)
        ax.grid(axis="x", color=GRID, linewidth=.8)
    ax = axs[0, 0]
    y = np.array([2, 1, 0])
    ax.set(yticks=y, yticklabels=["0–109 帧", "300–409 帧", "600–709 帧"], ylim=(-.52, 2.53),
           xlim=(1910, 2410), xticks=[2000, 2100, 2200, 2300, 2400])
    def speeds(which):
        return [w["speed_mm_s"] for w in read("short_"+which)["real"] if w["frames"] == 110]
    for yi, old, new in zip(y, speeds("before"), speeds("filtered")):
        ax.plot([new, old], [yi]*2, lw=2.5, color=GRID)
        ax.scatter([new, old], [yi]*2, color=[TEAL, ORANGE], s=85, zorder=4)
        ax.text(new-15, yi, f"{new:.1f}", ha="right", va="center", color=TEAL)
        ax.text(old+15, yi, f"{old:.1f}", va="center", color=ORANGE)
    ax.text(0, -.32, "橙色为原方法，绿色为修复后。每窗 110 帧。", transform=ax.transAxes, color=GREY)
    ax = axs[0, 1]
    v = [p[k]["phase_rms_ms"] for k in ("before", "estimator_only", "after")]
    ax.set(yticks=y, yticklabels=["原方法", "仅换测速", "再筛三维点"], ylim=(-.52, 2.53), xlim=(0, 17), xticks=[0, 4, 8, 12, 16])
    ax.barh(y, v, color=[ORANGE, BLUE, TEAL], height=.45)
    for yi, val in zip(y, v):
        ax.text(val+.22, yi, f"{val:.2f}", va="center")
    ax.text(0, -.32, "拟合方法和有效轨迹对均有变化。", transform=ax.transAxes, color=GREY)
    ax = axs[1, 0]
    ax.axvline(0, lw=1.4, ls="--", color=INK)
    ax.set(yticks=[1, 0], yticklabels=["固定方向", "重估方向"], ylim=(-.54, 1.76), xlim=(-.04, .03),
           xticks=[-.04, -.02, 0, .02])
    for yi, k in [(1, "paired_frozen"), (0, "paired")]:
        m = read(k)
        d = m["after"]["rmse_mm"]-m["before"]["rmse_mm"]
        lo, hi = m["paired_ci95"]["after_minus_before_mm"]
        ax.errorbar(d, yi, xerr=[[d-lo], [hi-d]], color=BLUE, fmt="o", capsize=6, lw=2.4, markersize=8)
        ax.text(d, yi+.21, f"{d:+.3f}   [{lo:+.3f}, {hi:+.3f}]", ha="center", color=BLUE, fontsize=11,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.8))
    ax.text(0, -.32, "修复后减修复前。两组粒子簇 95% 区间均跨零。", transform=ax.transAxes, color=GREY)
    ax = axs[1, 1]
    v = [g[k]["windows"]["full"]["apparent_m_s"] for k in ("r56", "r88", "r56_r88")]
    limit = g["r56"]["windows"]["full"]["linear_deep_limit_m_s"]
    ax.set(yticks=y, yticklabels=["R56", "R88", "低频融合"], xlim=(0, 2.55), ylim=(-.55, 2.94),
           xticks=[0, .5, 1, 1.5, 2, 2.5])
    ax.barh(y, v, color=[ORANGE]*3, height=.48)
    ax.axvline(limit, ls="--", color=INK, linewidth=1.65, ymax=.85)
    ax.text(limit, 2.6, f"线性深水上限 {limit:.3f}", ha="center", fontsize=11)
    for yi, val in zip(y, v):
        ax.text(val+.05, yi, f"{val:.3f}", va="center")
    ax.text(0, -.32, "均超出无流单一自由波上限，暂不做物理反演。", transform=ax.transAxes, color=GREY)
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--visual", type=Path, default=HERE/"grid_diagnostics.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    render(args.output, args.visual)
