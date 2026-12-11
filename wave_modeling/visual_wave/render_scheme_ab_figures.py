"""Render 2 publication-grade 300 DPI figures for Scheme A (v2) & Scheme B (v2).

Produces under outputs/blind_hole_study/:
  - fig4_zerodc_multilag_sustech.png  (Strict zero-intercept ZeroDC across R=56/72/88 px)
  - fig5_forliu_blind_sparse.png      (Honest label-sparsity comparison incl. Anchor+Pixel)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PKG_DIR = Path(__file__).resolve().parent
STUDY_DIR = PKG_DIR / "outputs" / "blind_hole_study"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.3,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})


def render_fig4_zerodc() -> Path:
    df = pd.read_csv(STUDY_DIR / "zerodc_multilag_summary.csv")
    with np.load(STUDY_DIR / "zerodc_multilag_traces.npz") as tr:
        s_mm = tr["s_mm"]
        still_t = tr["still_t"]
        H_old = tr["H_still_R56_f0"]
        H_r56 = tr["H_still_R56_strict"]
        H_r72 = tr["H_still_R72_strict"]
        H_r88 = tr["H_still_R88_strict"]
        H_zbg = tr["H_still_R56_zerobg"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.1))
    c_idx = len(s_mm) // 2

    # (a) Uncentered still-water null control (0.4-3.8 s)
    ax = axes[0]
    ax.axhline(0.0, color="#111111", ls="--", lw=1.2, label="Physical truth (eta = 0, X=0 => 0.00 mm)")
    for arr, col, ls, lw, lb in [
        (H_old, "#d62728", "-.", 1.6, "Prev [f0,d4] R=56"),
        (H_r56, "#1976d2", "-", 1.7, "StrictZeroDC R=56"),
        (H_r72, "#00897b", "--", 1.6, "StrictZeroDC R=72"),
        (H_r88, "#0b4f8a", "-", 2.1, "StrictZeroDC R=88"),
        (H_zbg, "#7b1fa2", ":", 1.5, "ZeroBG Strict R=56"),
    ]:
        rm0 = float(np.sqrt(np.mean(arr ** 2)))
        ax.plot(still_t, arr[:, c_idx], color=col, ls=ls, lw=lw,
                label=f"{lb} (mean={arr.mean():+.2f}, RMSE0={rm0:.2f})")
    ax.set_ylim(-29, 9)
    ax.set_xlabel("Pre-Wave Still-Water Time (s, 0 Markers)")
    ax.set_ylabel("Raw Uncentered Predicted eta (mm)")
    ax.set_title("(a) Strict Zero-Intercept Null Control (0.4-3.8 s)")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), framealpha=0.95, fontsize=6.7)

    # (b) Multi-lag phase recovery across R=56 / 72 / 88 px WITH swallow audit annotations
    ax = axes[1]
    lag_labels = ["(4)\n0.12 T", "(4,8)\n0.23 T", "(4,8,12)\n0.35 T", "(4,8,12,16)\n0.46 T"]
    m_names = [
        "2_DINO FixedBG StrictZeroDC (4)",
        "2_DINO FixedBG StrictZeroDC (4,8)",
        "2_DINO FixedBG StrictZeroDC (4,8,12)",
        "2_DINO FixedBG StrictZeroDC (4,8,12,16)",
    ]
    x = np.arange(len(lag_labels))

    for rad, col, mk, ls, lw in [
        (56, "#1976d2", "o", "--", 1.8),
        (72, "#00897b", "s", "-.", 1.9),
        (88, "#0b4f8a", "D", "-", 2.4),
    ]:
        sub_r = df[df["r_blind_px"] == rad]
        ys = [float(sub_r[sub_r["method"] == m].iloc[0]["R2"]) for m in m_names]
        sw_last = float(sub_r[sub_r["method"] == m_names[-1]].iloc[0]["test_maxlag_in_hole"])
        sw_tr_last = float(sub_r[sub_r["method"] == m_names[-1]].iloc[0]["train_maxlag_in_hole"])
        ax.plot(x, ys, marker=mk, color=col, ls=ls, lw=lw, ms=5.8,
                label=f"StrictZeroDC R={rad}px (lag16 in-hole te={sw_last:.0%}, tr={sw_tr_last:.0%})")

    # Reference baselines at R=88
    sub88 = df[df["r_blind_px"] == 88]
    r2_msk88 = float(sub88[sub88["method"] == "0_MASK_ONLY StrictZeroDC (4,8,12,16)"].iloc[0]["R2"])
    r2_pix88 = float(sub88[sub88["method"] == "1_Pixel StrictZeroDC (4,8,12,16)"].iloc[0]["R2"])
    ax.axhline(r2_pix88, color="#5c6bc0", ls=":", lw=1.4, label=f"Pixel StrictZeroDC R=88 ({r2_pix88:+.3f})")
    ax.axhline(r2_msk88, color="#ff7f0e", ls="-.", lw=1.3, label=f"MASK_ONLY StrictZeroDC R=88 ({r2_msk88:+.3f})")
    ax.axhline(0.0, color="#333333", lw=0.8)

    # Annotate final lag=(4,8,12,16) values cleanly in upper-left whitespace
    v56 = float(df[(df["r_blind_px"] == 56) & (df["method"] == m_names[-1])].iloc[0]["R2"])
    v72 = float(df[(df["r_blind_px"] == 72) & (df["method"] == m_names[-1])].iloc[0]["R2"])
    v88 = float(df[(df["r_blind_px"] == 88) & (df["method"] == m_names[-1])].iloc[0]["R2"])
    ax.text(
        0.04, 0.96,
        f"At lags=(4,8,12,16):\n  R=88: {v88:+.3f} (99.6% in-hole)\n  R=72: {v72:+.3f} (98.1% in-hole)\n  R=56: {v56:+.3f} (92.5% in-hole)",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.9, fontweight="bold", color="#0b4f8a",
        bbox=dict(boxstyle="round,pad=0.25", fc="#e3f2fd", ec="#64b5f6", alpha=0.94),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(lag_labels, fontsize=8.0)
    ax.set_ylim(-0.55, 0.72)
    ax.set_xlabel("Causal Multi-Lag Differences (Fraction of Wave Period T)")
    ax.set_ylabel("Held-Out Test R2 (SUSTech 26-36.2 s)")
    ax.set_title("(b) Radius x Lag Trade-Off (Swallow Rate Disclosed)")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower right", framealpha=0.93, fontsize=6.4)

    # (c) Pareto plot: Still-Water RMSE0 vs Held-Out Wave RMSE
    ax = axes[2]
    pareto_items = [
        (56, "2_DINO FixedBG [f0, d4] (GroupCV)", "Prev [f0,d4] R=56", "#d62728", "s", (-64, 12), False),
        (88, "2_DINO FixedBG StrictZeroDC (4,8,12,16)", "Strict R=88 (lag16 99.6%)", "#0b4f8a", "D", (46, 30), True),
        (72, "2_DINO FixedBG StrictZeroDC (4,8,12,16)", "Strict R=72 (lag16 98.1%)", "#00897b", "s", (50, 2), True),
        (56, "2_DINO FixedBG StrictZeroDC (4,8,12,16)", "Strict R=56 (lag16 92.5%)", "#1976d2", "o", (46, -24), True),
        (56, "3_DINO ZeroBG StrictZeroDC (4,8,12,16)", "ZeroBG Strict R=56", "#7b1fa2", "^", (10, -4), False),
        (88, "1_Pixel StrictZeroDC (4,8,12,16)", "Pixel Strict R=88", "#5c6bc0", "v", (10, -4), False),
        (88, "0_MASK_ONLY StrictZeroDC (4,8,12,16)", "MASK_ONLY R=88", "#ff7f0e", "X", (10, -4), False),
    ]
    for rad, mname, lb, col, mk, off_xy, use_arrow in pareto_items:
        sub = df[(df["r_blind_px"] == rad) & (df["method"] == mname)]
        if not len(sub):
            continue
        r = sub.iloc[0]
        sx, sy = float(r["still_rmse_to_zero_mm"]), float(r["RMSE"])
        ax.scatter(sx, sy, s=88 if rad == 88 and "Strict" in lb else 62, color=col, marker=mk,
                   edgecolors="#111111", linewidths=0.8, zorder=5)
        ap = dict(arrowstyle="->", color=col, lw=0.85) if use_arrow else None
        ax.annotate(f"{lb}\n({sx:.2f}, {sy:.2f})", (sx, sy), xytext=off_xy, textcoords="offset points",
                    fontsize=6.7, fontweight="bold" if "R=88 (" in lb else "normal", color=col, arrowprops=ap)

    ax.set_xlim(0.0, 23.0)
    ax.set_ylim(9.0, 18.2)
    ax.set_xlabel("Still-Water RMSE Against eta = 0 (mm, Lower Better)")
    ax.set_ylabel("Held-Out Wave Test RMSE (mm, Lower Better)")
    ax.set_title("(c) Pareto: Zero-Bias vs Swallow-Safe Wave Error")
    ax.grid(True, alpha=0.28)

    fig.suptitle("Scheme A v2 (SUSTech): Mathematically Strict Zero-Intercept Multi-Lag Differences & Radius Audit",
                 fontsize=11.4, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = STUDY_DIR / "fig4_zerodc_multilag_sustech.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}", flush=True)
    return out


def render_fig5_forliu_sparse() -> Path:
    df_sum = pd.read_csv(STUDY_DIR / "forliu_blind_sparse_summary.csv")
    with np.load(STUDY_DIR / "forliu_blind_sparse_demo.npz") as dm:
        rep_fr = int(dm["rep_fr"])
        tilt_deg = float(dm["plane_tilt_deg"]) if "plane_tilt_deg" in dm else 0.65
        u_ax = dm["u_axis_mm"]
        v_ax = dm["v_axis_mm"]
        f_del = dm["field_del_inhull"]
        f_vis = dm["field_blind_dino"]
        f_gb = dm["field_gblend"]
        tr_u, tr_v, tr_z = dm["tr_u"], dm["tr_v"], dm["tr_z"]
        te_u, te_v, te_z = dm["te_u"], dm["te_v"], dm["te_z"]

    fig = plt.figure(figsize=(15.2, 9.1))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.02, 1.18], hspace=0.38)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.24)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.26)

    vlim = 80.0
    panels = [
        (f_del, f"(a) 5% Label-Sparse Delaunay (fr={rep_fr}, {len(tr_u)} Anchors)"),
        (f_vis, f"(b) Blind-Hole DINOv3 L6+12 (R=64, local eta_dyn)"),
        (f_gb, f"(c) GaussianBlend (tilt={tilt_deg:.2f} deg vs score plane)"),
    ]
    for i, (fld, title) in enumerate(panels):
        ax = fig.add_subplot(gs_top[i])
        ax.set_facecolor("#eceff1")
        im = ax.pcolormesh(u_ax, v_ax, fld, cmap="RdBu_r", vmin=-vlim, vmax=vlim, shading="auto")
        ax.scatter(te_u, te_v, c=te_z, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                   s=42, edgecolors="#111111", linewidths=0.9, zorder=5, label=f"Held-out GT ({len(te_u)})")
        ax.scatter(tr_u, tr_v, c=tr_z, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                   marker="^", s=85, edgecolors="#00e676", linewidths=1.5, zorder=6, label=f"5% Anchors ({len(tr_u)})")
        ax.set_title(title, fontsize=9.1)
        ax.set_xlabel("u (mm)")
        if i == 0:
            ax.set_ylabel("v (mm)")
            ax.legend(loc="lower left", fontsize=7.1, framealpha=0.92)
        ax.set_aspect("equal", adjustable="box")
        if i == 2:
            cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
            cb.set_label("local eta_dyn (mm)", fontsize=8.2)

    sps = [5.0, 10.0, 25.0, 100.0]
    x = np.arange(len(sps))
    in_hulls = [float(df_sum[df_sum["sparsity_pct"] == sp]["in_hull_pct"].iloc[0]) for sp in sps]
    xlabels = [f"{int(sp)}% labels\n(in-hull {ih:.0f}%)" for sp, ih in zip(sps, in_hulls)]

    curve_specs = [
        ("0_Delaunay (+NN out-hull)", "Delaunay (+NN out-hull)", "#37474f", "s--", 1.9),
        ("1a_Offset_oracle_2f_Ridge (R=64)", "Offset_oracle 2f Ridge (fair)", "#d62728", "x:", 1.5),
        ("2_MASK_ONLY L6+12 (R=64, 2f)", "MASK_ONLY L6+12 (L2 leak)", "#ff7f0e", "^-.", 1.8),
        ("3_Pixel_Delta (R=64, 2f)", "Pixel_Delta 30d (R=64)", "#5c6bc0", "v:", 1.6),
        ("5a_GaussianBlend (Anchor+Pixel)", "GaussianBlend (Anchor+Pixel)", "#00897b", "o--", 2.2),
        ("5b_GaussianBlend (Anchor+BlindDINO)", "GaussianBlend (Anchor+BlindDINO)", "#0b4f8a", "D-", 2.5),
    ]

    for pi, (col_m, col_s, title, ylab) in enumerate([
        ("Common_RMSE", "Common_RMSE_std", "(d) Overall Common RMSE (3-Seed Mean +/- Std)", "Common Test RMSE (mm)"),
        ("OutHull_RMSE", "OutHull_RMSE_std", "(e) Out-of-Hull Extrapolation RMSE (3-Seed Mean +/- Std)", "Out-of-Hull RMSE (mm)"),
    ]):
        ax = fig.add_subplot(gs_bot[pi])
        for mkey, lb, col, fmt, lw in curve_specs:
            sub = df_sum[df_sum["method"] == mkey].set_index("sparsity_pct").loc[sps]
            ys = sub[col_m].to_numpy()
            es = sub[col_s].to_numpy()
            ax.errorbar(x, ys, yerr=es, fmt=fmt, color=col, lw=lw, ms=5.8, capsize=3.0, label=lb)
            if mkey in ("0_Delaunay (+NN out-hull)", "5a_GaussianBlend (Anchor+Pixel)", "5b_GaussianBlend (Anchor+BlindDINO)"):
                off0 = (5, 7) if "Delaunay" in mkey else ((5, 6) if "Pixel" in mkey else (5, -14))
                if pi == 0:
                    off1 = (6, -9) if "Delaunay" in mkey else ((6, 2) if "Pixel" in mkey else (6, 2))
                else:
                    off1 = (-34, -15) if "Delaunay" in mkey else ((-30, 9) if "Pixel" in mkey else (-32, 9))
                ax.annotate(f"{ys[0]:.1f}", (x[0], ys[0]), xytext=off0, textcoords="offset points",
                            fontsize=7.3, fontweight="bold", color=col)
                ax.annotate(f"{ys[-1]:.1f}", (x[-1], ys[-1]), xytext=off1, textcoords="offset points",
                            fontsize=7.3, fontweight="bold", color=col)
        if pi == 0:
            ax.set_xlim(-0.22, 3.32)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.1)
        ax.set_xlabel("Retained Training Track Labels (100% Unlabeled Physical Markers Remain on Water)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=9.5)
        ax.grid(True, alpha=0.28)
        ax.legend(loc="upper right", framealpha=0.93, fontsize=7.0)
        if pi == 0:
            ax.text(
                0.03, 0.04,
                "Honest boundary finding:\nAt 5% labels, Anchor+Pixel ~= Anchor+DINO\n(within 3-seed std); at 100%, Delaunay wins.",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=7.0, fontweight="bold",
                color="#b71c1c", bbox=dict(boxstyle="round,pad=0.24", fc="#ffebee", ec="#ef9a9a", alpha=0.94),
            )

    fig.suptitle("Scheme B v2 (For Liu B1 Label-Sparsity Boundary Audit, R_blind=64 px, 24.4% Ring Mask, 3 Seeds)",
                 fontsize=11.4, fontweight="bold", y=0.99)
    out = STUDY_DIR / "fig5_forliu_blind_sparse.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}", flush=True)
    return out


def main():
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    render_fig4_zerodc()
    render_fig5_forliu_sparse()
    print("[完成] 方案 A/B v2 两张专题图渲染完成。", flush=True)


if __name__ == "__main__":
    main()
