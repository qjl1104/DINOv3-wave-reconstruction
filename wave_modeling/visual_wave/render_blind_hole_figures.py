"""Render blind-hole diagnostics, keeping historical inputs separate from outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wave_modeling.visual_wave.datasets import SUSTech1123Adapter  # noqa: E402
from wave_modeling.visual_wave.decoders import compute_metrics  # noqa: E402
from wave_modeling.visual_wave.preprocess import SUSTECH_1123_MASK  # noqa: E402
from wave_modeling.visual_wave.blind_hole_core import (  # noqa: E402
    CROP_SZ,
    HALF,
    build_native_mask,
    check_study_output,
    cluster_bootstrap_metrics,
    compute_extended_diagnostics,
    make_hole_and_ring_masks,
    load_sustech_raw2d_and_clusters,
)

STUDY_DIR = PKG_DIR / "outputs" / "blind_hole_study"
PROBE_DIR = PKG_DIR / "outputs" / "blind_hole_probe"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})


def render_fig1_ablation(output_dir, STUDY_DIR) -> Path:
    df_sw = pd.read_csv(STUDY_DIR / "sustech_radius_sweep.csv")
    df_ab = pd.read_csv(STUDY_DIR / "sustech_r56_ablations.csv")
    meta = json.loads((STUDY_DIR / "study_meta.json").read_text(encoding="utf-8"))
    ds = SUSTech1123Adapter()
    with np.load(STUDY_DIR / "locked_model_r56.npz") as ck:
        bg_L = ck["bg_L"].astype(np.float32)
        dscale_L = float(ck["dscale_L"])
        n_safe_r56 = int(ck["test_verified_safe_mask"].sum())
        n_tot_r56 = len(ck["test_eta_true"])

        idx_ex = int(np.argmax(np.abs(ck["test_eta_true"])))
        sample = ds.df_primary[(ds.df_primary.frame == ck["test_frame"][idx_ex]) &
                               (ds.df_primary.seg_id == ck["test_seg_id"][idx_ex])]
        if len(sample) != 1:
            raise ValueError("Example query missing or ambiguous")
        row_ex = sample.iloc[0]
        if any(row_ex[key] != ck["test_" + key][idx_ex] for key in ("u_mm", "v_mm")):
            raise ValueError("Example query geometry changed")
    fr_ex = int(row_ex["frame"])
    u_p, v_p = float(row_ex["u_L"]), float(row_ex["v_L"])
    eta_ex = float(row_ex["eta_mm"])
    tracks = load_sustech_raw2d_and_clusters(ds)
    lid = tracks["seg_to_lr"][int(row_ex["seg_id"])][0]
    x, y = tracks["track_uv"]["L"][lid, fr_ex]
    dx_real, dy_real = x - round(u_p), y - round(v_p)

    gray = ds.read_raw("L", fr_ex)
    m_bin = build_native_mask(gray, SUSTECH_1123_MASK)
    delta = gray.astype(np.float32) - bg_L
    delta[m_bin] = 0.0
    masked_u8 = np.clip((delta / dscale_L) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)

    pad_raw = cv2.copyMakeBorder(gray, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)
    pad_msk = cv2.copyMakeBorder(masked_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
    uc, vc = int(round(u_p)), int(round(v_p))
    crop_raw = pad_raw[vc:vc + CROP_SZ, uc:uc + CROP_SZ]
    crop_r0 = pad_msk[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
    hole56, _, _, _ = make_hole_and_ring_masks(56)
    crop_r56 = crop_r0.copy()
    crop_r56[hole56] = 128

    fig = plt.figure(figsize=(15.2, 8.9))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.95, 1.38], hspace=0.35)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.22)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.85, 1.1], wspace=0.34)

    # Top row: visual panels
    ax_a = fig.add_subplot(gs_top[0])
    ax_a.imshow(crop_raw, cmap="gray", vmin=0, vmax=220)
    ax_a.plot(HALF, HALF, "+", color="#00e5ff", ms=10, mew=2, label="Query proj(xyz_p)")
    ax_a.plot(HALF + dx_real, HALF + dy_real, "o", mfc="none", mec="#ff3b30", ms=9, mew=1.8,
              label=f"Tracked center ({np.hypot(dx_real, dy_real):.1f} px)")
    for rad, col, ls in [(40, "#ffb703", "--"), (56, "#2ec4b6", "-")]:
        ax_a.add_patch(plt.Circle((HALF, HALF), rad, fill=False, ec=col, lw=1.6, ls=ls, label=f"R_blind={rad}px"))
    ax_a.set_title(f"(a) Raw 256x256 Crop (t={row_ex['t_s']:.2f}s, eta={eta_ex:+.1f} mm)", fontsize=9.5)
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ax_a.legend(loc="lower right", framealpha=0.88, fontsize=7.2)

    ax_b = fig.add_subplot(gs_top[1])
    ax_b.imshow(crop_r0, cmap="RdBu_r", vmin=40, vmax=215)
    ax_b.plot(HALF, HALF, "+", color="black", ms=9, mew=1.8)
    ax_b.plot(HALF + dx_real, HALF + dy_real, "o", mfc="none", mec="black", ms=8, mew=1.4)
    ax_b.set_title("(b) Dynamic Masked Delta (R=0: offset visible)", fontsize=9.5)
    ax_b.set_xticks([]); ax_b.set_yticks([])

    ax_c = fig.add_subplot(gs_top[2])
    ax_c.imshow(crop_r56, cmap="RdBu_r", vmin=40, vmax=215)
    ax_c.add_patch(plt.Circle((HALF, HALF), 56, fill=False, ec="#111111", lw=1.6, ls="--"))
    ax_c.plot(HALF, HALF, "+", color="#111111", ms=9, mew=1.8)
    ax_c.set_title(f"(c) Static Blind Hole (R=56: {n_safe_r56}/{n_tot_r56} pass 2-frame center margin)", fontsize=9.3)
    ax_c.set_xticks([]); ax_c.set_yticks([])

    # Bottom-left: Radius ablation with fair crop-level 2f Offset_oracle & cluster 95% CI band
    ax_d = fig.add_subplot(gs_bot[0])
    ax_d.axhline(0.0, color="#666666", lw=1.0, ls=":")

    def _ser(mname: str, col: str = "R2"):
        sub = df_sw[df_sw["method"] == mname].sort_values("r_blind_px")
        return sub["r_blind_px"].to_numpy(), sub[col].to_numpy()

    r_x, y_or = _ser("1a_Offset_oracle_2f_Ridge")
    _, y_og = _ser("1b_Offset_oracle_2f_RegGBDT")
    _, y_msk = _ser("2_MASK_ONLY L6+12 (2f_causal)")
    _, y_pix = _ser("3_Pixel_Delta (2f_causal)")
    _, y_d2f = _ser("4_DINO_MaskedDelta L6 (2f_causal)")
    _, y_dlo = _ser("4_DINO_MaskedDelta L6 (2f_causal)", "R2_ci_lo")
    _, y_dhi = _ser("4_DINO_MaskedDelta L6 (2f_causal)", "R2_ci_hi")
    _, y_int = _ser("4_DINO_MaskedDelta L6 (2f_causal)", "interior_R2")
    _, y_wt = _ser("4_DINO_MaskedDelta L6 (2f_causal)", "WT_R2")

    n_clus_te = int(meta["n_test_clusters"])
    n_clus_train = int(meta["n_train_14_clusters"])
    n_interior = int(_ser("4_DINO_MaskedDelta L6 (2f_causal)", "interior_N")[1][0])
    idx56 = int(np.flatnonzero(r_x == 56)[0])
    ax_d.fill_between(r_x, y_dlo, y_dhi, color="#0b4f8a", alpha=0.18, label=f"DINOv3 L6 95% Cluster CI (K={n_clus_te})")
    ax_d.plot(r_x, y_og, "o--", color="#d62728", lw=1.9, ms=5.5, label="Offset_oracle 2f RegGBDT (crop)")
    ax_d.plot(r_x, y_or, "s:", color="#ef5350", lw=1.5, ms=4.8, alpha=0.9, label="Offset_oracle 2f Ridge (crop)")
    ax_d.plot(r_x, y_msk, "^-.", color="#ff7f0e", lw=1.8, ms=5.5, label="MASK_ONLY L6+12 (2f_causal)")
    ax_d.plot(r_x, y_pix, "v:", color="#5c6bc0", lw=1.8, ms=5.5, label="Pixel_Delta 30d (2f_causal)")
    ax_d.plot(r_x, y_d2f, "o-", color="#0b4f8a", lw=2.5, ms=6.2, label=f"DINOv3 L6 MaskedDelta (2f, all N={n_tot_r56:,})")
    ax_d.plot(r_x, y_int, "D--", color="#00897b", lw=1.8, ms=5.0, label=f"DINOv3 L6 Interior Crops (no 128-pad, N={n_interior:,})")
    ax_d.plot(r_x, y_wt, "x:", color="#8e24aa", lw=1.4, ms=5.5, label="Wrong-Time Control (DINO 2f)")

    ax_d.annotate(f"{y_og[0]:+.2f}", (r_x[0], y_og[0]), xytext=(1, 7), textcoords="offset points",
                  color="#d62728", fontsize=7.8, fontweight="bold")
    ax_d.annotate(f"R=56 Ridge: {y_or[idx56]:+.2f}", (56, y_or[idx56]), xytext=(-6, 10), textcoords="offset points",
                  color="#d62728", fontsize=7.5, fontweight="bold")
    ax_d.annotate(f"R=56: {y_d2f[idx56]:+.3f}\nCI [{y_dlo[idx56]:+.2f},{y_dhi[idx56]:+.2f}]", (56, y_d2f[idx56]),
                  xytext=(.32, .90), textcoords="axes fraction", color="#0b4f8a", fontsize=7.6, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="#0b4f8a", lw=0.9),
                  bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#90caf9", alpha=0.9))
    ax_d.annotate(f"Interior: {y_int[idx56]:+.3f}", (56, y_int[idx56]), xytext=(-52, 16), textcoords="offset points",
                  color="#00897b", fontsize=7.6, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="#00897b", lw=0.8))

    ax_d.set_xlim(-3, 77)
    lower = np.nanmin([y_og, y_or, y_msk, y_pix, y_d2f, y_int, y_wt, y_dlo])
    ax_d.set_ylim(min(-1.26, lower - .33 * (1.06 - lower)), 1.06)
    ax_d.set_xticks(r_x)
    ax_d.set_xlabel("Static Centered Blind-Hole Radius R_blind (native pixels)")
    ax_d.set_ylabel(f"Held-Out Test R2 (SUSTech, K={n_clus_te} clusters)")
    ax_d.set_title("(d) Two-Frame Crop Ablations by Radius (95% CI)", fontsize=9.8)
    ax_d.grid(True, alpha=0.28)
    ax_d.legend(loc="lower left", ncol=2, framealpha=0.94, fontsize=6.8)

    # Bottom-right: Locked R=56 px focused ablations WITH 95% CI errorbars
    ax_e = fig.add_subplot(gs_bot[1])
    ab_show = [
        ("Win16->20\n(4s, ClusterCV)", df_ab[(df_ab["group"] == "Win16to20") & (df_ab["variant"].str.contains("DINO"))]),
        ("Mono Left\n(ClusterCV)", df_ab[df_ab["variant"].str.startswith("Monocular_L")]),
        ("Mono Right\n(ClusterCV)", df_ab[df_ab["variant"].str.startswith("Monocular_R")]),
        ("Stereo D0\n(Chrono Val)", df_ab[df_ab["variant"].str.contains("chrono")]),
        ("Stereo D0\n(seg_id GCV)", df_ab[df_ab["variant"].str.contains("seg_id GroupCV")]),
        (f"Stereo D0\n({n_clus_train}-Clust GCV)", df_ab[df_ab["variant"].str.contains("cluster_id GroupCV")]),
        ("Stereo D1\nPCARidge CCV", df_ab[df_ab["variant"].str.startswith("D1_PCARidge")]),
        ("Stereo D2\nPCAMLP Huber", df_ab[df_ab["variant"].str.startswith("D2_PCAMLP")]),
    ]
    labels, r2s, lo_err, hi_err, rmses, cols = [], [], [], [], [], []
    palette = ["#78909c", "#42a5f5", "#26a69a", "#1976d2", "#1565c0", "#0b4f8a", "#5c6bc0", "#7e57c2"]
    for (lb, sub), col in zip(ab_show, palette):
        if len(sub):
            r0 = sub.iloc[0]
            v = float(r0["R2"])
            labels.append(lb)
            r2s.append(v)
            lo_err.append(max(v - float(r0["R2_ci_lo"]), 0.0))
            hi_err.append(max(float(r0["R2_ci_hi"]) - v, 0.0))
            rmses.append(float(r0["RMSE"]))
            cols.append(col)

    y_pos = np.arange(len(labels))
    bars = ax_e.barh(y_pos, r2s, xerr=[lo_err, hi_err], color=cols, height=0.60,
                     edgecolor="#222222", lw=0.6, capsize=3.0, ecolor="#333333")
    ax_e.set_yticks(y_pos)
    ax_e.set_yticklabels(labels, fontsize=7.5)
    ax_e.set_ylim(len(labels) + 1.05, -0.55)
    x_min = min(0., min(np.array(r2s) - lo_err) - .05)
    x_max = max(np.array(r2s) + hi_err)
    ax_e.set_xlim(x_min, max(.92, x_max + .45 * (x_max - x_min)))
    ax_e.set_xlabel(f"Held-Out Test R2 +/- 95% Physical-Cluster CI (K={n_clus_te})")
    ax_e.set_title(f"(e) R=56 Ablations ({n_clus_train} train clusters in 14-20 s, {n_clus_te} test)", fontsize=9.6)
    ax_e.grid(axis="x", alpha=0.28)
    for b, r2v, hi_e, rm in zip(bars, r2s, hi_err, rmses):
        ax_e.text(r2v + hi_e + 0.015, b.get_y() + b.get_height() / 2,
                  f"{r2v:+.3f} ({rm:.1f}mm)", va="center", fontsize=7.0, fontweight="bold")

    pvp = meta.get("paired_dino_vs_pixel_r56", {})
    if pvp:
        ax_e.text(
            0.03, 0.02,
            f"Paired vs Pixel_Delta (K={pvp.get('n_clusters', n_clus_te)} clusters):\n"
            f"dR2 = {pvp['delta_R2']:+.3f} [{pvp['delta_R2_ci_lo']:+.3f}, {pvp['delta_R2_ci_hi']:+.3f}] | "
            f"dRMSE = {pvp['delta_RMSE']:+.2f} mm",
            transform=ax_e.transAxes, va="bottom", ha="left", fontsize=6.9, fontweight="bold",
            color="#0b4f8a", bbox=dict(boxstyle="round,pad=0.23", fc="#e3f2fd", ec="#64b5f6", alpha=0.95),
        )

    fig.suptitle(f"SUSTech 11/23 Blind-Hole Controls and Track-Cluster 95% CIs (N={n_tot_r56:,})",
                 fontsize=11.6, fontweight="bold", y=0.98)
    out = output_dir / "fig1_blind_hole_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}", flush=True)
    return out


def render_fig2_dense_wavefield(output_dir, STUDY_DIR) -> Path:
    ds = SUSTech1123Adapter()
    with np.load(STUDY_DIR / "locked_model_r56.npz") as ck:
        for key in ("frame", "seg_id", "u_mm", "v_mm", "eta_mm"):
            cached = ck["test_eta_true" if key == "eta_mm" else "test_" + key]
            if not np.array_equal(cached, ds.df_primary[key].to_numpy()):
                raise ValueError(f"R56 model and current evaluation rows differ in {key}")
        te_t = ck["test_t_s"]
        te_seg = ck["test_seg_id"]
        te_clus = ck["test_cluster_id"] if "test_cluster_id" in ck else te_seg
        te_true = ck["test_eta_true"]
        te_pred = ck["test_eta_pred"]
        te_wt = ck["test_eta_wt"]
        te_safe_m = ck["test_verified_safe_mask"]
    with np.load(STUDY_DIR / "dense_wavefield_r56.npz") as dw:
        s_mm = dw["s_mm"]
        still_t = dw["still_t"]
        H_still = dw["H_still"]
        wave_t = dw["wave_t"]
        H_wave = dw["H_wave"]
        rep_fr1 = int(dw["rep_fr1"])
        rep_fr2 = int(dw["rep_fr2"])
        u_ax = dw["u_axis_mm"]
        v_ax = dw["v_axis_mm"]
        field1 = dw["field1"]
        field2 = dw["field2"]
    summary = json.loads((STUDY_DIR / "dense_validation_summary.json").read_text(encoding="utf-8"))

    # Optionally load StrictZeroDC still-water trace for side-by-side uncentered comparison in (a)
    ztr_path = STUDY_DIR / "zerodc_multilag_traces.npz"
    ztr_still_t = ztr_H_strict = None
    if ztr_path.exists():
        with np.load(ztr_path) as ztr:
            if "H_still_R88_strict" in ztr:
                ztr_still_t = ztr["still_t"]
                ztr_H_strict = ztr["H_still_R88_strict"]
            elif "H_still_R56_strict" in ztr:
                ztr_still_t = ztr["still_t"]
                ztr_H_strict = ztr["H_still_R56_strict"]

    m_te = compute_metrics(te_pred, te_true)
    m_safe = compute_metrics(te_pred[te_safe_m], te_true[te_safe_m])
    m_wt = compute_metrics(te_wt, te_true)
    ci_te = cluster_bootstrap_metrics(te_true, te_pred, te_clus, n_boot=2000, seed=2026)
    diag_te = compute_extended_diagnostics(ds.df_primary, te_true, te_pred, ds.sides, ds.w0, ds.h0)
    ref = summary["stereo_train_ref"]
    te_audit = summary.get("test_gt_wavefield_audit", {})
    w20_36 = summary["wave_20_36s"]
    p_all = w20_36["all_20_36s"]
    p_gap = w20_36.get("unlabeled_sparse_gap_20_26s", w20_36.get("empty_gap_20_26s", {}))
    zt_sub = w20_36.get("center_margin_subset", {})
    still_info = summary["null_control_still_0_4s"]
    rep_info = summary["dense_rep_frames"]

    fig = plt.figure(figsize=(15.6, 9.6))
    gs = gridspec.GridSpec(2, 4, hspace=0.38, wspace=0.46)

    # (a) UNCENTERED Still-water null control vs unlabeled sparse-marker wave gap
    ax_a = fig.add_subplot(gs[0, 0:2])
    c_idx = len(s_mm) // 2
    ax_a.axhline(0.0, color="#111111", ls=":", lw=1.1, label="Still-water reference (eta = 0 mm)")
    ax_a.plot(still_t, H_still[:, c_idx], color="#d62728", lw=1.6, ls="-.",
              label=f"[f0, d4] R=56 raw (mean={still_info['mean_mm']:+.1f}, std={still_info['node_temporal_std_med_mm']:.2f} mm)")
    if ztr_still_t is not None and ztr_H_strict is not None:
        st_rm = float(np.sqrt(np.mean(ztr_H_strict ** 2)))
        ax_a.plot(ztr_still_t, ztr_H_strict[:, c_idx], color="#2e7d32", lw=2.0,
                  label=f"StrictZeroDC R=88 raw (mean={ztr_H_strict.mean():+.2f}, RMSE0={st_rm:.2f} mm)")
    sel_w = (wave_t >= 20.0) & (wave_t <= 26.0)
    n_gf = p_gap.get("n_frames_with_reliable_stereo_pts", 55)
    n_gtot = p_gap.get("n_sampled_frames", 150)
    ax_a.plot(wave_t[sel_w] - 15.0, H_wave[sel_w, c_idx],
              color="#0b4f8a", lw=1.5,
              label=f"Sparse-marker gap 20-26 s ({n_gf}/{n_gtot} frs w/ stereo pts, shifted -15 s)")
    ax_a.axvline(4.4, color="#888888", ls="--", lw=1.0)
    ax_a.text(2.1, 38.0, "Pre-wave still water\n(0 markers, raw)", ha="center", va="top", fontsize=7.8,
              color="#2e7d32", fontweight="bold")
    ax_a.text(8.0, 54.0, f"Unlabeled sparse-marker gap\n20-26 s ({n_gf}/{n_gtot} frs w/ pts)", ha="center", va="top", fontsize=7.6,
              color="#0b4f8a", fontweight="bold")
    ax_a.set_ylim(-38, 76)
    ax_a.set_xlabel("Time (s; wave segment shifted by -15 s)")
    ax_a.set_ylabel("Raw Uncentered Predicted eta (mm)")
    ax_a.set_title("(a) Honest Uncentered Still-Water Control vs Sparse-Marker Wave Gap", fontsize=9.5)
    ax_a.grid(True, alpha=0.28)
    ax_a.legend(loc="upper center", ncol=2, fontsize=6.7, framealpha=0.94)

    # (b) Two opposite-phase full-domain dense wavefield snapshots WITH honest GT RMSE
    vlim = 32.0
    for panel_i, (fr_i, fld, tag, fr_rmse) in enumerate([
        (rep_fr1, field1, "(b1) Frame t1", rep_info.get("fr1_gt_rmse_mm", float("nan"))),
        (rep_fr2, field2, "(b2) Frame t2 (+0.34s)", rep_info.get("fr2_gt_rmse_mm", float("nan"))),
    ]):
        ax_b = fig.add_subplot(gs[0, 2 + panel_i])
        im = ax_b.pcolormesh(u_ax, v_ax, fld, cmap="RdBu_r", vmin=-vlim, vmax=vlim, shading="auto")
        pts_fr = ds.df_primary[ds.df_primary["frame"] == fr_i]
        if len(pts_fr):
            ax_b.scatter(pts_fr["u_mm"], pts_fr["v_mm"], c=pts_fr["eta_mm"], cmap="RdBu_r",
                         vmin=-vlim, vmax=vlim, s=60, edgecolors="black", linewidths=1.2, zorder=5,
                         label=f"GT N={len(pts_fr)} (RMSE={fr_rmse:.1f}mm)")
            ax_b.legend(loc="upper left", fontsize=6.9, framealpha=0.92)
        ax_b.set_xlim(float(u_ax.min()) - 22.0, float(u_ax.max()) + 22.0)
        ax_b.set_ylim(float(v_ax.min()) - 25.0, float(v_ax.max()) + 25.0)
        t_fr = (fr_i + 937) / 50.0
        ax_b.set_title(f"{tag} (t={t_fr:.2f}s)", fontsize=9.4)
        ax_b.set_xlabel("u (mm)")
        if panel_i == 0:
            ax_b.set_ylabel("v (mm)")
        ax_b.set_aspect("equal", adjustable="box")
        if panel_i == 1:
            cb = fig.colorbar(im, ax=ax_b, fraction=0.048, pad=0.05)
            cb.set_label("eta (mm)", fontsize=8.2)

    # (c1) Scatter WITH regression slope & extreme shrinkage disclosure
    ax_c1 = fig.add_subplot(gs[1, 0])
    ax_c1.scatter(te_true, te_pred, s=8, alpha=0.38, color="#0b4f8a", edgecolors="none")
    lims = [-50, 50]
    ax_c1.plot(lims, lims, "k--", lw=1.0, label="y = x (ideal)")
    b1, b0 = np.polyfit(te_true, te_pred, 1)
    xs_fit = np.array([-45.0, 45.0])
    ax_c1.plot(xs_fit, b1 * xs_fit + b0, "-", color="#d62728", lw=1.5, label=f"Fit slope = {b1:.2f}")
    ax_c1.set_xlim(lims); ax_c1.set_ylim(lims)
    ax_c1.set_aspect("equal", adjustable="box")
    ax_c1.set_xlabel("Stereo GT eta (mm)")
    ax_c1.set_ylabel("Blind-Hole Predicted eta (mm)")
    ax_c1.set_title(f"(c1) Held-Out Markers ({ci_te['n_clusters']} clusters, N={len(te_true):,})", fontsize=9.4)
    ax_c1.text(
        0.04, 0.96,
        f"All RMSE = {m_te['RMSE']:.2f} (B0 margin={m_safe['RMSE']:.2f}) mm\n"
        f"R2 = {m_te['R2']:+.3f} [{ci_te['R2_ci_lo']:+.2f},{ci_te['R2_ci_hi']:+.2f}]\n"
        f"Ext(|eta|>=20) AmpR = {diag_te['ext_AmpR']:.2f}\n"
        f"SpR2 = {diag_te['within_frame_spatial_R2']:+.2f} | WT = {m_wt['R2']:+.2f}",
        transform=ax_c1.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax_c1.legend(loc="lower right", fontsize=6.9, framealpha=0.9)
    ax_c1.grid(True, alpha=0.25)

    # (c2) Longest test track waveform
    ax_c2 = fig.add_subplot(gs[1, 1])
    top_seg = int(pd.Series(te_seg).value_counts().index[0])
    sel_s = te_seg == top_seg
    ord_s = np.argsort(te_t[sel_s])
    t_tr, y_tr_s, p_tr_s = te_t[sel_s][ord_s], te_true[sel_s][ord_s], te_pred[sel_s][ord_s]
    m_seg = compute_metrics(p_tr_s, y_tr_s)
    ax_c2.plot(t_tr, y_tr_s, "o-", color="#222222", ms=2.2, lw=1.1, label="Stereo GT")
    ax_c2.plot(t_tr, p_tr_s, "-", color="#0b4f8a", lw=1.6, label="Blind-Hole DINO L6")
    ax_c2.set_xlabel("Time (s)")
    ax_c2.set_ylabel("eta (mm)")
    ax_c2.set_title(f"(c2) Held-Out Track #{top_seg} (r={m_seg['r']:.2f})", fontsize=9.4)
    ax_c2.grid(True, alpha=0.25)
    ax_c2.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # (d1) Continuous 20-36.2s Hovmoller with clarified title
    ax_d1 = fig.add_subplot(gs[1, 2])
    Hc = H_wave - H_wave.mean(axis=0, keepdims=True)
    im_h = ax_d1.pcolormesh(wave_t, s_mm, Hc.T, cmap="RdBu_r", vmin=-25, vmax=25, shading="auto")
    ax_d1.axvline(26.0, color="black", ls="--", lw=1.2)
    ax_d1.text(23.0, s_mm[-1] - 25, "20-26 s\n(traveling)", ha="center", va="top",
               fontsize=7.0, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.18", fc="white", alpha=0.88))
    ax_d1.text(31.1, s_mm[-1] - 25, "26-36 s\n(reflected)", ha="center", va="top",
               fontsize=7.0, fontweight="bold", color="#b71c1c",
               bbox=dict(boxstyle="round,pad=0.18", fc="white", alpha=0.88))
    ax_d1.set_xlabel("Time (s)")
    ax_d1.set_ylabel("Propagation Coord s (mm)")
    ax_d1.set_title(f"(d1) Hovmoller (phase-line fit R2={p_all['phase_line_r2']:.3f})", fontsize=9.2)
    cb_h = fig.colorbar(im_h, ax=ax_d1, fraction=0.052, pad=0.03)
    cb_h.set_label("eta (mm)", fontsize=7.8)

    # (d2) Spectrum & honest physical reflection note
    ax_d2 = fig.add_subplot(gs[1, 3])
    dt = float(np.median(np.diff(wave_t)))
    n_fft = 4096
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    win = np.hanning(len(wave_t))[:, None]
    spec = np.abs(np.fft.rfft(Hc * win, n=n_fft, axis=0)).mean(axis=1)
    spec = spec / (spec.max() + 1e-12)
    sel_f = (freqs >= 0.3) & (freqs <= 2.8)
    ax_d2.plot(freqs[sel_f], spec[sel_f], color="#0b4f8a", lw=1.8, label=f"Visual 20-36s ({p_all['f_vis_hz']:.2f} Hz)")
    ax_d2.axvline(ref["f_hz"], color="#d62728", ls="--", lw=1.5, label=f"Train stereo ({ref['f_hz']:.2f} Hz)")
    ax_d2.set_xlabel("Frequency (Hz)")
    ax_d2.set_ylabel("Norm. Amplitude")
    ax_d2.set_title("(d2) Spectrum & Reflection Audit", fontsize=9.4)
    refl_r = te_audit.get("reflection_ratio", float("nan"))
    support = zt_sub.get("frequency_support", {})
    zt_line = ""
    if support:
        n_gap = support["transition"]["effective"]["cells"]
        n_test = support["test"]["effective"]["cells"]
        zt_line = f"Margin screen, effective cells:\n  transition {n_gap}, test {n_test}\n"
    ax_d2.text(
        0.97, 0.64,
        f"Train 14-20s stereo:\n  f={ref['f_hz']:.2f}Hz, lam={ref['lambda_m']:.2f}m\n"
        f"Sparse Gap 20-26s:\n  f={p_gap['f_vis_hz']:.2f}Hz, lam={p_gap['lambda_vis_m']:.2f}m\n"
        f"{zt_line}"
        f"Test 26-36s stereo:\n  refl={refl_r:.0%} (standing)",
        transform=ax_d2.transAxes, ha="right", va="top", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cccccc", alpha=0.93),
    )
    ax_d2.grid(True, alpha=0.25)
    ax_d2.legend(loc="upper right", fontsize=7.0, framealpha=0.9)

    fig.suptitle("SUSTech 11/23 Blind-Hole (R=56 px) Dense Field, Uncentered Null Control & Physical Boundaries",
                 fontsize=11.6, fontweight="bold", y=0.98)
    out = output_dir / "fig2_sustech_blind_dense_wavefield.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}", flush=True)
    return out


def render_fig3_three_datasets(output_dir, PROBE_DIR) -> Path:
    df_pr = pd.read_csv(PROBE_DIR / "blind_hole_summary.csv")
    df_st = pd.read_csv(PROBE_DIR / "blind_hole_stratified.csv")
    # Use the same layer on all datasets.
    uniform_dino = "4_DINO_MaskedDelta L6 (2f_causal)"

    panels = [
        ("SUSTech_14to20", 0, 56, "SUSTech 11/23 \nR56, marker cues may remain"),
        ("SJTU_Temporal80_20", 0, 64, "SJTU Right View \nR64, nearby markers may remain"),
        ("ForLiu_B1toB23", 0, 64, "For Liu Irregular \nR64, block transfer with markers"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), sharey=True)
    method_specs = [
        ("Offset Oracle\n(2f Ridge)", "1a_Offset_oracle_2f_Ridge (outside-hole+uv)", "R2"),
        ("Offset Oracle\n(2f RegGBDT)", "1b_Offset_oracle_2f_RegGBDT (outside-hole+uv)", "R2"),
        ("MASK\nONLY", "2_MASK_ONLY L6+12 (2f_causal)", "R2"),
        ("Pixel\nDelta", "3_Pixel_Delta (2f_causal)", "R2"),
        ("DINOv3 L6\nMaskedDelta", uniform_dino, "R2"),
        ("Wrong\nTime", uniform_dino, "WT_R2"),
    ]

    for ax, (ds_name, r0, rb, title) in zip(axes, panels):
        sub0 = df_pr[(df_pr["dataset"] == ds_name) & (df_pr["r_blind_px"] == r0)]
        subb = df_pr[(df_pr["dataset"] == ds_name) & (df_pr["r_blind_px"] == rb)]
        v0, vb, xlabels = [], [], []
        for lb, mname, col in method_specs:
            xlabels.append(lb)
            v0.append(float(sub0[sub0["method"] == mname].iloc[0][col]))
            vb.append(float(subb[subb["method"] == mname].iloc[0][col]))

        x = np.arange(len(xlabels))
        w = 0.37
        b0 = ax.bar(x - w / 2, v0, width=w, color="#b0bec5", edgecolor="#37474f", lw=0.7, label=f"No Hole (R={r0} px)")
        colors_b = ["#ef5350", "#c62828", "#ff7f0e", "#5c6bc0", "#0b4f8a", "#8e24aa"]
        bb = ax.bar(x + w / 2, vb, width=w, color=colors_b, edgecolor="#111111", lw=0.7, label=f"Blind Hole (R={rb} px)")

        ax.axhline(0.0, color="#333333", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.5)
        ax.set_ylim(-1.14, 1.30)
        ax.set_title(title, fontsize=9.4, fontweight="bold")
        ax.grid(axis="y", alpha=0.28)
        ax.legend(loc="lower left", fontsize=7.3, framealpha=0.92)

        for rect, val in zip(b0, v0):
            va = "bottom" if val >= 0 else "top"
            dy = 0.025 if val >= 0 else -0.025
            ax.text(rect.get_x() + rect.get_width() / 2 - 0.03, val + dy, f"{val:+.2f}",
                    ha="center", va=va, fontsize=6.5, color="#455a64")
        for rect, val in zip(bb, vb):
            va = "bottom" if val >= 0 else "top"
            dy = 0.025 if val >= 0 else -0.025
            ax.text(rect.get_x() + rect.get_width() / 2 + 0.03, val + dy, f"{val:+.2f}",
                    ha="center", va=va, fontsize=7.0, fontweight="bold", color="#111111")

        # Mask strata are descriptive; no causal attribution.
        if ds_name == "SJTU_Temporal80_20":
            s_d = df_st[(df_st["dataset"] == ds_name) & (df_st["r_blind_px"] == rb) & (df_st["method"] == uniform_dino)]
            r_lo = float(s_d[s_d["stratum"].str.startswith("LowMask")].iloc[0]["R2"])
            r_hi = float(s_d[s_d["stratum"].str.startswith("HighMask")].iloc[0]["R2"])
            ax.text(
                0.50, 0.96,
                f"Mask strata (R=64 DINO L6):\nHighMask75% ({r_hi:+.2f}) vs LowMask25% ({r_lo:+.2f})",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.0, color="#b71c1c", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#ffebee", ec="#ef9a9a", alpha=0.94),
            )

    axes[0].set_ylabel("Held-Out Test R2 (256x256 Native Local Crops)")
    fig.suptitle("Three-Dataset Blind-Hole Controls (Uniform DINOv3 L6 & Fair 2f_causal Offset Oracles)",
                 fontsize=11.3, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = output_dir / "fig3_three_datasets_decomposition.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}", flush=True)
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    args = parser.parse_args()
    check_study_output(args.output_dir)
    render_fig1_ablation(args.output_dir, args.study_dir)
    render_fig2_dense_wavefield(args.output_dir, args.study_dir)
    render_fig3_three_datasets(args.output_dir, args.probe_dir)


if __name__ == "__main__":
    main()
