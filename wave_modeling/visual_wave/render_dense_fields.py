"""Render publication-grade dense full-water-domain wave reconstruction figures.

Generates 4 high-resolution (300 DPI) figures under ``wave_modeling/visual_wave/outputs/``:
  1. fig1_sustech1123_dense_extrap.png:
       <1% sparse SUSTech 11/23 frame dense visual reconstruction + long-horizon tracks
  2. fig2_forliu_hull_completion.png:
       For Liu irregular wave 10%-sparse out-of-hull completion (Delaunay vs DINO vs Hybrid) + curves
  3. fig3_sjtu_temporal_extrap.png:
       SJTU regular wave 80%->20% dense extrapolation snapshot + time series vs PINN (R2=-1.22)
  4. fig4_anti_leakage_overview.png:
       Three-dataset anti-leakage benchmark ladder (Mean / TestWT / Pixel / MASK_ONLY / DINO / PINN)

Usage:
    .venv_fs/Scripts/python.exe wave_modeling/visual_wave/render_dense_fields.py
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wave_modeling.visual_wave.datasets import (
    ForLiuAdapter,
    SJTURegularAdapter,
    SUSTech1123Adapter,
    build_physical_dense_grid,
    make_query_sets,
)
from wave_modeling.visual_wave.decoders import (
    GaussianBlendFusion,
    PCAMLPDecoder,
    RidgeDecoder,
    compute_metrics,
)
from wave_modeling.visual_wave.features import StreamingDinoExtractor, assemble_features
from wave_modeling.visual_wave.preprocess import (
    FORLIU_MASK,
    SJTU_RIGHT_MASK,
    SUSTECH_1123_MASK,
    CausalBackgroundModel,
    compute_aligned_size,
    mask_and_downscale,
)

OUT_DIR = PKG_DIR / "outputs"

# Clean publication styling (ASCII-safe + CJK fallback where supported)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "SimHei"],
    "axes.unicode_minus": False,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
})


def _render_field_2d(valid_mask_2d: np.ndarray, vals_valid: np.ndarray) -> np.ndarray:
    grid = np.full(valid_mask_2d.shape, np.nan, dtype=np.float64)
    grid[valid_mask_2d] = vals_valid
    return grid


# =====================================================================
# Figure 1: SUSTech 11/23 <1% Sparse Dense Field + Long-Horizon Tracks
# =====================================================================

def render_fig1_sustech(extractor: StreamingDinoExtractor) -> Path:
    t0 = time.time()
    print("\n[Fig 1] Rendering SUSTech 11/23 dense sparse-extrapolation figure...", flush=True)
    ds = SUSTech1123Adapter()
    nh, nw = compute_aligned_size(ds.h0, ds.w0, SUSTECH_1123_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0

    # Pick a vivid late sparse test frame (t in 30.5..34.0s) with multiple GT points & large |eta|
    sub_late = ds.df_test[(ds.df_test["t_s"] >= 30.8) & (ds.df_test["t_s"] <= 34.2)]
    fr_scores = sub_late.groupby("frame").agg(n=("eta_mm", "count"), amp=("eta_mm", lambda s: float(np.max(np.abs(s)))))
    fr_scores["score"] = fr_scores["n"] * 2.0 + fr_scores["amp"]
    rep_fr = int(fr_scores["score"].idxmax())
    rep_t = (rep_fr + 937) / 50.0
    rep_pts = ds.df_test[ds.df_test["frame"] == rep_fr].copy()
    print(f"  Selected representative sparse frame={rep_fr} (t={rep_t:.2f}s, N_gt={len(rep_pts)}, max|eta|={rep_pts['eta_mm'].abs().max():.1f}mm)", flush=True)

    # Fit causal FixedBG + streaming DINOv3 L6 (3f_diff) on 16-20s training frames only
    tr_frames = sorted(ds.df_tr16["frame"].unique())
    need_tr_frames = sorted(
        {fr + off for fr in tr_frames for off in (-ds.dt_frames, 0, ds.dt_frames) if fr + off in ds.map_l and fr + off in ds.map_r}
    )
    f2i_tr = {fr: i for i, fr in enumerate(need_tr_frames)}
    tr_bg_idx = np.array([f2i_tr[fr] for fr in tr_frames], dtype=int)
    splits = [("tr16", ds.df_tr16, None)]

    bg_models: dict[str, CausalBackgroundModel] = {}
    sampled_dino: dict = {}
    rep_triplets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    rep_raw_l = ds.read_raw("L", rep_fr)
    rep_delta_l = None
    rep_mask_l = None

    for side in ds.sides:
        g_list, m_list = [], []
        for fr in need_tr_frames:
            a, b = mask_and_downscale(ds.read_raw(side, fr), SUSTECH_1123_MASK)
            g_list.append(a)
            m_list.append(b)
        g_st = np.stack(g_list)
        m_st = np.stack(m_list)
        del g_list, m_list

        bg = CausalBackgroundModel().fit(g_st[tr_bg_idx], m_st[tr_bg_idx])
        bg_models[side] = bg
        u8 = bg.build_delta_fixed(g_st, m_st)
        q_dino = make_query_sets(splits, side, f2i_tr, sx, sy, nw, nh, ds.dt_frames, normalized=True)
        sampled_dino[("delta_fixed", side)] = extractor.extract_and_sample_streaming(u8, q_dino, layers=("L6",))
        del u8, g_st, m_st

        # Transform only the 3 frames (rep_fr - dt, rep_fr, rep_fr + dt) for dense inference
        trip = []
        for off in (-ds.dt_frames, 0, ds.dt_frames):
            gs, ms = mask_and_downscale(ds.read_raw(side, rep_fr + off), SUSTECH_1123_MASK)
            u8_f = bg.transform_frame(gs, ms, mode="delta_fixed")
            trip.append(u8_f)
            if side == "L" and off == 0:
                rep_delta_l = u8_f
                rep_mask_l = ms
        rep_triplets[side] = (trip[0], trip[1], trip[2])
        gc.collect()

    # Train winning strictly online-causal KISS decoder (D0_Ridge on FixedBG L6 2f_causal) on 16-20s
    X_tr = assemble_features(sampled_dino, {}, ds.sides, "dino", "delta_fixed", ("L6",), "2f_causal", "tr16")
    y_tr = ds.df_tr16["eta_mm"].to_numpy(dtype=np.float64)
    f_tr = ds.df_tr16["frame"].to_numpy(dtype=int)
    dec = RidgeDecoder(device=extractor.device).fit(X_tr, y_tr, f_tr)

    # Build regular physical grid on static mean plane covering all observed water domain
    all_u = np.concatenate([ds.df_tr14["u_mm"].to_numpy(), ds.df_test["u_mm"].to_numpy()])
    all_v = np.concatenate([ds.df_tr14["v_mm"].to_numpy(), ds.df_test["v_mm"].to_numpy()])
    u_lo, u_hi = float(np.percentile(all_u, 1) - 120.0), float(np.percentile(all_u, 99) + 120.0)
    v_lo, v_hi = float(np.percentile(all_v, 1) - 120.0), float(np.percentile(all_v, 99) + 120.0)
    grid_spec = build_physical_dense_grid(
        ds.c0, ds.e1, ds.e2, (u_lo, u_hi), (v_lo, v_hi), step_mm=15.0,
        project_fns={"L": ds.project_left, "R": ds.project_right},
        sides=ds.sides, w0=ds.w0, h0=ds.h0, sx=sx, sy=sy, nw=nw, nh=nh, margin_px=16,
    )

    X_dense = extractor.extract_dense_frame_points(
        rep_triplets, grid_spec.side_uv_norm, ds.sides, layers=("L6",), temporal="2f_causal"
    )
    eta_dense = dec.predict(X_dense)
    field_2d = _render_field_2d(grid_spec.valid_mask_2d, eta_dense)

    # Load benchmark cached test predictions for scatter & long-horizon curves
    cache = np.load(OUT_DIR / "cache_sustech_preds.npz")
    t_te = cache["t_s"]
    y_te = cache["y_te"]
    seg_te = cache["seg_id"]
    p_l6_2fc = cache["pred_tr16_dino_l6_2f_causal"]
    p_l6 = cache["pred_tr16_dino_l6_3f"]
    p_su = cache["pred_tr16_su_l612_3f"]
    p_pix = cache["pred_tr16_pixel3f"]
    p_msk = cache["pred_tr16_mask3f"]
    m26 = (t_te >= 26.0) & (t_te < 36.21)
    m_l6_2fc = compute_metrics(p_l6_2fc[m26], y_te[m26])

    # Compose 2-row publication figure (generous wspace to avoid colorbar/ylabel overlap)
    fig = plt.figure(figsize=(16.0, 8.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.42)

    # (a) Raw left frame + <1% sparse measured markers
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(rep_raw_l, cmap="gray", vmin=0, vmax=200)
    ax0.scatter(rep_pts["u_L"], rep_pts["v_L"], s=55, facecolors="none", edgecolors="#00e5ff", lw=1.6,
                label=f"Measured 3D ({len(rep_pts)} pts)")
    ax0.set_title(f"(a) Raw Left Frame (t={rep_t:.2f}s)\n<1% Sparse Stereo Points Only")
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.legend(loc="lower left", framealpha=0.85)

    # (b) Masked dynamic shading Delta-BG (L)
    ax1 = fig.add_subplot(gs[0, 1])
    rgb_d = np.stack([rep_delta_l, rep_delta_l, rep_delta_l], axis=-1)
    rgb_d[rep_mask_l] = np.array([220, 195, 130], dtype=np.uint8)  # soft tint for neutral-masked disks
    ax1.imshow(rgb_d)
    ax1.set_title("(b) Causal Delta-BG Shading\n(10mm Disks Masked -> Neutral Gray)")
    ax1.set_xticks([])
    ax1.set_yticks([])

    # (c) Full-water-domain dense DINOv3 reconstructed surface (crop tightly to valid water ROI)
    ax2 = fig.add_subplot(gs[0, 2])
    vmax = 26.0
    im2 = ax2.imshow(
        field_2d, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        extent=[grid_spec.u_axis_mm[0], grid_spec.u_axis_mm[-1], grid_spec.v_axis_mm[0], grid_spec.v_axis_mm[-1]],
        aspect="auto",
    )
    valid_rows = np.where(np.any(grid_spec.valid_mask_2d, axis=1))[0]
    valid_cols = np.where(np.any(grid_spec.valid_mask_2d, axis=0))[0]
    ax2.set_xlim(grid_spec.u_axis_mm[valid_cols[0]], grid_spec.u_axis_mm[valid_cols[-1]])
    ax2.set_ylim(grid_spec.v_axis_mm[valid_rows[0]], grid_spec.v_axis_mm[valid_rows[-1]])
    ax2.scatter(
        rep_pts["u_mm"], rep_pts["v_mm"], c=rep_pts["eta_mm"], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        s=68, edgecolors="k", linewidths=1.2, zorder=5, label="Indep. 3D GT",
    )
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.048, pad=0.03)
    cb2.set_label(r"$\eta$ (mm)", labelpad=2)
    ax2.set_title(f"(c) Dense DINOv3 Field (t={rep_t:.2f}s)\nTrained on 16-20s Only")
    ax2.set_xlabel("u (mm)")
    ax2.set_ylabel("v (mm)")
    ax2.legend(loc="lower right", framealpha=0.85)

    # (d) Scatter on all 1391 independent 26-36.2s points (strictly online-causal 2f_causal)
    ax3 = fig.add_subplot(gs[0, 3])
    ax3.scatter(y_te[m26], p_l6_2fc[m26], s=7, alpha=0.35, color="#1f77b4", edgecolors="none")
    lim = 40.0
    ax3.plot([-lim, lim], [-lim, lim], "k--", lw=1.1, label="y = x")
    slope, intercept = np.polyfit(y_te[m26], p_l6_2fc[m26], 1)
    xs = np.array([-lim, lim])
    ax3.plot(xs, slope * xs + intercept, color="#d62728", lw=1.4, label=f"Fit slope={slope:.2f}")
    ax3.set_xlim(-lim, lim)
    ax3.set_ylim(-lim, lim)
    ax3.set_aspect("equal", "box")
    ax3.grid(alpha=0.3)
    ax3.set_xlabel("Stereo 3D GT $\\eta$ (mm)")
    ax3.set_ylabel("DINOv3 Causal $\\hat{\\eta}$ (mm)")
    ax3.set_title(
        f"(d) 26-36.2s Online-Causal (N={int(m26.sum())})\n"
        f"RMSE={m_l6_2fc['RMSE']:.2f}mm, $R^2$={m_l6_2fc['R2']:.3f}, r={m_l6_2fc['r']:.3f}"
    )
    ax3.legend(loc="upper left", framealpha=0.85)

    # Bottom row: Top 2 longest independent tracks in 26-36.2s
    top_segs = pd.Series(seg_te[m26]).value_counts().index[:2].tolist()
    for idx_s, sid in enumerate(top_segs):
        ax_b = fig.add_subplot(gs[1, idx_s * 2:(idx_s + 1) * 2])
        ms = (seg_te == sid) & m26
        ord_i = np.argsort(t_te[ms])
        tt = t_te[ms][ord_i]
        yy = y_te[ms][ord_i]
        ax_b.plot(tt, yy, "k-", lw=2.0, label=f"Stereo 3D GT (seg #{sid}, n={len(tt)})")
        for pred_arr, lbl, col, ls in [
            (p_l6_2fc, "DINOv3 L6 (2f_causal)", "#d62728", "-"),
            (p_su, "STATIC_UNION (0 mask motion)", "#1f77b4", "--"),
            (p_pix, "Pixel_Delta 3f", "#2ca02c", ":"),
            (p_msk, "MASK_ONLY 3f (leak ceil)", "#7f7f7f", "-."),
        ]:
            pp = pred_arr[ms][ord_i]
            rm = float(np.sqrt(np.mean((pp - yy) ** 2)))
            ax_b.plot(tt, pp, color=col, ls=ls, lw=1.35, label=f"{lbl} ({rm:.1f}mm)")
        if tt[0] <= rep_t <= tt[-1]:
            ax_b.axvline(rep_t, color="#ff7f0e", ls=":", lw=1.3, label=f"Frame t={rep_t:.2f}s")
        ax_b.set_xlabel("t (s)  [6-16s after 16-20s training window]")
        ax_b.set_ylabel(r"$\eta$ (mm)")
        ax_b.set_title(f"({'e' if idx_s == 0 else 'f'}) Long-Horizon Extrapolation Track #{sid} (<1% Sparse Window)")
        ax_b.grid(alpha=0.3)
        ax_b.legend(loc="upper right", ncol=2, fontsize=7.3, framealpha=0.88)

    fig.suptitle(
        "SUSTech 11/23: Full-Domain Dense Visual Reconstruction & 6-16s Extrapolation Under <1% Marker Sparsity",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    out_path = OUT_DIR / "fig1_sustech1123_dense_extrap.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


# =====================================================================
# Figure 2: For Liu Irregular Wave Out-of-Convex-Hull Completion
# =====================================================================

def render_fig2_forliu(extractor: StreamingDinoExtractor) -> Path:
    t0 = time.time()
    print("\n[Fig 2] Rendering For Liu out-of-convex-hull dense completion figure...", flush=True)
    ds = ForLiuAdapter()
    nh, nw = compute_aligned_size(ds.h0, ds.w0, FORLIU_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0

    # Exact same track split as Scenario B (seed=42, 25% test tracks, 10% sparse anchors ~5-6 pts/f)
    all_tids = np.sort(ds.df_b1["track_id"].unique())
    perm_tids = np.random.default_rng(42).permutation(all_tids)
    te_tids = set(perm_tids[:int(0.25 * len(all_tids))])
    pool_tids = perm_tids[int(0.25 * len(all_tids)):]
    n_keep_10 = max(15, int(round(len(pool_tids) * 0.10)))
    keep_10 = set(pool_tids[:n_keep_10])

    df_tr10 = ds.df_b1[ds.df_b1["track_id"].isin(keep_10)].reset_index(drop=True)
    df_te = ds.df_b1[ds.df_b1["track_id"].isin(te_tids)].reset_index(drop=True)

    # Pick a representative B1 frame with >=5 anchors (clear convex hull) and >=12 test pts with large range
    best_fr, best_sc = ds.b1_frs[len(ds.b1_frs) // 2], -1.0
    for fr in ds.b1_frs:
        ga = df_tr10[df_tr10["frame"] == fr]
        gt = df_te[df_te["frame"] == fr]
        if len(ga) >= 5 and len(gt) >= 10:
            sc = float(gt["eta_dyn"].std()) + 0.5 * len(gt) + 0.4 * len(ga)
            if sc > best_sc:
                best_sc, best_fr = sc, int(fr)
    ga_rep = df_tr10[df_tr10["frame"] == best_fr].copy()
    gt_rep = df_te[df_te["frame"] == best_fr].copy()
    print(f"  Selected For Liu B1 frame={best_fr} (10%-sparse anchors={len(ga_rep)}, held-out test pts={len(gt_rep)})", flush=True)

    # Stream ONLY Block 1 needed frames to fit B1 FixedBG & DINOv3 L6+12 (3f_diff) on 10%-sparse tracks
    need_b1 = sorted({fr + off for fr in ds.b1_frs for off in (-ds.dt_frames, 0, ds.dt_frames) if 0 <= fr + off < 5000})
    f2i_b1 = {fr: i for i, fr in enumerate(need_b1)}
    b1_bg_idx = np.array([f2i_b1[fr] for fr in ds.b1_frs], dtype=int)
    splits = [("tr10", df_tr10, None), ("te", df_te, None)]

    sampled_dino: dict = {}
    rep_triplets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for side in ds.sides:
        g_list, m_list = [], []
        for fr in need_b1:
            a, b = mask_and_downscale(ds.read_raw(side, fr), FORLIU_MASK)
            g_list.append(a)
            m_list.append(b)
        g_st = np.stack(g_list)
        m_st = np.stack(m_list)
        del g_list, m_list

        bg = CausalBackgroundModel().fit(g_st[b1_bg_idx], m_st[b1_bg_idx])
        u8 = bg.build_delta_fixed(g_st, m_st)
        q_dino = make_query_sets(splits, side, f2i_b1, sx, sy, nw, nh, ds.dt_frames, normalized=True)
        sampled_dino[("delta_fixed", side)] = extractor.extract_and_sample_streaming(u8, q_dino, layers=("L6", "L12"))
        rep_triplets[side] = (
            u8[f2i_b1[best_fr - ds.dt_frames]].copy(),
            u8[f2i_b1[best_fr]].copy(),
            u8[f2i_b1[best_fr + ds.dt_frames]].copy(),
        )
        del u8, g_st, m_st
        gc.collect()

    X_tr10 = assemble_features(sampled_dino, {}, ds.sides, "dino", "delta_fixed", ("L6", "L12"), "3f_diff", "tr10")
    X_te = assemble_features(sampled_dino, {}, ds.sides, "dino", "delta_fixed", ("L6", "L12"), "3f_diff", "te")
    dec = RidgeDecoder(device=extractor.device).fit(
        X_tr10, df_tr10["eta_dyn"].to_numpy(dtype=np.float64), df_tr10["frame"].to_numpy(dtype=int)
    )
    p_te_vis = dec.predict(X_te)

    # Dense physical water-plane mesh
    u_lo, u_hi = float(ds.df_b1["u_mm"].quantile(0.01) - 60.0), float(ds.df_b1["u_mm"].quantile(0.99) + 60.0)
    v_lo, v_hi = float(ds.df_b1["v_mm"].quantile(0.01) - 60.0), float(ds.df_b1["v_mm"].quantile(0.99) + 60.0)
    grid_spec = build_physical_dense_grid(
        ds.c0, ds.e1, ds.e2, (u_lo, u_hi), (v_lo, v_hi), step_mm=20.0,
        project_fns={"L": ds.project_left, "R": ds.project_right},
        sides=ds.sides, w0=ds.w0, h0=ds.h0, sx=sx, sy=sy, nw=nw, nh=nh, margin_px=20,
    )
    X_dense = extractor.extract_dense_frame_points(
        rep_triplets, grid_spec.side_uv_norm, ds.sides, layers=("L6", "L12"), temporal="3f_diff"
    )
    vis_dense = dec.predict(X_dense)

    xy_anc = ga_rep[["u_mm", "v_mm"]].to_numpy()
    z_anc = ga_rep["eta_dyn"].to_numpy()
    gblend = GaussianBlendFusion(sigma_mm=250.0)
    hyb_dense, del_nn_dense, ih_dense = gblend.fuse_frame(xy_anc, z_anc, grid_spec.xy_valid_mm, vis_dense)
    del_inhull_only = np.where(ih_dense, del_nn_dense, np.nan)

    # Evaluate on held-out points in rep frame
    rep_te_mask = (df_te["frame"].to_numpy() == best_fr)
    xy_te_r = gt_rep[["u_mm", "v_mm"]].to_numpy()
    z_te_r = gt_rep["eta_dyn"].to_numpy()
    hyb_r, del_r, ih_r = gblend.fuse_frame(xy_anc, z_anc, xy_te_r, p_te_vis[rep_te_mask])
    rmse_del_r = compute_metrics(del_r, z_te_r)["RMSE"]
    rmse_vis_r = compute_metrics(p_te_vis[rep_te_mask], z_te_r)["RMSE"]
    rmse_hyb_r = compute_metrics(hyb_r, z_te_r)["RMSE"]

    # Convex hull boundary polygon of sparse anchors
    hull_xy = None
    if len(xy_anc) >= 3:
        hull = ConvexHull(xy_anc)
        verts = np.append(hull.vertices, hull.vertices[0])
        hull_xy = xy_anc[verts]

    f_del_2d = _render_field_2d(grid_spec.valid_mask_2d, del_inhull_only)
    f_vis_2d = _render_field_2d(grid_spec.valid_mask_2d, vis_dense)
    f_hyb_2d = _render_field_2d(grid_spec.valid_mask_2d, hyb_dense)
    ext = [grid_spec.u_axis_mm[0], grid_spec.u_axis_mm[-1], grid_spec.v_axis_mm[0], grid_spec.v_axis_mm[-1]]
    vmax = max(65.0, float(np.nanpercentile(np.abs(z_te_r), 98)))

    sp_df = pd.read_csv(OUT_DIR / "forliu_sparse_summary.csv")

    fig = plt.figure(figsize=(15.4, 8.8))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.34)

    panels = [
        (0, 2, f_del_2d, f"(a) Delaunay Convex Hull Only\n(Blind Outside Hull; Frame NN RMSE={rmse_del_r:.1f}mm)"),
        (2, 4, f_vis_2d, f"(b) Pure DINOv3 Visual Field (3f_diff)\n(Full-Domain Recovery; Frame RMSE={rmse_vis_r:.1f}mm)"),
        (4, 6, f_hyb_2d, f"(c) Hybrid (GaussianBlend Anchor+DINO)\n(Anchors In-Hull + Visual Out-Hull; RMSE={rmse_hyb_r:.1f}mm)"),
    ]
    top_axes = []
    im_last = None
    for c0_i, c1_i, fld, title in panels:
        ax = fig.add_subplot(gs[0, c0_i:c1_i])
        top_axes.append(ax)
        ax.set_facecolor("#eeeeee")
        im_last = ax.imshow(fld, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=ext, aspect="auto")
        if hull_xy is not None:
            ax.plot(hull_xy[:, 0], hull_xy[:, 1], "k--", lw=1.4, label="Anchor Convex Hull")
        ax.scatter(xy_anc[:, 0], xy_anc[:, 1], marker="^", s=62, c=z_anc, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   edgecolors="lime", linewidths=1.2, zorder=6, label=f"10% Anchors ({len(xy_anc)})")
        ax.scatter(xy_te_r[:, 0], xy_te_r[:, 1], marker="o", s=46, c=z_te_r, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   edgecolors="k", linewidths=1.0, zorder=5, label=f"Held-Out GT ({len(xy_te_r)})")
        ax.set_title(title)
        ax.set_xlabel("u (mm)")
        if c0_i == 0:
            ax.set_ylabel("v (mm)")
            ax.legend(loc="lower left", fontsize=7.2, framealpha=0.88)
        else:
            ax.set_yticklabels([])
    # Single shared colorbar cleanly on the right of panel (c)
    cb = fig.colorbar(im_last, ax=top_axes, fraction=0.018, pad=0.018)
    cb.set_label(r"$\eta$ (mm)")

    # Bottom-left: Out-of-Convex-Hull RMSE across 5%-100% sparsity (3-seed mean +- std)
    ax_bl = fig.add_subplot(gs[1, 0:3])
    method_styles = [
        ("Delaunay (+NN out-hull)", "Delaunay (+NN)", "#7f7f7f", "s", "--"),
        ("Pixel_Delta (3f_diff)", "Pixel_Delta (3f)", "#2ca02c", "^", ":"),
        ("1_MASK_ONLY (3f, leak ceil)", "MASK_ONLY (3f, leak)", "#9467bd", "v", "-."),
        ("2_DINO_Delta (2f_causal)", "DINOv3 Causal (2f)", "#1f77b4", "o", "-"),
        ("3a_GaussianBlend (Anchor+DINO)", "Hybrid GaussianBlend", "#d62728", "D", "-"),
        ("3c_ResidualKrig350_LOO (Anchor+DINO)", "ResidualKrig LOO (350mm)", "#ff7f0e", "P", "--"),
    ]
    for mkey, mlbl, col, mk, ls in method_styles:
        sub = sp_df[sp_df["method"] == mkey].sort_values("sparsity_pct")
        if len(sub) == 0:
            continue
        x_v = sub["sparsity_pct"].to_numpy()
        y_v = sub["OutHull_RMSE"].to_numpy()
        ax_bl.plot(x_v, y_v, color=col, marker=mk, ls=ls, lw=1.8, ms=5.5, label=mlbl)
        if "OutHull_RMSE_std" in sub.columns and mkey in ("Delaunay (+NN out-hull)", "3a_GaussianBlend (Anchor+DINO)"):
            sd_v = sub["OutHull_RMSE_std"].to_numpy()
            ax_bl.fill_between(x_v, y_v - sd_v, y_v + sd_v, color=col, alpha=0.14)
    ax_bl.set_xscale("log")
    ax_bl.set_xticks([5, 10, 25, 100])
    ax_bl.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_bl.set_xlabel("Retained 3D Anchor Track Fraction (%) [5% ~3 anchors/f -> 100% ~51 anchors/f]")
    ax_bl.set_ylabel("Out-of-Convex-Hull RMSE (mm)")
    ax_bl.set_title("(d) Out-of-Hull Error vs. 3D Anchor Fraction (3-Seed Mean $\\pm$ Std)")
    ax_bl.grid(alpha=0.3)
    ax_bl.legend(loc="upper right", ncol=2, fontsize=7.3, framealpha=0.9)

    # Bottom-right: Overall ALL RMSE across 5%-100% sparsity (3-seed mean +- std)
    ax_br = fig.add_subplot(gs[1, 3:6])
    for mkey, mlbl, col, mk, ls in method_styles:
        sub = sp_df[sp_df["method"] == mkey].sort_values("sparsity_pct")
        if len(sub) == 0:
            continue
        x_v = sub["sparsity_pct"].to_numpy()
        y_v = sub["ALL_RMSE"].to_numpy()
        ax_br.plot(x_v, y_v, color=col, marker=mk, ls=ls, lw=1.8, ms=5.5, label=mlbl)
        if "ALL_RMSE_std" in sub.columns and mkey in ("Delaunay (+NN out-hull)", "3a_GaussianBlend (Anchor+DINO)"):
            sd_v = sub["ALL_RMSE_std"].to_numpy()
            ax_br.fill_between(x_v, y_v - sd_v, y_v + sd_v, color=col, alpha=0.14)
    # Annotate 100% Hybrid champion point cleanly above the curve
    h100 = sp_df[(sp_df["method"] == "3a_GaussianBlend (Anchor+DINO)") & (sp_df["sparsity_pct"] == 100)].iloc[0]
    h100_sd = float(h100["ALL_RMSE_std"]) if "ALL_RMSE_std" in sp_df.columns else 0.0
    ax_br.annotate(
        f"100% Hybrid (3-seed):\n{h100['ALL_RMSE']:.2f}$\\pm${h100_sd:.2f}mm ($R^2$={h100['ALL_R2']:.3f})",
        xy=(100, h100["ALL_RMSE"]), xytext=(28, 17.5),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.3},
        fontsize=7.8, fontweight="bold", color="#d62728",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d62728", "alpha": 0.9},
    )
    ax_br.set_xscale("log")
    ax_br.set_xticks([5, 10, 25, 100])
    ax_br.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_br.set_xlabel("Retained 3D Anchor Track Fraction (%) [Same-Window B1 Evaluation]")
    ax_br.set_ylabel("Overall Held-Out Track RMSE (mm)")
    ax_br.set_title("(e) Overall Same-Window Reconstruction Error (25% Held-Out Tracks, 3 Seeds)")
    ax_br.grid(alpha=0.3)
    ax_br.legend(loc="upper right", ncol=2, fontsize=7.3, framealpha=0.9)

    fig.suptitle(
        "For Liu Irregular Wave (Block 1): Same-Window Sparse 3D Anchor Spatial Completion & Out-of-Hull Recovery",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    out_path = OUT_DIR / "fig2_forliu_hull_completion.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


# =====================================================================
# Figure 3: SJTU Regular Wave 80%->20% Temporal Extrapolation vs PINN
# =====================================================================

def render_fig3_sjtu(extractor: StreamingDinoExtractor) -> Path:
    t0 = time.time()
    print("\n[Fig 3] Rendering SJTU 80%->20% temporal extrapolation vs PINN figure...", flush=True)
    ds = SJTURegularAdapter(train_frac=0.8, train_frame_step=5, test_frame_step=2)
    nh, nw = compute_aligned_size(ds.h0, ds.w0, SJTU_RIGHT_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0

    cache = np.load(OUT_DIR / "cache_sjtu_extrap.npz")
    fr_te = cache["frame"]
    t_te = cache["t_s"]
    u_te = cache["u_mm"]
    v_te = cache["v_mm"]
    y_te = cache["y_te"]
    p_pinn = cache["pred_pinn"]
    p_causal = cache["pred_dino_l612_2fc"]
    p_ridge = cache["pred_dino_l612_3f"]
    p_mlp = cache["ablate_D2b_PCAResMLP_Huber"]
    p_msk = cache["pred_mask3f"]
    p_pix = cache["pred_pixel3f"]
    p_wt = cache["pred_dino_wt"]

    # Pick a representative future frame deep inside last 20% (~t=17.6s, frame ~880)
    avail_frs = np.unique(fr_te)
    rep_fr = int(avail_frs[np.argmin(np.abs(avail_frs - 880))])
    rep_t = rep_fr / 50.0
    m_rep = (fr_te == rep_fr)
    print(f"  Selected SJTU future frame={rep_fr} (t={rep_t:.2f}s, N_pts={int(m_rep.sum())})", flush=True)

    # Fit causal FixedBG strictly on guard-banded train frames (fr <= 795)
    g_list, m_list = [], []
    for fr in ds.tr_frames_sel:
        a, b = mask_and_downscale(ds.read_raw("R", fr), SJTU_RIGHT_MASK)
        g_list.append(a)
        m_list.append(b)
    bg = CausalBackgroundModel().fit(np.stack(g_list), np.stack(m_list))
    del g_list, m_list
    gc.collect()

    # Load EXACT benchmark-evaluated PCAMLP checkpoint (100% weight consistency with time-series!)
    ckpt_path = OUT_DIR / "cache_sjtu_mlp.pt"
    if ckpt_path.exists():
        dec_mlp = PCAMLPDecoder.load_checkpoint(ckpt_path, device=extractor.device)
        print(f"  Loaded exact evaluated checkpoint: {ckpt_path.name}", flush=True)
    else:
        raise FileNotFoundError(f"Expected benchmark checkpoint {ckpt_path}; run run_benchmarks.py first.")

    # Build rep frame triplet & dense physical mesh
    trip = []
    rep_delta_r = None
    rep_mask_r = None
    for off in (-ds.dt_frames, 0, ds.dt_frames):
        gs, ms = mask_and_downscale(ds.read_raw("R", rep_fr + off), SJTU_RIGHT_MASK)
        u8_f = bg.transform_frame(gs, ms, mode="delta_fixed")
        trip.append(u8_f)
        if off == 0:
            rep_delta_r = u8_f
            rep_mask_r = ms

    u_lo, u_hi = float(u_te[m_rep].min() - 80.0), float(u_te[m_rep].max() + 80.0)
    v_lo, v_hi = float(v_te[m_rep].min() - 80.0), float(v_te[m_rep].max() + 80.0)
    grid_spec = build_physical_dense_grid(
        ds.c0, ds.e1, ds.e2, (u_lo, u_hi), (v_lo, v_hi), step_mm=22.0,
        project_fns={"R": ds.project_right},
        sides=("R",), w0=ds.w0, h0=ds.h0, sx=sx, sy=sy, nw=nw, nh=nh, margin_px=12,
    )
    X_dense = extractor.extract_dense_frame_points(
        {"R": (trip[0], trip[1], trip[2])}, grid_spec.side_uv_norm, ("R",), layers=("L6", "L12"), temporal="3f_diff"
    )
    field_2d = _render_field_2d(grid_spec.valid_mask_2d, dec_mlp.predict(X_dense))
    ext = [grid_spec.u_axis_mm[0], grid_spec.u_axis_mm[-1], grid_spec.v_axis_mm[0], grid_spec.v_axis_mm[-1]]
    vmax = 48.0

    # Virtual center wave gauge time series over last 20% (t = 16.0 - 19.9s)
    uc, vc = float(np.median(u_te)), float(np.median(v_te))
    rad = np.hypot(u_te - uc, v_te - vc)
    in_gauge = rad <= 160.0
    ts_rows = []
    for fr in np.sort(np.unique(fr_te)):
        mg = in_gauge & (fr_te == fr)
        if mg.sum() >= 3:
            ts_rows.append((
                fr / 50.0,
                float(np.median(y_te[mg])),
                float(np.median(p_mlp[mg])),
                float(np.median(p_causal[mg])),
                float(np.median(p_pinn[mg])),
                float(np.median(p_msk[mg])),
            ))
    ts_arr = np.asarray(ts_rows)

    m_pinn = compute_metrics(p_pinn, y_te)
    m_pix = compute_metrics(p_pix, y_te)
    m_msk = compute_metrics(p_msk, y_te)
    m_causal = compute_metrics(p_causal, y_te)
    m_mlp = compute_metrics(p_mlp, y_te)
    m_wt = compute_metrics(p_wt, y_te)

    fig = plt.figure(figsize=(15.4, 8.7))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.12, 1.0], hspace=0.38, wspace=0.38)

    # (a) Right view dynamic Delta-BG
    ax0 = fig.add_subplot(gs[0, 0:2])
    rgb_r = np.stack([rep_delta_r, rep_delta_r, rep_delta_r], axis=-1)
    rgb_r[rep_mask_r] = np.array([215, 190, 125], dtype=np.uint8)
    ax0.imshow(rgb_r)
    ax0.set_title(f"(a) SJTU Right-View Delta-BG (t={rep_t:.2f}s)\nTight Foam Mask (15.5%) -> Neutral Gray")
    ax0.set_xticks([])
    ax0.set_yticks([])

    # (b) DINOv3 dense reconstructed wave field + GT scatter (shared colorbar with (c))
    ax1 = fig.add_subplot(gs[0, 2:4])
    im1 = ax1.imshow(field_2d, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=ext, aspect="auto")
    ax1.scatter(u_te[m_rep], v_te[m_rep], c=y_te[m_rep], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                s=22, edgecolors="k", linewidths=0.55, zorder=5, label=f"Stereo 3D GT ({int(m_rep.sum())} pts)")
    r_rep_dino = compute_metrics(p_mlp[m_rep], y_te[m_rep])["RMSE"]
    ax1.set_xlim(ext[0], ext[1])
    ax1.set_ylim(ext[2], ext[3])
    ax1.set_title(f"(b) DINOv3 Visual Recon (t={rep_t:.2f}s)\nFrame RMSE={r_rep_dino:.2f}mm (vs GT Circles)")
    ax1.set_xlabel("u (mm)")
    ax1.set_ylabel("v (mm)")
    ax1.legend(loc="lower right", fontsize=7.4, framealpha=0.88)

    # (c) PINN blind coordinate extrapolation on exact same future frame (phase-collapsed)
    ax2 = fig.add_subplot(gs[0, 4:6])
    ax2.scatter(u_te[m_rep], v_te[m_rep], c=p_pinn[m_rep], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                s=34, edgecolors="none", label="PINN Blind Pred")
    ax2.scatter(u_te[m_rep][::4], v_te[m_rep][::4], c=y_te[m_rep][::4], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                s=40, edgecolors="k", linewidths=0.9, label="Stereo GT (every 4th)")
    r_rep_pinn = compute_metrics(p_pinn[m_rep], y_te[m_rep])["RMSE"]
    ax2.set_xlim(ext[0], ext[1])
    ax2.set_ylim(ext[2], ext[3])
    ax2.set_yticklabels([])
    ax2.set_title(f"(c) PINNWaveV2 Blind Extrap (t={rep_t:.2f}s)\nNo Future Images (Frame RMSE={r_rep_pinn:.1f}mm)")
    ax2.set_xlabel("u (mm)")
    ax2.legend(loc="lower right", fontsize=7.4, framealpha=0.88)
    cb12 = fig.colorbar(im1, ax=[ax1, ax2], fraction=0.024, pad=0.02)
    cb12.set_label(r"$\eta$ (mm)")

    # (d) Virtual center-gauge time series across guard-banded last 20% (fr 804-994)
    ax3 = fig.add_subplot(gs[1, 0:4])
    ax3.plot(ts_arr[:, 0], ts_arr[:, 1], "k-", lw=2.2, label="Stereo 3D GT (center virtual gauge)")
    ax3.plot(ts_arr[:, 0], ts_arr[:, 2], "#d62728", lw=1.7, label=f"DINOv3 ResMLP (3f: {m_mlp['RMSE']:.2f}mm, $R^2$={m_mlp['R2']:.3f})")
    ax3.plot(ts_arr[:, 0], ts_arr[:, 3], "#ff7f0e", ls="--", lw=1.4, label=f"DINOv3 Ridge (2f_causal: {m_causal['RMSE']:.2f}mm, $R^2$={m_causal['R2']:.3f})")
    ax3.plot(ts_arr[:, 0], ts_arr[:, 4], "#9467bd", ls="-.", lw=1.6, label=f"PINN Blind Extrap ({m_pinn['RMSE']:.2f}mm, $R^2$={m_pinn['R2']:.2f})")
    ax3.plot(ts_arr[:, 0], ts_arr[:, 5], "#7f7f7f", ls=":", lw=1.3, label=f"MASK_ONLY 3f ({m_msk['RMSE']:.2f}mm, leak ceil)")
    ax3.axvline(rep_t, color="#1f77b4", ls=":", lw=1.2, alpha=0.8)
    ax3.set_ylim(-50, 72)
    ax3.set_xlabel("t (s)  [Guard-Banded Unseen Last 20% Window: fr 804-994]")
    ax3.set_ylabel(r"Center Surface $\eta$ (mm)")
    ax3.set_title("(d) Unseen Last-20% Time Series: Real-Time Visual Recon vs. Blind PINN Extrapolation")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.92)

    # (e) Bar summary on all N=37,460 guard-banded future points
    ax4 = fig.add_subplot(gs[1, 4:6])
    bars = [
        ("PINN\n(Blind)", m_pinn["RMSE"], m_pinn["R2"], "#9467bd"),
        ("TestWT\n(Perm)", m_wt["RMSE"], m_wt["R2"], "#bdbdbd"),
        ("Pixel\nDelta", m_pix["RMSE"], m_pix["R2"], "#2ca02c"),
        ("MASK\nONLY 3f", m_msk["RMSE"], m_msk["R2"], "#7f7f7f"),
        ("DINO\nCausal 2f", m_causal["RMSE"], m_causal["R2"], "#ff7f0e"),
        ("DINO\nResMLP", m_mlp["RMSE"], m_mlp["R2"], "#d62728"),
    ]
    xs = np.arange(len(bars))
    rmses = [b[1] for b in bars]
    cols = [b[3] for b in bars]
    ax4.bar(xs, rmses, color=cols, width=0.62, edgecolor="k", linewidth=0.6)
    for i, (_, rm, r2, _) in enumerate(bars):
        ax4.text(i, rm + 1.0, f"{rm:.1f}\n({r2:+.2f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax4.set_xticks(xs)
    ax4.set_xticklabels([b[0] for b in bars], fontsize=7.4)
    ax4.set_ylim(0, max(rmses) * 1.24)
    ax4.set_ylabel("Last 20% RMSE (mm)")
    ax4.set_title(f"(e) Guard-Banded Eval (N={len(y_te):,})\nTop: RMSE (mm) & ($R^2$)")
    ax4.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "SJTU Regular Wave (Right Raw View, Guard-Banded Last 20%): Real-Time Visual Recon vs. Blind PINN Extrap",
        fontsize=12.1, fontweight="bold", y=0.985,
    )
    out_path = OUT_DIR / "fig3_sjtu_temporal_extrap.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


# =====================================================================
# Figure 4: Three-Dataset Anti-Leakage Benchmark Ladder
# =====================================================================

def render_fig4_overview() -> Path:
    t0 = time.time()
    print("\n[Fig 4] Rendering three-dataset anti-leakage overview figure...", flush=True)
    df = pd.read_csv(OUT_DIR / "benchmark_summary.csv")
    abl = pd.read_csv(OUT_DIR / "decoder_ablation.csv")

    def _pick(dataset: str, method: str) -> tuple[float, float]:
        row = df[(df["dataset"] == dataset) & (df["method"] == method)].iloc[0]
        return float(row["RMSE"]), float(row["R2"])

    def _pick_wt(dataset: str, method: str) -> tuple[float, float]:
        row = df[(df["dataset"] == dataset) & (df["method"] == method)].iloc[0]
        return float(row["WT_RMSE"]), float(row["WT_R2"])

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9))

    # Panel 1: SUSTech 11/23 (16-20s & 14.1-20s -> 26-36.2s)
    sus_items = [
        ("Train\nMean", *_pick("SUSTech_16to20", "0_TrainMean"), "#b0b0b0"),
        ("TestWT\n(Perm)", *_pick_wt("SUSTech_16to20", "2_DINO_FixedBG L6 (2f_causal)"), "#c7c7c7"),
        ("MASK\n1f L12", *_pick("SUSTech_16to20", "1_MASK_ONLY L12 (1f, leak ceil)"), "#969696"),
        ("MASK\n3f L6+12", *_pick("SUSTech_16to20", "1_MASK_ONLY L6+12 (3f_diff, leak)"), "#737373"),
        ("Pixel\nDelta 1f", *_pick("SUSTech_16to20", "Pixel_Delta (FixedBG, 1f)"), "#2ca02c"),
        ("DINO 2f\nCausal 16s", *_pick("SUSTech_16to20", "2_DINO_FixedBG L6 (2f_causal)"), "#ff7f0e"),
        ("DINO 3f\n14-20s", *_pick("SUSTech_14to20", "2_DINO_FixedBG L6 (3f_diff)"), "#d62728"),
    ]

    # Panel 2: For Liu Cross-Block (B1 -> B2/B3)
    fl_items = [
        ("Train\nMean", *_pick("ForLiu_CrossBlock", "0_TrainMean"), "#b0b0b0"),
        ("TestWT\n(Perm)", *_pick_wt("ForLiu_CrossBlock", "2_DINO_SlidingBG L6+12 (2f_causal)"), "#c7c7c7"),
        ("Pixel\nDelta 2f", *_pick("ForLiu_CrossBlock", "Pixel_Delta (FixedBG, 2f_causal)"), "#2ca02c"),
        ("MASK\n1f L12", *_pick("ForLiu_CrossBlock", "1_MASK_ONLY L12 (1f, leak ceil)"), "#969696"),
        ("MASK\n3f L6+12", *_pick("ForLiu_CrossBlock", "1_MASK_ONLY L6+12 (3f_diff, leak)"), "#737373"),
        ("DINO Fix\n1f L6+12", *_pick("ForLiu_CrossBlock", "2_DINO_FixedBG L6+12 (1f)"), "#ff7f0e"),
        ("DINO Slid\nCausal 2f", *_pick("ForLiu_CrossBlock", "2_DINO_SlidingBG L6+12 (2f_causal)"), "#d62728"),
    ]

    # Panel 3: SJTU Right View (Guard-Banded 80% -> 20% vs Blind PINN)
    sj_mlp = abl[(abl["dataset"] == "SJTU_Temporal80_20") & (abl["decoder"] == "D2b_PCAResMLP_Huber")].iloc[0]
    sj_items = [
        ("PINN\n(Blind)", *_pick("SJTU_Temporal80_20", "0_PINNWaveV2 (Blind Coord Extrap)"), "#9467bd"),
        ("TestWT\n(Perm)", *_pick_wt("SJTU_Temporal80_20", "2_DINO_FixedBG L6+12 (2f_causal)"), "#c7c7c7"),
        ("MASK\n1f L6", *_pick("SJTU_Temporal80_20", "1_MASK_ONLY L6 (1f, leak ceil)"), "#969696"),
        ("Pixel\nDelta 2f", *_pick("SJTU_Temporal80_20", "Pixel_Delta (FixedBG, 2f_causal)"), "#2ca02c"),
        ("MASK\n3f L6+12", *_pick("SJTU_Temporal80_20", "1_MASK_ONLY L6+12 (3f_diff, leak)"), "#737373"),
        ("DINO\nCausal 2f", *_pick("SJTU_Temporal80_20", "2_DINO_FixedBG L6+12 (2f_causal)"), "#ff7f0e"),
        ("DINO\nResMLP", float(sj_mlp["RMSE"]), float(sj_mlp["R2"]), "#d62728"),
    ]

    specs = [
        (axes[0], sus_items, "(a) SUSTech 11/23 (<1% Sparse)\nLong-Horizon 6-16s Visual Recon (N=1,391)"),
        (axes[1], fl_items, "(b) For Liu Irregular Wave\nCross-Block B1 -> B2/B3 (N=8,557)"),
        (axes[2], sj_items, "(c) SJTU Regular Wave (Guard-Banded)\nVisual Recon vs. Blind PINN (N=37,460)"),
    ]
    for ax, items, title in specs:
        xs = np.arange(len(items))
        rmses = [it[1] for it in items]
        r2s = [it[2] for it in items]
        cols = [it[3] for it in items]
        ax.bar(xs, rmses, color=cols, width=0.64, edgecolor="k", linewidth=0.6)
        ymax = max(rmses) * 1.24
        ax.set_ylim(0, ymax)
        for i, (rm, r2) in enumerate(zip(rmses, r2s)):
            ax.text(i, rm + ymax * 0.015, f"{rm:.1f}\n({r2:+.2f})", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([it[0] for it in items], fontsize=7.5)
        ax.set_ylabel("Test RMSE (mm)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Three-Dataset Anti-Leakage Benchmark Summary  [Bar Labels: RMSE (mm) & ($R^2$)]",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_path = OUT_DIR / "fig4_anti_leakage_overview.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    extractor = StreamingDinoExtractor()
    render_fig1_sustech(extractor)
    render_fig2_forliu(extractor)
    render_fig3_sjtu(extractor)
    render_fig4_overview()
    print(f"\nALL 4 PAPER FIGURES RENDERED in {time.time() - t_all:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
