"""Render publication-grade dense full-water-domain wave reconstruction figures.

Generates the available 300 DPI figures under ``outputs/train_pool_score/``:
  1. fig1_sustech1123_dense_extrap.png:
       SUSTech 11/23 dense visual reconstruction and later held-out tracks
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

import argparse
import gc
import sys
import time
from pathlib import Path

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
    BENCHMARK_OUTPUTS,
    BenchmarkInputError,
    DEFAULT_SJTU_PKL,
    ForLiuAdapter,
    SJTURegularAdapter,
    SUSTech1123Adapter,
    benchmark_output_dir,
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

OUT_DIR = BENCHMARK_OUTPUTS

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
# Figure 1: SUSTech 11/23 Dense Field + Long-Horizon Tracks
# =====================================================================

def render_fig1_sustech(extractor: StreamingDinoExtractor) -> Path:
    t0 = time.time()
    print("\n[Fig 1] Rendering SUSTech 11/23 dense sparse-extrapolation figure...", flush=True)
    ds = SUSTech1123Adapter()
    with np.load(OUT_DIR / "cache_sustech_preds.npz") as saved:
        cache = dict(saved)
    for key, col in (("frame", "frame"), ("t_s", "t_s"), ("seg_id", "seg_id"), ("y_te", "eta_mm")):
        if key not in cache or not np.array_equal(cache[key], ds.df_test[col].to_numpy()):
            raise BenchmarkInputError(f"SUSTech prediction cache has a different test cohort ({key}).")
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
    t_te = cache["t_s"]
    y_te = cache["y_te"]
    seg_te = cache["seg_id"]
    p_l6_2fc = cache["pred_tr16_dino_l6_2f_causal"]
    p_su = cache["pred_tr16_su_l612_3f"]
    p_pix = cache["pred_tr16_pixel3f"]
    p_msk = cache["pred_tr16_mask3f"]
    m26 = (t_te >= 26.0) & (t_te < 36.21)
    m_l6_2fc = compute_metrics(p_l6_2fc[m26], y_te[m26])

    # Compose 2-row publication figure (generous wspace to avoid colorbar/ylabel overlap)
    fig = plt.figure(figsize=(16.0, 8.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.42)

    # (a) Raw left frame + measured markers
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(rep_raw_l, cmap="gray", vmin=0, vmax=200)
    ax0.scatter(rep_pts["u_L"], rep_pts["v_L"], s=55, facecolors="none", edgecolors="#00e5ff", lw=1.6,
                label=f"Mean-plane queries ({len(rep_pts)} pts)")
    ax0.set_title(f"(a) Raw Left Frame (t={rep_t:.2f}s)\nHeld-Out Marker Queries")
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
        s=68, edgecolors="k", linewidths=1.2, zorder=5, label="Held-out stereo markers",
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
            (p_su, "STATIC_UNION (offline)", "#1f77b4", "--"),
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
        ax_b.set_title(f"({'e' if idx_s == 0 else 'f'}) Later Held-Out Track #{sid}")
        ax_b.grid(alpha=0.3)
        ax_b.legend(loc="upper right", ncol=2, fontsize=7.3, framealpha=0.88)

    fig.suptitle(
        "SUSTech 11/23: Dense Visual Reconstruction on Later Frames, Evaluated at Sparse Markers",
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
    ds = ForLiuAdapter(sparse_only=True)
    from wave_modeling.visual_wave.blind_hole_core import GroupCVRidgeDecoder
    sp_df = pd.read_csv(OUT_DIR / "forliu_sparse_summary.csv")
    if "selected_groups" not in sp_df:
        raise BenchmarkInputError("Regenerate ForLiu sparse results with known group identities.")
    if sp_df.empty or "score_plane" not in sp_df or not sp_df.score_plane.eq("full_training_pool").all():
        raise BenchmarkInputError("The ForLiu results need the full training-pool scoring normal.")
    nh, nw = compute_aligned_size(ds.h0, ds.w0, FORLIU_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0

    # Same group split as Scenario B (seed=42, nominal 25% test and 10% training groups)
    # Older published tables include singletons. Do not mix their scores with
    # the new two-observation geometry in the same figure.
    legacy = "min_center_observations" not in sp_df
    if not legacy and not sp_df.min_center_observations.eq(2).all():
        raise BenchmarkInputError("Inconsistent ForLiu centering conventions.")
    setting = next(s for s in ds.sparse_splits(42, legacy_singletons=legacy) if s.fraction == 0.10)
    df_tr10, df_te = setting.train, setting.test

    # Select the supported frame closest to the window midpoint, without reading test heights.
    midpoint = np.median(ds.b1_frs)
    candidates = [fr for fr in ds.b1_frs if (df_tr10.frame == fr).sum() >= 5
                  and (df_te.frame == fr).sum() >= 10]
    best_fr = min(candidates, key=lambda fr: abs(fr - midpoint))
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
    dec = GroupCVRidgeDecoder(device=extractor.device).fit(
        X_tr10, df_tr10["eta_dyn"].to_numpy(dtype=np.float64), df_tr10["group_id"].to_numpy(dtype=int)
    )
    p_te_vis = dec.predict(X_te)

    # Dense physical water-plane mesh
    u_lo, u_hi = float(df_tr10["u_mm"].quantile(0.01) - 60.0), float(df_tr10["u_mm"].quantile(0.99) + 60.0)
    v_lo, v_hi = float(df_tr10["v_mm"].quantile(0.01) - 60.0), float(df_tr10["v_mm"].quantile(0.99) + 60.0)
    grid_spec = build_physical_dense_grid(
        setting.center, setting.e1, setting.e2, (u_lo, u_hi), (v_lo, v_hi), step_mm=20.0,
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
    def frame_rmse(pred):
        height = setting.score_predictions(pred, gt_rep)
        return compute_metrics(height, gt_rep.score_truth.to_numpy())["RMSE"]
    rmse_del_r, rmse_vis_r, rmse_hyb_r = map(frame_rmse, (del_r, p_te_vis[rep_te_mask], hyb_r))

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

    fig = plt.figure(figsize=(15.4, 8.8))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.34)

    panels = [
        (0, 2, f_del_2d, f"(a) Delaunay Field Shown Inside Hull\nFrame RMSE incl. NN outside hull: {rmse_del_r:.1f} mm"),
        (2, 4, f_vis_2d, f"(b) DINOv3 Field (3f_diff)\n(Marker-Based Evaluation; Frame RMSE={rmse_vis_r:.1f}mm)"),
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
        ("3c_ResidualKrig350_GroupOOF (Anchor+DINO)", "ResidualKrig group OOF (350mm)", "#ff7f0e", "P", "--"),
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
    ax_bl.set_xlabel("Retained training groups (%)")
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
        y_v = sub["Common_RMSE"].to_numpy()
        ax_br.plot(x_v, y_v, color=col, marker=mk, ls=ls, lw=1.8, ms=5.5, label=mlbl)
        if mkey in ("Delaunay (+NN out-hull)", "3a_GaussianBlend (Anchor+DINO)"):
            sd_v = sub["Common_RMSE_std"].to_numpy()
            ax_br.fill_between(x_v, y_v - sd_v, y_v + sd_v, color=col, alpha=0.14)
    # Annotate 100% Hybrid champion point cleanly above the curve
    h100 = sp_df[(sp_df["method"] == "3a_GaussianBlend (Anchor+DINO)") & (sp_df["sparsity_pct"] == 100)].iloc[0]
    h100_sd = float(h100["Common_RMSE_std"])
    ax_br.annotate(
        f"100% Hybrid (3-seed):\n{h100['Common_RMSE']:.2f}$\\pm${h100_sd:.2f}mm ($R^2$={h100['Common_R2']:.3f})",
        xy=(100, h100["Common_RMSE"]), xytext=(28, 17.5),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.3},
        fontsize=7.8, fontweight="bold", color="#d62728",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d62728", "alpha": 0.9},
    )
    ax_br.set_xscale("log")
    ax_br.set_xticks([5, 10, 25, 100])
    ax_br.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_br.set_xlabel("Retained training groups (%) [same-window B1]")
    ax_br.set_ylabel("Common-Support Held-Out RMSE (mm)")
    ax_br.set_title("(e) Same-Window Error on Fixed Common Support (3 Seeds)")
    ax_br.grid(alpha=0.3)
    ax_br.legend(loc="upper right", ncol=2, fontsize=7.3, framealpha=0.9)

    fig.suptitle(
        "For Liu Irregular Wave (Block 1): Same-Window Sparse Anchor Completion, Evaluated at Held-Out Markers",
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

def sjtu_cache_paths(directory: Path) -> tuple[Path, Path]:
    names = ("cache_sjtu_extrap.npz", "cache_sjtu_mlp.pt")
    cache, checkpoint = (directory / name for name in names)
    if directory.resolve() == BENCHMARK_OUTPUTS.resolve() and not (cache.exists() or checkpoint.exists()):
        archived = tuple(BENCHMARK_OUTPUTS.parent / name for name in names)
        if all(path.is_file() for path in archived):
            return archived
    return cache, checkpoint


def render_fig3_sjtu(extractor: StreamingDinoExtractor, pkl_path: Path = DEFAULT_SJTU_PKL, *, legacy_temporal_targets=False) -> Path:
    t0 = time.time()
    print("\n[Fig 3] Rendering SJTU 80%->20% temporal extrapolation vs PINN figure...", flush=True)
    ds = SJTURegularAdapter(pkl_path=pkl_path, train_frac=0.8, train_frame_step=5, test_frame_step=2,
                            legacy_temporal_targets=legacy_temporal_targets)
    nh, nw = compute_aligned_size(ds.h0, ds.w0, SJTU_RIGHT_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0

    cache_path, ckpt_path = sjtu_cache_paths(OUT_DIR)
    with np.load(cache_path) as cache:
        archived = "trajectory_sha256" not in cache
        sign = -1 if archived else 1
        try:
            ds.verify_prediction_cache(cache, cache_path, ckpt_path, height_sign=sign)
        except (KeyError, ValueError, AssertionError) as exc:
            raise BenchmarkInputError(f"SJTU inputs {cache_path} and {ckpt_path} failed validation: {exc}") from exc
        print(f"  Verified dense predictions and checkpoint in {cache_path.parent} for {ds.pkl_path} "
              f"(N={len(ds.df_test):,}).", flush=True)
        fr_te, u_te, v_te = (cache[col] for col in ("frame", "u_mm", "v_mm"))
        y_te, p_pinn, p_causal, p_ridge, p_mlp, p_msk, p_pix, p_wt = (
            sign * cache[col] for col in ("y_te", "pred_pinn", "pred_dino_l612_2fc",
                                          "pred_dino_l612_3f", "ablate_D2b_PCAResMLP_Huber",
                                          "pred_mask3f", "pred_pixel3f", "pred_dino_wt")
        )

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
    field_2d = _render_field_2d(grid_spec.valid_mask_2d, sign * dec_mlp.predict(X_dense))
    ext = [grid_spec.u_axis_mm[0], grid_spec.u_axis_mm[-1], grid_spec.v_axis_mm[0], grid_spec.v_axis_mm[-1]]
    vmax = 48.0

    # Median of the available stereo targets in a central disk. Empty frames
    # remain gaps and are never interpolated into a gauge record.
    uc, vc = float(np.median(u_te)), float(np.median(v_te))
    rad = np.hypot(u_te - uc, v_te - vc)
    in_gauge = rad <= 160.0
    ts_rows = []
    for fr in np.sort(np.unique(fr_te)):
        mg = in_gauge & (fr_te == fr)
        series = (y_te, p_mlp, p_causal, p_pinn, p_msk)
        values = [float(np.median(a[mg])) for a in series] if mg.sum() >= 3 else [np.nan]*len(series)
        ts_rows.append((fr / 50.0, *values))
    ts_arr = np.asarray(ts_rows)

    m_pinn = compute_metrics(p_pinn, y_te)
    m_pix = compute_metrics(p_pix, y_te)
    m_msk = compute_metrics(p_msk, y_te)
    m_causal = compute_metrics(p_causal, y_te)
    m_ridge = compute_metrics(p_ridge, y_te)
    m_mlp = compute_metrics(p_mlp, y_te)
    m_wt = compute_metrics(p_wt, y_te)

    fig = plt.figure(figsize=(16.2, 8.7))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.12, 1.0], hspace=0.38, wspace=0.53)

    # (a) Right view dynamic Delta-BG
    ax0 = fig.add_subplot(gs[0, 0:2])
    rgb_r = np.stack([rep_delta_r, rep_delta_r, rep_delta_r], axis=-1)
    rgb_r[rep_mask_r] = np.array([215, 190, 125], dtype=np.uint8)
    ax0.imshow(rgb_r)
    ax0.set_title(f"(a) Right view at {rep_t:.2f} s\nBackground difference · mask in gold ({rep_mask_r.mean():.1%})")
    ax0.set_xticks([])
    ax0.set_yticks([])

    # (b) DINOv3 dense reconstructed wave field + GT scatter (shared colorbar with (c))
    ax1 = fig.add_subplot(gs[0, 2:4])
    im1 = ax1.imshow(field_2d, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=ext, aspect="auto")
    ax1.scatter(u_te[m_rep], v_te[m_rep], c=y_te[m_rep], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                s=22, edgecolors="k", linewidths=0.55, zorder=5, label=f"Stereo targets ({int(m_rep.sum())} points)")
    r_rep_dino = compute_metrics(p_mlp[m_rep], y_te[m_rep])["RMSE"]
    ax1.set_xlim(ext[0], ext[1])
    ax1.set_ylim(ext[2], ext[3])
    ax1.set_title(f"(b) DINOv3 with test images\nMarker query RMSE {r_rep_dino:.2f} mm")
    ax1.set_xlabel("u (mm)")
    ax1.set_ylabel("v (mm)")
    ax1.legend(loc="lower right", fontsize=7.4, framealpha=0.88)

    # (c) PINN blind coordinate extrapolation on exact same future frame (phase-collapsed)
    ax2 = fig.add_subplot(gs[0, 4:6])
    ax2.scatter(u_te[m_rep], v_te[m_rep], c=p_pinn[m_rep], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                s=34, edgecolors="none", label="PINN prediction")
    ax2.scatter(u_te[m_rep][::4], v_te[m_rep][::4], c=y_te[m_rep][::4], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                s=40, edgecolors="k", linewidths=0.9, label="Every fourth stereo target")
    r_rep_pinn = compute_metrics(p_pinn[m_rep], y_te[m_rep])["RMSE"]
    ax2.set_xlim(ext[0], ext[1])
    ax2.set_ylim(ext[2], ext[3])
    ax2.set_yticklabels([])
    ax2.set_title(f"(c) PINN without test images\nMarker query RMSE {r_rep_pinn:.1f} mm")
    ax2.set_xlabel("u (mm)")
    ax2.legend(loc="lower right", fontsize=7.4, framealpha=0.88)
    cb12 = fig.colorbar(im1, ax=[ax1, ax2], fraction=0.024, pad=0.02)
    cb12.set_label(r"$\eta$ (mm)")

    # (d) Virtual center-gauge time series across guard-banded last 20% (fr 804-994)
    ax3 = fig.add_subplot(gs[1, 0:4])
    ax3.plot(ts_arr[:, 0], ts_arr[:, 1], "k-", lw=2.2, label="Stereo targets")
    ax3.plot(ts_arr[:, 0], ts_arr[:, 2], "#d62728", lw=1.7, label="DINOv3 ResMLP · 3 frames")
    ax3.plot(ts_arr[:, 0], ts_arr[:, 3], "#ff7f0e", ls="--", lw=1.4, label="DINOv3 Ridge · 2 frames")
    ax3.plot(ts_arr[:, 0], ts_arr[:, 4], "#9467bd", ls="-.", lw=1.6, label="PINN extrapolation")
    ax3.plot(ts_arr[:, 0], ts_arr[:, 5], "#7f7f7f", ls=":", lw=1.3, label="Mask only · 3 frames")
    ax3.axvline(rep_t, color="#1f77b4", ls=":", lw=1.2, alpha=0.8)
    lower = min(-50., 10. * np.floor(np.nanmin(ts_arr[:, 1:], initial=-50.) / 10.))
    upper = max(72., 10. * np.ceil(np.nanmax(ts_arr[:, 1:], initial=50.) / 10.) + 22.)
    ax3.set_ylim(lower, upper)
    ax3.set_xlabel(f"Time (s) · frames {fr_te.min()}–{fr_te.max()}")
    ax3.set_ylabel("Relative elevation (mm)")
    ax3.set_title("(d) Median within 160 mm of the center · at least three markers per frame")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.92)

    # (e) Bar summary on the guard-banded test cohort
    ax4 = fig.add_subplot(gs[1, 4:6])
    bars = [
        ("PINN\n(Blind)", m_pinn["RMSE"], m_pinn["R2"], "#9467bd"),
        ("Pixel\nDelta", m_pix["RMSE"], m_pix["R2"], "#2ca02c"),
        ("Mask\nonly 3f", m_msk["RMSE"], m_msk["R2"], "#7f7f7f"),
        ("Ridge 3f\narchive" if archived else "Ridge 3f\nshuffled", m_wt["RMSE"], m_wt["R2"], "#bdbdbd"),
        ("Ridge 3f\naligned", m_ridge["RMSE"], m_ridge["R2"], "#1f77b4"),
        ("Ridge 2f\ncausal", m_causal["RMSE"], m_causal["R2"], "#ff7f0e"),
        ("ResMLP\n3 frames", m_mlp["RMSE"], m_mlp["R2"], "#d62728"),
    ]
    xs = np.arange(len(bars))
    rmses = [b[1] for b in bars]
    cols = [b[3] for b in bars]
    ax4.bar(xs, rmses, color=cols, width=0.62, edgecolor="k", linewidth=0.6)
    for i, (_, rm, r2, _) in enumerate(bars):
        ax4.text(i, rm + 1.0, f"{rm:.2f}\n({r2:+.2f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax4.set_xticks(xs)
    ax4.set_xticklabels([b[0] for b in bars], fontsize=7.4)
    ax4.set_ylim(0, max(rmses) * 1.24)
    ax4.set_ylabel("Last 20% RMSE (mm)")
    ax4.set_title(f"(e) All {len(y_te):,} marker queries\nRMSE in mm and $R^2$ in parentheses")
    ax4.grid(axis="y", alpha=0.3)

    reference = "Legacy pooled offsets" if legacy_temporal_targets else "Training-period offsets only"
    fig.suptitle(
        f"SJTU regular wave  ·  Final 20% of the recording  ·  {reference}",
        fontsize=12.1, fontweight="bold", y=0.985,
    )
    fig.text(.5, .018, "The image models see the marked scene during testing. Marker geometry can supply height cues. "
             "Scores refer to stereo targets at marker locations.", ha="center", fontsize=9)
    out_path = OUT_DIR / "fig3_sjtu_temporal_extrap.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


# =====================================================================
# Figure 4: Three-Dataset Anti-Leakage Benchmark Ladder
# =====================================================================

def render_fig4_overview(pkl_path: Path = DEFAULT_SJTU_PKL, *, legacy_temporal_targets=False) -> Path:
    t0 = time.time()
    print("\n[Fig 4] Rendering three-dataset anti-leakage overview figure...", flush=True)
    run_command = (f'.venv_fs/Scripts/python.exe -m wave_modeling.visual_wave.run_benchmarks '
                   f'--sjtu-pkl "{pkl_path}" --out-dir "{OUT_DIR}" --datasets')
    summary_path = OUT_DIR / "benchmark_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Generate SUSTech and ForLiu scores with: {run_command} sustech forliu")
    df = pd.read_csv(summary_path)

    def _row(dataset, method):
        matches = df[(df["dataset"] == dataset) & (df["method"] == method)]
        if len(matches) != 1:
            raise BenchmarkInputError(f"Expected one row for {dataset}, {method}.")
        return matches.iloc[0]

    def _pick(dataset, method):
        row = _row(dataset, method)
        return float(row["RMSE"]), float(row["R2"])

    def _pick_wt(dataset, method):
        row = _row(dataset, method)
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
    abl_path = OUT_DIR / "decoder_ablation.csv"
    abl = pd.read_csv(abl_path) if abl_path.exists() else pd.DataFrame(columns=["dataset", "decoder"])
    ds = SJTURegularAdapter(pkl_path=pkl_path, train_frac=0.8, train_frame_step=5, test_frame_step=2,
                            legacy_temporal_targets=legacy_temporal_targets)
    sj_ablation = abl[(abl["dataset"] == "SJTU_Temporal80_20") & (abl["decoder"] == "D2b_PCAResMLP_Huber")]
    sj_summary = df[df["dataset"] == "SJTU_Temporal80_20"]
    full_rows = pd.concat([sj_summary, sj_ablation], ignore_index=True)
    # Partial reruns may leave a full benchmark and a focused control for different geometries.
    if (not sj_summary.empty and len(sj_ablation) == 1 and "trajectory_sha256" in full_rows
            and full_rows.trajectory_sha256.eq(ds.provenance["trajectory_sha256"]).all()):
        ds.verify_result_rows(full_rows)
        sj_title = f"(c) SJTU Regular Wave (Guard-Banded)\nVisual Recon vs. Blind PINN (N={len(ds.df_test):,})"
        sj_mlp = sj_ablation.iloc[0]
        sj_items = [
            ("PINN\n(Blind)", *_pick("SJTU_Temporal80_20", "0_PINNWaveV2 (Blind Coord Extrap)"), "#9467bd"),
            ("TestWT\n(Perm)", *_pick_wt("SJTU_Temporal80_20", "2_DINO_FixedBG L6+12 (2f_causal)"), "#c7c7c7"),
            ("MASK\n1f L6", *_pick("SJTU_Temporal80_20", "1_MASK_ONLY L6 (1f, leak ceil)"), "#969696"),
            ("Pixel\nDelta 2f", *_pick("SJTU_Temporal80_20", "Pixel_Delta (FixedBG, 2f_causal)"), "#2ca02c"),
            ("MASK\n3f L6+12", *_pick("SJTU_Temporal80_20", "1_MASK_ONLY L6+12 (3f_diff, leak)"), "#737373"),
            ("DINO\nCausal 2f", *_pick("SJTU_Temporal80_20", "2_DINO_FixedBG L6+12 (2f_causal)"), "#ff7f0e"),
            ("DINO\nResMLP", float(sj_mlp["RMSE"]), float(sj_mlp["R2"]), "#d62728"),
        ]
    else:
        control_path = OUT_DIR / "sjtu_wrong_time_control.csv"
        if not control_path.exists():
            raise BenchmarkInputError("Missing SJTU control panel.")
        controls = pd.read_csv(control_path)
        ds.verify_result_rows(controls)
        sj_items = []
        labels = {
            "D0_Ridge L6+12 2f_causal": "Ridge 2f",
            "D0_Ridge L6+12 3f_diff": "Ridge 3f",
            "D2b_PCAResMLP_Huber frozen L6+12 3f_diff": "MLP 3f",
        }
        for row in controls.itertuples():
            label = labels[row.method]
            sj_items.extend([(label, row.RMSE, row.R2, "#1f77b4"),
                             (f"{label}\nTestWT", row.WT_RMSE, row.WT_R2, "#bdbdbd")])
        if not sj_items:
            raise ValueError(f"No verified SJTU controls in {control_path}. Run: {run_command} sjtu-wt")
        sj_title = f"(c) SJTU Regular Wave (Guard-Banded)\nAligned vs. Wrong-Time Images (N={controls['N'].iloc[0]:,})"
        print(f"  Using verified SJTU controls. To include all baseline methods, run: {run_command} sjtu", flush=True)

    specs = [
        (axes[0], sus_items, "(a) SUSTech 11/23 (Held-Out Markers)\nLong-Horizon 6-16s Visual Recon (N=1,391)"),
        (axes[1], fl_items, "(b) For Liu Irregular Wave\nCross-Block B1 -> B2/B3 (N=8,557)"),
        (axes[2], sj_items, sj_title),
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
        "Three-Dataset Marker-Conditioned Benchmark Summary  [Bar Labels: RMSE (mm) & ($R^2$)]",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_path = OUT_DIR / "fig4_anti_leakage_overview.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Render figures for completed visual benchmarks.")
    parser.add_argument("--figures", type=int, choices=(1, 2, 3, 4), nargs="+",
                        help="Specific figures required. By default render each available figure.")
    parser.add_argument("--sjtu-pkl", type=Path, default=DEFAULT_SJTU_PKL)
    parser.add_argument("--legacy-temporal-targets", action="store_true",
                        help="For replaying archived mixed-origin predictions only")
    parser.add_argument("--out-dir", type=Path, help="Override the trajectory-specific output directory.")
    args = parser.parse_args()
    OUT_DIR = benchmark_output_dir(args.sjtu_pkl, args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    required = {1: ([OUT_DIR / "cache_sustech_preds.npz"], "sustech"),
                2: ([OUT_DIR / "forliu_sparse_summary.csv"], "forliu-sparse"),
                3: (sjtu_cache_paths(OUT_DIR), "sjtu"),
                4: ([OUT_DIR / "benchmark_summary.csv"], "sustech forliu sjtu-wt")}
    def unavailable(number, reason):
        datasets = required[number][1]
        msg = (f"Skipping Figure {number}. {reason} Run python -m wave_modeling.visual_wave.run_benchmarks "
               f'--datasets {datasets} --out-dir "{OUT_DIR}" --sjtu-pkl "{args.sjtu_pkl}"')
        if args.figures:
            parser.error(msg)
        print(msg, flush=True)

    figures = []
    for number in dict.fromkeys(args.figures or required):
        paths, _ = required[number]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            unavailable(number, f"Missing {', '.join(missing)}.")
        else:
            figures.append(number)
    if not figures:
        parser.error("No completed benchmark products in the selected directory.")
    render = {1: render_fig1_sustech, 2: render_fig2_forliu}
    extractor = StreamingDinoExtractor() if any(i != 4 for i in figures) else None
    rendered = []
    for number in figures:
        try:
            if number == 4:
                render_fig4_overview(args.sjtu_pkl, legacy_temporal_targets=args.legacy_temporal_targets)
            elif number == 3:
                render_fig3_sjtu(extractor, args.sjtu_pkl, legacy_temporal_targets=args.legacy_temporal_targets)
            else:
                render[number](extractor)
        except BenchmarkInputError as exc:
            unavailable(number, str(exc))
            continue
        rendered.append(number)
    if not rendered:
        parser.error("No compatible benchmark products in the selected directory.")
    print(f"\nFigures {rendered} rendered in {time.time() - t_all:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
