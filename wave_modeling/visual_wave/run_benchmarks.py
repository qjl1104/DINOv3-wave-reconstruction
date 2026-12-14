"""Three-dataset marker-conditioned reconstruction and decoder/fusion benchmarks.

Evaluates the standalone ``wave_modeling/visual_wave`` module across:
  1. SUSTech 11/23 long-horizon sparse extrapolation (16-20s & 14.1-20s -> 26-36.2s)
  2. For Liu 5000 irregular wave pairs (B1->B2/3 cross-block & B1 3-seed sparse hull completion)
  3. SJTU regular wave right raw view (first 80% -> last 20% strictly guard-banded vs PINN)

Key rigor guarantees:
  - Strictly separates online-causal backward difference (``2f_causal``: [f(t), f(t)-f(t-4)])
    from offline centered difference (``3f_diff``: [f(t), f(t+4)-f(t-4)]).
  - Enforces +-dt_frames temporal guard band on SJTU (train fr<=795, test fr>=804).
  - Uses fixed-alpha group out-of-fold residuals with refitted fold geometry for ResidualAnchorFusion.
  - Reports SJTU foam-distance stratified audit (d>=0 / d>0 / d>=16 / d>=32 native px)
    to describe sensitivity to mask proximity.
  - Use a fresh --out-dir for SUSTech and For Liu. D1-D4 are only available with
    --legacy-fixed-geometry-ablations, a separate historical diagnostic.
  - ``--datasets forliu-sparse`` runs only the sparse study. In its tables, Common
    uses frozen shared anchor support; FullCohort covers every held-out marker.
  - ``--datasets sjtu-wt`` recomputes the principal SJTU wrong-time controls. A
    supplied MLP checkpoint requires its paired prediction cache for verification.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wave_modeling.visual_wave.datasets import (
    BENCHMARK_OUTPUTS,
    DEFAULT_SJTU_PKL,
    ForLiuAdapter,
    SJTURegularAdapter,
    SUSTech1123Adapter,
    benchmark_output_dir,
    extract_uv_matrix,
    make_query_sets,
)
from wave_modeling.run_real_pinn import file_sha256
from wave_modeling.visual_wave.blind_hole_core import load_sustech_raw2d_and_clusters, map_sustech_clusters
from wave_modeling.visual_wave.fold_geometry import GeometryRidge, forliu_folds, sustech_fold
from wave_modeling.visual_wave.decoders import (
    GaussianBlendFusion,
    PCAMLPDecoder,
    ResidualAnchorFusion,
    RidgeDecoder,
    build_decoder_suite,
    make_inner_val_mask,
    compute_metrics,
)
from wave_modeling.visual_wave.features import (
    StreamingDinoExtractor,
    assemble_features,
    sample_pixel_stats_streaming,
)
from wave_modeling.visual_wave.preprocess import (
    FORLIU_MASK,
    SJTU_RIGHT_MASK,
    SUSTECH_1123_MASK,
    CausalBackgroundModel,
    compute_aligned_size,
    mask_and_downscale,
)

OUT_DIR = BENCHMARK_OUTPUTS


def _fmt(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}" if np.isfinite(v) else "  nan"


def _save_merged_csv(path: Path, new_rows: list[dict], replace_datasets: set[str], key_col: str = "dataset") -> None:
    """Incrementally merge rows by ``key_col`` so single-dataset reruns never wipe other datasets."""
    df_new = pd.DataFrame(new_rows)
    if path.exists() and key_col in df_new.columns:
        df_old = pd.read_csv(path)
        if key_col in df_old.columns:
            # Align schema cleanly if columns changed
            df_old = df_old[~df_old[key_col].isin(replace_datasets)]
            if len(df_old) > 0:
                df_new = pd.concat([df_old, df_new], ignore_index=True)
    df_new.to_csv(path, index=False)


# =====================================================================
# 1. SUSTech 11/23 Benchmark & Decoder Ablation
# =====================================================================

def run_sustech_benchmark(
    extractor: StreamingDinoExtractor,
    summary_rows: list[dict],
    ablation_rows: list[dict],
    meta: dict,
) -> None:
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print("[1/3] SUSTech 11/23 Long-Horizon Sparse Extrapolation (16-20s & 14.1-20s -> 26-36.2s)", flush=True)
    print("=" * 78, flush=True)

    ds = SUSTech1123Adapter()
    nh, nw = compute_aligned_size(ds.h0, ds.w0, SUSTECH_1123_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0

    raw2d = load_sustech_raw2d_and_clusters(ds)
    windows = {"tr16": ds.df_tr16, "tr14": ds.df_tr14}
    train_groups = map_sustech_clusters(pd.concat(windows.values()), raw2d)
    if np.intersect1d(train_groups, map_sustech_clusters(ds.df_test, raw2d)).size:
        raise ValueError("SUSTech training and test observations share a trajectory cluster.")
    folds = {key: sustech_fold(ds, key, raw2d) for key in windows}
    side_stats = {}
    sampled = {key: ({}, {}) for key in windows}

    for side in ds.sides:
        stacks = [mask_and_downscale(ds.read_raw(side, fr), SUSTECH_1123_MASK) for fr in ds.all_frames]
        gray, masks = (np.stack(x) for x in zip(*stacks))
        del stacks
        stats = side_stats[side] = {}
        for key, df in windows.items():
            dino, pix = sampled[key]
            fold = folds[key]
            outer = [(key, df, None), ("te", ds.df_test, None), ("wt", ds.df_primary, ds.test_wt_perm)]
            for tag, train, splits in (
                (key, df, outer),
                (fold.key, fold.rows.loc[fold.train], [(fold.key, fold.rows, None)]),
            ):
                idx = np.array([ds.f2i[fr] for fr in sorted(train.frame.unique())])
                bg = CausalBackgroundModel().fit(gray[idx], masks[idx])
                args = (splits, side, ds.f2i, sx, sy, nw, nh, ds.dt_frames)
                q = make_query_sets(*args, normalized=True)
                # Causal sliding uses only the history through each query.
                stop = 1 + max(int(frames.max()) for frames, _ in q.values())
                g, m = gray[:stop], masks[:stop]
                fixed = bg.build_delta_fixed(g, m)
                pix.setdefault(side, {}).update(sample_pixel_stats_streaming(
                    fixed, make_query_sets(*args, normalized=False)))
                dino.setdefault(("delta_fixed", side), {}).update(extractor.extract_and_sample_streaming(fixed, q))
                del fixed
                dino.setdefault(("mask_only", side), {}).update(
                    extractor.extract_and_sample_streaming(bg.build_mask_only(m), q))
                sliding = bg.build_delta_sliding(g, m, np.asarray(ds.all_frames[:stop]), window_frames=300)
                dino.setdefault(("delta_sliding", side), {}).update(extractor.extract_and_sample_streaming(sliding, q))
                del sliding
                # A test-mask union would also change training features.
                union, _, frac = bg.build_delta_static_union(g, m, idx)
                dino.setdefault(("delta_static_union", side), {}).update(
                    extractor.extract_and_sample_streaming(union, q))
                del union
                stats[tag] = dict(bg_frames=np.asarray(ds.all_frames)[idx].tolist(),
                                  train_union_pct=float(frac * 100), delta_std=bg.d_std)
                print(f"  {side} {tag} background: {len(idx)} training frames", flush=True)
        del gray, masks
        gc.collect()

    t_te = ds.df_test["t_s"].to_numpy()
    m24 = (t_te >= 24.0) & (t_te < 26.0)
    m26_30 = (t_te >= 26.0) & (t_te < 30.0)
    m30 = (t_te >= 30.0) & (t_te < 36.21)
    m_all = (t_te >= 26.0) & (t_te < 36.21)
    y_te = ds.df_test["eta_mm"].to_numpy(dtype=np.float64)

    cache_preds = {
        "frame": ds.df_test["frame"].to_numpy(),
        "t_s": t_te,
        "seg_id": ds.df_test["seg_id"].to_numpy(),
        "y_te": y_te,
    }

    for tr_tag, sname in (("SUSTech_16to20", "tr16"), ("SUSTech_14to20", "tr14")):
        df_tr, fold = windows[sname], folds[sname]
        sampled_dino, pix_map = sampled[sname]
        y_tr = df_tr["eta_mm"].to_numpy(dtype=np.float64)
        fix_mode = "delta_fixed"

        p_mean = np.full_like(y_te, float(np.mean(y_tr)))
        mm = compute_metrics(p_mean[m_all], y_te[m_all])
        summary_rows.append({
            "dataset": tr_tag, "split": f"26-36.2s (N={int(m_all.sum())})", "method": "0_TrainMean",
            "decoder": "Const", "RMSE": mm["RMSE"], "R2": mm["R2"], "r": 0.0, "AmpR": 0.0,
            "WT_RMSE": mm["RMSE"], "WT_R2": mm["R2"],
            "sub1_name": "RMSE_26_30s", "sub1_val": compute_metrics(p_mean[m26_30], y_te[m26_30])["RMSE"],
            "sub2_name": "RMSE_30_36s", "sub2_val": compute_metrics(p_mean[m30], y_te[m30])["RMSE"],
        })

        baseline_exps = [
            ("Pixel_Delta (FixedBG, 1f)", "pixel", fix_mode, (), "1f"),
            ("Pixel_Delta (FixedBG, 2f_causal)", "pixel", fix_mode, (), "2f_causal"),
            ("Pixel_Delta (FixedBG, 3f_diff)", "pixel", fix_mode, (), "3f_diff"),
            ("1_MASK_ONLY L12 (1f, leak ceil)", "dino", "mask_only", ("L12",), "1f"),
            ("1_MASK_ONLY L6+12 (2f_causal, leak)", "dino", "mask_only", ("L6", "L12"), "2f_causal"),
            ("1_MASK_ONLY L6+12 (3f_diff, leak)", "dino", "mask_only", ("L6", "L12"), "3f_diff"),
            ("2_DINO_FixedBG L6 (1f)", "dino", fix_mode, ("L6",), "1f"),
            ("2_DINO_FixedBG L12 (1f)", "dino", fix_mode, ("L12",), "1f"),
            ("2_DINO_FixedBG L6+12 (1f)", "dino", fix_mode, ("L6", "L12"), "1f"),
            ("2_DINO_FixedBG L6 (2f_causal)", "dino", fix_mode, ("L6",), "2f_causal"),
            ("2_DINO_FixedBG L6+12 (2f_causal)", "dino", fix_mode, ("L6", "L12"), "2f_causal"),
            ("2_DINO_FixedBG L6 (3f_diff)", "dino", fix_mode, ("L6",), "3f_diff"),
            ("2_DINO_FixedBG L12 (3f_diff)", "dino", fix_mode, ("L12",), "3f_diff"),
            ("2_DINO_FixedBG L6+12 (3f_diff)", "dino", fix_mode, ("L6", "L12"), "3f_diff"),
            ("2_DINO_SlidingBG L6+12 (3f_diff)", "dino", "delta_sliding", ("L6", "L12"), "3f_diff"),
            ("3_STATIC_UNION L6 (1f, train union)", "dino", "delta_static_union", ("L6",), "1f"),
            ("3_STATIC_UNION L6+12 (3f_diff, train union)", "dino", "delta_static_union", ("L6", "L12"), "3f_diff"),
        ]

        print(f"\n  --- {tr_tag} (N_tr={len(df_tr)}, N_te_26_36={int(m_all.sum())}, bg={fix_mode}) ---", flush=True)
        print(f"  {'Method':38s} | {'24-26':>6s} {'26-30':>6s} {'30-36':>6s} | {'26-36 RMSE':>10s} {'R2':>7s} {'r':>6s} {'AmpR':>5s} | {'WT_R2':>7s}", flush=True)
        for label, kind, mode, layers, temp in baseline_exps:
            Xtr = assemble_features(sampled_dino, pix_map, ds.sides, kind, mode, layers, temp, sname)
            Xte = assemble_features(sampled_dino, pix_map, ds.sides, kind, mode, layers, temp, "te")
            Xwt = assemble_features(sampled_dino, pix_map, ds.sides, kind, mode, layers, temp, "wt")

            dec = GeometryRidge(device=extractor.device, alphas=RidgeDecoder(device=extractor.device).alphas).fit(
                Xtr, y_tr, [fold],
                lambda f: assemble_features(sampled_dino, pix_map, ds.sides, kind, mode, layers, temp, f.key),
            )
            pred = dec.predict(Xte)
            pred_wt = dec.predict(Xwt)

            r24 = compute_metrics(pred[m24], y_te[m24])["RMSE"]
            r26 = compute_metrics(pred[m26_30], y_te[m26_30])["RMSE"]
            r30 = compute_metrics(pred[m30], y_te[m30])["RMSE"]
            ma = compute_metrics(pred[m_all], y_te[m_all])
            mwt = compute_metrics(pred_wt, y_te[m_all])
            print(
                f"  {label:38s} | {r24:6.2f} {r26:6.2f} {r30:6.2f} | "
                f"{ma['RMSE']:10.2f} {ma['R2']:7.4f} {ma['r']:6.3f} {ma['AmpR']:5.2f} | {mwt['R2']:7.3f}",
                flush=True,
            )
            summary_rows.append({
                "dataset": tr_tag, "split": f"26-36.2s (N={int(m_all.sum())})", "method": label,
                "decoder": "D0_Ridge", **dec.info, "RMSE": ma["RMSE"], "R2": ma["R2"], "r": ma["r"], "AmpR": ma["AmpR"],
                "WT_RMSE": mwt["RMSE"], "WT_R2": mwt["R2"],
                "sub1_name": "RMSE_26_30s", "sub1_val": r26,
                "sub2_name": "RMSE_30_36s", "sub2_val": r30,
            })
            if sname == "tr16":
                key_map = {
                    "Pixel_Delta (FixedBG, 3f_diff)": "pred_tr16_pixel3f",
                    "1_MASK_ONLY L6+12 (3f_diff, leak)": "pred_tr16_mask3f",
                    "2_DINO_FixedBG L6 (2f_causal)": "pred_tr16_dino_l6_2f_causal",
                    "2_DINO_FixedBG L6 (3f_diff)": "pred_tr16_dino_l6_3f",
                    "2_DINO_FixedBG L6+12 (3f_diff)": "pred_tr16_dino_l612_3f",
                    "3_STATIC_UNION L6+12 (3f_diff, train union)": "pred_tr16_su_l612_3f",
                }
                if label in key_map:
                    cache_preds[key_map[label]] = pred.astype(np.float32)

            if mode == fix_mode and kind == "dino" and temp == "3f_diff" and "L6" in layers:
                ablation_rows.append({
                    "dataset": tr_tag, "feature": "FixedBG_L6_3f" if len(layers) == 1 else "FixedBG_L6+12_3f",
                    "decoder": "D0_Ridge", "val_RMSE": dec.info["val_rmse"], "RMSE": ma["RMSE"], "R2": ma["R2"],
                    "r": ma["r"], "AmpR": ma["AmpR"], "RMSE_late": r30, "WT_RMSE": mwt["RMSE"],
                    "WT_R2": mwt["R2"], "info": json.dumps(dec.info),
                })

    np.savez_compressed(OUT_DIR / "cache_sustech_preds.npz", **cache_preds)
    meta["sustech"] = {
        "validation": "Purged forward cluster holdout, training-only plane and background.",
        "ablation": "D0 only. Legacy D1-D4 assume fixed precomputed geometry and are disabled.",
        "folds": [f.audit() for f in folds.values()],
        "track_source": "size10/reliable_points.csv",
        "raw_directories": {"L": str(ds.raw_l), "R": str(ds.raw_r)},
        "n_tr16": int(len(ds.df_tr16)),
        "n_tr14": int(len(ds.df_tr14)),
        "n_test_26_36": int(m_all.sum()),
        "sides": side_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    gc.collect()


# =====================================================================
# 2. For Liu 5000 Irregular Wave Benchmark & 3-Seed Group OOF Residual Fusion
# =====================================================================

def run_forliu_benchmark(
    extractor: StreamingDinoExtractor,
    summary_rows: list[dict],
    ablation_rows: list[dict],
    sparse_rows: list[dict],
    meta: dict,
) -> None:
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print("[2/3] For Liu 5000 Irregular Wave: Cross-Block (B1->B2/3) & 3-Seed Group OOF Hull Completion", flush=True)
    print("=" * 78, flush=True)

    ds = ForLiuAdapter()
    nh, nw = compute_aligned_size(ds.h0, ds.w0, FORLIU_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0

    splits = [
        ("b1", ds.df_b1, None),
        ("b23", ds.df_b23, None),
        ("wt", ds.df_b23, ds.wt_perm),
    ]
    folds = forliu_folds(ds)
    splits.extend((f.key, f.rows, None) for f in folds)
    b1_indices = np.array([ds.f2i[fr] for fr in ds.b1_frs], dtype=int)
    all_f_arr = np.array(ds.all_frames, dtype=np.int64)

    sampled_dino: dict = {}
    sampled_pix: dict = {}
    side_stats = {}

    for side in ds.sides:
        ts = time.time()
        g_list, m_list = [], []
        for fr in ds.all_frames:
            a, b = mask_and_downscale(ds.read_raw(side, fr), FORLIU_MASK)
            g_list.append(a)
            m_list.append(b)
        g_st = np.stack(g_list)
        m_st = np.stack(m_list)
        del g_list, m_list

        # Strictly causal FixedBG fitted ONLY on Block 1 frames
        bg = CausalBackgroundModel().fit(g_st[b1_indices], m_st[b1_indices])
        q_dino = make_query_sets(splits, side, ds.f2i, sx, sy, nw, nh, ds.dt_frames, normalized=True)
        q_pix = make_query_sets(splits, side, ds.f2i, sx, sy, nw, nh, ds.dt_frames, normalized=False)

        u8 = bg.build_mask_only(m_st)
        sampled_dino[("mask_only", side)] = extractor.extract_and_sample_streaming(u8, q_dino)
        del u8

        u8 = bg.build_delta_fixed(g_st, m_st)
        sampled_pix[side] = sample_pixel_stats_streaming(u8, q_pix)
        sampled_dino[("delta_fixed", side)] = extractor.extract_and_sample_streaming(u8, q_dino)
        del u8

        u8 = bg.build_delta_sliding(g_st, m_st, all_f_arr, window_frames=600)
        sampled_dino[("delta_sliding", side)] = extractor.extract_and_sample_streaming(u8, q_dino)
        del u8

        side_stats[side] = {"mask_pct": float(m_st.mean() * 100.0), "delta_std": bg.d_std, "d_scale": bg.d_scale}
        print(
            f"  [{side}] 3 modes streamed in {time.time() - ts:.1f}s | tight mask={m_st.mean()*100:.1f}% | B1 delta_std={bg.d_std:.2f}",
            flush=True,
        )
        del g_st, m_st
        gc.collect()

    # ---------- Scenario A: Cross-Block Extrapolation (B1 -> B2 & B3) ----------
    y_tr = ds.df_b1["eta_dyn"].to_numpy(dtype=np.float64)
    groups_b1 = ds.df_b1["group_id"].to_numpy(dtype=int)
    y_b2 = ds.df_b2["eta_dyn"].to_numpy(dtype=np.float64)
    y_b3 = ds.df_b3["eta_dyn"].to_numpy(dtype=np.float64)
    y_b23 = ds.df_b23["eta_dyn"].to_numpy(dtype=np.float64)
    n2 = len(ds.df_b2)

    p_m = np.full_like(y_b23, float(np.mean(y_tr)))
    mm = compute_metrics(p_m, y_b23)
    summary_rows.append({
        "dataset": "ForLiu_CrossBlock", "split": "B1->B2/B3", "method": "0_TrainMean",
        "decoder": "Const", "RMSE": mm["RMSE"], "R2": mm["R2"], "r": 0.0, "AmpR": 0.0,
        "WT_RMSE": mm["RMSE"], "WT_R2": mm["R2"],
        "sub1_name": "RMSE_B2", "sub1_val": compute_metrics(p_m[:n2], y_b2)["RMSE"],
        "sub2_name": "RMSE_B3", "sub2_val": compute_metrics(p_m[n2:], y_b3)["RMSE"],
    })

    exps = [
        ("Pixel_Delta (FixedBG, 1f)", "pixel", "delta_fixed", (), "1f"),
        ("Pixel_Delta (FixedBG, 2f_causal)", "pixel", "delta_fixed", (), "2f_causal"),
        ("Pixel_Delta (FixedBG, 3f_diff)", "pixel", "delta_fixed", (), "3f_diff"),
        ("1_MASK_ONLY L6 (1f, leak ceil)", "dino", "mask_only", ("L6",), "1f"),
        ("1_MASK_ONLY L12 (1f, leak ceil)", "dino", "mask_only", ("L12",), "1f"),
        ("1_MASK_ONLY L6+12 (2f_causal, leak)", "dino", "mask_only", ("L6", "L12"), "2f_causal"),
        ("1_MASK_ONLY L6+12 (3f_diff, leak)", "dino", "mask_only", ("L6", "L12"), "3f_diff"),
        ("2_DINO_FixedBG L6 (1f)", "dino", "delta_fixed", ("L6",), "1f"),
        ("2_DINO_FixedBG L12 (1f)", "dino", "delta_fixed", ("L12",), "1f"),
        ("2_DINO_FixedBG L6+12 (1f)", "dino", "delta_fixed", ("L6", "L12"), "1f"),
        ("2_DINO_FixedBG L6+12 (2f_causal)", "dino", "delta_fixed", ("L6", "L12"), "2f_causal"),
        ("2_DINO_SlidingBG L6+12 (2f_causal)", "dino", "delta_sliding", ("L6", "L12"), "2f_causal"),
        ("2_DINO_FixedBG L6 (3f_diff)", "dino", "delta_fixed", ("L6",), "3f_diff"),
        ("2_DINO_FixedBG L12 (3f_diff)", "dino", "delta_fixed", ("L12",), "3f_diff"),
        ("2_DINO_FixedBG L6+12 (3f_diff)", "dino", "delta_fixed", ("L6", "L12"), "3f_diff"),
        ("2_DINO_SlidingBG L6+12 (3f_diff)", "dino", "delta_sliding", ("L6", "L12"), "3f_diff"),
    ]
    print(f"\n  --- Scenario A: Cross-Block B1 -> B2/B3 (N_tr={len(y_tr)}, N_te={len(y_b23)}, std={y_b23.std():.2f}mm) ---", flush=True)
    print(f"  {'Method':38s} | {'B2 RMSE':>7s} {'B3 RMSE':>7s} | {'B2+3 RMSE':>9s} {'R2':>7s} {'r':>6s} {'AmpR':>5s} | {'WT_R2':>7s}", flush=True)
    for label, kind, mode, layers, temp in exps:
        Xtr = assemble_features(sampled_dino, sampled_pix, ds.sides, kind, mode, layers, temp, "b1")
        Xte = assemble_features(sampled_dino, sampled_pix, ds.sides, kind, mode, layers, temp, "b23")
        Xwt = assemble_features(sampled_dino, sampled_pix, ds.sides, kind, mode, layers, temp, "wt")
        dec = GeometryRidge(device=extractor.device).fit(
            Xtr, y_tr, folds,
            lambda f: assemble_features(sampled_dino, sampled_pix, ds.sides, kind, mode, layers, temp, f.key),
        )
        pred = dec.predict(Xte)
        pred_wt = dec.predict(Xwt)
        rm2 = compute_metrics(pred[:n2], y_b2)["RMSE"]
        rm3 = compute_metrics(pred[n2:], y_b3)["RMSE"]
        ma = compute_metrics(pred, y_b23)
        mwt = compute_metrics(pred_wt, y_b23)
        print(
            f"  {label:38s} | {rm2:7.2f} {rm3:7.2f} | {ma['RMSE']:9.2f} {ma['R2']:7.4f} {ma['r']:6.3f} {ma['AmpR']:5.2f} | {mwt['R2']:7.3f}",
            flush=True,
        )
        summary_rows.append({
            "dataset": "ForLiu_CrossBlock", "split": "B1->B2/B3", "method": label,
            "decoder": "D0_Ridge", **dec.info, "RMSE": ma["RMSE"], "R2": ma["R2"], "r": ma["r"], "AmpR": ma["AmpR"],
            "WT_RMSE": mwt["RMSE"], "WT_R2": mwt["R2"],
            "sub1_name": "RMSE_B2", "sub1_val": rm2,
            "sub2_name": "RMSE_B3", "sub2_val": rm3,
        })

        if mode == "delta_fixed" and kind == "dino" and temp == "3f_diff" and len(layers) == 2:
            ablation_rows.append({
                "dataset": "ForLiu_CrossBlock", "feature": "FixedBG_L6+12_3f", "decoder": "D0_Ridge",
                "val_RMSE": dec.info["val_rmse"], "RMSE": ma["RMSE"], "R2": ma["R2"],
                "r": ma["r"], "AmpR": ma["AmpR"], "RMSE_late": rm3,
                "WT_RMSE": mwt["RMSE"], "WT_R2": mwt["R2"], "info": json.dumps(dec.info),
            })

    # ---------- Scenario B: B1 Same-Window Sparse 3D Anchor Completion (3 Seeds + Group OOF Residual) ----------
    print("\n  --- Scenario B: For Liu B1 Same-Window Sparse 3D Anchor Completion (3 Seeds, Group OOF Kriging) ---", flush=True)
    sampled_dino.clear()
    sampled_pix.clear()
    del Xtr, Xte, Xwt
    gc.collect()
    run_forliu_sparse(ds, extractor, sparse_rows)
    meta["forliu"] = {
        "known_b1_groups": len(np.unique(groups_b1)), "cross_block_identity": "unknown",
        "ablation_validation": "D0 only. Legacy D1-D4 require fixed precomputed geometry and are disabled.",
        "ridge_validation": "5-fold grouped, training-only plane and local heights, shared B1 images.",
        "folds": [f.audit() for f in folds],
        "n_b1": len(ds.df_b1), "n_b2": len(ds.df_b2), "n_b3": len(ds.df_b3),
        "sparse_seeds": [42, 43, 44], "sides": side_stats, "elapsed_s": round(time.time() - t0, 1),
        "sparse_plane": "Each seed/fraction fits only retained anchors at scheduled B1 times.",
        "sparse_scoring": "Fixed visible test keys and full training-pool scoring normal per seed. "
                          "Common metrics use the same anchor-supported frames at every density. "
                          "FullCohort metrics require predictions at every held-out marker.",
    }


def run_forliu_sparse(ds, extractor, sparse_rows):
    # Raw images, marker masks and background are independent of the training geometry.
    frames = sorted({fr + offset for fr in ds.b1_frs for offset in (-ds.dt_frames, 0, ds.dt_frames)})
    f2i = {fr: i for i, fr in enumerate(frames)}
    bg_indices = [f2i[fr] for fr in ds.b1_frs]
    nh, nw = compute_aligned_size(ds.h0, ds.w0, FORLIU_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0
    images = {}
    for side in ds.sides:
        downscaled = [mask_and_downscale(ds.read_raw(side, fr), FORLIU_MASK) for fr in frames]
        gray, masks = (np.stack(x) for x in zip(*downscaled))
        bg = CausalBackgroundModel().fit(gray[bg_indices], masks[bg_indices])
        images[side] = (bg.build_delta_fixed(gray, masks), bg.build_mask_only(masks))
        del gray, masks, downscaled

    gblend = GaussianBlendFusion(sigma_mm=250.0)
    res_fuse_260 = ResidualAnchorFusion(length_scale_mm=260.0, noise_reg=0.05)
    res_fuse_350 = ResidualAnchorFusion(length_scale_mm=350.0, noise_reg=0.08)

    seeds = (42, 43, 44)
    validation = []
    seed_records: list[dict] = []
    for seed in seeds:
        settings = ds.sparse_splits(seed)
        shared_frames = set.intersection(*(set(s.train.frame.unique()) for s in settings))
        # One frozen transformer pass per frame and image mode serves all four planes.
        # Query keys retain setting identity because every plane has different projections.
        cv = [forliu_folds(ds, setting, str(i)) for i, setting in enumerate(settings)]
        query_rows = [(f.key, f.rows, None) for folds in cv for f in folds]
        for i, setting in enumerate(settings):
            query_rows.extend([(f"{i}_train", setting.train, None), (f"{i}_test", setting.test, None)])
        dino, pix = {}, {}
        for side, (delta, mask_only) in images.items():
            args = (query_rows, side, f2i, sx, sy, nw, nh, ds.dt_frames)
            q = make_query_sets(*args, normalized=True)
            pix[side] = sample_pixel_stats_streaming(delta, make_query_sets(*args, normalized=False))
            for mode, stack in (("delta_fixed", delta), ("mask_only", mask_only)):
                dino[mode, side] = extractor.extract_and_sample_streaming(stack, q)
        for i, setting in enumerate(settings):
            frac = setting.fraction
            df_tr_s, df_te_b1 = setting.train, setting.test
            n_keep = df_tr_s.track_id.nunique()
            y_te_b1 = df_te_b1["score_truth"].to_numpy()
            y_tr_s = df_tr_s["eta_dyn"].to_numpy(dtype=np.float64)
            audit = {"seed": seed, "fraction": frac, "folds": [f.audit() for f in cv[i]], "models": {},
                     "min_center_observations": setting.min_observations,
                     "train_groups": sorted(set(df_tr_s.group_id)), "test_groups": sorted(set(df_te_b1.group_id))}
            validation.append(audit)
            def fit_predict(kind, mode, temporal, oof=False):
                args = (dino, pix, ds.sides, kind, mode, ("L6", "L12"), temporal)
                x = assemble_features(*args, f"{i}_train")
                decoder = GeometryRidge(device=extractor.device).fit(
                    x, y_tr_s, cv[i], lambda f: assemble_features(*args, f.key),
                    oof_setting=setting if oof else None,
                )
                audit["models"][str((kind, mode, temporal))] = decoder.info
                pred = decoder.predict(assemble_features(*args, f"{i}_test"))
                return (pred, decoder.oof) if oof else pred
            p_pix = fit_predict("pixel", "delta_fixed", "3f_diff")
            p_msk = fit_predict("dino", "mask_only", "3f_diff")
            p_d1f = fit_predict("dino", "delta_fixed", "1f")
            p_d2c = fit_predict("dino", "delta_fixed", "2f_causal")
            p_d3f, p_d3f_oof = fit_predict("dino", "delta_fixed", "3f_diff", oof=True)

            pred_del_fb = np.zeros(len(df_te_b1), dtype=np.float64)
            pred_gblend = np.zeros(len(df_te_b1), dtype=np.float64)
            pred_res260 = np.zeros(len(df_te_b1), dtype=np.float64)
            pred_res350 = np.zeros(len(df_te_b1), dtype=np.float64)
            in_hull = np.zeros(len(df_te_b1), dtype=bool)

            for fr, gte in df_te_b1.groupby("frame"):
                idx_te = gte.index.to_numpy()
                tr_fr_mask = (df_tr_s["frame"].to_numpy() == fr)
                xy_te = gte[["u_mm", "v_mm"]].to_numpy()
                xy_tr = df_tr_s.loc[tr_fr_mask, ["u_mm", "v_mm"]].to_numpy()
                z_tr = y_tr_s[tr_fr_mask]
                zv_tr_oof = p_d3f_oof[tr_fr_mask]

                gb, dfb, ih = gblend.fuse_frame(xy_tr, z_tr, xy_te, p_d3f[idx_te])
                pred_del_fb[idx_te] = dfb
                pred_gblend[idx_te] = gb
                in_hull[idx_te] = ih
                pred_res260[idx_te] = res_fuse_260.fuse_frame(xy_tr, z_tr, zv_tr_oof, xy_te, p_d3f[idx_te])
                pred_res350[idx_te] = res_fuse_350.fuse_frame(xy_tr, z_tr, zv_tr_oof, xy_te, p_d3f[idx_te])

            supported = df_te_b1.frame.isin(shared_frames).to_numpy()
            in_hull &= supported
            out_hull = supported & ~in_hull
            avg_a = len(df_tr_s) / len(ds.b1_frs)
            for ml, pp in [
                ("Delaunay (+NN out-hull)", pred_del_fb),
                ("Pixel_Delta (3f_diff)", p_pix),
                ("1_MASK_ONLY (3f, leak ceil)", p_msk),
                ("2_DINO_Delta (1f)", p_d1f),
                ("2_DINO_Delta (2f_causal)", p_d2c),
                ("2_DINO_Delta (3f_diff)", p_d3f),
                ("3a_GaussianBlend (Anchor+DINO)", pred_gblend),
                ("3b_ResidualKrig260_GroupOOF (Anchor+DINO)", pred_res260),
                ("3c_ResidualKrig350_GroupOOF (Anchor+DINO)", pred_res350),
            ]:
                pp = setting.score_predictions(pp)
                ma = compute_metrics(pp[supported], y_te_b1[supported])
                ok = np.isfinite(pp)
                full = compute_metrics(pp, y_te_b1) if ok.all() else {"RMSE": np.nan, "R2": np.nan}
                mi = compute_metrics(pp[in_hull], y_te_b1[in_hull]) if in_hull.sum() > 10 else {"RMSE": np.nan, "R2": np.nan}
                mo = compute_metrics(pp[out_hull], y_te_b1[out_hull]) if out_hull.sum() > 10 else {"RMSE": np.nan, "R2": np.nan}
                seed_records.append({
                    "seed": seed,
                    "score_plane": "full_training_pool",
                    "min_center_observations": setting.min_observations,
                    "score_nx": setting.score_normal[0], "score_ny": setting.score_normal[1],
                    "score_nz": setting.score_normal[2],
                    "sparsity_pct": frac * 100,
                    **setting.counts(),
                    "n_test": len(y_te_b1), "n_common": int(supported.sum()), "n_predicted": int(ok.sum()),
                    "n_in_hull_common": int(in_hull.sum()), "n_out_hull_common": int(out_hull.sum()),
                    "FullCohort_RMSE": full["RMSE"], "FullCohort_R2": full["R2"],
                    "avg_anchors_per_frame": float(avg_a),
                    "in_hull_pct": float(in_hull[supported].mean() * 100.0),
                    "method": ml,
                    "Common_RMSE": ma["RMSE"], "Common_R2": ma["R2"], "Common_AmpR": ma["AmpR"],
                    "InHull_RMSE": mi["RMSE"], "InHull_R2": mi["R2"],
                    "OutHull_RMSE": mo["RMSE"], "OutHull_R2": mo["R2"],
                })
            print(f"  [seed {seed}, {frac:.0%}] {n_keep} tracks; {supported.sum()}/{len(supported)} common points", flush=True)
        dino.clear()
        pix.clear()

    # Aggregate 3-seed mean +- std
    (OUT_DIR / "forliu_sparse_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf8")
    df_seed = pd.DataFrame(seed_records)
    df_seed.to_csv(OUT_DIR / "forliu_sparse_by_seed.csv", index=False)
    method_order = [
        "Delaunay (+NN out-hull)",
        "Pixel_Delta (3f_diff)",
        "1_MASK_ONLY (3f, leak ceil)",
        "2_DINO_Delta (1f)",
        "2_DINO_Delta (2f_causal)",
        "2_DINO_Delta (3f_diff)",
        "3a_GaussianBlend (Anchor+DINO)",
        "3b_ResidualKrig260_GroupOOF (Anchor+DINO)",
        "3c_ResidualKrig350_GroupOOF (Anchor+DINO)",
    ]
    for sp in (5, 10, 25, 100):
        sub_sp = df_seed[df_seed["sparsity_pct"] == sp]
        avg_a = sub_sp["avg_anchors_per_frame"].mean()
        inh_m = sub_sp["in_hull_pct"].mean()
        print(
            f"\n  Sparsity {sp:3d}% (3-seed mean+-std | ~{avg_a:.1f} anchors/f | "
            f"InHull={inh_m:.1f}%, OutHull={100.0 - inh_m:.1f}%)",
            flush=True,
        )
        print(f"  {'Method':38s} | {'Common RMSE (std)':>15s} {'R2':>7s} | {'InHull RMSE':>11s} | {'OutHull RMSE (std)':>18s}", flush=True)
        for ml in method_order:
            g = sub_sp[sub_sp["method"] == ml]
            row = {
                "sparsity_pct": sp,
                "score_plane": "full_training_pool",
                "min_center_observations": int(g["min_center_observations"].iloc[0]),
                "n_seeds": len(seeds),
                "pool_groups": int(g["pool_groups"].iloc[0]),
                "selected_groups": int(g["selected_groups"].iloc[0]),
                "realized_pct": float(g["realized_pct"].mean()),
                "n_train_tracks": float(g["n_train_tracks"].mean()),
                "avg_anchors_per_frame": round(float(g["avg_anchors_per_frame"].mean()), 2),
                "in_hull_pct": round(float(g["in_hull_pct"].mean()), 2),
                "method": ml,
                "n_test_total": int(g["n_test"].sum()), "n_common_total": int(g["n_common"].sum()),
                "n_predicted_total": int(g["n_predicted"].sum()),
                "Common_RMSE": float(g["Common_RMSE"].mean()),
                "Common_RMSE_std": float(g["Common_RMSE"].std(ddof=0)),
                "Common_R2": float(g["Common_R2"].mean()),
                "Common_AmpR": float(g["Common_AmpR"].mean()),
                "FullCohort_RMSE": float(g["FullCohort_RMSE"].mean(skipna=False)),
                "FullCohort_R2": float(g["FullCohort_R2"].mean(skipna=False)),
                "InHull_RMSE": float(g["InHull_RMSE"].mean()),
                "InHull_RMSE_std": float(g["InHull_RMSE"].std(ddof=0)),
                "InHull_R2": float(g["InHull_R2"].mean()),
                "OutHull_RMSE": float(g["OutHull_RMSE"].mean()),
                "OutHull_RMSE_std": float(g["OutHull_RMSE"].std(ddof=0)),
                "OutHull_R2": float(g["OutHull_R2"].mean()),
            }
            sparse_rows.append(row)
            print(
                f"  {ml:38s} | {row['Common_RMSE']:7.2f} +- {row['Common_RMSE_std']:4.2f} {row['Common_R2']:7.4f} | "
                f"{_fmt(row['InHull_RMSE']):>11s} | {row['OutHull_RMSE']:7.2f} +- {row['OutHull_RMSE_std']:4.2f}",
                flush=True,
            )



# =====================================================================
# 3. SJTU Regular Wave Right Raw View (Guard-Banded 80%->20% + Distance Audit)
# =====================================================================

def _run_sjtu_pinn_temporal_readonly(ds: SJTURegularAdapter, epochs: int = 2500) -> tuple[np.ndarray, dict]:
    """Run read-only PINNWaveV2 on exact same 80%->20% split matching run_real_pinn_honest.py."""
    from wave_modeling import run_real_pinn as rrp
    from wave_modeling.pinn_v2 import PINNWaveV2, train_pinn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    md = rrp.measure_direction(ds.pinn_tr_series)
    c_meas, n_dir = (None, None) if md is None else md
    rotated = n_dir is not None

    pts_tr = ds.pinn_tr_pts.copy()
    pts_te = ds.pinn_te_pts.copy()
    if rotated:
        R = np.array([[n_dir[0], n_dir[1]], [-n_dir[1], n_dir[0]]])
        pts_tr[:, :2] = pts_tr[:, :2] @ R.T
        pts_te[:, :2] = pts_te[:, :2] @ R.T

    c_prior = float(c_meas) if c_meas is not None else float(rrp.C_THEORY)
    bounds = rrp.compute_bounds(pts_tr)
    xyt = torch.tensor(pts_tr[:, [0, 1, 3]], dtype=torch.float32)
    eta_t = torch.tensor(pts_tr[:, 2:3], dtype=torch.float32)
    xyt_te = torch.tensor(pts_te[:, [0, 1, 3]], dtype=torch.float32)

    sigmas = (0.5, 0.3, 8.0) if rotated else (0.5, 0.5, 8.0)
    torch.manual_seed(0)
    np.random.seed(0)
    t_p0 = time.time()
    model = PINNWaveV2(bounds, c_init=c_prior, learn_c=False, sigmas=sigmas)
    model = train_pinn(
        model, xyt, eta_t, bounds, epochs=epochs,
        lambda_phys=1.0, n_colloc=2048, log_every=1000, device=device, seed=0,
    )

    model.eval()
    with torch.no_grad():
        pred_full = torch.cat(
            [model.predict(xyt_te[i:i + 4096].to(device)) for i in range(0, len(xyt_te), 4096)]
        ).cpu().numpy().ravel()
    elapsed = time.time() - t_p0

    m_full = compute_metrics(pred_full, ds.pinn_te_pts[:, 2])
    pred_aligned = pred_full[ds.test_pinn_row_idx]
    m_aligned = compute_metrics(pred_aligned, ds.df_test["eta_mm"].to_numpy(dtype=np.float64))
    info = {
        "target": ds.pinn_meta["target"],
        "temporal_counts": ds.pinn_meta["temporal_counts"],
        "c_prior": c_prior,
        "dir_prior": None if n_dir is None else [float(n_dir[0]), float(n_dir[1])],
        "full_test_N": int(len(ds.pinn_te_pts)),
        "full_test_RMSE": m_full["RMSE"],
        "full_test_R2": m_full["R2"],
        "aligned_test_N": int(len(pred_aligned)),
        "aligned_test_RMSE": m_aligned["RMSE"],
        "aligned_test_R2": m_aligned["R2"],
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"  [PINNWaveV2 80%->20% Blind] c={c_prior:.1f} | Full(N={len(pred_full)}): RMSE={m_full['RMSE']:.2f}mm, "
        f"R2={m_full['R2']:.4f} | GuardBanded(N={len(pred_aligned)}): RMSE={m_aligned['RMSE']:.2f}mm, "
        f"R2={m_aligned['R2']:.4f}, r={m_aligned['r']:.3f} ({elapsed:.1f}s)",
        flush=True,
    )
    return pred_aligned, info


def _compute_dist_to_mask_native(
    m_st: np.ndarray, df_test: pd.DataFrame, f2i: dict[int, int], sx: float, sy: float, scale: float
) -> np.ndarray:
    """Compute Euclidean distance (in native image px) from each test query point to nearest foam mask."""
    _, nh, nw = m_st.shape
    u_s = np.clip(np.round(df_test["u_R"].to_numpy() * sx).astype(int), 0, nw - 1)
    v_s = np.clip(np.round(df_test["v_R"].to_numpy() * sy).astype(int), 0, nh - 1)
    frs = df_test["frame"].to_numpy(dtype=int)
    dist_native = np.zeros(len(df_test), dtype=np.float32)
    for fr in np.unique(frs):
        rows = np.where(frs == fr)[0]
        dt_map = cv2.distanceTransform((~m_st[f2i[int(fr)]]).astype(np.uint8), cv2.DIST_L2, 5)
        dist_native[rows] = dt_map[v_s[rows], u_s[rows]] / scale
    return dist_native


def run_sjtu_wrong_time_control(extractor, checkpoint=None, reference_cache=None, height_sign=1,
                                pkl_path=DEFAULT_SJTU_PKL):
    """Recompute the principal right-view controls without rerunning the full decoder sweep."""
    ds = SJTURegularAdapter(pkl_path=pkl_path, train_frac=0.8, train_frame_step=5, test_frame_step=2)
    if checkpoint is not None:
        with np.load(reference_cache) as cache:
            checkpoint_hash = ds.verify_prediction_cache(cache, reference_cache, checkpoint, height_sign)
            reference_prediction = height_sign * cache["ablate_D2b_PCAResMLP_Huber"]
    nh, nw = compute_aligned_size(ds.h0, ds.w0, SJTU_RIGHT_MASK.scale)
    train_frames = np.asarray(ds.tr_frames_sel)
    frames = [mask_and_downscale(ds.read_raw("R", fr), SJTU_RIGHT_MASK) for fr in ds.all_frames]
    gray, mask = (np.stack(x) for x in zip(*frames))
    del frames
    idx = [ds.f2i[fr] for fr in train_frames]
    bg = CausalBackgroundModel().fit(gray[idx], mask[idx])
    delta = bg.build_delta_fixed(gray, mask)
    del gray, mask
    splits = [("tr", ds.df_train, None), ("te", ds.df_test, None), ("wt", ds.df_test, ds.wt_perm)]
    q = make_query_sets(splits, "R", ds.f2i, nw / ds.w0, nh / ds.h0, nw, nh, ds.dt_frames, normalized=True)
    sampled = {("delta_fixed", "R"): extractor.extract_and_sample_streaming(delta, q)}
    del delta
    rows = []
    def features(mode, split):
        return assemble_features(sampled, {}, ds.sides, "dino", "delta_fixed", ("L6", "L12"), mode, split)
    def record(name, predict, mode):
        pred = predict(features(mode, "te"))
        wrong = predict(features(mode, "wt"))
        y = ds.df_test.eta_mm.to_numpy()
        actual, control = compute_metrics(pred, y), compute_metrics(wrong, y)
        rows.append({
            **ds.provenance, "method": name, "min_shift": min(abs(i - j) for i, j in ds.wt_perm.items()),
            "RMSE": actual["RMSE"], "R2": actual["R2"], "WT_RMSE": control["RMSE"], "WT_R2": control["R2"],
        })
        return pred
    for mode in ("2f_causal", "3f_diff"):
        decoder = RidgeDecoder(device=extractor.device).fit(
            features(mode, "tr"), ds.df_train.eta_mm.to_numpy(), ds.df_train.frame.to_numpy())
        record(f"D0_Ridge L6+12 {mode}", decoder.predict, mode)
    if checkpoint is not None:
        # The caller identifies the checkpoint's height convention; the paired cache
        # verifies row identity, targets and correct-time predictions before accepting it.
        model = PCAMLPDecoder.load_checkpoint(checkpoint, device=extractor.device)
        pred = record("D2b_PCAResMLP_Huber frozen L6+12 3f_diff",
                      lambda x: height_sign * model.predict(x), "3f_diff")
        np.testing.assert_allclose(pred, reference_prediction, atol=0.1, rtol=1e-4)
        rows[-1].update(checkpoint=Path(checkpoint).name, checkpoint_sha256=checkpoint_hash,
                        checkpoint_height_sign=height_sign)
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "sjtu_wrong_time_control.csv", index=False)
    print(table.to_string(index=False), flush=True)
    return ds.provenance


def run_sjtu_benchmark(
    extractor: StreamingDinoExtractor,
    summary_rows: list[dict],
    ablation_rows: list[dict],
    meta: dict,
    pinn_epochs: int = 2500,
    pkl_path: Path = DEFAULT_SJTU_PKL,
) -> None:
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print("[3/3] SJTU Regular Wave Right View: Guard-Banded 80%->20% Visual Recon vs PINN Blind Extrap", flush=True)
    print("=" * 78, flush=True)

    ds = SJTURegularAdapter(pkl_path=pkl_path, train_frac=0.8, train_frame_step=5, test_frame_step=2)
    def release_workspace():
        # The SJTU designs alternate between 1,536 and 6,144 columns. Keeping
        # all previous CUDA block sizes resident causes paging on a 16 GB GPU.
        # Release only unused blocks between fits, never inside a training loop.
        if torch.device(extractor.device).type == "cuda":
            torch.cuda.empty_cache()

    nh, nw = compute_aligned_size(ds.h0, ds.w0, SJTU_RIGHT_MASK.scale)
    sx, sy = nw / ds.w0, nh / ds.h0
    print(
        f"  Guard-banded split: f_split={ds.f_split} | Train fr=[{min(ds.tr_frames_sel)},{max(ds.tr_frames_sel)}] "
        f"(N={len(ds.df_train)}) | Test fr=[{min(ds.te_frames_sel)},{max(ds.te_frames_sel)}] (N={len(ds.df_test)})",
        flush=True,
    )
    assert max(ds.tr_frames_sel) + ds.dt_frames <= ds.f_split, "Train +dt crossed f_split!"
    assert min(ds.te_frames_sel) - ds.dt_frames > ds.f_split, "Test -dt crossed f_split!"

    y_tr = ds.df_train["eta_mm"].to_numpy(dtype=np.float64)
    f_tr = ds.df_train["frame"].to_numpy(dtype=int)
    y_te = ds.df_test["eta_mm"].to_numpy(dtype=np.float64)
    uv_tr = extract_uv_matrix(ds.df_train, ds.sides, ds.w0, ds.h0)
    uv_te = extract_uv_matrix(ds.df_test, ds.sides, ds.w0, ds.h0)
    split_lbl = f"fr 4-{max(ds.tr_frames_sel)} -> {min(ds.te_frames_sel)}-{max(ds.te_frames_sel)}"

    p_mean = np.full_like(y_te, float(np.mean(y_tr)))
    mm = compute_metrics(p_mean, y_te)
    summary_rows.append({
        "dataset": "SJTU_Temporal80_20", "split": split_lbl, "method": "0_TrainMean",
        "decoder": "Const", "RMSE": mm["RMSE"], "R2": mm["R2"], "r": 0.0, "AmpR": 0.0,
        "WT_RMSE": mm["RMSE"], "WT_R2": mm["R2"],
        "sub1_name": "", "sub1_val": np.nan, "sub2_name": "", "sub2_val": np.nan,
    })

    pred_pinn, pinn_info = _run_sjtu_pinn_temporal_readonly(ds, epochs=pinn_epochs)
    mp = compute_metrics(pred_pinn, y_te)
    summary_rows.append({
        "dataset": "SJTU_Temporal80_20", "split": split_lbl,
        "method": "0_PINNWaveV2 (Blind Coord Extrap)", "decoder": "PINN",
        "RMSE": mp["RMSE"], "R2": mp["R2"], "r": mp["r"], "AmpR": mp["AmpR"],
        "WT_RMSE": np.nan, "WT_R2": np.nan,
        "sub1_name": "FullTest_RMSE", "sub1_val": pinn_info["full_test_RMSE"],
        "sub2_name": "FullTest_R2", "sub2_val": pinn_info["full_test_R2"],
    })

    # Load & mask SJTU right raw frames once
    ts = time.time()
    g_list, m_list = [], []
    for fr in ds.all_frames:
        a, b = mask_and_downscale(ds.read_raw("R", fr), SJTU_RIGHT_MASK)
        g_list.append(a)
        m_list.append(b)
    g_st = np.stack(g_list)
    m_st = np.stack(m_list)
    del g_list, m_list

    tr_indices = np.array([ds.f2i[fr] for fr in ds.tr_frames_sel], dtype=int)
    bg = CausalBackgroundModel().fit(g_st[tr_indices], m_st[tr_indices])
    mask_pct = float(m_st.mean() * 100.0)
    dist_to_mask = _compute_dist_to_mask_native(m_st, ds.df_test, ds.f2i, sx, sy, SJTU_RIGHT_MASK.scale)
    print(
        f"  [R] loaded {len(ds.all_frames)} frames in {time.time() - ts:.1f}s | "
        f"tight mask={mask_pct:.1f}% | train delta_std={bg.d_std:.2f} | "
        f"test pts dist>=16px: {(dist_to_mask >= 16).mean()*100:.1f}%, >=32px: {(dist_to_mask >= 32).mean()*100:.1f}%",
        flush=True,
    )

    splits = [("tr", ds.df_train, None), ("te", ds.df_test, None), ("wt", ds.df_test, ds.wt_perm)]
    q_dino = make_query_sets(splits, "R", ds.f2i, sx, sy, nw, nh, ds.dt_frames, normalized=True)
    q_pix = make_query_sets(splits, "R", ds.f2i, sx, sy, nw, nh, ds.dt_frames, normalized=False)

    cache_sjtu = {
        **ds.provenance,
        "frame": ds.df_test["frame"].to_numpy(),
        "t_s": ds.df_test["t_s"].to_numpy(),
        "u_mm": ds.df_test["u_mm"].to_numpy(),
        "v_mm": ds.df_test["v_mm"].to_numpy(),
        "dist_to_mask_px": dist_to_mask,
        "y_te": y_te,
        "pred_pinn": pred_pinn.astype(np.float32),
    }
    dist_audit_preds: dict[str, np.ndarray] = {}

    print(f"\n  --- SJTU Right View Visual Reconstruction (N_tr={len(y_tr)}, N_te={len(y_te)}, std={y_te.std():.2f}mm) ---", flush=True)
    print(f"  {'Method':38s} | {'RMSE':>8s} {'R2':>8s} {'r':>6s} {'AmpR':>5s} | {'WT_RMSE':>7s} {'WT_R2':>7s}", flush=True)

    # Mode A: MASK_ONLY (anti-leakage ceiling)
    u8_msk = bg.build_mask_only(m_st)
    sd_msk = {("mask_only", "R"): extractor.extract_and_sample_streaming(u8_msk, q_dino)}
    del u8_msk
    for label, layers, temp in [
        ("1_MASK_ONLY L6 (1f, leak ceil)", ("L6",), "1f"),
        ("1_MASK_ONLY L12 (1f, leak ceil)", ("L12",), "1f"),
        ("1_MASK_ONLY L6+12 (2f_causal, leak)", ("L6", "L12"), "2f_causal"),
        ("1_MASK_ONLY L6+12 (3f_diff, leak)", ("L6", "L12"), "3f_diff"),
    ]:
        Xtr = assemble_features(sd_msk, {}, ds.sides, "dino", "mask_only", layers, temp, "tr")
        Xte = assemble_features(sd_msk, {}, ds.sides, "dino", "mask_only", layers, temp, "te")
        Xwt = assemble_features(sd_msk, {}, ds.sides, "dino", "mask_only", layers, temp, "wt")
        dec = RidgeDecoder(device=extractor.device).fit(Xtr, y_tr, f_tr)
        pred = dec.predict(Xte)
        pred_wt = dec.predict(Xwt)
        ma = compute_metrics(pred, y_te)
        mwt = compute_metrics(pred_wt, y_te)
        print(
            f"  {label:38s} | {ma['RMSE']:8.2f} {ma['R2']:8.4f} {ma['r']:6.3f} {ma['AmpR']:5.2f} | "
            f"{mwt['RMSE']:7.2f} {mwt['R2']:7.3f}",
            flush=True,
        )
        m_unm = dist_to_mask > 0.0
        m_f16 = dist_to_mask >= 16.0
        summary_rows.append({
            "dataset": "SJTU_Temporal80_20", "split": split_lbl, "method": label,
            "decoder": "D0_Ridge", "RMSE": ma["RMSE"], "R2": ma["R2"], "r": ma["r"], "AmpR": ma["AmpR"],
            "WT_RMSE": mwt["RMSE"], "WT_R2": mwt["R2"],
            "sub1_name": "RMSE_unmasked", "sub1_val": compute_metrics(pred[m_unm], y_te[m_unm])["RMSE"] if m_unm.sum() >= 30 else np.nan,
            "sub2_name": "RMSE_far16px", "sub2_val": compute_metrics(pred[m_f16], y_te[m_f16])["RMSE"] if m_f16.sum() >= 30 else np.nan,
        })
        if label in ("1_MASK_ONLY L6 (1f, leak ceil)", "1_MASK_ONLY L6+12 (2f_causal, leak)", "1_MASK_ONLY L6+12 (3f_diff, leak)"):
            dist_audit_preds[label] = pred
        if label == "1_MASK_ONLY L6+12 (3f_diff, leak)":
            cache_sjtu["pred_mask3f"] = pred.astype(np.float32)
        del Xtr, Xte, Xwt, dec
        release_workspace()
    del sd_msk
    gc.collect()

    # Mode B: DELTA_FIXED (Pixel_Delta + DINOv3 + D0..D4 Decoder Ablation)
    u8_fix = bg.build_delta_fixed(g_st, m_st)
    sp_fix = {"R": sample_pixel_stats_streaming(u8_fix, q_pix)}
    sd_fix = {("delta_fixed", "R"): extractor.extract_and_sample_streaming(u8_fix, q_dino)}
    del u8_fix, g_st, m_st
    gc.collect()

    for label, kind, layers, temp in [
        ("Pixel_Delta (FixedBG, 1f)", "pixel", (), "1f"),
        ("Pixel_Delta (FixedBG, 2f_causal)", "pixel", (), "2f_causal"),
        ("Pixel_Delta (FixedBG, 3f_diff)", "pixel", (), "3f_diff"),
        ("2_DINO_FixedBG L6 (1f)", "dino", ("L6",), "1f"),
        ("2_DINO_FixedBG L12 (1f)", "dino", ("L12",), "1f"),
        ("2_DINO_FixedBG L6+12 (1f)", "dino", ("L6", "L12"), "1f"),
        ("2_DINO_FixedBG L6 (2f_causal)", "dino", ("L6",), "2f_causal"),
        ("2_DINO_FixedBG L6+12 (2f_causal)", "dino", ("L6", "L12"), "2f_causal"),
        ("2_DINO_FixedBG L6 (3f_diff)", "dino", ("L6",), "3f_diff"),
        ("2_DINO_FixedBG L12 (3f_diff)", "dino", ("L12",), "3f_diff"),
        ("2_DINO_FixedBG L6+12 (3f_diff)", "dino", ("L6", "L12"), "3f_diff"),
    ]:
        Xtr = assemble_features(sd_fix, sp_fix, ds.sides, kind, "delta_fixed", layers, temp, "tr")
        Xte = assemble_features(sd_fix, sp_fix, ds.sides, kind, "delta_fixed", layers, temp, "te")
        Xwt = assemble_features(sd_fix, sp_fix, ds.sides, kind, "delta_fixed", layers, temp, "wt")
        dec = RidgeDecoder(device=extractor.device).fit(Xtr, y_tr, f_tr)
        pred = dec.predict(Xte)
        pred_wt = dec.predict(Xwt)
        ma = compute_metrics(pred, y_te)
        mwt = compute_metrics(pred_wt, y_te)
        print(
            f"  {label:38s} | {ma['RMSE']:8.2f} {ma['R2']:8.4f} {ma['r']:6.3f} {ma['AmpR']:5.2f} | "
            f"{mwt['RMSE']:7.2f} {mwt['R2']:7.3f}",
            flush=True,
        )
        m_unm = dist_to_mask > 0.0
        m_f16 = dist_to_mask >= 16.0
        summary_rows.append({
            "dataset": "SJTU_Temporal80_20", "split": split_lbl, "method": label,
            "decoder": "D0_Ridge", "RMSE": ma["RMSE"], "R2": ma["R2"], "r": ma["r"], "AmpR": ma["AmpR"],
            "WT_RMSE": mwt["RMSE"], "WT_R2": mwt["R2"],
            "sub1_name": "RMSE_unmasked", "sub1_val": compute_metrics(pred[m_unm], y_te[m_unm])["RMSE"] if m_unm.sum() >= 30 else np.nan,
            "sub2_name": "RMSE_far16px", "sub2_val": compute_metrics(pred[m_f16], y_te[m_f16])["RMSE"] if m_f16.sum() >= 30 else np.nan,
        })
        if label in ("2_DINO_FixedBG L6 (1f)", "2_DINO_FixedBG L6+12 (2f_causal)", "2_DINO_FixedBG L6+12 (3f_diff)"):
            dist_audit_preds[label] = pred
        if label == "Pixel_Delta (FixedBG, 3f_diff)":
            cache_sjtu["pred_pixel3f"] = pred.astype(np.float32)
        elif label == "2_DINO_FixedBG L6+12 (2f_causal)":
            cache_sjtu["pred_dino_l612_2fc"] = pred.astype(np.float32)
        elif label == "2_DINO_FixedBG L6+12 (3f_diff)":
            cache_sjtu["pred_dino_l612_3f"] = pred.astype(np.float32)
            cache_sjtu["pred_dino_wt"] = pred_wt.astype(np.float32)
        del Xtr, Xte, Xwt, dec
        release_workspace()

    # Decoder ablation D0..D4 (fair k_dim=256) + 3-seed stability check on champion PCAResMLP_Huber
    Xtr = assemble_features(sd_fix, sp_fix, ds.sides, "dino", "delta_fixed", ("L6", "L12"), "3f_diff", "tr")
    Xte = assemble_features(sd_fix, sp_fix, ds.sides, "dino", "delta_fixed", ("L6", "L12"), "3f_diff", "te")
    Xwt = assemble_features(sd_fix, sp_fix, ds.sides, "dino", "delta_fixed", ("L6", "L12"), "3f_diff", "wt")
    print(f"\n  [Decoder Ablation] SJTU_Temporal80_20 | FixedBG_L6+12_3f (D={Xtr.shape[1]})", flush=True)
    print(f"  {'Decoder':22s} | {'ValRMSE':>7s} | {'RMSE':>8s} {'R2':>8s} {'r':>6s} {'AmpR':>5s} | {'WT_R2':>7s}", flush=True)
    for dec in build_decoder_suite(device=extractor.device, seed=42):
        dec.fit(Xtr, y_tr, f_tr, uv_tr=uv_tr)
        pred = dec.predict(Xte, uv_te=uv_te)
        pred_wt = dec.predict(Xwt, uv_te=uv_te)
        ma = compute_metrics(pred, y_te)
        mwt = compute_metrics(pred_wt, y_te)
        val_rmse = float(dec.info.get("val_rmse", np.nan))
        print(
            f"  {dec.name:22s} | {_fmt(val_rmse):>7s} | {ma['RMSE']:8.2f} {ma['R2']:8.4f} "
            f"{ma['r']:6.3f} {ma['AmpR']:5.2f} | {mwt['R2']:7.3f}",
            flush=True,
        )
        ablation_rows.append({
            "dataset": "SJTU_Temporal80_20", "feature": "FixedBG_L6+12_3f", "decoder": dec.name,
            "val_RMSE": val_rmse, "RMSE": ma["RMSE"], "R2": ma["R2"],
            "r": ma["r"], "AmpR": ma["AmpR"], "RMSE_late": np.nan,
            "WT_RMSE": mwt["RMSE"], "WT_R2": mwt["R2"], "info": json.dumps(dec.info),
        })
        cache_sjtu[f"ablate_{dec.name}"] = pred.astype(np.float32)
        if dec.name == "D2b_PCAResMLP_Huber":
            dec.save_checkpoint(OUT_DIR / "cache_sjtu_mlp.pt")
            cache_sjtu["checkpoint_sha256"] = file_sha256(OUT_DIR / "cache_sjtu_mlp.pt")
            dist_audit_preds["3_DINO_ResMLP_Huber (3f_diff)"] = pred
        release_workspace()

    # 3-seed stability check on D2b_PCAResMLP_Huber
    mlp_seed_rmses = []
    for sd_i in (42, 43, 44):
        m_sd = PCAMLPDecoder(k_dim=256, hidden_dim=128, dropout=0.25, loss_type="huber", seed=sd_i, device=extractor.device)
        m_sd.fit(Xtr, y_tr, f_tr)
        p_sd = m_sd.predict(Xte)
        mlp_seed_rmses.append(compute_metrics(p_sd, y_te)["RMSE"])
        del m_sd
        release_workspace()
    print(
        f"  [3-Seed Stability] D2b_PCAResMLP_Huber(k=256) RMSE: "
        f"{np.mean(mlp_seed_rmses):.2f} +- {np.std(mlp_seed_rmses):.2f} mm ({[round(x, 2) for x in mlp_seed_rmses]})",
        flush=True,
    )

    # Foam-distance stratified pure-dark-water audit
    print("\n  --- SJTU Mask-Distance Stratified Audit (Distance to Nearest Foam Mask, Native px) ---", flush=True)
    # NOTE(2026-12-09 审计)：距离为原生像素；SJTU scale=0.3125 下 1 ViT patch = 16/0.3125 ≈ 51 原生 px，
    # 16/32/48px 仅约 0.3/0.6/0.9 patch，且 DINO 3×3 pool 感受野约 ±77px，本分层隔离不了感受野。
    # 查询点为测试标识物 η=0 脚点投影，存在几何泄漏，见 audit_geometric_leak.py。
    strata = [
        ("ALL (d>=0px)", dist_to_mask >= 0.0),
        ("Unmasked (d>0px)", dist_to_mask > 0.0),
        ("Far >=16px (~0.3 patch)", dist_to_mask >= 16.0),
        ("Far >=32px (~0.6 patch)", dist_to_mask >= 32.0),
        ("Far >=48px (~0.9 patch)", dist_to_mask >= 48.0),
    ]
    dist_rows = []
    print(f"  {'Method':38s} | {'ALL':>8s} | {'d>0px':>8s} | {'d>=16px':>8s} | {'d>=32px':>8s} | {'d>=48px':>8s}", flush=True)
    for mlabel, pp in dist_audit_preds.items():
        vals = []
        for sname, smask in strata:
            if smask.sum() >= 30:
                ms = compute_metrics(pp[smask], y_te[smask])
                vals.append(ms["RMSE"])
                dist_rows.append({
                    "method": mlabel, "stratum": sname, "N": int(smask.sum()),
                    "pct": round(float(smask.mean() * 100.0), 2),
                    "RMSE": ms["RMSE"], "R2": ms["R2"], "r": ms["r"],
                })
            else:
                vals.append(np.nan)
        print(
            f"  {mlabel:38s} | {_fmt(vals[0]):>8s} | {_fmt(vals[1]):>8s} | "
            f"{_fmt(vals[2]):>8s} | {_fmt(vals[3]):>8s} | {_fmt(vals[4]):>8s}",
            flush=True,
        )
    for row in summary_rows + ablation_rows:
        if row["dataset"] == "SJTU_Temporal80_20":
            row.update(ds.provenance)
    for row in dist_rows:
        row.update({key: val for key, val in ds.provenance.items() if key != "N"})
    pd.DataFrame(dist_rows).to_csv(OUT_DIR / "sjtu_distance_audit.csv", index=False)

    np.savez_compressed(OUT_DIR / "cache_sjtu_extrap.npz", **cache_sjtu)
    meta["sjtu"] = {
        **ds.provenance,
        "f_split": int(ds.f_split),
        "temporal_evaluation": ds.pinn_meta,
        "train_fr_range": [int(min(ds.tr_frames_sel)), int(max(ds.tr_frames_sel))],
        "test_fr_range": [int(min(ds.te_frames_sel)), int(max(ds.te_frames_sel))],
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "mask_pct": mask_pct,
        "delta_std": bg.d_std,
        "mlp_3seed_rmse": [round(float(x), 3) for x in mlp_seed_rmses],
        "pinn_baseline": pinn_info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    del sd_fix, sp_fix
    gc.collect()


def run_legacy_decoder_ablations(dataset, extractor):
    """Reproduce historical D1-D4 on outer-fitted geometry, separately labelled."""
    if dataset == "sustech":
        ds = SUSTech1123Adapter()
        cfg, test, wt, perm = SUSTECH_1123_MASK, ds.df_test, ds.df_primary, ds.test_wt_perm
        windows = (("SUSTech_16to20", ds.df_tr16), ("SUSTech_14to20", ds.df_tr14))
        layer_sets = [("L6",), ("L6", "L12")]
        target = "eta_mm"
        active = test.t_s.between(26, 36.2).to_numpy()
        late = test.t_s.between(30, 36.2).to_numpy()
    else:
        ds = ForLiuAdapter()
        cfg, test, wt, perm = FORLIU_MASK, ds.df_b23, ds.df_b23, ds.wt_perm
        windows = (("ForLiu_CrossBlock", ds.df_b1),)
        layer_sets = [("L6", "L12")]
        target = "eta_dyn"
        active = np.ones(len(test), dtype=bool)
        late = np.arange(len(test)) >= len(ds.df_b2)
    nh, nw = compute_aligned_size(ds.h0, ds.w0, cfg.scale)
    rows = []
    for name, train in windows:
        if dataset == "sustech":
            frames = train.frame.to_numpy(int)
            bg_frames = sorted(train.frame.unique())
        else:
            labels, inverse = np.unique(train.group_id, return_inverse=True)
            frames = np.random.default_rng(42).permutation(len(labels))[inverse]
            tr, va = make_inner_val_mask(frames)
            if np.intersect1d(frames[tr], frames[va]).size:
                raise ValueError("Historical ForLiu validation would split a group.")
            bg_frames = ds.b1_frs
        idx = [ds.f2i[fr] for fr in bg_frames]
        splits = [("train", train, None), ("test", test, None), ("wt", wt, perm)]
        dino = {}
        for side in ds.sides:
            pairs = [mask_and_downscale(ds.read_raw(side, fr), cfg) for fr in ds.all_frames]
            gray, masks = (np.stack(stack) for stack in zip(*pairs))
            del pairs
            bg = CausalBackgroundModel().fit(gray[idx], masks[idx])
            q = make_query_sets(splits, side, ds.f2i, nw/ds.w0, nh/ds.h0, nw, nh, ds.dt_frames, normalized=True)
            dino["delta_fixed", side] = extractor.extract_and_sample_streaming(bg.build_delta_fixed(gray, masks), q)
            del gray, masks
        uv = [extract_uv_matrix(frame, ds.sides, ds.w0, ds.h0) for _, frame, _ in splits]
        y = test[target].to_numpy()
        for layers in layer_sets:
            xtr, xte, xwt = [assemble_features(dino, {}, ds.sides, "dino", "delta_fixed", layers, "3f_diff", key)
                             for key, _, _ in splits]
            for dec in build_decoder_suite(device=extractor.device):
                dec.fit(xtr, train[target].to_numpy(), frames, uv_tr=uv[0])
                pred = dec.predict(xte, uv_te=uv[1])
                wrong = dec.predict(xwt, uv_te=uv[2])
                actual = compute_metrics(pred[active], y[active])
                control = compute_metrics(wrong, y[active])
                rows.append(dict(dataset=name, validation="LEGACY_outer_geometry_and_background",
                                 feature="FixedBG_L6_3f" if len(layers) == 1 else "FixedBG_L6+12_3f",
                                 decoder=dec.name, val_RMSE=dec.info.get("val_rmse"), **actual,
                                 RMSE_late=compute_metrics(pred[late], y[late])["RMSE"],
                                 WT_RMSE=control["RMSE"], WT_R2=control["R2"], info=json.dumps(dec.info)))
    return rows


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Run audit-hardened 3-dataset visual wave benchmarks.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["sustech", "forliu", "sjtu"],
        choices=["sustech", "forliu", "forliu-sparse", "sjtu", "sjtu-wt"],
    )
    parser.add_argument("--legacy-fixed-geometry-ablations", action="store_true",
                        help="Only historical SUSTech/ForLiu D0-D4 with outer-fitted validation geometry.")
    parser.add_argument("--pinn-epochs", type=int, default=2500)
    parser.add_argument("--sjtu-pkl", type=Path, default=DEFAULT_SJTU_PKL,
                        help="SJTU 3D trajectories (default: the production PINN trajectory input).")
    parser.add_argument("--out-dir", type=Path, help="Override the trajectory-specific output directory.")
    parser.add_argument("--sjtu-mlp-checkpoint", type=Path)
    parser.add_argument("--sjtu-reference-cache", type=Path)
    parser.add_argument("--sjtu-checkpoint-height-sign", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args()
    if args.legacy_fixed_geometry_ablations:
        if not set(args.datasets) <= {"sustech", "forliu"} or args.out_dir is None:
            parser.error("Legacy ablations require explicit --datasets sustech and/or forliu plus --out-dir.")
        dest = args.out_dir / "legacy_fixed_geometry"
        if dest.exists():
            parser.error("Legacy output already exists. Choose a new --out-dir.")
        dest.mkdir(parents=True)
        print("LEGACY D0-D4: validation uses the outer training plane and background. Diagnostic only.", flush=True)
        extractor = StreamingDinoExtractor()
        rows = [row for name in args.datasets for row in run_legacy_decoder_ablations(name, extractor)]
        pd.DataFrame(rows).to_csv(dest / "legacy_decoder_ablation.csv", index=False)
        return
    if bool(args.sjtu_mlp_checkpoint) != bool(args.sjtu_reference_cache):
        parser.error("Supply both the SJTU checkpoint and its paired prediction cache.")

    if {"sjtu", "sjtu-wt"}.intersection(args.datasets) and not args.sjtu_pkl.is_file():
        parser.error(f"SJTU trajectories missing at {args.sjtu_pkl}. Supply the 3D trajectory file with --sjtu-pkl.")
    if {"sustech", "forliu", "forliu-sparse"}.intersection(args.datasets):
        if args.out_dir is None or (args.out_dir.exists() and any(args.out_dir.iterdir())):
            parser.error("Use --out-dir with a fresh empty directory for geometry-refitted benchmarks.")
        print("SUSTech and ForLiu use refitted geometry. Legacy fixed-geometry D1-D4 ablations disabled.")
    OUT_DIR = benchmark_output_dir(args.sjtu_pkl, args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    extractor = StreamingDinoExtractor()
    print(f"StreamingDinoExtractor ready on {extractor.device} ({extractor.model_path})", flush=True)

    summary_rows: list[dict] = []
    ablation_rows: list[dict] = []
    sparse_rows: list[dict] = []

    meta_path = OUT_DIR / "benchmark_meta.json"
    meta: dict = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["device"] = str(extractor.device)
    meta["last_run_datasets"] = args.datasets

    replace_ds: set[str] = set()
    if "sustech" in args.datasets:
        replace_ds |= {"SUSTech_16to20", "SUSTech_14to20"}
        run_sustech_benchmark(extractor, summary_rows, ablation_rows, meta)
    if "forliu" in args.datasets:
        replace_ds |= {"ForLiu_CrossBlock"}
        run_forliu_benchmark(extractor, summary_rows, ablation_rows, sparse_rows, meta)
    elif "forliu-sparse" in args.datasets:
        run_forliu_sparse(ForLiuAdapter(sparse_only=True), extractor, sparse_rows)
    if "sjtu" in args.datasets:
        replace_ds |= {"SJTU_Temporal80_20"}
        run_sjtu_benchmark(extractor, summary_rows, ablation_rows, meta, pinn_epochs=args.pinn_epochs,
                           pkl_path=args.sjtu_pkl)
    if "sjtu-wt" in args.datasets:
        meta["sjtu_wt"] = run_sjtu_wrong_time_control(extractor, args.sjtu_mlp_checkpoint,
                                                     args.sjtu_reference_cache, args.sjtu_checkpoint_height_sign,
                                                     pkl_path=args.sjtu_pkl)

    if summary_rows:
        _save_merged_csv(OUT_DIR / "benchmark_summary.csv", summary_rows, replace_ds, key_col="dataset")
    if ablation_rows:
        _save_merged_csv(OUT_DIR / "decoder_ablation.csv", ablation_rows, replace_ds, key_col="dataset")
    if sparse_rows:
        pd.DataFrame(sparse_rows).to_csv(OUT_DIR / "forliu_sparse_summary.csv", index=False)
        meta["forliu_sparse"] = {"split": "known_identity_groups",
                                 "validation": "5-fold refitted geometry, shared unlabelled B1 images",
                                 "residual_oof": "Fixed alpha=1000 on each fold, mapped to outer anchor normal",
                                 "scoring_normal": "full_training_pool", "seeds": [42, 43, 44],
                                 "fractions": [0.05, 0.10, 0.25, 1.0]}

    meta["last_run_elapsed_s"] = round(time.time() - t_all, 1)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL BENCHMARKS DONE in {meta['last_run_elapsed_s']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
