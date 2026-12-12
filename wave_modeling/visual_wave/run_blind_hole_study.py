"""SUSTech two-frame crop ablations, physical-cluster CV and paired bootstrap.

Report the raw center margin separately from the compact-component screen.
All ablations share the same two-view, two-frame reference strata.
Use --output-dir to write models and tables into a separate study directory.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
import torch

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wave_modeling.visual_wave.datasets import SUSTech1123Adapter  # noqa: E402
from wave_modeling.visual_wave.decoders import (  # noqa: E402
    PCAMLPDecoder,
    RidgeDecoder,
    compute_metrics,
)
from wave_modeling.visual_wave.features import StreamingDinoExtractor  # noqa: E402
from wave_modeling.visual_wave.preprocess import SUSTECH_1123_MASK, MaskConfig  # noqa: E402
from wave_modeling.visual_wave.blind_hole_core import (  # noqa: E402
    CROP_SZ,
    HALF,
    K_NN,
    SUSTECH_HALO_PX,
    CropDinoRunner,
    GPUPixelStatsExtractor,
    GroupCVPCARidgeDecoder,
    GroupCVRidgeDecoder,
    audit_sustech_raw2d_multiframe,
    attach_sustech_footprints,
    study_output_dir,
    locked_inputs,
    build_native_mask,
    build_sustech_full_lookup,
    cluster_bootstrap_metrics,
    compute_extended_diagnostics,
    compute_swallow_stats,
    extract_crop_offset_oracle_row,
    fit_bg_from_cache,
    fit_eval_fair_offset_oracles,
    load_sustech_raw2d_and_clusters,
    make_hole_and_ring_masks,
    map_sustech_clusters,
    paired_cluster_bootstrap,
    summarize_swallow_subsets,
)

RADII = (0, 16, 24, 40, 56, 72)
LOCKED_R = 56
BATCH_SIZE = 256


def preload_sustech_frames(
    ds: SUSTech1123Adapter, frames: Sequence[int], cfg: MaskConfig
) -> tuple[dict[tuple[str, int], np.ndarray], dict[tuple[str, int], np.ndarray]]:
    """Preload all unique raw grayscale frames & native masks into RAM (~1.1 GB)."""
    raw_cache: dict[tuple[str, int], np.ndarray] = {}
    mask_cache: dict[tuple[str, int], np.ndarray] = {}
    u_frs = sorted({int(f) for f in frames})
    for side in ds.sides:
        for fr in u_frs:
            g = ds.read_raw(side, fr)
            raw_cache[(side, fr)] = g
            mask_cache[(side, fr)] = build_native_mask(g, cfg)
    return raw_cache, mask_cache


def extract_crops_cached(
    ds: SUSTech1123Adapter,
    raw_cache: dict[tuple[str, int], np.ndarray],
    mask_cache: dict[tuple[str, int], np.ndarray],
    bgs: dict[str, tuple[np.ndarray, float]],
    splits: dict[str, tuple[pd.DataFrame, dict[int, int] | None]],
    r_blind: int,
    runner: CropDinoRunner,
    modes: Sequence[str] = ("mask_only", "masked_delta"),
) -> dict:
    """Fast GPU-accelerated RAM-cached crop extraction for one blind-hole radius (2f oracle included)."""
    hole_px, px_regions, tok_in_np, tok_out_np = make_hole_and_ring_masks(r_blind)
    outside_hole_px = ~hole_px
    tok_in_t = torch.from_numpy(tok_in_np).to(runner.ext.device)
    tok_out_t = torch.from_numpy(tok_out_np).to(runner.ext.device)
    pix_gpu = GPUPixelStatsExtractor(px_regions, runner.ext.device)

    offsets = ("0", "m")
    C = runner.ext.embed_dim
    res_dino: dict[tuple[str, str, str, str], dict[str, np.ndarray]] = {}
    res_pix: dict[tuple[str, str, str], np.ndarray] = {}
    res_off: dict[tuple[str, str, str], np.ndarray] = {}
    res_rmf: dict[tuple[str, str], np.ndarray] = {}

    for side in ds.sides:
        for sname, (df_s, _) in splits.items():
            n = len(df_s)
            res_rmf[(side, sname)] = np.zeros(n, dtype=np.float32)
            for off in offsets:
                res_off[(side, sname, off)] = np.full((n, 3 * K_NN + 2), 1e4, dtype=np.float64)
                res_pix[(side, sname, off)] = np.empty((n, 30), dtype=np.float32)
                for mode in modes:
                    res_dino[(mode, side, sname, off)] = {
                        lay: np.empty((n, 2 * C), dtype=np.float16) for lay in runner.layers
                    }

    for side in ds.sides:
        bg, d_scale = bgs[side]
        frame_jobs: dict[int, list[tuple[str, str, int, float, float]]] = {}
        for sname, (df_s, perm) in splits.items():
            frs = df_s["frame"].to_numpy(int)
            us = df_s[f"u_{side}"].to_numpy(np.float64)
            vs = df_s[f"v_{side}"].to_numpy(np.float64)
            for row_i in range(len(df_s)):
                base_fr = int(perm[frs[row_i]]) if perm is not None else int(frs[row_i])
                frame_jobs.setdefault(base_fr, []).append((sname, "0", row_i, float(us[row_i]), float(vs[row_i])))
                frame_jobs.setdefault(base_fr - ds.dt_frames, []).append(
                    (sname, "m", row_i, float(us[row_i]), float(vs[row_i]))
                )

        buf_meta: list[tuple[str, str, int]] = []
        buf_crops = {m: [] for m in modes}

        def _flush():
            if not buf_meta:
                return
            for mode in modes:
                arr = np.stack(buf_crops[mode], axis=0)
                if mode == "masked_delta":
                    pfeats = pix_gpu.forward_crops(arr, batch_size=BATCH_SIZE)
                    for k_idx, (sn, of, ri) in enumerate(buf_meta):
                        res_pix[(side, sn, of)][ri] = pfeats[k_idx]
                feats = runner.forward_crops(arr, tok_in_t, tok_out_t, batch_size=BATCH_SIZE)
                for k_idx, (sn, of, ri) in enumerate(buf_meta):
                    for lay in runner.layers:
                        res_dino[(mode, side, sn, of)][lay][ri] = feats[lay][k_idx]
            buf_meta.clear()
            for mode in modes:
                buf_crops[mode].clear()

        for fr in sorted(frame_jobs.keys()):
            gray = raw_cache[(side, fr)]
            m_bin = mask_cache[(side, fr)]
            delta = gray.astype(np.float32) - bg
            delta[m_bin] = 0.0
            masked_u8 = np.clip((delta / d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)
            mask_u8 = m_bin.astype(np.uint8) * 255

            pad_masked = cv2.copyMakeBorder(masked_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
            pad_mask = cv2.copyMakeBorder(mask_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)

            for sname, off, row_i, u_raw, v_raw in frame_jobs[fr]:
                uc = int(np.clip(round(u_raw), 0, ds.w0 - 1))
                vc = int(np.clip(round(v_raw), 0, ds.h0 - 1))
                c_masked = pad_masked[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                c_mask = pad_mask[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                if r_blind > 0:
                    c_masked[hole_px] = 128
                    c_mask[hole_px] = 0

                res_off[(side, sname, off)][row_i] = extract_crop_offset_oracle_row(
                    c_mask, u_raw, v_raw, ds.w0, ds.h0, k_nn=K_NN
                )
                if off == "0":
                    res_rmf[(side, sname)][row_i] = float((c_mask[outside_hole_px] > 0).mean())

                buf_meta.append((sname, off, row_i))
                if "mask_only" in modes:
                    buf_crops["mask_only"].append(c_mask)
                if "masked_delta" in modes:
                    buf_crops["masked_delta"].append(c_masked)
                if len(buf_meta) >= 1024:
                    _flush()
        _flush()
        if runner.ext.device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "dino": res_dino,
        "pixel": res_pix,
        "offset_oracle": res_off,
        "ring_mask_frac": res_rmf,
    }


def assemble(pack: dict, kind: str, mode: str, sides: Sequence[str], layers: Sequence[str],
             temporal: str, split: str) -> np.ndarray:
    def _one(off: str) -> np.ndarray:
        parts = []
        for s in sides:
            if kind == "pixel":
                parts.append(pack["pixel"][(s, split, off)].astype(np.float32))
            else:
                for lay in layers:
                    parts.append(pack["dino"][(mode, s, split, off)][lay].astype(np.float32))
        return np.hstack(parts)

    f0 = _one("0")
    if temporal == "1f":
        return f0
    fm = _one("m")
    return np.hstack([f0, f0 - fm])


def main():
    OUT_DIR = study_output_dir("locked_model_r56.npz", "sustech_radius_sweep.csv", "sustech_r56_ablations.csv", "study_meta.json")
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = SUSTech1123Adapter()
    full_lookup = build_sustech_full_lookup(ds)
    raw2d_pack = load_sustech_raw2d_and_clusters(ds)

    needed_frs = set()
    for df_s, perm in [
        (ds.df_tr14, None),
        (ds.df_tr16, None),
        (ds.df_primary, None),
        (ds.df_primary, ds.test_wt_perm),
    ]:
        for fr in df_s["frame"].unique():
            bfr = int(perm[int(fr)]) if perm is not None else int(fr)
            needed_frs.add(bfr)
            needed_frs.add(bfr - ds.dt_frames)

    print(f"[预载] 缓存 {len(needed_frs)} 对 SUSTech 原片与原生掩膜至内存...", flush=True)
    t0 = time.time()
    raw_cache, mask_cache = preload_sustech_frames(ds, sorted(needed_frs), SUSTECH_1123_MASK)
    attach_sustech_footprints(ds, raw2d_pack, pd.concat([ds.df_tr14, ds.df_primary]),
                              (0,), frames=needed_frs, raw_cache=raw_cache)
    print(f"  完成 ({time.time() - t0:.1f}s)", flush=True)

    bgs_14 = {s: fit_bg_from_cache(raw_cache, mask_cache, s, ds.df_tr14["frame"].unique()) for s in ds.sides}
    bgs_16 = {s: fit_bg_from_cache(raw_cache, mask_cache, s, ds.df_tr16["frame"].unique()) for s in ds.sides}

    extractor = StreamingDinoExtractor()
    runner = CropDinoRunner(extractor, layers=("L6", "L12"))

    y_tr14 = ds.df_tr14["eta_mm"].to_numpy(np.float64)
    y_tr16 = ds.df_tr16["eta_mm"].to_numpy(np.float64)
    y_te = ds.df_primary["eta_mm"].to_numpy(np.float64)
    fr_tr14 = ds.df_tr14["frame"].to_numpy(int)
    fr_tr16 = ds.df_tr16["frame"].to_numpy(int)
    seg_tr14 = ds.df_tr14["seg_id"].to_numpy(int)
    seg_tr16 = ds.df_tr16["seg_id"].to_numpy(int)
    seg_te = ds.df_primary["seg_id"].to_numpy(int)
    clus_tr14 = map_sustech_clusters(ds.df_tr14, raw2d_pack)
    clus_tr16 = map_sustech_clusters(ds.df_tr16, raw2d_pack)
    clus_te = map_sustech_clusters(ds.df_primary, raw2d_pack)
    print(
        f"[轨迹簇并查集] tr14: {len(np.unique(seg_tr14))} 段 -> {len(np.unique(clus_tr14))} 物理簇 | "
        f"tr16: {len(np.unique(seg_tr16))} 段 -> {len(np.unique(clus_tr16))} 物理簇 | "
        f"test: {len(np.unique(seg_te))} 段 -> {len(np.unique(clus_te))} 物理簇 "
        f"(跨集共享簇={len(set(clus_tr14) & set(clus_te))})",
        flush=True,
    )

    splits_14 = {
        "train": (ds.df_tr14, None),
        "test": (ds.df_primary, None),
        "test_wt": (ds.df_primary, ds.test_wt_perm),
    }

    sweep_rows: list[dict] = []
    ablation_rows: list[dict] = []
    locked_pack_14 = None
    locked_p_pix = None
    locked_raw2d_r56 = None

    print(f"\n{'=' * 88}\n[实验 1] SUSTech_14to20 完整静止盲洞半径消融 (裁片级 2f Oracle + 物理轨迹簇 CV & CI): R={RADII}\n{'=' * 88}", flush=True)
    for r_blind in RADII:
        tr0 = time.time()
        sw_tr = compute_swallow_stats(
            ds.df_tr14, ds.sides, {"L": ds.project_left, "R": ds.project_right},
            ds.c0, ds.e1, ds.e2, ds.n_unit, "eta_mm", float(np.linalg.norm(ds.n_plane)),
            r_blind, "seg_id", ds.dt_frames, halo_px=SUSTECH_HALO_PX, full_lookup=full_lookup,
            w0=ds.w0, h0=ds.h0,
        )
        sw = compute_swallow_stats(
            ds.df_primary, ds.sides, {"L": ds.project_left, "R": ds.project_right},
            ds.c0, ds.e1, ds.e2, ds.n_unit, "eta_mm", float(np.linalg.norm(ds.n_plane)),
            r_blind, "seg_id", ds.dt_frames, halo_px=SUSTECH_HALO_PX, full_lookup=full_lookup,
            w0=ds.w0, h0=ds.h0,
        )
        raw2d_tr = audit_sustech_raw2d_multiframe(
            ds.df_tr14, ds.w0, ds.h0, raw2d_pack, r_blind, offsets=(0, ds.dt_frames), halo_px=SUSTECH_HALO_PX
        )
        raw2d_te = audit_sustech_raw2d_multiframe(
            ds.df_primary, ds.w0, ds.h0, raw2d_pack, r_blind, offsets=(0, ds.dt_frames), halo_px=SUSTECH_HALO_PX
        )
        pack = extract_crops_cached(ds, raw_cache, mask_cache, bgs_14, splits_14, r_blind, runner)
        rmf_te = np.mean([pack["ring_mask_frac"][(s, "test")] for s in ds.sides], axis=0)
        q25 = float(np.percentile(rmf_te, 25))
        low_mask = rmf_te <= q25
        hi_mask = ~low_mask
        lo_nseg = int(pd.Series(clus_te[low_mask]).nunique())
        lo_ystd = float(np.std(y_te[low_mask]))
        hi_ystd = float(np.std(y_te[hi_mask]))

        print(
            f"\n--- R_blind={r_blind:2d} px ({time.time() - tr0:.1f}s) | "
            f"Raw2D Test 2-frame: center_margin={raw2d_te['n_verified_safe']}/{raw2d_te['n_total']} "
            f"({raw2d_te['frac_verified_safe_total']:.1%}), breach={raw2d_te['n_halo_breach']}, "
            f"unverified={raw2d_te['n_unverified_missing']} | "
            f"Train center_margin={raw2d_tr['n_verified_safe']}/{raw2d_tr['n_total']} | "
            f"Low25%({lo_nseg}clusters, ystd={lo_ystd:.1f} vs Hi75% {hi_ystd:.1f}) ---",
            flush=True,
        )

        def _rec_sweep(method: str, p_te: np.ndarray, p_wt: np.ndarray, extra: dict | None = None):
            m = compute_metrics(p_te, y_te)
            mw = compute_metrics(p_wt, y_te)
            ml = compute_metrics(p_te[low_mask], y_te[low_mask])
            mh = compute_metrics(p_te[hi_mask], y_te[hi_mask])
            ci = cluster_bootstrap_metrics(y_te, p_te, clus_te, n_boot=2000, seed=2026)
            diag = compute_extended_diagnostics(ds.df_primary, y_te, p_te, ds.sides, ds.w0, ds.h0)
            sub_sw = summarize_swallow_subsets(y_te, p_te, raw2d_te)
            print(
                f"  {method:<36s} RMSE={m['RMSE']:5.2f} (CenterMargin={sub_sw['verified_safe_RMSE']:5.2f}) "
                f"R2={m['R2']:+.3f} [{ci['R2_ci_lo']:+.3f},{ci['R2_ci_hi']:+.3f}] "
                f"WT={mw['R2']:+.2f} | SpR2={diag['within_frame_spatial_R2']:+.3f}",
                flush=True,
            )
            row = {
                "r_blind_px": r_blind,
                "method": method,
                "audit_scope": "common_stereo_t_t_minus_4",
                "n_clusters_te": ci["n_clusters"],
                "RMSE": m["RMSE"], "R2": m["R2"], "r": m["r"], "AmpR": m["AmpR"],
                "R2_ci_lo": ci["R2_ci_lo"], "R2_ci_hi": ci["R2_ci_hi"],
                "RMSE_ci_lo": ci["RMSE_ci_lo"], "RMSE_ci_hi": ci["RMSE_ci_hi"],
                "WT_RMSE": mw["RMSE"], "WT_R2": mw["R2"],
                "Low25_RMSE": ml["RMSE"], "Low25_R2": ml["R2"], "Low25_n_seg": lo_nseg, "Low25_y_std": lo_ystd,
                "Hi75_RMSE": mh["RMSE"], "Hi75_R2": mh["R2"], "Hi75_y_std": hi_ystd,
                "reprojection_frac_d0_in_hole": sw["frac_d0_in_hole"], "reprojection_frac_d0_safe": sw["frac_d0_safe"],
                "reprojection_frac_dm_in_hole": sw["frac_dm_in_hole"], "reprojection_frac_dm_safe": sw["frac_dm_safe"],
                "reprojection_train_frac_dm_safe": sw_tr["frac_dm_safe"],
                "raw2d_verified_safe_N": sub_sw["verified_safe_N"],
                "raw2d_halo_breach_N": sub_sw["halo_breach_N"],
                "raw2d_unverified_N": sub_sw["unverified_N"],
                "raw2d_frac_verified_safe_total": raw2d_te["frac_verified_safe_total"],
                **{k: val for k, val in sub_sw.items() if k.startswith("footprint_")},
                "verified_safe_RMSE": sub_sw["verified_safe_RMSE"],
                "verified_safe_R2": sub_sw["verified_safe_R2"],
                "halo_breach_RMSE": sub_sw["halo_breach_RMSE"],
                "unverified_RMSE": sub_sw["unverified_RMSE"],
                "ring_mask_med": float(np.median(rmf_te)),
                **diag,
            }
            if extra:
                row.update(extra)
            sweep_rows.append(row)

        mp = np.full_like(y_te, y_tr14.mean())
        _rec_sweep("0_TrainMean", mp, mp)

        # Fair crop-level 2f_causal regularized Offset_oracle baselines (physical-cluster GroupCV Ridge + RegGBDT)
        Xtr_o = np.hstack([pack["offset_oracle"][(s, "train", of)] for s in ds.sides for of in ("0", "m")])
        Xte_o = np.hstack([pack["offset_oracle"][(s, "test", of)] for s in ds.sides for of in ("0", "m")])
        Xwt_o = np.hstack([pack["offset_oracle"][(s, "test_wt", of)] for s in ds.sides for of in ("0", "m")])
        for o_name, (p_o_te, p_o_wt) in fit_eval_fair_offset_oracles(
            Xtr_o, y_tr14, fr_tr14, Xte_o, Xwt_o, tr_groups=clus_tr14
        ).items():
            _rec_sweep(o_name, p_o_te, p_o_wt)

        for label, kind, mode, layers, temp in [
            ("2_MASK_ONLY L6+12 (1f)", "dino", "mask_only", ("L6", "L12"), "1f"),
            ("2_MASK_ONLY L6+12 (2f_causal)", "dino", "mask_only", ("L6", "L12"), "2f_causal"),
            ("3_Pixel_Delta (1f)", "pixel", "", (), "1f"),
            ("3_Pixel_Delta (2f_causal)", "pixel", "", (), "2f_causal"),
            ("4_DINO_MaskedDelta L6 (1f)", "dino", "masked_delta", ("L6",), "1f"),
            ("4_DINO_MaskedDelta L6 (2f_causal)", "dino", "masked_delta", ("L6",), "2f_causal"),
            ("4_DINO_MaskedDelta L6+12 (2f_causal)", "dino", "masked_delta", ("L6", "L12"), "2f_causal"),
        ]:
            Xtr = assemble(pack, kind, mode, ds.sides, layers, temp, "train")
            Xte = assemble(pack, kind, mode, ds.sides, layers, temp, "test")
            Xwt = assemble(pack, kind, mode, ds.sides, layers, temp, "test_wt")
            dec = GroupCVRidgeDecoder().fit(Xtr, y_tr14, clus_tr14)
            p_te_m = dec.predict(Xte)
            _rec_sweep(label, p_te_m, dec.predict(Xwt),
                       extra={"best_alpha": dec.info.get("best_alpha"), "val_rmse": dec.info.get("val_rmse")})
            if r_blind == LOCKED_R and label == "3_Pixel_Delta (2f_causal)":
                locked_p_pix = p_te_m

        if r_blind == LOCKED_R:
            locked_pack_14 = pack
            locked_raw2d_r56 = raw2d_te
        else:
            del pack
            gc.collect()
        pd.DataFrame(sweep_rows).to_csv(OUT_DIR / "sustech_radius_sweep.csv", index=False)

    # =========================================================================
    # Experiment 2: Reviewer ablations at locked R = 56 px (physical cluster GroupCV & CIs)
    # =========================================================================
    print(f"\n{'=' * 88}\n[实验 2] R_blind={LOCKED_R} px 专项消融（单目/双目 + 物理轨迹簇 GroupCV + 双训练窗 + 解码头）\n{'=' * 88}", flush=True)

    def _rec_abl(group: str, variant: str, y_true: np.ndarray, p_te: np.ndarray, p_wt: np.ndarray,
                 extra: dict | None = None):
        m = compute_metrics(p_te, y_true)
        mw = compute_metrics(p_wt, y_true)
        ci = cluster_bootstrap_metrics(y_true, p_te, clus_te, n_boot=2000, seed=2026)
        diag = compute_extended_diagnostics(ds.df_primary, y_true, p_te, ds.sides, ds.w0, ds.h0)
        sub_sw = summarize_swallow_subsets(y_true, p_te, locked_raw2d_r56)
        print(
            f"  [{group:<10s}] {variant:<38s} RMSE={m['RMSE']:5.2f} (CenterMargin={sub_sw['verified_safe_RMSE']:5.2f}) "
            f"R2={m['R2']:+.3f} [{ci['R2_ci_lo']:+.3f},{ci['R2_ci_hi']:+.3f}] WT={mw['R2']:+.2f}",
            flush=True,
        )
        row = {
            "audit_scope": "common_stereo_t_t_minus_4",
            "group": group, "variant": variant, "r_blind_px": LOCKED_R,
            "n_clusters_te": ci["n_clusters"],
            "RMSE": m["RMSE"], "R2": m["R2"], "r": m["r"], "AmpR": m["AmpR"],
            "R2_ci_lo": ci["R2_ci_lo"], "R2_ci_hi": ci["R2_ci_hi"],
            "RMSE_ci_lo": ci["RMSE_ci_lo"], "RMSE_ci_hi": ci["RMSE_ci_hi"],
            "verified_safe_N": sub_sw["verified_safe_N"],
            **{k: val for k, val in sub_sw.items() if k.startswith("footprint_")},
            "verified_safe_RMSE": sub_sw["verified_safe_RMSE"],
            "verified_safe_R2": sub_sw["verified_safe_R2"],
            "unverified_N": sub_sw["unverified_N"],
            "unverified_RMSE": sub_sw["unverified_RMSE"],
            "WT_RMSE": mw["RMSE"], "WT_R2": mw["R2"],
            **diag,
        }
        if extra:
            row.update(extra)
        ablation_rows.append(row)

    # 2a. View ablation
    for v_name, v_sides in [("Monocular_L (L6, 2f_causal)", ("L",)),
                            ("Monocular_R (L6, 2f_causal)", ("R",)),
                            ("Stereo_LR (L6, 2f_causal)", ("L", "R"))]:
        Xtr = assemble(locked_pack_14, "dino", "masked_delta", v_sides, ("L6",), "2f_causal", "train")
        Xte = assemble(locked_pack_14, "dino", "masked_delta", v_sides, ("L6",), "2f_causal", "test")
        Xwt = assemble(locked_pack_14, "dino", "masked_delta", v_sides, ("L6",), "2f_causal", "test_wt")
        dec = GroupCVRidgeDecoder().fit(Xtr, y_tr14, clus_tr14)
        _rec_abl("View", v_name, y_te, dec.predict(Xte), dec.predict(Xwt),
                 extra={"best_alpha": dec.info.get("best_alpha"), "val_rmse": dec.info.get("val_rmse")})

    # 2b. Decoder & Inner-Val strategy ablation (Chronological vs seg_id vs Physical Cluster GroupCV)
    Xtr_main = assemble(locked_pack_14, "dino", "masked_delta", ("L", "R"), ("L6",), "2f_causal", "train")
    Xte_main = assemble(locked_pack_14, "dino", "masked_delta", ("L", "R"), ("L6",), "2f_causal", "test")
    Xwt_main = assemble(locked_pack_14, "dino", "masked_delta", ("L", "R"), ("L6",), "2f_causal", "test_wt")

    dec_d0_chr = RidgeDecoder().fit(Xtr_main, y_tr14, fr_tr14)
    p_te_chr = dec_d0_chr.predict(Xte_main)
    p_wt_chr = dec_d0_chr.predict(Xwt_main)
    _rec_abl("Decoder", "D0_Ridge (chrono inner-val)", y_te, p_te_chr, p_wt_chr,
             extra={"best_alpha": dec_d0_chr.info.get("best_alpha"), "val_rmse": dec_d0_chr.info.get("val_rmse")})

    dec_d0_seg = GroupCVRidgeDecoder().fit(Xtr_main, y_tr14, seg_tr14)
    _rec_abl("Decoder", "D0_Ridge (5-fold seg_id GroupCV)", y_te,
             dec_d0_seg.predict(Xte_main), dec_d0_seg.predict(Xwt_main),
             extra={"best_alpha": dec_d0_seg.info.get("best_alpha"), "val_rmse": dec_d0_seg.info.get("val_rmse")})

    dec_d0_gcv = GroupCVRidgeDecoder().fit(Xtr_main, y_tr14, clus_tr14)
    p_te_gcv = dec_d0_gcv.predict(Xte_main)
    p_wt_gcv = dec_d0_gcv.predict(Xwt_main)
    _rec_abl("Decoder", "D0_Ridge (5-fold cluster_id GroupCV)", y_te, p_te_gcv, p_wt_gcv,
             extra={"best_alpha": dec_d0_gcv.info.get("best_alpha"), "val_rmse": dec_d0_gcv.info.get("val_rmse")})

    dec_d1_gcv = GroupCVPCARidgeDecoder(k_grid=(64, 128, 256, 512)).fit(Xtr_main, y_tr14, clus_tr14)
    _rec_abl("Decoder", f"D1_PCARidge ClusterCV (k={dec_d1_gcv.info.get('best_k')})", y_te,
             dec_d1_gcv.predict(Xte_main), dec_d1_gcv.predict(Xwt_main),
             extra={"best_alpha": dec_d1_gcv.info.get("best_alpha"), "val_rmse": dec_d1_gcv.info.get("val_rmse")})

    dec_d2 = PCAMLPDecoder(k_dim=128, hidden_dim=128, loss_type="huber", seed=42).fit(Xtr_main, y_tr14, fr_tr14)
    _rec_abl("Decoder", "D2_PCAMLP_Huber (k=128)", y_te,
             dec_d2.predict(Xte_main), dec_d2.predict(Xwt_main),
             extra={"val_rmse": dec_d2.info.get("val_rmse")})

    # Same-architecture MASK_ONLY L6 (2f_causal) physical-cluster GroupCV decoder for grid coupling control
    Xtr_mask_l6 = assemble(locked_pack_14, "dino", "mask_only", ("L", "R"), ("L6",), "2f_causal", "train")
    Xte_mask_l6 = assemble(locked_pack_14, "dino", "mask_only", ("L", "R"), ("L6",), "2f_causal", "test")
    Xwt_mask_l6 = assemble(locked_pack_14, "dino", "mask_only", ("L", "R"), ("L6",), "2f_causal", "test_wt")
    dec_mask_l6 = GroupCVRidgeDecoder().fit(Xtr_mask_l6, y_tr14, clus_tr14)
    p_te_mask_l6 = dec_mask_l6.predict(Xte_mask_l6)
    _rec_abl("Control", "2_MASK_ONLY L6 (2f_causal, ClusterCV)", y_te, p_te_mask_l6, dec_mask_l6.predict(Xwt_mask_l6),
             extra={"best_alpha": dec_mask_l6.info.get("best_alpha"), "val_rmse": dec_mask_l6.info.get("val_rmse")})

    # Paired Cluster Bootstrap (physical particle clusters): DINO_L6 (ClusterCV) vs Pixel_Delta (2f_causal)
    paired_vs_pix = paired_cluster_bootstrap(y_te, p_te_gcv, locked_p_pix, clus_te, n_boot=2000, seed=2026)
    print(
        f"\n  [配对显著性检验 (K={paired_vs_pix['n_clusters']} 独立物理轨迹簇)] DINO_L6(ClusterCV) vs Pixel_Delta(2f): "
        f"ΔR2={paired_vs_pix['delta_R2']:+.3f} 95%CI [{paired_vs_pix['delta_R2_ci_lo']:+.3f}, {paired_vs_pix['delta_R2_ci_hi']:+.3f}] "
        f"(P>0={paired_vs_pix['p_delta_R2_gt_0']:.1%}) | "
        f"ΔRMSE={paired_vs_pix['delta_RMSE']:+.2f} mm [{paired_vs_pix['delta_RMSE_ci_lo']:+.2f}, {paired_vs_pix['delta_RMSE_ci_hi']:+.2f}]",
        flush=True,
    )

    # 2c. Training window check: 16-20s (4s) -> 26-36.2s at locked R=56 px
    splits_16 = {
        "train": (ds.df_tr16, None),
        "test": (ds.df_primary, None),
        "test_wt": (ds.df_primary, ds.test_wt_perm),
    }
    pack_16 = extract_crops_cached(ds, raw_cache, mask_cache, bgs_16, splits_16, LOCKED_R, runner)
    Xtr_o16 = np.hstack([pack_16["offset_oracle"][(s, "train", of)] for s in ds.sides for of in ("0", "m")])
    Xte_o16 = np.hstack([pack_16["offset_oracle"][(s, "test", of)] for s in ds.sides for of in ("0", "m")])
    Xwt_o16 = np.hstack([pack_16["offset_oracle"][(s, "test_wt", of)] for s in ds.sides for of in ("0", "m")])
    for o_name, (p_o_te, p_o_wt) in fit_eval_fair_offset_oracles(
        Xtr_o16, y_tr16, fr_tr16, Xte_o16, Xwt_o16, tr_groups=clus_tr16
    ).items():
        _rec_abl("Win16to20", o_name, y_te, p_o_te, p_o_wt)

    for label, kind, mode, layers, temp in [
        ("2_MASK_ONLY L6+12 (2f_causal)", "dino", "mask_only", ("L6", "L12"), "2f_causal"),
        ("3_Pixel_Delta (2f_causal)", "pixel", "", (), "2f_causal"),
        ("4_DINO_MaskedDelta L6 (2f_causal)", "dino", "masked_delta", ("L6",), "2f_causal"),
    ]:
        Xtr = assemble(pack_16, kind, mode, ds.sides, layers, temp, "train")
        Xte = assemble(pack_16, kind, mode, ds.sides, layers, temp, "test")
        Xwt = assemble(pack_16, kind, mode, ds.sides, layers, temp, "test_wt")
        dec = GroupCVRidgeDecoder().fit(Xtr, y_tr16, clus_tr16)
        _rec_abl("Win16to20", label, y_te, dec.predict(Xte), dec.predict(Xwt),
                 extra={"best_alpha": dec.info.get("best_alpha"), "val_rmse": dec.info.get("val_rmse")})

    _rec_abl("Win14to20", "4_DINO_MaskedDelta L6 (2f_causal)", y_te, p_te_gcv, p_wt_gcv,
             extra={"best_alpha": dec_d0_gcv.info.get("best_alpha"), "val_rmse": dec_d0_gcv.info.get("val_rmse")})

    # Persist locked R=56 ClusterCV D0_Ridge model + MASK_ONLY control weights + sample identity keys
    st = dec_d0_gcv._state
    st_m = dec_mask_l6._state
    r56_subsets = summarize_swallow_subsets(y_te, p_te_gcv, locked_raw2d_r56)
    np.savez_compressed(
        OUT_DIR / "locked_model_r56.npz",
        input_digest=locked_inputs(ds, (0, ds.dt_frames)),
        r_blind=np.int32(LOCKED_R),
        crop_sz=np.int32(CROP_SZ),
        dt_frames=np.int32(ds.dt_frames),
        w=st["w"].detach().cpu().numpy().astype(np.float32),
        mu=st["mu"].detach().cpu().numpy().astype(np.float32),
        sd_safe=st["sd_safe"].detach().cpu().numpy().astype(np.float32),
        active=st["active"].detach().cpu().numpy().astype(np.float32),
        ym=np.float32(st["ym"].detach().cpu().item()),
        alpha=np.float32(st["alpha"]),
        mask_w=st_m["w"].detach().cpu().numpy().astype(np.float32),
        mask_mu=st_m["mu"].detach().cpu().numpy().astype(np.float32),
        mask_sd_safe=st_m["sd_safe"].detach().cpu().numpy().astype(np.float32),
        mask_active=st_m["active"].detach().cpu().numpy().astype(np.float32),
        mask_ym=np.float32(st_m["ym"].detach().cpu().item()),
        mask_alpha=np.float32(st_m["alpha"]),
        bg_L=bgs_14["L"][0].astype(np.float32),
        dscale_L=np.float32(bgs_14["L"][1]),
        bg_R=bgs_14["R"][0].astype(np.float32),
        dscale_R=np.float32(bgs_14["R"][1]),
        test_frame=ds.df_primary["frame"].to_numpy(np.int32),
        test_t_s=ds.df_primary["t_s"].to_numpy(np.float64),
        test_seg_id=seg_te.astype(np.int32),
        test_cluster_id=clus_te.astype(np.int32),
        test_u_mm=ds.df_primary["u_mm"].to_numpy(np.float64),
        test_v_mm=ds.df_primary["v_mm"].to_numpy(np.float64),
        test_eta_true=y_te.astype(np.float64),
        test_eta_pred=p_te_gcv.astype(np.float64),
        test_eta_mask_pred=p_te_mask_l6.astype(np.float64),
        test_eta_wt=p_wt_gcv.astype(np.float64),
        test_eta_pix=locked_p_pix.astype(np.float64),
        test_footprint_pass=locked_raw2d_r56["mask_footprint_pass"],
        test_footprint_breach=locked_raw2d_r56["mask_footprint_breach"],
        test_footprint_unknown=locked_raw2d_r56["mask_footprint_unknown"],
        test_verified_safe_mask=locked_raw2d_r56["mask_verified_safe"],
        test_ring_mask_frac=np.mean([locked_pack_14["ring_mask_frac"][(s, "test")] for s in ds.sides], axis=0),
    )

    pd.DataFrame(sweep_rows).to_csv(OUT_DIR / "sustech_radius_sweep.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "sustech_r56_ablations.csv", index=False)
    (OUT_DIR / "study_meta.json").write_text(
        json.dumps({
            "screening": "verified_safe = center margin only; footprint = observed dilated component, both views",
            "version": "v4_component_screen_and_raw2d_multiframe_audit",
            "radii": list(RADII),
            "locked_r": LOCKED_R,
            "crop_sz": CROP_SZ,
            "sustech_halo_px": SUSTECH_HALO_PX,
            "n_train_14": len(y_tr14),
            "n_train_14_segments": int(pd.Series(seg_tr14).nunique()),
            "n_train_14_clusters": int(pd.Series(clus_tr14).nunique()),
            "n_train_16": len(y_tr16),
            "n_train_16_segments": int(pd.Series(seg_tr16).nunique()),
            "n_train_16_clusters": int(pd.Series(clus_tr16).nunique()),
            "n_test": len(y_te),
            "n_test_segments": int(pd.Series(seg_te).nunique()),
            "n_test_clusters": int(pd.Series(clus_te).nunique()),
            "r56_raw2d_2frame_subsets": r56_subsets,
            "paired_dino_vs_pixel_r56": paired_vs_pix,
            "elapsed_s": round(time.time() - t_start, 1),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\n[完成] SUSTech 严谨版 v4 主研究全部完成，总耗时 {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
