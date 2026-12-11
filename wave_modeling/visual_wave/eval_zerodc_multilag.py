"""Scheme A (v2 reviewer-hardened): Mathematically strict Zero-DC multi-lag & radius sweep.

Fixes two major flaws identified in self-review:
1. Multi-lag drift out of R=56 px: at lag=12/16 (0.24-0.32 s), 7.5%-15.6% of markers
   drift outside R=56 px. Here we explicitly audit exact swallow rates (both center < R
   and halo-cleared < R - 10.8 px) across R_blind in {56, 72, 88} px and every lag set,
   plus inside-hole vs drifted-out stratification.
2. Mathematical zero-bias guarantee: standard RidgeDecoder subtracts training feature
   mean ``mu`` and adds intercept ``ym``, so X=0 does NOT strictly yield 0 unless the
   training window happens to average to zero. We introduce ``ZeroInterceptRidgeDecoder``
   (RMS-only scaling, zero intercept, 5-fold seg_id GroupCV) which guarantees
   ``f(t) == f(t - lag) => X == 0 => y_hat === 0.000 mm`` identically.

Outputs saved exclusively to ``outputs/blind_hole_study/zerodc_multilag_*`` and
``locked_model_zerodc.npz``.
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
from wave_modeling.visual_wave.decoders import RidgeDecoder, compute_metrics  # noqa: E402
from wave_modeling.visual_wave.eval_blind_dense_wavefield import (  # noqa: E402
    analyze_hovmoller_physics,
    fit_training_plane_wave,
)
from wave_modeling.visual_wave.features import StreamingDinoExtractor  # noqa: E402
from wave_modeling.visual_wave.preprocess import SUSTECH_1123_MASK  # noqa: E402
from wave_modeling.visual_wave.blind_hole_core import (  # noqa: E402
    CROP_SZ,
    HALF,
    SUSTECH_HALO_PX,
    CropDinoRunner,
    GPUPixelStatsExtractor,
    GroupCVRidgeDecoder,
    ZeroInterceptRidgeDecoder,
    build_sustech_full_lookup,
    cluster_bootstrap_metrics,
    compute_extended_diagnostics,
    fit_bg_from_cache,
    make_hole_and_ring_masks,
)
from wave_modeling.visual_wave.run_blind_hole_study import preload_sustech_frames  # noqa: E402

OUT_DIR = PKG_DIR / "outputs" / "blind_hole_study"
RADII_SCHEMEA = (56, 72, 88)
LAGS = (4, 8, 12, 16)
OFFSETS = (0, 4, 8, 12, 16)
BATCH_SIZE = 256


def compute_multilag_swallow(
    df: pd.DataFrame,
    full_lookup: dict[tuple[int, int], dict[str, tuple[float, float]]],
    sides: Sequence[str],
    r_blind: int,
    max_lag: int,
    halo_px: float = SUSTECH_HALO_PX,
) -> dict[str, float]:
    """Compute exact center & halo-cleared swallow fraction at lag = max_lag."""
    segs = df["seg_id"].to_numpy(int)
    frs = df["frame"].to_numpy(int)
    u_s = {s: df[f"u_{s}"].to_numpy(np.float64) for s in sides}
    v_s = {s: df[f"v_{s}"].to_numpy(np.float64) for s in sides}
    dists = []
    for i in range(len(df)):
        hit = full_lookup.get((segs[i], frs[i] - max_lag))
        if hit is not None:
            d = max(float(np.hypot(hit[s][0] - u_s[s][i], hit[s][1] - v_s[s][i])) for s in sides)
            dists.append(d)
    arr = np.asarray(dists, dtype=np.float64)
    r_safe = max(float(r_blind) - float(halo_px), 0.0)
    if not len(arr):
        return {"n": 0, "p95": float("nan"), "max": float("nan"), "in_hole": float("nan"), "safe": float("nan")}
    return {
        "n": int(len(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "in_hole": float((arr < r_blind).mean()),
        "safe": float((arr < r_safe).mean()),
    }


def extract_multilag_features(
    ds: SUSTech1123Adapter,
    raw_cache: dict[tuple[str, int], np.ndarray],
    mask_cache: dict[tuple[str, int], np.ndarray],
    bgs: dict[str, tuple[np.ndarray, float]],
    splits: dict[str, tuple[pd.DataFrame, dict[int, int] | None]],
    still_frs: Sequence[int],
    wave_frs: Sequence[int],
    line_uv: dict[str, np.ndarray],
    r_blind: int,
    runner: CropDinoRunner,
    include_zero_bg: bool = False,
) -> dict:
    """GPU-accelerated extraction of L6 ring-pooled features & exact pixel stats for one radius."""
    hole_px, px_regions, tok_in_np, tok_out_np = make_hole_and_ring_masks(r_blind)
    outside_hole_px = ~hole_px
    tok_in_t = torch.from_numpy(tok_in_np).to(runner.ext.device)
    tok_out_t = torch.from_numpy(tok_out_np).to(runner.ext.device)
    pix_gpu = GPUPixelStatsExtractor(px_regions, runner.ext.device)

    modes = ("mask_only", "fixed_bg", "zero_bg") if include_zero_bg else ("mask_only", "fixed_bg")
    C = runner.ext.embed_dim
    M_line = len(line_uv["L"])

    def _line_df(frs: Sequence[int]) -> pd.DataFrame:
        rows = []
        for fr in frs:
            for j in range(M_line):
                rows.append((int(fr), line_uv["L"][j, 0], line_uv["L"][j, 1],
                             line_uv["R"][j, 0], line_uv["R"][j, 1]))
        return pd.DataFrame(rows, columns=["frame", "u_L", "v_L", "u_R", "v_R"])

    all_splits = dict(splits)
    all_splits["still_line"] = (_line_df(still_frs), None)
    all_splits["wave_line"] = (_line_df(wave_frs), None)

    res_dino: dict[tuple[str, str, str, int], np.ndarray] = {}
    res_pix: dict[tuple[str, str, int], np.ndarray] = {}
    res_rmf: dict[tuple[str, str], np.ndarray] = {}

    for side in ds.sides:
        for sname, (df_s, _) in all_splits.items():
            n = len(df_s)
            res_rmf[(side, sname)] = np.zeros(n, dtype=np.float32)
            for off in OFFSETS:
                res_pix[(side, sname, off)] = np.empty((n, 30), dtype=np.float32)
                for mode in modes:
                    res_dino[(mode, side, sname, off)] = np.empty((n, 2 * C), dtype=np.float16)

    for side in ds.sides:
        bg, d_scale = bgs[side]
        frame_jobs: dict[int, list[tuple[str, int, int, int, int]]] = {}
        for sname, (df_s, perm) in all_splits.items():
            frs = df_s["frame"].to_numpy(int)
            us = np.round(df_s[f"u_{side}"].to_numpy(np.float64)).astype(int)
            vs = np.round(df_s[f"v_{side}"].to_numpy(np.float64)).astype(int)
            for ri in range(len(df_s)):
                base_fr = int(perm[frs[ri]]) if perm is not None else int(frs[ri])
                for off in OFFSETS:
                    frame_jobs.setdefault(base_fr - off, []).append((sname, off, ri, int(us[ri]), int(vs[ri])))

        buf_meta: list[tuple[str, int, int]] = []
        buf_crops = {m: [] for m in modes}

        def _flush():
            if not buf_meta:
                return
            for mode in modes:
                arr = np.stack(buf_crops[mode], axis=0)
                if mode == "fixed_bg":
                    pf = pix_gpu.forward_crops(arr, batch_size=BATCH_SIZE)
                    for k_idx, (sn, of, ri) in enumerate(buf_meta):
                        res_pix[(side, sn, of)][ri] = pf[k_idx]
                feats = runner.forward_crops(arr, tok_in_t, tok_out_t, batch_size=BATCH_SIZE)["L6"]
                for k_idx, (sn, of, ri) in enumerate(buf_meta):
                    res_dino[(mode, side, sn, of)][ri] = feats[k_idx]
            buf_meta.clear()
            for mode in modes:
                buf_crops[mode].clear()

        for fr in sorted(frame_jobs.keys()):
            gray = raw_cache[(side, fr)]
            m_bin = mask_cache[(side, fr)]
            delta = gray.astype(np.float32) - bg
            delta[m_bin] = 0.0
            fixed_u8 = np.clip((delta / d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)
            mask_u8 = m_bin.astype(np.uint8) * 255

            pad_fixed = cv2.copyMakeBorder(fixed_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
            pad_mask = cv2.copyMakeBorder(mask_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)
            if include_zero_bg:
                valid_g = gray[~m_bin]
                frame_med = int(round(float(np.median(valid_g)))) if len(valid_g) else 64
                pad_gray = cv2.copyMakeBorder(gray, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=frame_med)
            else:
                frame_med = 64
                pad_gray = None

            for sname, off, ri, u_c, v_c in frame_jobs[fr]:
                uc = int(np.clip(u_c, 0, ds.w0 - 1))
                vc = int(np.clip(v_c, 0, ds.h0 - 1))
                c_fixed = pad_fixed[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                c_mask = pad_mask[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                c_fixed[hole_px] = 128
                c_mask[hole_px] = 0

                if off == 0:
                    res_rmf[(side, sname)][ri] = float((c_mask[outside_hole_px] > 0).mean())

                buf_meta.append((sname, off, ri))
                buf_crops["mask_only"].append(c_mask)
                buf_crops["fixed_bg"].append(c_fixed)
                if include_zero_bg and pad_gray is not None:
                    c_gray = pad_gray[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                    unmasked_ring = outside_hole_px & (c_mask == 0)
                    rmed = int(round(float(np.median(c_gray[unmasked_ring])))) if np.any(unmasked_ring) else frame_med
                    c_gray[hole_px | (c_mask > 0)] = rmed
                    buf_crops["zero_bg"].append(c_gray)
                if len(buf_meta) >= 1024:
                    _flush()
        _flush()
        if runner.ext.device.type == "cuda":
            torch.cuda.empty_cache()

    return {"dino": res_dino, "pixel": res_pix, "ring_mask_frac": res_rmf}


def build_design(
    pack: dict,
    kind: str,
    mode: str,
    sides: Sequence[str],
    include_f0: bool,
    lags: Sequence[int],
    split: str,
) -> np.ndarray:
    def _get(off: int) -> np.ndarray:
        parts = []
        for s in sides:
            if kind == "pixel":
                parts.append(pack["pixel"][(s, split, off)].astype(np.float32))
            else:
                parts.append(pack["dino"][(mode, s, split, off)].astype(np.float32))
        return np.hstack(parts)

    f0 = _get(0)
    blocks = [f0] if include_f0 else []
    for lg in lags:
        blocks.append(f0 - _get(lg))
    return np.hstack(blocks)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = SUSTech1123Adapter()
    full_lookup = build_sustech_full_lookup(ds)

    stereo_ref = fit_training_plane_wave(ds.df_tr14)
    du, dv = stereo_ref["dir_u"], stereo_ref["dir_v"]
    s_cand = np.linspace(-260.0, 260.0, 27)
    u_line = -45.0 + s_cand * du
    v_line = 75.0 + s_cand * dv
    xyz_line = ds.c0[None, :] + u_line[:, None] * ds.e1[None, :] + v_line[:, None] * ds.e2[None, :]
    uvL_line = ds.project_left(xyz_line)
    uvR_line = ds.project_right(xyz_line)
    ok = (
        (uvL_line[:, 0] >= 40) & (uvL_line[:, 0] < ds.w0 - 40)
        & (uvL_line[:, 1] >= 40) & (uvL_line[:, 1] < ds.h0 - 40)
        & (uvR_line[:, 0] >= 40) & (uvR_line[:, 0] < ds.w0 - 40)
        & (uvR_line[:, 1] >= 40) & (uvR_line[:, 1] < ds.h0 - 40)
    )
    s_mm = s_cand[ok]
    line_uv = {"L": uvL_line[ok], "R": uvR_line[ok]}
    M_line = len(s_mm)

    still_frs = [f for f in range(-917, -746, 4) if all((f - of) in ds.map_l and (f - of) in ds.map_r for of in OFFSETS)]
    wave_frs = [f for f in range(63, 874, 4) if all((f - of) in ds.map_l and (f - of) in ds.map_r for of in OFFSETS)]
    still_t = (np.asarray(still_frs) + 937) / 50.0
    wave_t = (np.asarray(wave_frs) + 937) / 50.0

    needed_frs = set()
    for df_s, perm in [(ds.df_tr14, None), (ds.df_primary, None), (ds.df_primary, ds.test_wt_perm)]:
        for fr in df_s["frame"].unique():
            bfr = int(perm[int(fr)]) if perm is not None else int(fr)
            for of in OFFSETS:
                needed_frs.add(bfr - of)
    for fr in still_frs + wave_frs:
        for of in OFFSETS:
            needed_frs.add(fr - of)

    print(f"[预载] 缓存 {len(needed_frs)} 对 SUSTech 原片与原生掩膜 (R={RADII_SCHEMEA}, lags={LAGS})...", flush=True)
    raw_cache, mask_cache = preload_sustech_frames(ds, sorted(needed_frs), SUSTECH_1123_MASK)
    bgs = {s: fit_bg_from_cache(raw_cache, mask_cache, s, ds.df_tr14["frame"].unique()) for s in ds.sides}
    print(f"  完成 ({time.time() - t0:.1f}s) | still={len(still_frs)} frs (0.4-3.8s), wave={len(wave_frs)} frs", flush=True)

    extractor = StreamingDinoExtractor()
    runner = CropDinoRunner(extractor, layers=("L6",))

    y_tr = ds.df_tr14["eta_mm"].to_numpy(np.float64)
    y_te = ds.df_primary["eta_mm"].to_numpy(np.float64)
    fr_tr = ds.df_tr14["frame"].to_numpy(int)
    seg_tr = ds.df_tr14["seg_id"].to_numpy(int)
    seg_te = ds.df_primary["seg_id"].to_numpy(int)

    splits = {
        "train": (ds.df_tr14, None),
        "test": (ds.df_primary, None),
        "test_wt": (ds.df_primary, ds.test_wt_perm),
    }

    rows: list[dict] = []
    saved_traces: dict[str, np.ndarray] = {}
    saved_models: dict[str, dict] = {}

    for r_blind in RADII_SCHEMEA:
        t_r = time.time()
        inc_zbg = (r_blind == 56)
        pack = extract_multilag_features(
            ds, raw_cache, mask_cache, bgs, splits, still_frs, wave_frs, line_uv,
            r_blind=r_blind, runner=runner, include_zero_bg=inc_zbg,
        )
        rmf_te = np.mean([pack["ring_mask_frac"][(s, "test")] for s in ds.sides], axis=0)
        low_mask = rmf_te <= float(np.percentile(rmf_te, 25))

        sw_tr = {lg: compute_multilag_swallow(ds.df_tr14, full_lookup, ds.sides, r_blind, lg) for lg in LAGS}
        sw_te = {lg: compute_multilag_swallow(ds.df_primary, full_lookup, ds.sides, r_blind, lg) for lg in LAGS}
        print(f"\n{'=' * 112}\n[方案 A v2 | R_blind = {r_blind:2d} px ({time.time() - t_r:.1f}s)]", flush=True)
        for lg in LAGS:
            print(
                f"  lag={lg:2d} 吞没审计 | Train <R:{sw_tr[lg]['in_hole']:6.1%} (halo:{sw_tr[lg]['safe']:6.1%}, max={sw_tr[lg]['max']:5.1f}) "
                f"| Test <R:{sw_te[lg]['in_hole']:6.1%} (halo:{sw_te[lg]['safe']:6.1%}, max={sw_te[lg]['max']:5.1f})",
                flush=True,
            )
        print("=" * 112, flush=True)

        # (label, kind, mode, sides, inc_f0, lags, solver_kind)
        specs = [
            ("0_MASK_ONLY StrictZeroDC (4,8,12,16)", "dino", "mask_only", ("L", "R"), False, (4, 8, 12, 16), "strict_zero"),
            ("1_Pixel StrictZeroDC (4,8,12,16)", "pixel", "", ("L", "R"), False, (4, 8, 12, 16), "strict_zero"),
            ("2_DINO FixedBG [f0, d4] (GroupCV)", "dino", "fixed_bg", ("L", "R"), True, (4,), "group_cv"),
            ("2_DINO FixedBG StrictZeroDC (4)", "dino", "fixed_bg", ("L", "R"), False, (4,), "strict_zero"),
            ("2_DINO FixedBG StrictZeroDC (4,8)", "dino", "fixed_bg", ("L", "R"), False, (4, 8), "strict_zero"),
            ("2_DINO FixedBG StrictZeroDC (4,8,12)", "dino", "fixed_bg", ("L", "R"), False, (4, 8, 12), "strict_zero"),
            ("2_DINO FixedBG StrictZeroDC (4,8,12,16)", "dino", "fixed_bg", ("L", "R"), False, (4, 8, 12, 16), "strict_zero"),
            ("2_DINO FixedBG StdRidgeZeroDC (4,8,12,16)", "dino", "fixed_bg", ("L", "R"), False, (4, 8, 12, 16), "std_ridge"),
        ]
        if inc_zbg:
            specs.extend([
                ("1_Pixel FixedBG [f0, d4]", "pixel", "", ("L", "R"), True, (4,), "group_cv"),
                ("3_DINO ZeroBG StrictZeroDC (4,8,12,16)", "dino", "zero_bg", ("L", "R"), False, (4, 8, 12, 16), "strict_zero"),
            ])

        for label, kind, mode, sides, inc_f0, lags, solver in specs:
            Xtr = build_design(pack, kind, mode, sides, inc_f0, lags, "train")
            Xte = build_design(pack, kind, mode, sides, inc_f0, lags, "test")
            Xwt = build_design(pack, kind, mode, sides, inc_f0, lags, "test_wt")
            Xst = build_design(pack, kind, mode, sides, inc_f0, lags, "still_line")
            Xwv = build_design(pack, kind, mode, sides, inc_f0, lags, "wave_line")

            if solver == "strict_zero":
                dec = ZeroInterceptRidgeDecoder().fit(Xtr, y_tr, seg_tr)
            elif solver == "group_cv":
                dec = GroupCVRidgeDecoder().fit(Xtr, y_tr, seg_tr)
            else:
                dec = RidgeDecoder().fit(Xtr, y_tr, fr_tr)

            p_te = dec.predict(Xte)
            p_wt = dec.predict(Xwt)
            H_st = dec.predict(Xst).reshape(len(still_frs), M_line)
            H_wv = dec.predict(Xwv).reshape(len(wave_frs), M_line)
            exact_zero_pred = float(dec.predict(np.zeros((1, Xtr.shape[1]), dtype=np.float32))[0])

            m = compute_metrics(p_te, y_te)
            mw = compute_metrics(p_wt, y_te)
            ml = compute_metrics(p_te[low_mask], y_te[low_mask])
            ci = cluster_bootstrap_metrics(y_te, p_te, seg_te, n_boot=2000, seed=2026)
            diag = compute_extended_diagnostics(ds.df_primary, y_te, p_te, ds.sides, ds.w0, ds.h0)
            st_mean = float(H_st.mean())
            st_std = float(np.median(H_st.std(axis=0)))
            st_rmse0 = float(np.sqrt(np.mean(H_st ** 2)))
            wv_std = float(np.median(H_wv.std(axis=0)))
            snr = float(wv_std / max(st_std, 1e-6))
            phys = analyze_hovmoller_physics(H_wv, s_mm / 1000.0, wave_t)
            max_lg = max(lags)

            print(
                f"  R={r_blind:2d} {label:<42s} | Test={m['RMSE']:5.2f} R2={m['R2']:+.3f} "
                f"[{ci['R2_ci_lo']:+.2f},{ci['R2_ci_hi']:+.2f}] WT={mw['R2']:+.2f} "
                f"| Still mean={st_mean:+5.2f} RMSE0={st_rmse0:4.2f} (X=0:{exact_zero_pred:+.2f}) "
                f"| sw_te={sw_te[max_lg]['in_hole']:.0%}",
                flush=True,
            )

            rows.append({
                "r_blind_px": r_blind,
                "method": label,
                "solver": solver,
                "kind": kind, "mode": mode, "sides": "+".join(sides),
                "include_f0": inc_f0, "lags": ",".join(map(str, lags)),
                "max_lag": max_lg,
                "train_maxlag_in_hole": sw_tr[max_lg]["in_hole"],
                "train_maxlag_safe": sw_tr[max_lg]["safe"],
                "test_maxlag_in_hole": sw_te[max_lg]["in_hole"],
                "test_maxlag_safe": sw_te[max_lg]["safe"],
                "RMSE": m["RMSE"], "R2": m["R2"], "r": m["r"], "AmpR": m["AmpR"],
                "R2_ci_lo": ci["R2_ci_lo"], "R2_ci_hi": ci["R2_ci_hi"],
                "RMSE_ci_lo": ci["RMSE_ci_lo"], "RMSE_ci_hi": ci["RMSE_ci_hi"],
                "Low25_RMSE": ml["RMSE"], "Low25_R2": ml["R2"],
                "WT_R2": mw["R2"],
                "pred_at_exact_zero_mm": exact_zero_pred,
                "still_mean_mm": st_mean, "still_node_std_mm": st_std, "still_rmse_to_zero_mm": st_rmse0,
                "wave_node_std_mm": wv_std, "snr_wave_over_still": snr,
                "hov_f_hz": phys["f_vis_hz"], "hov_lambda_m": phys["lambda_vis_m"],
                "hov_phase_r2": phys["phase_line_r2"],
                "best_alpha": dec.info.get("best_alpha"), "val_rmse": dec.info.get("val_rmse"),
                **diag,
            })

            if r_blind == 56 and label == "2_DINO FixedBG [f0, d4] (GroupCV)":
                saved_traces["H_still_R56_f0"] = H_st.astype(np.float32)
                saved_traces["H_wave_R56_f0"] = H_wv.astype(np.float32)
                saved_traces["pred_te_R56_f0"] = p_te.astype(np.float32)
            if label == "2_DINO FixedBG StrictZeroDC (4,8,12,16)":
                saved_traces[f"H_still_R{r_blind}_strict"] = H_st.astype(np.float32)
                saved_traces[f"H_wave_R{r_blind}_strict"] = H_wv.astype(np.float32)
                saved_traces[f"pred_te_R{r_blind}_strict"] = p_te.astype(np.float32)
                st = dec._state
                saved_models[f"R{r_blind}"] = {
                    "r_blind": r_blind,
                    "lags": np.asarray(lags, dtype=np.int32),
                    "w": st["w"].detach().cpu().numpy().astype(np.float32),
                    "rms_safe": st["rms_safe"].detach().cpu().numpy().astype(np.float32),
                    "active": st["active"].detach().cpu().numpy().astype(np.float32),
                    "alpha": float(st["alpha"]),
                }
            if r_blind == 56 and label == "3_DINO ZeroBG StrictZeroDC (4,8,12,16)":
                saved_traces["H_still_R56_zerobg"] = H_st.astype(np.float32)
                saved_traces["pred_te_R56_zerobg"] = p_te.astype(np.float32)

        pd.DataFrame(rows).to_csv(OUT_DIR / "zerodc_multilag_summary.csv", index=False)
        pack.clear()
        gc.collect()
        if runner.ext.device.type == "cuda":
            torch.cuda.empty_cache()

    # Persist R=88 (near-zero-drift) and R=56 StrictZeroDC models for dense evaluation
    model_payload = {
        "bg_L": bgs["L"][0].astype(np.float32),
        "dscale_L": np.float32(bgs["L"][1]),
        "bg_R": bgs["R"][0].astype(np.float32),
        "dscale_R": np.float32(bgs["R"][1]),
    }
    for k_tag, md in saved_models.items():
        model_payload[f"{k_tag}_r_blind"] = np.int32(md["r_blind"])
        model_payload[f"{k_tag}_lags"] = md["lags"]
        model_payload[f"{k_tag}_w"] = md["w"]
        model_payload[f"{k_tag}_rms_safe"] = md["rms_safe"]
        model_payload[f"{k_tag}_active"] = md["active"]
        model_payload[f"{k_tag}_alpha"] = np.float32(md["alpha"])
    np.savez_compressed(OUT_DIR / "locked_model_zerodc.npz", **model_payload)

    np.savez_compressed(
        OUT_DIR / "zerodc_multilag_traces.npz",
        s_mm=s_mm, still_t=still_t, wave_t=wave_t,
        y_te=y_te.astype(np.float32), te_t=ds.df_primary["t_s"].to_numpy(np.float32),
        **saved_traces,
    )
    (OUT_DIR / "zerodc_multilag_meta.json").write_text(
        json.dumps({
            "version": "v2_strict_zero_intercept_and_radius_audit",
            "radii": list(RADII_SCHEMEA),
            "lags": list(LAGS),
            "sustech_halo_px": SUSTECH_HALO_PX,
            "stereo_ref": stereo_ref,
            "elapsed_s": round(time.time() - t0, 1),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\n[完成] 方案 A v2 总耗时 {time.time() - t0:.1f}s -> {OUT_DIR / 'zerodc_multilag_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
