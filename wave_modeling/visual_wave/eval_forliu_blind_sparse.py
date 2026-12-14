"""For Liu B1 same-window nested group-label subsampling.

Unlabelled markers remain in the images. Raw 2D tracks and connected mask
components audit observed support only, not unknown glare or physical accuracy.
"""
from __future__ import annotations

import argparse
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
from sklearn.ensemble import HistGradientBoostingRegressor

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wave_modeling.visual_wave.fold_geometry import GeometryRidge, forliu_folds
from wave_modeling.visual_wave.datasets import (  # noqa: E402
    ForLiuAdapter,
    build_physical_dense_grid,
    make_wrong_time_perm,
)
from wave_modeling.visual_wave.decoders import (  # noqa: E402
    GaussianBlendFusion,
    compute_metrics,
)
from wave_modeling.visual_wave.features import StreamingDinoExtractor  # noqa: E402
from wave_modeling.visual_wave.preprocess import FORLIU_MASK  # noqa: E402
from wave_modeling.visual_wave.blind_hole_core import (  # noqa: E402
    CROP_SZ,
    HALF,
    K_NN,
    CropDinoRunner,
    GPUPixelStatsExtractor,
    build_native_mask,
    extract_crop_offset_oracle_row,
    fit_bg_from_cache,
    make_hole_and_ring_masks,
)

OUT_DIR = PKG_DIR / "outputs" / "blind_hole_study"
R_BLIND = 64
OFFSETS = (0, 4, 8)
SEEDS = (42, 43, 44)
FRACTIONS = (0.05, 0.10, 0.25, 1.0)
BATCH_SIZE = 128


def preload_forliu_b1(ds: ForLiuAdapter, frames: Sequence[int]):
    """Preload unique B1 grayscale frames & native masks into RAM (~600 MB)."""
    raw_cache: dict[tuple[str, int], np.ndarray] = {}
    mask_cache: dict[tuple[str, int], np.ndarray] = {}
    u_frs = sorted({int(f) for f in frames})
    for side in ds.sides:
        for fr in u_frs:
            g = ds.read_raw(side, fr)
            raw_cache[(side, fr)] = g
            mask_cache[(side, fr)] = build_native_mask(g, FORLIU_MASK)
    return raw_cache, mask_cache


def component_extent(mask, center, uv, radius):
    """Connected dilated mask touching a measured center, clipped after a breach."""
    x, y = center
    x0, y0 = max(0, x-radius), max(0, y-radius)
    window = mask[y0:y+radius+1, x0:x+radius+1]
    u, v = int(round(uv[0]))-x0, int(round(uv[1]))-y0
    if not (0 <= u < window.shape[1] and 0 <= v < window.shape[0] and window[v, u]):
        return None
    part = window.astype(np.uint8)
    cv2.floodFill(part, None, (u, v), 2, flags=8)
    dy, dx = np.where(part == 2)
    return float(np.hypot(dx+x0-x, dy+y0-y).max())


def audit_forliu_swallow(ds, df, r_blind, lookup, masks, perm=None):
    """Per-lag and joint three-way counts on the full query denominator."""
    n = len(df)
    dist = np.full((n, len(OFFSETS), 2), np.nan)
    extent = dist.copy()
    frames = df.frame.to_numpy(int)
    tids = df.track_id.to_numpy(int)
    for side_idx, side in enumerate(ds.sides):
        centers = np.clip(np.rint(df[[f"u_{side}", f"v_{side}"]].to_numpy()).astype(int),
                          0, [ds.w0-1, ds.h0-1])
        for i, (tid, frame) in enumerate(zip(tids, frames)):
            for j, off in enumerate(OFFSETS):
                fr = int(perm[frame] if perm is not None else frame) - off
                uv = lookup.get((tid, fr), {}).get(side)
                if uv is None or not np.isfinite(uv).all():
                    continue
                d = float(np.hypot(*(uv - centers[i])))
                dist[i, j, side_idx] = d
                extent[i, j, side_idx] = d if d >= r_blind else component_extent(
                    masks[side, fr], centers[i], uv, r_blind)
    def counts(values):
        breach = (values >= r_blind).any(axis=(1, 2))
        missing = ~breach & ~np.isfinite(values).all(axis=(1, 2))
        return dict(total=n, inside=int((~breach & ~missing).sum()),
                    breach=int(breach.sum()), unknown=int(missing.sum()))
    return {key: {"center": counts(dist[:, idx]), "connected_mask": counts(extent[:, idx])}
            for key, idx in (("lag0", [0]), ("lag4", [1]), ("lag8", [2]),
                             ("two_frames", [0, 1]), ("three_frames", [0, 1, 2]))}


def extract_seed_crops_blind(
    ds: ForLiuAdapter,
    raw_cache: dict[tuple[str, int], np.ndarray],
    mask_cache: dict[tuple[str, int], np.ndarray],
    bgs: dict[str, tuple[np.ndarray, float]],
    query_splits: dict[str, tuple[pd.DataFrame, dict[int, int] | None]],
    runner: CropDinoRunner,
    *,
    paired_only: bool = False,
) -> dict:
    """GPU-accelerated blind-holed (R=64 px) L6+L12 DINO, MaskOnly, Pixel, and 2f Offset_oracle."""
    hole_px, px_regions, tok_in_np, tok_out_np = make_hole_and_ring_masks(R_BLIND)
    outside_hole_px = ~hole_px
    tok_in_t = torch.from_numpy(tok_in_np).to(runner.ext.device)
    tok_out_t = torch.from_numpy(tok_out_np).to(runner.ext.device)
    pix_gpu = GPUPixelStatsExtractor(px_regions, runner.ext.device)
    # The paired repair study uses only actual-time masked delta crops t, t-4.
    offsets = OFFSETS[:2] if paired_only else OFFSETS

    evaluated = 0
    requested = 0
    C = runner.ext.embed_dim
    res_dino: dict[tuple[str, str, str, int], dict[str, np.ndarray]] = {}
    res_pix: dict[tuple[str, str, int], np.ndarray] = {}
    res_off: dict[tuple[str, str, int], np.ndarray] = {}
    res_rmf: dict[tuple[str, str], np.ndarray] = {}

    for side in ds.sides:
        for sname, (df_s, _) in query_splits.items():
            n = len(df_s)
            res_rmf[(side, sname)] = np.zeros(n, dtype=np.float32)
            for off in offsets:
                res_pix[(side, sname, off)] = np.empty((n, 30), dtype=np.float32)
                if not paired_only and off in (0, 4):
                    res_off[(side, sname, off)] = np.full((n, 3 * K_NN + 2), 1e4, dtype=np.float64)
                    res_dino[("mask_only", side, sname, off)] = {
                        lay: np.empty((n, 2 * C), dtype=np.float16) for lay in runner.layers
                    }
                res_dino[("masked_delta", side, sname, off)] = {
                    lay: np.empty((n, 2 * C), dtype=np.float16) for lay in runner.layers
                }

    for side in ds.sides:
        bg, d_scale = bgs[side]
        frame_jobs: dict[int, list[tuple[str, int, int, float, float]]] = {}
        for sname, (df_s, perm) in query_splits.items():
            frs = df_s["frame"].to_numpy(int)
            us = df_s[f"u_{side}"].to_numpy(np.float64)
            vs = df_s[f"v_{side}"].to_numpy(np.float64)
            for ri in range(len(df_s)):
                bfr = int(perm[frs[ri]]) if perm is not None else int(frs[ri])
                for off in offsets:
                    frame_jobs.setdefault(bfr - off, []).append((sname, off, ri, float(us[ri]), float(vs[ri])))

        buf_meta_md: list[list[tuple[str, int, int]]] = []
        buf_crops_md: list[np.ndarray] = []
        buf_meta_mk: list[list[tuple[str, int, int]]] = []
        buf_crops_mk: list[np.ndarray] = []

        def _flush_mode(mode: str, meta_list: list, crop_list: list):
            nonlocal evaluated, requested
            if not meta_list:
                return
            evaluated += len(meta_list)
            requested += sum(map(len, meta_list))
            arr = np.stack(crop_list, axis=0)
            if mode == "masked_delta":
                pf = pix_gpu.forward_crops(arr, batch_size=BATCH_SIZE)
                for stats, jobs in zip(pf, meta_list, strict=True):
                    for sn, of, ri in jobs:
                        res_pix[(side, sn, of)][ri] = stats
            feats = runner.forward_crops(arr, tok_in_t, tok_out_t, batch_size=BATCH_SIZE)
            for k_idx, jobs in enumerate(meta_list):
                for sn, of, ri in jobs:
                    for lay in runner.layers:
                        res_dino[(mode, side, sn, of)][lay][ri] = feats[lay][k_idx]
            meta_list.clear()
            crop_list.clear()

        for j, fr in enumerate(sorted(frame_jobs.keys())):
            if j and j % 50 == 0:
                print(f"  {side} {j}/{len(frame_jobs)} frames, evaluated {evaluated}/{requested} crops", flush=True)
            gray = raw_cache[(side, fr)]
            m_bin = mask_cache[(side, fr)]
            delta = gray.astype(np.float32) - bg
            delta[m_bin] = 0.0
            masked_u8 = np.clip((delta / d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)
            mask_u8 = m_bin.astype(np.uint8) * 255

            pad_masked = cv2.copyMakeBorder(masked_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
            pad_mask = cv2.copyMakeBorder(mask_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)

            # Within one side and actual image, rounded centers uniquely
            # identify the padded crops. Preserve subpixel oracle inputs.
            by_center = {}
            for sname, off, ri, u_raw, v_raw in frame_jobs[fr]:
                uc = int(np.clip(round(u_raw), 0, ds.w0 - 1))
                vc = int(np.clip(round(v_raw), 0, ds.h0 - 1))
                by_center.setdefault((uc, vc), []).append((sname, off, ri, u_raw, v_raw))
            for (uc, vc), jobs in by_center.items():
                c_masked = pad_masked[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                c_mask = pad_mask[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                c_masked[hole_px] = 128
                c_mask[hole_px] = 0
                mask_jobs = []
                for sname, off, ri, u_raw, v_raw in jobs:
                    if not paired_only and off in (0, 4):
                        mask_jobs.append((sname, off, ri))
                        res_off[(side, sname, off)][ri] = extract_crop_offset_oracle_row(
                            c_mask, u_raw, v_raw, ds.w0, ds.h0, k_nn=K_NN
                        )
                    if off == 0:
                        res_rmf[(side, sname)][ri] = float((c_mask[outside_hole_px] > 0).mean())
                buf_meta_md.append([job[:3] for job in jobs])
                buf_crops_md.append(c_masked)
                if len(buf_meta_md) >= 1024:
                    _flush_mode("masked_delta", buf_meta_md, buf_crops_md)
                if mask_jobs:
                    buf_meta_mk.append(mask_jobs)
                    buf_crops_mk.append(c_mask)
                    if len(buf_meta_mk) >= 1024:
                        _flush_mode("mask_only", buf_meta_mk, buf_crops_mk)

        _flush_mode("masked_delta", buf_meta_md, buf_crops_md)
        _flush_mode("mask_only", buf_meta_mk, buf_crops_mk)
        if runner.ext.device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"  DINO crops requested={requested}, evaluated={evaluated}", flush=True)
    return {"crops": dict(requested=requested, evaluated=evaluated), "dino": res_dino, "pixel": res_pix, "offset_oracle": res_off, "ring_mask_frac": res_rmf}


def build_feat(pack: dict, kind: str, mode: str, sides: Sequence[str], layers: Sequence[str],
               inc_f0: bool, lags: Sequence[int], sname: str) -> np.ndarray:
    def _one(off: int) -> np.ndarray:
        parts = []
        for s in sides:
            if kind == "pixel":
                parts.append(pack["pixel"][(s, sname, off)].astype(np.float32))
            else:
                for lay in layers:
                    parts.append(pack["dino"][(mode, s, sname, off)][lay].astype(np.float32))
        return np.hstack(parts)

    f0 = _one(0)
    blocks = [f0] if inc_f0 else []
    for lg in lags:
        blocks.append(f0 - _one(lg))
    return np.hstack(blocks)


def render_demo_frame_5pct(
    ds: ForLiuAdapter,
    raw_cache: dict[tuple[str, int], np.ndarray],
    mask_cache: dict[tuple[str, int], np.ndarray],
    bgs: dict[str, tuple[np.ndarray, float]],
    setting,
    decoder: GeometryRidge,
    runner: CropDinoRunner,
) -> None:
    """Compute one 5%-label-sparse representative frame in strict unified local-plane eta_dyn coords."""
    df_tr = setting.train
    df_te = setting.test
    tr_cnt = df_tr.groupby("frame").size()
    te_agg = df_te.groupby("frame").agg(n=("eta_dyn", "count"), amp=("eta_dyn", lambda s: float(np.std(s))))
    cand = te_agg.join(tr_cnt.rename("n_tr"), how="inner")
    cand = cand[(cand["n_tr"] >= 2) & (cand["n_tr"] <= 5) & (cand["n"] >= 15)]
    rep_fr = int((cand["amp"] + 0.5 * cand["n"]).idxmax()) if len(cand) else int(df_te["frame"].iloc[0])

    u_all = np.concatenate([df_tr["u_mm"].to_numpy(), df_te["u_mm"].to_numpy()])
    v_all = np.concatenate([df_tr["v_mm"].to_numpy(), df_te["v_mm"].to_numpy()])
    u_lo, u_hi = float(np.percentile(u_all, 2)), float(np.percentile(u_all, 98))
    v_lo, v_hi = float(np.percentile(v_all, 2)), float(np.percentile(v_all, 98))

    grid_spec = build_physical_dense_grid(
        setting.center, setting.e1, setting.e2,
        u_bounds=(u_lo, u_hi), v_bounds=(v_lo, v_hi), step_mm=45.0,
        project_fns={"L": ds.project_left, "R": ds.project_right},
        sides=("L", "R"), w0=ds.w0, h0=ds.h0, sx=1.0, sy=1.0, nw=ds.w0, nh=ds.h0, margin_px=30,
    )
    xyz_g = (
        setting.center[None, :]
        + grid_spec.xy_valid_mm[:, 0:1] * setting.e1[None, :]
        + grid_spec.xy_valid_mm[:, 1:2] * setting.e2[None, :]
    )
    uv_g = {"L": ds.project_left(xyz_g), "R": ds.project_right(xyz_g)}
    M = len(xyz_g)
    hole_px, _, tok_in_np, tok_out_np = make_hole_and_ring_masks(R_BLIND)
    tok_in_t = torch.from_numpy(tok_in_np).to(runner.ext.device)
    tok_out_t = torch.from_numpy(tok_out_np).to(runner.ext.device)

    feats = {}
    for side in ("L", "R"):
        bg, d_scale = bgs[side]
        us = np.clip(np.round(uv_g[side][:, 0]).astype(int), 0, ds.w0 - 1)
        vs = np.clip(np.round(uv_g[side][:, 1]).astype(int), 0, ds.h0 - 1)
        for off in (0, 4):
            fr = rep_fr - off
            gray = raw_cache[(side, fr)]
            m_bin = mask_cache[(side, fr)]
            delta = gray.astype(np.float32) - bg
            delta[m_bin] = 0.0
            u8 = np.clip((delta / d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)
            pad = cv2.copyMakeBorder(u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
            crops = np.empty((M, CROP_SZ, CROP_SZ), dtype=np.uint8)
            for j in range(M):
                crops[j] = pad[vs[j]:vs[j] + CROP_SZ, us[j]:us[j] + CROP_SZ]
            crops[:, hole_px] = 128
            out = runner.forward_crops(crops, tok_in_t, tok_out_t, batch_size=BATCH_SIZE)
            feats[(side, off)] = np.hstack([out["L6"].astype(np.float32), out["L12"].astype(np.float32)])

    f0 = np.hstack([feats[("L", 0)], feats[("R", 0)]])
    f4 = np.hstack([feats[("L", 4)], feats[("R", 4)]])
    pred_vis = decoder.predict(np.hstack([f0, f0 - f4]))

    tr_f = df_tr[df_tr["frame"] == rep_fr]
    te_f = df_te[df_te["frame"] == rep_fr]
    gblend = GaussianBlendFusion(sigma_mm=250.0)
    gb_grid, del_grid, ih_grid = gblend.fuse_frame(
        tr_f[["u_mm", "v_mm"]].to_numpy(), tr_f["eta_dyn"].to_numpy(),
        grid_spec.xy_valid_mm, pred_vis,
    )

    def _to2d(vals):
        arr = np.full(grid_spec.valid_mask_2d.shape, np.nan, dtype=np.float64)
        arr[grid_spec.valid_mask_2d] = vals
        return arr

    del_inhull = del_grid.copy()
    del_inhull[~ih_grid] = np.nan
    tilt_deg = float(np.degrees(np.arccos(np.clip(np.dot(setting.normal, setting.score_normal), -1.0, 1.0))))

    # Strictly unified local-plane eta_dyn coordinates for fields, anchors, and held-out GT markers!
    np.savez_compressed(
        OUT_DIR / "forliu_blind_sparse_demo.npz",
        rep_fr=np.int32(rep_fr),
        plane_tilt_deg=np.float32(tilt_deg),
        u_axis_mm=grid_spec.u_axis_mm,
        v_axis_mm=grid_spec.v_axis_mm,
        field_del_inhull=_to2d(del_inhull),
        field_del_nn=_to2d(del_grid),
        field_blind_dino=_to2d(pred_vis),
        field_gblend=_to2d(gb_grid),
        tr_u=tr_f["u_mm"].to_numpy(), tr_v=tr_f["v_mm"].to_numpy(), tr_z=tr_f["eta_dyn"].to_numpy(),
        te_u=te_f["u_mm"].to_numpy(), te_v=te_f["v_mm"].to_numpy(), te_z=te_f["eta_dyn"].to_numpy(),
    )
    print(f"  [Demo 5% 稠密波面 (统一局部平面 eta_dyn, 倾角差 {tilt_deg:.2f}°)] fr={rep_fr}, anchors={len(tr_f)}, GT={len(te_f)}", flush=True)


def main():
    t0 = time.time()
    global OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    OUT_DIR = parser.parse_args().output_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if any(OUT_DIR.glob("forliu_blind_sparse*")):
        parser.error("Choose a fresh output directory for this experiment.")
    ds = ForLiuAdapter(sparse_only=True)

    needed_frs = sorted({fr - off for fr in ds.b1_frs for off in OFFSETS if fr - off >= 0})
    print(f"[预载] 缓存 {len(needed_frs)} 对 For Liu B1 原片与原生掩膜 (R_blind={R_BLIND} px, v5 每段至少两次观测)...", flush=True)
    raw_cache, mask_cache = preload_forliu_b1(ds, needed_frs)
    bgs = {s: fit_bg_from_cache(raw_cache, mask_cache, s, ds.b1_frs) for s in ds.sides}
    print(f"  完成 ({time.time() - t0:.1f}s) | BG d_scale L={bgs['L'][1]:.2f}, R={bgs['R'][1]:.2f}", flush=True)

    extractor = StreamingDinoExtractor()
    runner = CropDinoRunner(extractor, layers=("L6", "L12"))
    gblend = GaussianBlendFusion(sigma_mm=250.0)

    seed_records: list[dict] = []
    swallow_audit = []
    fold_audit = []
    lookup = ds.raw_track_lookup()

    for seed in SEEDS:
        ts = time.time()
        settings = ds.sparse_splits(seed, fractions=FRACTIONS)
        shared_frames = set.intersection(*(set(s.train.frame.unique()) for s in settings))
        wt_perm = make_wrong_time_perm(np.array(ds.b1_frs, dtype=int), min_shift=150, seed=100 + seed)
        for setting in settings:
            if setting.train.group_id.nunique() < 5:
                raise ValueError("ForLiu requires five distinct training groups for inner CV.")
            supported = setting.test.frame.isin(shared_frames)
            record = dict(seed=seed, fraction=setting.fraction, **setting.counts(),
                          common=int(supported.sum()), test=len(setting.test),
                          common_frames=setting.test.loc[supported, "frame"].nunique(),
                          train_groups=sorted(set(setting.train.group_id)),
                          test_groups=sorted(set(setting.test.group_id)),
                          center=setting.center.tolist(), normal=setting.normal.tolist(),
                          score_normal=setting.score_normal.tolist())
            for split, frame, perm in (("test_audit", setting.test, None),
                                       ("common_audit", setting.test[supported], None),
                                       ("wrong_time_audit", setting.test, wt_perm),
                                       ("train_audit", setting.train, None)):
                record[split] = audit_forliu_swallow(ds, frame, R_BLIND, lookup, mask_cache, perm)
            swallow_audit.append(record)
            print(f"  {seed} {setting.fraction:g} raw 2D t,t-4,t-8: {record['test_audit']['three_frames']}", flush=True)

        cv = [forliu_folds(ds, setting, str(i)) for i, setting in enumerate(settings)]
        query_splits = {f.key: (f.rows, None) for folds in cv for f in folds}
        for i, setting in enumerate(settings):
            query_splits[f"{i}_train"] = (setting.train.reset_index(drop=True), None)
            query_splits[f"{i}_test"] = (setting.test.reset_index(drop=True), None)
            query_splits[f"{i}_test_wt"] = (setting.test.reset_index(drop=True), wt_perm)

        print(f"\n{'=' * 92}\n[Seed {seed}] 提取 4 档独立平面盲洞特征 + Wrong-Time (R={R_BLIND} px)...", flush=True)
        pack = extract_seed_crops_blind(ds, raw_cache, mask_cache, bgs, query_splits, runner)
        print(f"  Seed {seed} 特征提取完成 ({time.time() - ts:.1f}s)", flush=True)

        for i, setting in enumerate(settings):
            frac = setting.fraction
            df_tr = setting.train.reset_index(drop=True)
            df_te = setting.test.reset_index(drop=True)
            y_tr = df_tr["eta_dyn"].to_numpy(np.float64)
            y_te = df_te["score_truth"].to_numpy(np.float64)

            models = {}
            fold_audit.append(dict(seed=seed, fraction=frac, folds=[f.audit() for f in cv[i]],
                                   models=models, seed_crops=pack["crops"]))

            def oracle(split, linear=True):
                x = np.hstack([pack["offset_oracle"][(s, split, of)] for s in ds.sides for of in (0, 4)])
                return np.where(x > 500., 0., x) if linear else x

            ridge = GeometryRidge().fit(oracle(f"{i}_train"), y_tr, cv[i], lambda f: oracle(f.key))
            models["oracle"] = ridge.info
            gbdt = HistGradientBoostingRegressor(
                max_iter=80, learning_rate=.05, max_leaf_nodes=7, l2_regularization=20.,
                random_state=0, early_stopping=False,
            ).fit(oracle(f"{i}_train", False), y_tr)
            eval_keys = (f"{i}_test", f"{i}_test_wt")
            fair_offs = {
                "1a_Offset_oracle_2f_Ridge": tuple(ridge.predict(oracle(k)) for k in eval_keys),
                "1b_Offset_oracle_2f_RegGBDT": tuple(gbdt.predict(oracle(k, False)) for k in eval_keys),
            }

            def _fit_pred(kind, mode, layers, inc_f0, lags):
                Xtr = build_feat(pack, kind, mode, ds.sides, layers, inc_f0, lags, f"{i}_train")
                Xte = build_feat(pack, kind, mode, ds.sides, layers, inc_f0, lags, f"{i}_test")
                Xwt = build_feat(pack, kind, mode, ds.sides, layers, inc_f0, lags, f"{i}_test_wt")
                dec = GeometryRidge().fit(
                    Xtr, y_tr, cv[i],
                    lambda f: build_feat(pack, kind, mode, ds.sides, layers, inc_f0, lags, f.key),
                )
                models[str((kind, mode, layers, inc_f0, lags))] = dec.info
                return dec.predict(Xte), dec.predict(Xwt), dec

            p_msk, p_msk_wt, _ = _fit_pred("dino", "mask_only", ("L6", "L12"), True, (4,))
            p_pix, p_pix_wt, _ = _fit_pred("pixel", "", (), True, (4,))
            p_d1f, p_d1f_wt, _ = _fit_pred("dino", "masked_delta", ("L6",), True, ())
            p_dl6, p_dl6_wt, _ = _fit_pred("dino", "masked_delta", ("L6",), True, (4,))
            p_d2c, p_d2c_wt, dec_main = _fit_pred("dino", "masked_delta", ("L6", "L12"), True, (4,))
            p_zdc, p_zdc_wt, _ = _fit_pred("dino", "masked_delta", ("L6", "L12"), False, (4, 8))

            # Spatial anchor fusion: Delaunay, Anchor+Pixel_Delta, Anchor+BlindDINO (+ matched Wrong-Time visual prior controls)
            pred_del = np.zeros(len(df_te), dtype=np.float64)
            pred_gb_pix = np.zeros(len(df_te), dtype=np.float64)
            pred_gb_pix_wt = np.zeros(len(df_te), dtype=np.float64)
            pred_gb_dino = np.zeros(len(df_te), dtype=np.float64)
            pred_gb_dino_wt = np.zeros(len(df_te), dtype=np.float64)
            in_hull = np.zeros(len(df_te), dtype=bool)
            for fr, gte in df_te.groupby("frame"):
                idx_te = gte.index.to_numpy()
                tr_m = df_tr["frame"].to_numpy() == fr
                tr_xy = df_tr.loc[tr_m, ["u_mm", "v_mm"]].to_numpy()
                tr_z = y_tr[tr_m]
                q_xy = gte[["u_mm", "v_mm"]].to_numpy()
                gb_d, dfb, ih = gblend.fuse_frame(tr_xy, tr_z, q_xy, p_d2c[idx_te])
                gb_d_wt, _, _ = gblend.fuse_frame(tr_xy, tr_z, q_xy, p_d2c_wt[idx_te])
                gb_p, _, _ = gblend.fuse_frame(tr_xy, tr_z, q_xy, p_pix[idx_te])
                gb_p_wt, _, _ = gblend.fuse_frame(tr_xy, tr_z, q_xy, p_pix_wt[idx_te])
                pred_del[idx_te] = dfb
                pred_gb_pix[idx_te] = gb_p
                pred_gb_pix_wt[idx_te] = gb_p_wt
                pred_gb_dino[idx_te] = gb_d
                pred_gb_dino_wt[idx_te] = gb_d_wt
                in_hull[idx_te] = ih

            if seed == 42 and abs(frac - 0.05) < 1e-6:
                render_demo_frame_5pct(ds, raw_cache, mask_cache, bgs, setting, dec_main, runner)

            supported = df_te["frame"].isin(shared_frames).to_numpy()
            in_hull &= supported
            out_hull = supported & ~in_hull
            avg_a = len(df_tr) / len(ds.b1_frs)
            rmf_med = float(np.median(np.mean([pack["ring_mask_frac"][(s, f"{i}_test")] for s in ds.sides], axis=0)))

            print(
                f"  -- Seed {seed} | {frac*100:4.0f}% ({setting.selected_groups:3d} groups, anchors/fr={avg_a:4.1f}, "
                f"in-hull={in_hull[supported].mean()*100:4.1f}%, ring_mask={rmf_med:.1%}) --",
                flush=True,
            )
            eval_list = [
                ("0_Delaunay (+NN out-hull)", pred_del, None),
                ("1a_Offset_oracle_2f_Ridge (R=64)", fair_offs["1a_Offset_oracle_2f_Ridge"][0], fair_offs["1a_Offset_oracle_2f_Ridge"][1]),
                ("1b_Offset_oracle_2f_RegGBDT (R=64)", fair_offs["1b_Offset_oracle_2f_RegGBDT"][0], fair_offs["1b_Offset_oracle_2f_RegGBDT"][1]),
                ("2_MASK_ONLY L6+12 (R=64, 2f)", p_msk, p_msk_wt),
                ("3_Pixel_Delta (R=64, 2f)", p_pix, p_pix_wt),
                ("4a_BlindDINO L6 (R=64, 1f)", p_d1f, p_d1f_wt),
                ("4b_BlindDINO L6 (R=64, 2f)", p_dl6, p_dl6_wt),
                ("4c_BlindDINO L6+12 (R=64, 2f)", p_d2c, p_d2c_wt),
                ("4d_BlindDINO ZeroDC (R=64, 4&8)", p_zdc, p_zdc_wt),
                ("5a_GaussianBlend (Anchor+Pixel)", pred_gb_pix, pred_gb_pix_wt),
                ("5b_GaussianBlend (Anchor+BlindDINO)", pred_gb_dino, pred_gb_dino_wt),
            ]
            predictions = dict(frame=df_te.frame.to_numpy(), track_id=df_te.track_id.to_numpy(),
                               n_center=df_te.n_center.to_numpy(),
                               group_id=df_te.group_id.to_numpy(), score_truth=y_te,
                               supported=supported, in_hull=in_hull)
            for ml, raw_pp, raw_wt in eval_list:
                pp = setting.score_predictions(raw_pp, df_te)
                predictions[ml] = pp
                ma = compute_metrics(pp[supported], y_te[supported])
                ok = np.isfinite(pp)
                full = compute_metrics(pp, y_te) if ok.all() else {"RMSE": np.nan, "R2": np.nan}
                mi = compute_metrics(pp[in_hull], y_te[in_hull]) if in_hull.sum() > 10 else {"RMSE": np.nan, "R2": np.nan}
                mo = compute_metrics(pp[out_hull], y_te[out_hull]) if out_hull.sum() > 10 else {"RMSE": np.nan, "R2": np.nan}
                if raw_wt is not None:
                    pwt = setting.score_predictions(raw_wt, df_te)
                    predictions["WT_" + ml] = pwt
                    mwt = compute_metrics(pwt[supported], y_te[supported])
                    mwt_out = compute_metrics(pwt[out_hull], y_te[out_hull]) if out_hull.sum() > 10 else {"RMSE": np.nan, "R2": np.nan}
                else:
                    mwt = {"RMSE": np.nan, "R2": np.nan}
                    mwt_out = {"RMSE": np.nan, "R2": np.nan}

                # Frame-mean vs within-frame spatial residual R2 on supported test points
                dtmp = pd.DataFrame({"frame": df_te["frame"][supported], "y": y_te[supported], "p": pp[supported]})
                fm = dtmp.groupby("frame")[["y", "p"]].mean()
                m_fm = compute_metrics(fm["p"], fm["y"])
                ys = dtmp["y"] - dtmp.groupby("frame")["y"].transform("mean")
                ps = dtmp["p"] - dtmp.groupby("frame")["p"].transform("mean")
                m_sp = compute_metrics(ps, ys)

                wt_str = f"WT={mwt['R2']:+.2f}" if np.isfinite(mwt["R2"]) else "WT=  n/a"
                print(
                    f"     {ml:<36s} Common={ma['RMSE']:5.2f} (R2={ma['R2']:+.3f}) | "
                    f"Out={mo['RMSE']:5.2f} | SpR2={m_sp['R2']:+.3f} | {wt_str}",
                    flush=True,
                )
                seed_records.append({
                    "seed": seed,
                    "sparsity_pct": frac * 100.0,
                    "r_blind_px": R_BLIND,
                    **setting.counts(),
                    "n_common_frames": df_te.loc[supported, "frame"].nunique(),
                    "n_predicted": int(ok.sum()),
                    "n_in_hull_common": int(in_hull.sum()), "n_out_hull_common": int(out_hull.sum()),
                    "avg_anchors_per_frame": float(avg_a),
                    "in_hull_pct": float(in_hull[supported].mean() * 100.0),
                    "ring_mask_med": rmf_med,
                    "method": ml,
                    "n_test": len(y_te),
                    "n_common": int(supported.sum()),
                    "Common_RMSE": ma["RMSE"], "Common_R2": ma["R2"], "Common_AmpR": ma["AmpR"],
                    "WT_RMSE": mwt["RMSE"], "WT_R2": mwt["R2"],
                    "OutHull_WT_RMSE": mwt_out["RMSE"], "OutHull_WT_R2": mwt_out["R2"],
                    "FrameMean_R2": m_fm["R2"], "WithinFrame_Spatial_R2": m_sp["R2"],
                    "FullCohort_RMSE": full["RMSE"], "FullCohort_R2": full["R2"],
                    "InHull_RMSE": mi["RMSE"], "InHull_R2": mi["R2"],
                    "OutHull_RMSE": mo["RMSE"], "OutHull_R2": mo["R2"],
                })

            np.savez_compressed(OUT_DIR / f"forliu_blind_sparse_predictions_{seed}_{round(frac*100)}.npz",
                                **predictions)
        pd.DataFrame(seed_records).to_csv(OUT_DIR / "forliu_blind_sparse_by_seed.csv", index=False)
        pack.clear()
        gc.collect()
        if runner.ext.device.type == "cuda":
            print(f"  Peak reserved GPU memory {torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
            torch.cuda.empty_cache()

    df_seed = pd.DataFrame(seed_records)
    method_order = [
        "0_Delaunay (+NN out-hull)",
        "1a_Offset_oracle_2f_Ridge (R=64)",
        "1b_Offset_oracle_2f_RegGBDT (R=64)",
        "2_MASK_ONLY L6+12 (R=64, 2f)",
        "3_Pixel_Delta (R=64, 2f)",
        "4a_BlindDINO L6 (R=64, 1f)",
        "4b_BlindDINO L6 (R=64, 2f)",
        "4c_BlindDINO L6+12 (R=64, 2f)",
        "4d_BlindDINO ZeroDC (R=64, 4&8)",
        "5a_GaussianBlend (Anchor+Pixel)",
        "5b_GaussianBlend (Anchor+BlindDINO)",
    ]
    summary_rows = []
    print(f"\n{'=' * 104}\n[方案 B v5 3-Seed 汇总] For Liu B1 标签抽稀边界测试 (R_blind={R_BLIND} px, 全场未标注粒子仍在场)\n{'=' * 104}", flush=True)
    for sp in [5.0, 10.0, 25.0, 100.0]:
        print(f"  === Label Sparsity {sp:.0f}% ===", flush=True)
        pix_ref = df_seed[(df_seed["sparsity_pct"] == sp) & (df_seed["method"] == "3_Pixel_Delta (R=64, 2f)")].set_index("seed")
        for ml in method_order:
            sub = df_seed[(df_seed["sparsity_pct"] == sp) & (df_seed["method"] == ml)].sort_values("seed")
            n_val_common = int(sub["Common_RMSE"].notna().sum())
            n_val_full = int(sub["FullCohort_RMSE"].notna().sum())
            n_val_in = int(sub["InHull_RMSE"].notna().sum())
            n_val_out = int(sub["OutHull_RMSE"].notna().sum())
            n_val_wt = int(sub["WT_R2"].notna().sum())

            # Paired comparison on exact shared valid seeds against 3_Pixel_Delta
            joined = sub.set_index("seed")[["Common_RMSE"]].join(
                pix_ref[["Common_RMSE"]].rename(columns={"Common_RMSE": "pix_rmse"}), how="inner"
            ).dropna()
            paired_drmse_vs_pix = float((joined["pix_rmse"] - joined["Common_RMSE"]).mean()) if len(joined) else float("nan")

            row = {
                "sparsity_pct": sp,
                "r_blind_px": R_BLIND,
                "n_seeds_run": len(sub),
                "n_valid_common": n_val_common,
                "n_valid_full_cohort": n_val_full,
                "n_valid_inhull": n_val_in,
                "n_valid_outhull": n_val_out,
                "n_valid_wt": n_val_wt,
                "selected_groups": int(sub["selected_groups"].iloc[0]),
                "pool_groups": int(sub["pool_groups"].iloc[0]),
                "realized_pct": float(sub["realized_pct"].mean()),
                **{col + "_total": int(sub[col].sum()) for col in (
                    "n_test", "n_common", "n_train_groups", "n_train_tracks", "n_train_anchors",
                    "n_predicted", "n_in_hull_common", "n_out_hull_common")},
                "avg_anchors_per_frame": float(sub["avg_anchors_per_frame"].mean()),
                "in_hull_pct": float(sub["in_hull_pct"].mean()),
                "ring_mask_med": float(sub["ring_mask_med"].mean()),
                "method": ml,
                "Common_RMSE": float(sub["Common_RMSE"].mean()),
                "Common_RMSE_std": float(sub["Common_RMSE"].std(ddof=1)) if n_val_common >= 2 else float("nan"),
                "Common_R2": float(sub["Common_R2"].mean()),
                "paired_Common_dRMSE_vs_Pixel": paired_drmse_vs_pix,
                "WT_RMSE": float(sub["WT_RMSE"].mean()) if n_val_wt > 0 else float("nan"),
                "WT_R2": float(sub["WT_R2"].mean()) if n_val_wt > 0 else float("nan"),
                "OutHull_WT_RMSE": float(sub["OutHull_WT_RMSE"].mean()) if sub["OutHull_WT_RMSE"].notna().any() else float("nan"),
                "OutHull_WT_R2": float(sub["OutHull_WT_R2"].mean()) if sub["OutHull_WT_R2"].notna().any() else float("nan"),
                "FrameMean_R2": float(sub["FrameMean_R2"].mean()),
                "WithinFrame_Spatial_R2": float(sub["WithinFrame_Spatial_R2"].mean()),
                "FullCohort_RMSE": float(sub["FullCohort_RMSE"].mean()) if n_val_full == len(sub) else float("nan"),
                "FullCohort_RMSE_partial": float(sub["FullCohort_RMSE"].mean()) if n_val_full > 0 else float("nan"),
                "InHull_RMSE": float(sub["InHull_RMSE"].mean()),
                "InHull_RMSE_std": float(sub["InHull_RMSE"].std(ddof=1)) if n_val_in >= 2 else float("nan"),
                "OutHull_RMSE": float(sub["OutHull_RMSE"].mean()),
                "OutHull_RMSE_std": float(sub["OutHull_RMSE"].std(ddof=1)) if n_val_out >= 2 else float("nan"),
                "OutHull_R2": float(sub["OutHull_R2"].mean()),
            }
            summary_rows.append(row)
            wt_s = f"WT={row['WT_R2']:+.2f}(OutWT={row['OutHull_WT_RMSE']:4.1f})" if np.isfinite(row["WT_R2"]) else "WT= n/a"
            print(
                f"    {ml:<36s} Common({n_val_common}s)={row['Common_RMSE']:5.2f}±{row['Common_RMSE_std']:.2f} "
                f"(R2={row['Common_R2']:+.3f}) | Out={row['OutHull_RMSE']:5.2f} | Full({n_val_full}s)={row['FullCohort_RMSE_partial']:5.2f} | {wt_s}",
                flush=True,
            )

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "forliu_blind_sparse_summary.csv", index=False)
    (OUT_DIR / "forliu_blind_sparse_meta.json").write_text(
        json.dumps({
            "version": "v5_min_two",
            "min_center_observations": 2,
            "crop_batch_size": BATCH_SIZE,
            "inner_validation": "5-fold known groups, training-only plane, projected queries and local heights.",
            "background": "Shared unlabelled B1 images (same-window interpolation).",
            "fold_audit": fold_audit,
            "r_blind": R_BLIND,
            "seeds": list(SEEDS),
            "fractions": list(FRACTIONS),
            "swallow_audit": swallow_audit,
            "audit_scope": "Raw 2D centers and touching connected dilated masks. Unknown glare is not certified.",
            "elapsed_s": round(time.time() - t0, 1),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\n[完成] 方案 B v5 总耗时 {time.time() - t0:.1f}s -> {OUT_DIR / 'forliu_blind_sparse_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
