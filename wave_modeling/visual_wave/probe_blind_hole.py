"""Blind-hole local-crop probe. Hole geometry alone cannot certify marker exclusion.

SUSTech uses raw 2D observations and observed component footprints, For Liu
uses raw tracks and connected native masks, SJTU reports reprojected centers.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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

from wave_modeling.visual_wave.blind_hole_core import (  # noqa: E402
    CROP_SZ,
    GRID_N,
    HALF,
    K_NN,
    PATCH,
    CropDinoRunner,
    GPUPixelStatsExtractor,
    GroupCVRidgeDecoder,
    attach_sustech_footprints,
    audit_sustech_raw2d_multiframe,
    build_native_mask,
    build_sjtu_full_lookup_and_ids,
    cluster_bootstrap_metrics,
    compute_extended_diagnostics,
    compute_swallow_stats,
    extract_crop_offset_oracle_row,
    extract_pixel_crop_feats,
    fit_bg_from_cache,
    fit_eval_fair_offset_oracles,
    fit_native_bg,
    load_sustech_raw2d_and_clusters,
    make_hole_and_ring_masks,
    map_sustech_clusters,
    paired_cluster_bootstrap,
)
from wave_modeling.visual_wave.datasets import (  # noqa: E402
    DEFAULT_SJTU_PKL,
    ForLiuAdapter,
    SJTURegularAdapter,
    SUSTech1123Adapter,
    make_wrong_time_perm,
)
from wave_modeling.visual_wave.decoders import compute_metrics  # noqa: E402
from wave_modeling.visual_wave.features import DEFAULT_DINO_PATH, StreamingDinoExtractor  # noqa: E402
from wave_modeling.visual_wave.preprocess import (  # noqa: E402
    FORLIU_MASK,
    SJTU_RIGHT_MASK,
    SUSTECH_1123_MASK,
    MaskConfig,
)

__all__ = [
    "CROP_SZ",
    "HALF",
    "PATCH",
    "GRID_N",
    "K_NN",
    "CropDinoRunner",
    "build_native_mask",
    "fit_native_bg",
    "make_hole_and_ring_masks",
    "extract_pixel_crop_feats",
    "extract_crop_offset_oracle_row",
    "fit_eval_fair_offset_oracles",
    "cluster_bootstrap_metrics",
    "paired_cluster_bootstrap",
    "compute_extended_diagnostics",
    "compute_swallow_stats",
]

OUT_DIR = PKG_DIR / "outputs" / "blind_hole_probe"
BATCH_SIZE = 256


def preload_needed_masks_and_raw(
    ds,
    cfg: MaskConfig,
    sides: Sequence[str],
    splits: dict[str, tuple[pd.DataFrame, dict[int, int] | None]],
    dt_frames: int,
    need_raw: bool = True,
) -> tuple[dict[tuple[str, int], np.ndarray], dict[tuple[str, int], np.ndarray]]:
    """Preload unique frames & native binary masks once across all blind-hole radii."""
    needed_frs: set[int] = set()
    for df_s, perm in splits.values():
        for fr in df_s["frame"].unique():
            bfr = int(perm[int(fr)]) if perm is not None else int(fr)
            needed_frs.add(bfr)
            needed_frs.add(bfr - dt_frames)
    u_frs = sorted(needed_frs)
    raw_cache: dict[tuple[str, int], np.ndarray] = {}
    mask_cache: dict[tuple[str, int], np.ndarray] = {}
    for side in sides:
        for fr in u_frs:
            g = ds.read_raw(side, fr)
            mask_cache[(side, fr)] = build_native_mask(g, cfg)
            if need_raw:
                raw_cache[(side, fr)] = g
    return raw_cache, mask_cache


def extract_oracles_and_ring_mask_only(
    ds,
    mask_cache: dict[tuple[str, int], np.ndarray],
    sides: Sequence[str],
    splits: dict[str, tuple[pd.DataFrame, dict[int, int] | None]],
    dt_frames: int,
    r_blind: int,
) -> tuple[dict[tuple[str, str, str], np.ndarray], dict[tuple[str, str], np.ndarray]]:
    """Extract exact 2f_causal outside-hole Offset_oracle features & ring_mask_frac without ViT pass."""
    hole_px, _, _, _ = make_hole_and_ring_masks(r_blind)
    outside_hole_px = ~hole_px
    offsets = ("0", "m")
    res_off: dict[tuple[str, str, str], np.ndarray] = {}
    res_rmf: dict[tuple[str, str], np.ndarray] = {}

    for side in sides:
        for sname, (df_s, _) in splits.items():
            n = len(df_s)
            res_rmf[(side, sname)] = np.zeros(n, dtype=np.float32)
            for off in offsets:
                res_off[(side, sname, off)] = np.full((n, 3 * K_NN + 2), 1e4, dtype=np.float64)

        frame_jobs: dict[int, list[tuple[str, str, int, float, float]]] = {}
        for sname, (df_s, perm) in splits.items():
            frs = df_s["frame"].to_numpy(int)
            us = df_s[f"u_{side}"].to_numpy(np.float64)
            vs = df_s[f"v_{side}"].to_numpy(np.float64)
            for row_i in range(len(df_s)):
                base_fr = int(perm[int(frs[row_i])]) if perm is not None else int(frs[row_i])
                frame_jobs.setdefault(base_fr, []).append((sname, "0", row_i, float(us[row_i]), float(vs[row_i])))
                frame_jobs.setdefault(base_fr - dt_frames, []).append(
                    (sname, "m", row_i, float(us[row_i]), float(vs[row_i]))
                )

        for fr in sorted(frame_jobs.keys()):
            mask_u8 = mask_cache[(side, fr)].astype(np.uint8) * 255
            pad_mask = cv2.copyMakeBorder(mask_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)
            for sname, off, row_i, u_raw, v_raw in frame_jobs[fr]:
                uc = int(np.clip(round(u_raw), 0, ds.w0 - 1))
                vc = int(np.clip(round(v_raw), 0, ds.h0 - 1))
                c_mask = pad_mask[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                if r_blind > 0:
                    c_mask[hole_px] = 0
                res_off[(side, sname, off)][row_i] = extract_crop_offset_oracle_row(
                    c_mask, u_raw, v_raw, ds.w0, ds.h0, k_nn=K_NN
                )
                if off == "0":
                    res_rmf[(side, sname)][row_i] = float((c_mask[outside_hole_px] > 0).mean())
    return res_off, res_rmf


def extract_dataset_crops_for_radius(
    ds,
    raw_cache: dict[tuple[str, int], np.ndarray],
    mask_cache: dict[tuple[str, int], np.ndarray],
    sides: Sequence[str],
    bgs: dict[str, tuple[np.ndarray, float]],
    splits: dict[str, tuple[pd.DataFrame, dict[int, int] | None]],
    dt_frames: int,
    r_blind: int,
    runner: CropDinoRunner,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """GPU-accelerated blind-holed crop extraction across all feature families."""
    hole_px, px_regions, tok_in_np, tok_out_np = make_hole_and_ring_masks(r_blind)
    outside_hole_px = ~hole_px
    tok_in_t = torch.from_numpy(tok_in_np).to(runner.ext.device)
    tok_out_t = torch.from_numpy(tok_out_np).to(runner.ext.device)
    pix_gpu = GPUPixelStatsExtractor(px_regions, runner.ext.device)

    modes = ("mask_only", "masked_delta", "raw_delta")
    offsets = ("0", "m")
    c_dim = runner.ext.embed_dim

    res_dino: dict[tuple[str, str, str, str], dict[str, np.ndarray]] = {}
    res_pix: dict[tuple[str, str, str], np.ndarray] = {}
    res_off: dict[tuple[str, str, str], np.ndarray] = {}
    res_rmf: dict[tuple[str, str], np.ndarray] = {}

    for side in sides:
        for sname, (df_s, _) in splits.items():
            n = len(df_s)
            res_rmf[(side, sname)] = np.zeros(n, dtype=np.float32)
            for off in offsets:
                res_off[(side, sname, off)] = np.full((n, 3 * K_NN + 2), 1e4, dtype=np.float64)
                res_pix[(side, sname, off)] = np.empty((n, 30), dtype=np.float32)
                for mode in modes:
                    res_dino[(mode, side, sname, off)] = {
                        lay: np.empty((n, 2 * c_dim), dtype=np.float16) for lay in runner.layers
                    }

    for side in sides:
        bg, d_scale = bgs[side]
        frame_jobs: dict[int, list[tuple[str, str, int, float, float]]] = {}
        for sname, (df_s, perm) in splits.items():
            frs = df_s["frame"].to_numpy(int)
            us = df_s[f"u_{side}"].to_numpy(np.float64)
            vs = df_s[f"v_{side}"].to_numpy(np.float64)
            for row_i in range(len(df_s)):
                base_fr = int(perm[int(frs[row_i])]) if perm is not None else int(frs[row_i])
                frame_jobs.setdefault(base_fr, []).append((sname, "0", row_i, float(us[row_i]), float(vs[row_i])))
                frame_jobs.setdefault(base_fr - dt_frames, []).append(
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
                    pfeats = pix_gpu.forward_crops(arr, batch_size=batch_size)
                    for k_idx, (sn, of, ri) in enumerate(buf_meta):
                        res_pix[(side, sn, of)][ri] = pfeats[k_idx]
                feats = runner.forward_crops(arr, tok_in_t, tok_out_t, batch_size=batch_size)
                for k_idx, (sn, of, ri) in enumerate(buf_meta):
                    for lay in runner.layers:
                        res_dino[(mode, side, sn, of)][lay][ri] = feats[lay][k_idx]
            buf_meta.clear()
            for mode in modes:
                buf_crops[mode].clear()

        for fr in sorted(frame_jobs.keys()):
            gray = raw_cache[(side, fr)]
            m_bin = mask_cache[(side, fr)]
            delta_raw = gray.astype(np.float32) - bg
            raw_u8 = np.clip((delta_raw / d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)
            delta_masked = delta_raw.copy()
            delta_masked[m_bin] = 0.0
            masked_u8 = np.clip((delta_masked / d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)
            mask_u8 = m_bin.astype(np.uint8) * 255

            pad_raw = cv2.copyMakeBorder(raw_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
            pad_masked = cv2.copyMakeBorder(masked_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
            pad_mask = cv2.copyMakeBorder(mask_u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)

            for sname, off, row_i, u_raw, v_raw in frame_jobs[fr]:
                uc = int(np.clip(round(u_raw), 0, ds.w0 - 1))
                vc = int(np.clip(round(v_raw), 0, ds.h0 - 1))
                c_raw = pad_raw[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                c_masked = pad_masked[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                c_mask = pad_mask[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()

                if r_blind > 0:
                    c_raw[hole_px] = 128
                    c_masked[hole_px] = 128
                    c_mask[hole_px] = 0

                res_off[(side, sname, off)][row_i] = extract_crop_offset_oracle_row(
                    c_mask, u_raw, v_raw, ds.w0, ds.h0, k_nn=K_NN
                )
                if off == "0":
                    res_rmf[(side, sname)][row_i] = float((c_mask[outside_hole_px] > 0).mean())

                buf_meta.append((sname, off, row_i))
                buf_crops["mask_only"].append(c_mask)
                buf_crops["masked_delta"].append(c_masked)
                buf_crops["raw_delta"].append(c_raw)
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


def assemble_matrix(
    pack: dict,
    kind: str,
    mode: str,
    sides: Sequence[str],
    layers: Sequence[str],
    temporal: str,
    split_name: str,
) -> np.ndarray:
    def _one(off: str) -> np.ndarray:
        parts = []
        for s in sides:
            if kind == "pixel":
                parts.append(pack["pixel"][(s, split_name, off)].astype(np.float32))
            else:
                for lay in layers:
                    parts.append(pack["dino"][(mode, s, split_name, off)][lay].astype(np.float32))
        return np.hstack(parts)

    f0 = _one("0")
    if temporal == "1f":
        return f0
    fm = _one("m")
    return np.hstack([f0, f0 - fm])


def probe_signature(train, test, groups, perm, raw_cache, cfg, radii, model_dir=DEFAULT_DINO_PATH):
    """Bind ordered queries, labels, membership, frame content and feature implementation."""
    digest = hashlib.sha256()
    for df in (train, test):
        digest.update(repr(list(zip(df.columns, map(str, df.dtypes)))).encode())
        digest.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    digest.update(np.asarray(groups, dtype="<i8").tobytes())
    digest.update(repr((sorted((int(k), int(v)) for k, v in perm.items()), cfg, radii, CROP_SZ)).encode())
    for key, raw in sorted(raw_cache.items()):
        digest.update(repr((key, raw.shape, raw.dtype.str)).encode())
        digest.update(np.ascontiguousarray(raw))
    for path in (Path(__file__), PKG_DIR / "features.py", PKG_DIR / "preprocess.py",
                 PKG_DIR / "blind_hole_core.py", PKG_DIR / "decoders.py", PKG_DIR / "datasets.py",
                 model_dir / "model.safetensors", model_dir / "config.json", model_dir / "preprocessor_config.json"):
        digest.update(bytes.fromhex(file_digest(path)))
    return digest.hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_probe_cache(directory, meta):
    for name in ("blind_hole_summary.csv", "blind_hole_stratified.csv"):
        path = directory / name
        if not path.is_file() or meta.get("csv_sha256", {}).get(name) != file_digest(path):
            raise ValueError(f"Unbound or modified {name}. Run a full probe in a fresh directory.")


def probe_coverage(ds, df, meta, radius, masks):
    """Use actual rounded query centers. Missing sides never count as a pass."""
    from wave_modeling.visual_wave.eval_forliu_blind_sparse import component_extent

    raw_pack = meta.get("raw2d")
    lookup = meta.get("full_lookup")
    ids, frames = df[meta["id_col"]].to_numpy(int), df.frame.to_numpy(int)
    distances = np.full((len(df), 2, len(ds.sides)), np.nan)
    footprints = distances.copy()
    for k, side in enumerate(ds.sides):
        centers = np.clip(np.rint(df[[f"u_{side}", f"v_{side}"]].to_numpy()).astype(int),
                          0, [ds.w0 - 1, ds.h0 - 1])
        for i, (tid, frame) in enumerate(zip(ids, frames)):
            for j, lag in enumerate((0, ds.dt_frames)):
                fr = int(frame) - lag
                if raw_pack is not None:
                    pair = raw_pack["seg_to_lr"].get(tid)
                    uv = None if pair is None else raw_pack["track_uv"][side].get((pair[k], fr))
                else:
                    uv = lookup.get((tid, fr), {}).get(side)
                if uv is None or not np.isfinite(uv).all():
                    continue
                d = float(np.hypot(*(np.asarray(uv) - centers[i])))
                distances[i, j, k] = d
                if isinstance(ds, ForLiuAdapter):
                    footprints[i, j, k] = d if d >= radius else component_extent(
                        masks[side, fr], centers[i], uv, radius)
    result = {"coverage_source": meta["coverage_source"],
              "audit_scope": "common_paired_t_and_t_minus_dt", "audit_views": "+".join(ds.sides)}
    for j, label in enumerate(("d0", "dm")):
        dist = distances[:, j].max(axis=1)
        known = dist[np.isfinite(dist)]
        result[label + "_n"] = len(known)
        result[label + "_max_px"] = float(known.max()) if len(known) else np.nan
        result[label + "_p95_px"] = float(np.percentile(known, 95)) if len(known) else np.nan
        result[f"frac_{label}_in_hole"] = float((known < radius).mean()) if len(known) else np.nan
    for name, arr in (("center", distances), ("connected_mask", footprints)):
        if name == "connected_mask" and not isinstance(ds, ForLiuAdapter):
            continue
        breach = (arr >= radius).any(axis=(1, 2))
        unknown = ~breach & ~np.isfinite(arr).all(axis=(1, 2))
        result[f"n_{name}_pass"] = int((~breach & ~unknown).sum())
        result[f"n_{name}_breach"] = int(breach.sum())
        result[f"n_{name}_unknown"] = int(unknown.sum())
    if raw_pack is not None:
        audit = audit_sustech_raw2d_multiframe(df, ds.w0, ds.h0, raw_pack, radius, (0, ds.dt_frames))
        for key in ("n_footprint_pass", "n_footprint_breach", "n_footprint_unknown",
                    "n_verified_safe", "n_halo_breach", "n_unverified_missing"):
            result[key] = audit[key]
    return result


def eval_one_dataset(
    name: str,
    ds,
    cfg: MaskConfig,
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    wt_perm: dict[int, int],
    ycol: str,
    sides: Sequence[str],
    radii: Sequence[int],
    runner: CropDinoRunner | None,
    swallow_meta: dict,
    summary_rows: list[dict],
    strat_rows: list[dict],
    signatures: dict,
    existing_sum: pd.DataFrame | None = None,
    existing_strat: pd.DataFrame | None = None,
) -> None:
    print(f"\n{'=' * 78}\n[{name}] train={len(df_tr)} / test={len(df_te)} | sides={sides} | radii={radii}\n{'=' * 78}",
          flush=True)
    t0 = time.time()
    splits = {
        "train": (df_tr, None),
        "test": (df_te, None),
        "test_wt": (df_te, wt_perm),
    }
    need_raw = runner is not None
    raw_cache, mask_cache = preload_needed_masks_and_raw(ds, cfg, sides, splits, ds.dt_frames, need_raw=True)
    signature = probe_signature(df_tr, df_te, swallow_meta["tr_groups"], wt_perm, raw_cache, cfg, radii)
    if not need_raw and signatures.get(name) != signature:
        raise ValueError(f"Probe input signature mismatch for {name}. Run the full probe.")
    signatures[name] = signature
    if "raw2d" in swallow_meta:
        attach_sustech_footprints(ds, swallow_meta["raw2d"], df_te, (0, ds.dt_frames), raw_cache=raw_cache)
    bgs = {}
    if need_raw:
        bgs = {s: fit_bg_from_cache(raw_cache, mask_cache, s, df_tr["frame"].unique()) for s in sides}
        print(f"  Preloaded {len(mask_cache)//len(sides)} frame pairs & causal BG in {time.time() - t0:.1f}s: "
              + ", ".join(f"{s}: d_scale={bgs[s][1]:.2f}" for s in sides), flush=True)
    else:
        print(f"  Preloaded {len(mask_cache)//len(sides)} native mask pairs in {time.time() - t0:.1f}s (oracle/swallow refresh)",
              flush=True)

    y_tr = df_tr[ycol].to_numpy(np.float64)
    y_te = df_te[ycol].to_numpy(np.float64)
    tr_frames = df_tr["frame"].to_numpy(int)
    tr_groups = np.asarray(swallow_meta["tr_groups"])
    if len(tr_groups) != len(df_tr) or len(np.unique(tr_groups)) < 5:
        raise ValueError("The probe requires at least five training groups for grouped CV.")

    # Validate cohort sizes before reusing cached visual rows in --update-oracles-only
    if runner is None and existing_sum is not None:
        sub_exist = existing_sum[existing_sum["dataset"] == name]
        if sub_exist.empty:
            raise ValueError(f"Dataset '{name}' missing from existing summary CSV during --update-oracles-only.")
        if "input_sha256" not in sub_exist or not sub_exist.input_sha256.eq(signature).all():
            raise ValueError(f"Missing or stale signature on cached {name} rows.")
        ex_ntr = int(sub_exist["N_train"].iloc[0])
        ex_nte = int(sub_exist["N_test"].iloc[0])
        if ex_ntr != len(y_tr) or ex_nte != len(y_te):
            raise ValueError(
                f"Cohort mismatch for '{name}' in --update-oracles-only: "
                f"existing (N_train={ex_ntr}, N_test={ex_nte}) vs current ({len(y_tr)}, {len(y_te)}). "
                "Run full probe without --update-oracles-only when changing sampling stride."
            )

    for r_blind in radii:
        tr0 = time.time()
        sw = probe_coverage(ds, df_te, swallow_meta, r_blind, mask_cache)
        sw.update(input_sha256=signature, n_train_groups=len(np.unique(tr_groups)),
                  n_excluded_unbound=swallow_meta.get("n_excluded_unbound", 0),
                  cross_block_identity=swallow_meta.get("cross_block_identity", "not_applicable"))
        print(f"\n--- {name} | R_blind = {r_blind} px ---", flush=True)
        print(f"  Self-offset audit (test): t max={sw['d0_max_px']:.1f}px (p95={sw['d0_p95_px']:.1f}, "
              f"<R: {sw['frac_d0_in_hole']:.1%}, n={sw['d0_n']}) | t-{ds.dt_frames} max={sw['dm_max_px']:.1f}px "
              f"(p95={sw['dm_p95_px']:.1f}, <R: {sw['frac_dm_in_hole']:.1%}, n={sw['dm_n']})", flush=True)

        if runner is not None:
            pack = extract_dataset_crops_for_radius(
                ds, raw_cache, mask_cache, sides, bgs, splits, ds.dt_frames, r_blind, runner
            )
            res_off = pack["offset_oracle"]
            res_rmf = pack["ring_mask_frac"]
        else:
            pack = None
            res_off, res_rmf = extract_oracles_and_ring_mask_only(
                ds, mask_cache, sides, splits, ds.dt_frames, r_blind
            )

        rmf_te = np.mean([res_rmf[(s, "test")] for s in sides], axis=0)
        q25 = float(np.percentile(rmf_te, 25))
        low_mask = rmf_te <= q25
        hi_mask = ~low_mask
        print(f"  Extraction done in {time.time() - tr0:.1f}s | test ring_mask_frac "
              f"p25/med/p75={q25:.2%}/{np.median(rmf_te):.2%}/{np.percentile(rmf_te, 75):.2%}", flush=True)

        def _record(method: str, pred_te: np.ndarray, pred_wt: np.ndarray | None, extra: dict | None = None):
            m_te = compute_metrics(pred_te, y_te)
            m_wt = compute_metrics(pred_wt, y_te) if pred_wt is not None else {"RMSE": np.nan, "R2": np.nan}
            m_lo = compute_metrics(pred_te[low_mask], y_te[low_mask])
            m_hi = compute_metrics(pred_te[hi_mask], y_te[hi_mask])
            print(f"  {method:<44s} RMSE={m_te['RMSE']:6.2f}  R2={m_te['R2']:+.3f}  r={m_te['r']:+.3f}  "
                  f"WT_R2={m_wt['R2']:+.3f} | Low25% R2={m_lo['R2']:+.3f} Hi75% R2={m_hi['R2']:+.3f}", flush=True)
            row = {
                "dataset": name,
                "r_blind_px": r_blind,
                "method": method,
                "N_train": len(y_tr),
                "N_test": len(y_te),
                "RMSE": m_te["RMSE"],
                "R2": m_te["R2"],
                "r": m_te["r"],
                "AmpR": m_te["AmpR"],
                "WT_RMSE": m_wt["RMSE"],
                "WT_R2": m_wt["R2"],
                "ring_mask_med": float(np.median(rmf_te)),
                **sw,
            }
            if extra:
                row.update(extra)
            summary_rows.append(row)
            strat_rows.append({
                "dataset": name, "r_blind_px": r_blind, "method": method,
                "stratum": f"LowMask_Q25 (<={q25:.3f})", "N": int(low_mask.sum()),
                "RMSE": m_lo["RMSE"], "R2": m_lo["R2"], "r": m_lo["r"],
            })
            strat_rows.append({
                "dataset": name, "r_blind_px": r_blind, "method": method,
                "stratum": f"HighMask_75 (>{q25:.3f})", "N": int(hi_mask.sum()),
                "RMSE": m_hi["RMSE"], "R2": m_hi["R2"], "r": m_hi["r"],
            })

        # 0. TrainMean
        mean_pred = np.full_like(y_te, y_tr.mean())
        _record("0_TrainMean", mean_pred, mean_pred)

        # 1. Fair crop-level 2f_causal Offset_oracle (strictly inside blind-holed 256x256 crop)
        Xtr_off = np.hstack([res_off[(s, "train", of)] for s in sides for of in ("0", "m")])
        Xte_off = np.hstack([res_off[(s, "test", of)] for s in sides for of in ("0", "m")])
        Xwt_off = np.hstack([res_off[(s, "test_wt", of)] for s in sides for of in ("0", "m")])
        for o_name, (p_te_o, p_wt_o) in fit_eval_fair_offset_oracles(
            Xtr_off, y_tr, tr_frames, Xte_off, Xwt_off, tr_groups=tr_groups
        ).items():
            _record(f"{o_name} (outside-hole+uv)", p_te_o, p_wt_o)

        if runner is not None and pack is not None:
            configs = [
                ("2_MASK_ONLY L6+12 (1f)", "dino", "mask_only", ("L6", "L12"), "1f"),
                ("2_MASK_ONLY L6+12 (2f_causal)", "dino", "mask_only", ("L6", "L12"), "2f_causal"),
                ("3_Pixel_Delta (1f)", "pixel", "", (), "1f"),
                ("3_Pixel_Delta (2f_causal)", "pixel", "", (), "2f_causal"),
                ("4_DINO_MaskedDelta L6 (1f)", "dino", "masked_delta", ("L6",), "1f"),
                ("4_DINO_MaskedDelta L6 (2f_causal)", "dino", "masked_delta", ("L6",), "2f_causal"),
                ("4_DINO_MaskedDelta L6+12 (1f)", "dino", "masked_delta", ("L6", "L12"), "1f"),
                ("4_DINO_MaskedDelta L6+12 (2f_causal)", "dino", "masked_delta", ("L6", "L12"), "2f_causal"),
                ("5_DINO_RawDelta L6 (1f)", "dino", "raw_delta", ("L6",), "1f"),
                ("5_DINO_RawDelta L6+12 (2f_causal)", "dino", "raw_delta", ("L6", "L12"), "2f_causal"),
            ]
            for label, kind, mode, layers, temp in configs:
                X_tr = assemble_matrix(pack, kind, mode, sides, layers, temp, "train")
                X_te = assemble_matrix(pack, kind, mode, sides, layers, temp, "test")
                X_wt = assemble_matrix(pack, kind, mode, sides, layers, temp, "test_wt")
                dec = GroupCVRidgeDecoder().fit(X_tr, y_tr, tr_groups)
                _record(label, dec.predict(X_te), dec.predict(X_wt),
                        extra={"best_alpha": dec.info.get("best_alpha"), "val_rmse": dec.info.get("val_rmse")})
            del pack
        elif existing_sum is not None and existing_strat is not None:
            # Preserve frozen ViT & pixel rows while updating exact full-rate swallow stats
            sub_s = existing_sum[
                (existing_sum["dataset"] == name)
                & (existing_sum["r_blind_px"] == r_blind)
                & (~existing_sum["method"].str.startswith(("0_", "1")))
            ]
            for _, erow in sub_s.iterrows():
                d_row = erow.to_dict()
                d_row.update(sw)
                summary_rows.append(d_row)
            sub_st = existing_strat[
                (existing_strat["dataset"] == name)
                & (existing_strat["r_blind_px"] == r_blind)
                & (~existing_strat["method"].str.startswith(("0_", "1")))
            ]
            for _, strow in sub_st.iterrows():
                strat_rows.append(strow.to_dict())

        gc.collect()
        if runner is not None and runner.ext.device.type == "cuda":
            torch.cuda.empty_cache()

    raw_cache.clear()
    mask_cache.clear()
    gc.collect()


DATASET_KEY_TO_NAME = {
    "sustech": "SUSTech_14to20",
    "forliu": "ForLiu_B1toB23",
    "sjtu": "SJTU_Temporal80_20",
}
CANONICAL_DATASET_ORDER = ("SUSTech_14to20", "ForLiu_B1toB23", "SJTU_Temporal80_20")


def merge_probe_tables_preserving_unselected(
    new_df: pd.DataFrame,
    prev_df: pd.DataFrame | None,
    selected_dataset_names: Sequence[str],
) -> pd.DataFrame:
    """Merge newly evaluated dataset rows with unselected datasets from ``prev_df`` without data loss."""
    if prev_df is None or prev_df.empty:
        return new_df.reset_index(drop=True)
    sel_set = set(selected_dataset_names)
    kept_prev = prev_df[~prev_df["dataset"].isin(sel_set)]
    if kept_prev.empty:
        return new_df.reset_index(drop=True)
    combined = pd.concat([kept_prev, new_df], ignore_index=True)
    order_map = {d: idx for idx, d in enumerate(CANONICAL_DATASET_ORDER)}
    combined["_ds_ord"] = combined["dataset"].map(lambda x: order_map.get(str(x), 99))
    combined["_row_ord"] = np.arange(len(combined))
    combined = combined.sort_values(["_ds_ord", "_row_ord"], kind="mergesort").drop(columns=["_ds_ord", "_row_ord"])
    return combined.reset_index(drop=True)


def validate_oracle_refresh_meta(
    selected_keys: Sequence[str],
    prev_meta: dict,
    sjtu_train_stride: int,
    sjtu_test_stride: int,
) -> None:
    """Ensure --update-oracles-only does not splice new oracle strides onto old visual scores."""
    if "sjtu" in selected_keys and prev_meta:
        prev_tr = prev_meta.get("sjtu_train_stride")
        prev_te = prev_meta.get("sjtu_test_stride")
        if (prev_tr is not None and int(prev_tr) != int(sjtu_train_stride)) or (
            prev_te is not None and int(prev_te) != int(sjtu_test_stride)
        ):
            raise ValueError(
                f"SJTU stride mismatch in --update-oracles-only: previous ({prev_tr}, {prev_te}) "
                f"vs requested ({sjtu_train_stride}, {sjtu_test_stride}). Run full probe instead."
            )


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Blind-hole local-crop probe.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", default=["sustech", "forliu", "sjtu"],
                        choices=["sustech", "forliu", "sjtu"])
    parser.add_argument("--sjtu-train-stride", type=int, default=4)
    parser.add_argument("--sjtu-test-stride", type=int, default=3)
    parser.add_argument(
        "--update-oracles-only",
        action="store_true",
        help="Recompute fair 2f_causal Offset_oracle baselines & full-rate t,t-dt swallow stats into existing CSVs.",
    )
    args = parser.parse_args()

    if min(args.sjtu_train_stride, args.sjtu_test_stride) < 1:
        parser.error("SJTU strides must be positive.")
    OUT_DIR = args.output_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sum_csv = OUT_DIR / "blind_hole_summary.csv"
    strat_csv = OUT_DIR / "blind_hole_stratified.csv"
    meta_path = OUT_DIR / "probe_meta.json"
    prev_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    if sum_csv.exists() or strat_csv.exists() or prev_meta:
        validate_probe_cache(OUT_DIR, prev_meta)
    signatures = dict(prev_meta.get("input_signatures", {}))
    prev_sum_all = pd.read_csv(sum_csv, float_precision="round_trip") if sum_csv.is_file() else None
    prev_strat_all = pd.read_csv(strat_csv, float_precision="round_trip") if strat_csv.is_file() else None
    existing_sum = prev_sum_all if args.update_oracles_only else None
    existing_strat = prev_strat_all if args.update_oracles_only else None
    if args.update_oracles_only:
        if existing_sum is None or existing_strat is None:
            raise FileNotFoundError("Missing existing probe CSVs for --update-oracles-only; run full probe first.")
        validate_oracle_refresh_meta(args.datasets, prev_meta, args.sjtu_train_stride, args.sjtu_test_stride)

    runner = None
    if not args.update_oracles_only:
        extractor = StreamingDinoExtractor()
        runner = CropDinoRunner(extractor, layers=("L6", "L12"))

    summary_rows: list[dict] = []
    strat_rows: list[dict] = []
    t_all = time.time()

    if "sustech" in args.datasets:
        ds = SUSTech1123Adapter()
        sustech_raw2d = load_sustech_raw2d_and_clusters(ds)
        sustech_tr_clus = map_sustech_clusters(ds.df_tr14, sustech_raw2d)
        eval_one_dataset(
            "SUSTech_14to20",
            ds,
            SUSTECH_1123_MASK,
            ds.df_tr14,
            ds.df_primary,
            ds.test_wt_perm,
            "eta_mm",
            ds.sides,
            radii=(0, 40, 56),
            runner=runner,
            swallow_meta={
                "id_col": "seg_id",
                "raw2d": sustech_raw2d,
                "coverage_source": "raw_2d_and_observed_footprint",
                "tr_groups": sustech_tr_clus,
            },
            summary_rows=summary_rows,
            strat_rows=strat_rows,
            signatures=signatures,
            existing_sum=existing_sum,
            existing_strat=existing_strat,
        )

    if "forliu" in args.datasets:
        fl = ForLiuAdapter()
        forliu_lookup = fl.raw_track_lookup((2, 3))
        eval_one_dataset(
            "ForLiu_B1toB23",
            fl,
            FORLIU_MASK,
            fl.df_b1,
            fl.df_b23,
            fl.wt_perm,
            "eta_dyn",
            fl.sides,
            radii=(0, 64),
            runner=runner,
            swallow_meta={
                "id_col": "track_id",
                "full_lookup": forliu_lookup,
                "tr_groups": fl.df_b1["group_id"].to_numpy(int),
                "coverage_source": "raw_2d_and_connected_mask",
                "cross_block_identity": "unknown",
            },
            summary_rows=summary_rows,
            strat_rows=strat_rows,
            signatures=signatures,
            existing_sum=existing_sum,
            existing_strat=existing_strat,
        )

    if "sjtu" in args.datasets:
        sj = SJTURegularAdapter(pkl_path=DEFAULT_SJTU_PKL, train_frac=0.8, train_frame_step=5, test_frame_step=2)
        tr_frs = np.sort(sj.df_train["frame"].unique())[::args.sjtu_train_stride]
        te_frs = np.sort(sj.df_test["frame"].unique())[::args.sjtu_test_stride]
        df_tr_s = sj.df_train[sj.df_train["frame"].isin(tr_frs)].reset_index(drop=True)
        df_te_s = sj.df_test[sj.df_test["frame"].isin(te_frs)].reset_index(drop=True)
        sjtu_lookup, (df_tr_s, df_te_s) = build_sjtu_full_lookup_and_ids(sj, df_tr_s, df_te_s)
        n_unbound = int((df_tr_s.cluster_id < 0).sum())
        df_tr_s = df_tr_s[df_tr_s.cluster_id >= 0].reset_index(drop=True)
        wt_perm_s = make_wrong_time_perm(df_te_s["frame"].unique(), min_shift=36, seed=123)
        eval_one_dataset(
            "SJTU_Temporal80_20",
            sj,
            SJTU_RIGHT_MASK,
            df_tr_s,
            df_te_s,
            wt_perm_s,
            "eta_mm",
            sj.sides,
            radii=(0, 64),
            runner=runner,
            swallow_meta={
                "id_col": "seg_id",
                "full_lookup": sjtu_lookup,
                "coverage_source": "reprojected_center_only",
                "n_excluded_unbound": n_unbound,
                "tr_groups": df_tr_s["cluster_id"].to_numpy(int),
            },
            summary_rows=summary_rows,
            strat_rows=strat_rows,
            signatures=signatures,
            existing_sum=existing_sum,
            existing_strat=existing_strat,
        )

    sel_names = [DATASET_KEY_TO_NAME[k] for k in args.datasets]
    out_sum_df = merge_probe_tables_preserving_unselected(pd.DataFrame(summary_rows), prev_sum_all, sel_names)
    out_strat_df = merge_probe_tables_preserving_unselected(pd.DataFrame(strat_rows), prev_strat_all, sel_names)
    out_sum_df.to_csv(sum_csv, index=False)
    out_strat_df.to_csv(strat_csv, index=False)

    all_present_keys = [
        k for k, ds_name in DATASET_KEY_TO_NAME.items()
        if ds_name in set(out_sum_df["dataset"].unique())
    ]
    meta_payload = {
        "version": "v4_group_cv_content_bound",
        "coverage_rule": "Paired t and t-dt, strict radius (boundary counted as a breach).",
        "classification": "Connected mask may include adjacent markers. Center-only results make no halo claim.",
        "input_signatures": signatures,
        "csv_sha256": {path.name: file_digest(path) for path in (sum_csv, strat_csv)},
        "crop_sz": CROP_SZ,
        "datasets": all_present_keys,
        "last_refreshed_datasets": list(args.datasets),
        "sjtu_train_stride": args.sjtu_train_stride if "sjtu" in args.datasets else prev_meta.get("sjtu_train_stride", args.sjtu_train_stride),
        "sjtu_test_stride": args.sjtu_test_stride if "sjtu" in args.datasets else prev_meta.get("sjtu_test_stride", args.sjtu_test_stride),
        "full_run_elapsed_s": prev_meta.get("full_run_elapsed_s", prev_meta.get("elapsed_s", round(time.time() - t_all, 1)))
        if args.update_oracles_only else round(time.time() - t_all, 1),
        "last_refresh_s": round(time.time() - t_all, 1),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    print(f"\n[完成] 用时 {time.time() - t_all:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
