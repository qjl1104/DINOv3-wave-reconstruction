"""Held-out SUSTech marked-scene grid fusion and matched controls.

The fixed stencil uses projected query locations only. The observed-footprint
stencil is a retrospective diagnostic requiring held-out marker tracks. Both
can contain other particles, reflections, and undetected target fragments.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wave_modeling.pinn_v2 import PINNWaveV2, train_pinn  # noqa: E402
from wave_modeling.visual_wave.blind_hole_core import (  # noqa: E402
    CROP_SZ,
    HALF,
    SUSTECH_HALO_PX,
    CropDinoRunner,
    GroupCVRidgeDecoder,
    ZeroInterceptRidgeDecoder,
    audit_sustech_raw2d_multiframe,
    attach_sustech_footprints,
    footprint_hits_crop,
    sustech_input_digest,
    locked_inputs,
    build_native_mask,
    check_study_output,
    cluster_bootstrap_metrics,
    compute_extended_diagnostics,
    load_sustech_raw2d_and_clusters,
    make_group_folds,
    make_hole_and_ring_masks,
    map_sustech_clusters,
    paired_cluster_bootstrap,
    sha256_file,
    summarize_swallow_subsets,
)
from wave_modeling.visual_wave.datasets import (  # noqa: E402
    DEFAULT_SUSTECH_CALIB,
    SUSTech1123Adapter,
    build_physical_dense_grid,
)
from wave_modeling.visual_wave.decoders import compute_metrics  # noqa: E402
from wave_modeling.visual_wave.eval_blind_dense_wavefield import (  # noqa: E402
    fit_training_plane_wave,
)
from wave_modeling.visual_wave.features import StreamingDinoExtractor  # noqa: E402
from wave_modeling.visual_wave.preprocess import SUSTECH_1123_MASK  # noqa: E402

STUDY_DIR = PKG_DIR / "outputs" / "blind_hole_study"
MODEL_R56_NPZ = STUDY_DIR / "locked_model_r56.npz"
MODEL_ZDC_NPZ = STUDY_DIR / "locked_model_zerodc.npz"
TRACES_ZDC_NPZ = STUDY_DIR / "zerodc_multilag_traces.npz"
GRID_CACHE_NPZ = STUDY_DIR / "visual_physics_grid_cache.npz"

BATCH_SIZE = 256
GRID_U_BOUNDS = (-220.0, 140.0)
GRID_V_BOUNDS = (-160.0, 360.0)
GRID_STEP_MM = 40.0
WAVE_FR_START = 353   # t = 25.80 s (0.20 s before test start 26.0 s)
WAVE_FR_END = 873     # t = 36.20 s (0.08 s after test end 36.12 s)
WAVE_FR_STEP = 2      # 25 Hz; all lags (4,8,12,16) are multiples of 2 -> max frame reuse
STILL_FR_START = -917  # t = 0.40 s
STILL_FR_END = -746    # t = 3.82 s
STILL_FR_STEP = 4
TRAIN_GRID_FR_START = -232  # t = 14.10 s (strictly inside 14.1-20.0 s training window)
TRAIN_GRID_FR_END = 62      # t = 19.98 s
TRAIN_GRID_FR_STEP = 4

PINN_SIGMAS = (0.4, 0.5, 7.5)
PINN_EPOCHS = 3000
PINN_N_COLLOC = 2048
PINN_C_INIT = 1500.0
PINN_SEEDS = (0, 1, 2)
GAUSS_SIGMA_XY_MM = 80.0
GAUSS_SIGMA_T_S = 0.06


def build_sample_identity_keys(df: pd.DataFrame) -> list[tuple[int, int, int, int]]:
    """Build deterministic per-sample identity keys (frame, seg_id, u_um, v_um)."""
    frs = df["frame"].to_numpy(int)
    segs = df["seg_id"].to_numpy(int)
    us = np.round(df["u_mm"].to_numpy(np.float64) * 1000.0).astype(np.int64)
    vs = np.round(df["v_mm"].to_numpy(np.float64) * 1000.0).astype(np.int64)
    return [(int(frs[i]), int(segs[i]), int(us[i]), int(vs[i])) for i in range(len(df))]


def sample_keys_sha256(df: pd.DataFrame) -> str:
    """Compute SHA-256 digest of ordered sample identity keys."""
    import hashlib

    raw = json.dumps(build_sample_identity_keys(df), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def align_predictions_by_sample_keys(
    cached_frames: np.ndarray,
    cached_segs: np.ndarray,
    cached_u_mm: np.ndarray,
    cached_v_mm: np.ndarray,
    cached_pred: np.ndarray,
    target_df: pd.DataFrame,
) -> np.ndarray:
    """Align cached predictions to ``target_df`` row order via exact sample identity keys.

    Prevents silent misalignment if ``target_df`` rows are reordered, subsetted, or altered.
    """
    frs = np.asarray(cached_frames, dtype=int)
    segs = np.asarray(cached_segs, dtype=int)
    us = np.round(np.asarray(cached_u_mm, dtype=np.float64) * 1000.0).astype(np.int64)
    vs = np.round(np.asarray(cached_v_mm, dtype=np.float64) * 1000.0).astype(np.int64)
    preds = np.asarray(cached_pred, dtype=np.float64)
    if any(a.ndim != 1 for a in (frs, segs, us, vs, preds)) or not np.isfinite(preds).all():
        raise ValueError("Expected finite 1D predictions and 1D keys")
    if not (len(frs) == len(segs) == len(us) == len(vs) == len(preds)):
        raise ValueError("Cached sample identity arrays have inconsistent lengths.")

    key_to_idx: dict[tuple[int, int, int, int], int] = {}
    for idx in range(len(preds)):
        k = (int(frs[idx]), int(segs[idx]), int(us[idx]), int(vs[idx]))
        if k in key_to_idx:
            raise ValueError(f"Duplicate sample identity key in cache: {k}")
        key_to_idx[k] = idx

    tgt_keys = build_sample_identity_keys(target_df)
    if len(set(tgt_keys)) != len(tgt_keys):
        raise ValueError("Duplicate sample identity key in target")
    if len(tgt_keys) != len(preds):
        raise ValueError(f"Sample count mismatch: target_df has {len(tgt_keys)}, cache has {len(preds)}.")
    out = np.empty(len(tgt_keys), dtype=np.float64)
    for row_i, k in enumerate(tgt_keys):
        hit = key_to_idx.get(k)
        if hit is None:
            raise ValueError(f"Target sample identity key missing from cache at row {row_i}: {k}")
        out[row_i] = preds[hit]
    return out


def expected_grid_cache_signature(
    r56_path: Path = MODEL_R56_NPZ,
    zdc_path: Path = MODEL_ZDC_NPZ,
    traces_path: Path = TRACES_ZDC_NPZ,
    ds: SUSTech1123Adapter | None = None,
    calib_path: Path = DEFAULT_SUSTECH_CALIB,
    *, legacy=False,
) -> dict[str, str]:
    """Build deterministic provenance signature binding grid cache to models, calibration & sample keys."""
    sig = {
        "schema_version": "v3_cluster_cv_mask_ctrl_frozen_train_gain",
        "r56_model_sha256": sha256_file(r56_path),
        "zdc_model_sha256": sha256_file(zdc_path),
        "zdc_traces_sha256": sha256_file(traces_path),
        "calib_sha256": sha256_file(calib_path) if Path(calib_path).is_file() else "missing",
        "grid_spec": (
            f"u={GRID_U_BOUNDS}|v={GRID_V_BOUNDS}|step={GRID_STEP_MM}|"
            f"train={TRAIN_GRID_FR_START}:{TRAIN_GRID_FR_END}:{TRAIN_GRID_FR_STEP}|"
            f"wave={WAVE_FR_START}:{WAVE_FR_END}:{WAVE_FR_STEP}|"
            f"still={STILL_FR_START}:{STILL_FR_END}:{STILL_FR_STEP}"
        ),
    }
    if ds is not None:
        rel_p = ds.base_dir / "size10" / "reliable_points.csv"
        m16_p = ds.base_dir / "use_cases" / "local_field" / "measured_stereo_points_16to20.csv"
        sig["reliable_points_sha256"] = sha256_file(rel_p) if rel_p.is_file() else "missing"
        sig["m16_points_sha256"] = sha256_file(m16_p) if m16_p.is_file() else "missing"
        sig["train_sample_keys_sha256"] = sample_keys_sha256(ds.df_tr14)
        sig["test_sample_keys_sha256"] = sample_keys_sha256(ds.df_primary)
    if not legacy:
        sig["schema_version"] = "v4_component_audit"
        sig["processing_sha256"] = sha256_file(Path(__file__))
        sig["mask"] = repr(SUSTECH_1123_MASK)
        if ds is not None:
            offsets = (0, 4, 8, 12, 16)
            frames = set()
            for start, end, step in ((TRAIN_GRID_FR_START, TRAIN_GRID_FR_END, TRAIN_GRID_FR_STEP),
                                     (WAVE_FR_START, WAVE_FR_END, WAVE_FR_STEP),
                                     (STILL_FR_START, STILL_FR_END, STILL_FR_STEP)):
                for fr in range(start, end+1, step):
                    if all(fr-off in ds.map_l and fr-off in ds.map_r for off in offsets):
                        frames.update(fr-off for off in offsets)
            frames.update(int(fr)-off for df in (ds.df_tr14, ds.df_primary)
                          for fr in df.frame.unique() for off in offsets)
            sig["grid_inputs_sha256"] = sustech_input_digest(ds, frames)
    return sig


def grid_payload_digest(data):
    """Bind grid values, sample order, array shapes and dtypes to the provenance."""
    import hashlib
    digest = hashlib.sha256()
    for key in sorted(set(data) - {"payload_sha256"}):
        arr = np.asarray(data[key])
        digest.update(json.dumps((key, arr.shape, arr.dtype.str)).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def verify_grid_cache_signature(cache_mapping: dict, expected_sig: dict[str, str]) -> bool:
    """Return True iff cached NPZ contains a matching provenance signature."""
    if "cache_signature_json" not in cache_mapping:
        return False
    raw = cache_mapping["cache_signature_json"]
    txt = str(raw.item()) if hasattr(raw, "item") else str(raw)
    try:
        actual = json.loads(txt)
    except json.JSONDecodeError:
        return False
    if actual != expected_sig:
        return False
    if "grid_inputs_sha256" in expected_sig:
        return str(cache_mapping.get("payload_sha256", "")) == grid_payload_digest(cache_mapping)
    return True


class PaddedFrameProvider:
    """Lazy bounded cache for fixed-background masked delta frames (identical to locked models)."""

    def __init__(
        self,
        ds: SUSTech1123Adapter,
        bgs: dict[str, tuple[np.ndarray, float]],
        max_items: int = 160,
    ) -> None:
        self.ds = ds
        self.bgs = bgs
        self.max_items = int(max_items)
        self._cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def get(self, side: str, fr: int) -> tuple[np.ndarray, np.ndarray]:
        key = (side, int(fr))
        if key not in self._cache:
            if len(self._cache) >= self.max_items:
                self._cache.clear()
            gray = self.ds.read_raw(side, int(fr))
            m_bin = build_native_mask(gray, SUSTECH_1123_MASK)
            bg, d_scale = self.bgs[side]
            delta = gray.astype(np.float32) - bg
            delta[m_bin] = 0.0
            u8 = np.clip((delta / d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)
            pad_u8 = cv2.copyMakeBorder(u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
            pad_mask = cv2.copyMakeBorder(
                m_bin.astype(np.uint8), HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0
            )
            self._cache[key] = (pad_u8, pad_mask)
        return self._cache[key]

    def clear(self) -> None:
        self._cache.clear()


def extract_df_multilag_design(
    ds: SUSTech1123Adapter,
    provider: PaddedFrameProvider,
    runner: CropDinoRunner,
    df: pd.DataFrame,
    r_blind: int,
    include_f0: bool,
    lags: Sequence[int],
) -> np.ndarray:
    """Extract L6 ring-pooled stereo design matrix for dataframe rows (train or test)."""
    hole_px, _, tok_in_np, tok_out_np = make_hole_and_ring_masks(r_blind)
    tok_in_t = torch.from_numpy(tok_in_np).to(runner.ext.device)
    tok_out_t = torch.from_numpy(tok_out_np).to(runner.ext.device)
    offsets = (0,) + tuple(int(lg) for lg in lags)
    n = len(df)
    c_dim = runner.ext.embed_dim
    feats: dict[tuple[str, int], np.ndarray] = {
        (s, off): np.empty((n, 2 * c_dim), dtype=np.float16)
        for s in ("L", "R")
        for off in offsets
    }

    frs = df["frame"].to_numpy(int)
    for side in ("L", "R"):
        us = np.clip(np.round(df[f"u_{side}"].to_numpy(np.float64)).astype(int), 0, ds.w0 - 1)
        vs = np.clip(np.round(df[f"v_{side}"].to_numpy(np.float64)).astype(int), 0, ds.h0 - 1)
        frame_jobs: dict[int, list[tuple[int, int, int, int]]] = {}
        for ri in range(n):
            base_fr = int(frs[ri])
            for off in offsets:
                frame_jobs.setdefault(base_fr - off, []).append((off, ri, int(us[ri]), int(vs[ri])))

        buf_meta: list[tuple[int, int]] = []
        buf_crops: list[np.ndarray] = []

        def _flush():
            if not buf_meta:
                return
            arr = np.stack(buf_crops, axis=0)
            out = runner.forward_crops(arr, tok_in_t, tok_out_t, batch_size=BATCH_SIZE)["L6"]
            for k_idx, (of, ri) in enumerate(buf_meta):
                feats[(side, of)][ri] = out[k_idx]
            buf_meta.clear()
            buf_crops.clear()

        for fr in sorted(frame_jobs.keys()):
            pad_u8, _ = provider.get(side, fr)
            for of, ri, uc, vc in frame_jobs[fr]:
                crop = pad_u8[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
                if r_blind > 0:
                    crop[hole_px] = 128
                buf_meta.append((of, ri))
                buf_crops.append(crop)
                if len(buf_meta) >= 1024:
                    _flush()
        _flush()
        provider.clear()

    def _side_concat(off: int) -> np.ndarray:
        return np.hstack([feats[("L", off)].astype(np.float32), feats[("R", off)].astype(np.float32)])

    f0 = _side_concat(0)
    blocks = [f0] if include_f0 else []
    for lg in lags:
        blocks.append(f0 - _side_concat(int(lg)))
    return np.hstack(blocks).astype(np.float32)


def compute_decoder_oof_gain(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seg_tr: np.ndarray,
    decoder_kind: str,
) -> dict:
    """Nested 5-fold decoder predictions on 14.1–20 s training clusters.

    The locked model supplies the geometry, background and feature matrix.
    Only the ridge fit and penalty selection are cross-fitted here.
    """
    folds = make_group_folds(seg_tr, n_splits=5)
    oof_pred = np.zeros(len(y_tr), dtype=np.float64)
    fold_alphas = []
    for tr_m, va_m in folds:
        if decoder_kind == "group_cv":
            dec = GroupCVRidgeDecoder(n_splits=4).fit(X_tr[tr_m], y_tr[tr_m], seg_tr[tr_m])
        elif decoder_kind == "strict_zero":
            dec = ZeroInterceptRidgeDecoder(n_splits=4).fit(X_tr[tr_m], y_tr[tr_m], seg_tr[tr_m])
        else:
            raise ValueError(f"Unknown decoder_kind: {decoder_kind}")
        oof_pred[va_m] = dec.predict(X_tr[va_m]).astype(np.float64)
        fold_alphas.append(float(dec.info["best_alpha"]))

    m_oof = compute_metrics(oof_pred, y_tr)
    std_y = float(np.std(y_tr))
    std_oof = float(np.std(oof_pred))
    slope_oof = float(np.polyfit(y_tr, oof_pred, 1)[0])
    g_std = float(std_y / max(std_oof, 1e-6))
    g_inv_slope = float(1.0 / max(slope_oof, 1e-3))
    return {
        "oof_pred": oof_pred.astype(np.float32),
        "oof_RMSE": float(m_oof["RMSE"]),
        "oof_R2": float(m_oof["R2"]),
        "oof_r": float(m_oof["r"]),
        "oof_AmpR": float(m_oof["AmpR"]),
        "oof_slope": slope_oof,
        "g_std_oof": g_std,
        "g_inv_slope_oof": g_inv_slope,
        "fold_alphas": fold_alphas,
    }


def predict_grid_multilag(
    ds: SUSTech1123Adapter,
    provider: PaddedFrameProvider,
    runner: CropDinoRunner,
    frames: Sequence[int],
    uv_per_side: dict[str, np.ndarray],
    r_blind: int,
    include_f0: bool,
    lags: Sequence[int],
    linear_fn,
    mask_linear_fn=None,
) -> tuple[np.ndarray, float, np.ndarray | None]:
    """Predict (T, M) eta_mm on fixed regular physical grid nodes (plus optional MASK_ONLY control)."""
    hole_px, _, tok_in_np, tok_out_np = make_hole_and_ring_masks(r_blind)
    outside_hole_px = ~hole_px
    tok_in_t = torch.from_numpy(tok_in_np).to(runner.ext.device)
    tok_out_t = torch.from_numpy(tok_out_np).to(runner.ext.device)

    T = len(frames)
    M = len(uv_per_side["L"])
    offsets = (0,) + tuple(int(lg) for lg in lags)
    need_mask_ctrl = mask_linear_fn is not None

    uniq_frs = sorted({int(fr) - off for fr in frames for off in offsets})
    frame_feats: dict[tuple[str, int], np.ndarray] = {}
    frame_mask_feats: dict[tuple[str, int], np.ndarray] = {}
    rmf_vals = []

    for side in ("L", "R"):
        us = np.clip(np.round(uv_per_side[side][:, 0]).astype(int), 0, ds.w0 - 1)
        vs = np.clip(np.round(uv_per_side[side][:, 1]).astype(int), 0, ds.h0 - 1)
        buf_frs: list[int] = []
        buf_crops: list[np.ndarray] = []
        buf_mcrops: list[np.ndarray] = []

        def _flush():
            if not buf_frs:
                return
            arr = np.concatenate(buf_crops, axis=0)
            out = runner.forward_crops(arr, tok_in_t, tok_out_t, batch_size=BATCH_SIZE)["L6"]
            for k_idx, fr_k in enumerate(buf_frs):
                frame_feats[(side, fr_k)] = out[k_idx * M:(k_idx + 1) * M]
            if need_mask_ctrl:
                marr = np.concatenate(buf_mcrops, axis=0)
                mout = runner.forward_crops(marr, tok_in_t, tok_out_t, batch_size=BATCH_SIZE)["L6"]
                for k_idx, fr_k in enumerate(buf_frs):
                    frame_mask_feats[(side, fr_k)] = mout[k_idx * M:(k_idx + 1) * M]
            buf_frs.clear()
            buf_crops.clear()
            buf_mcrops.clear()

        fr_set_eval = {int(fr) for fr in frames}
        for fr in uniq_frs:
            pad_u8, pad_mask = provider.get(side, fr)
            crops = np.empty((M, CROP_SZ, CROP_SZ), dtype=np.uint8)
            mcrops = np.empty((M, CROP_SZ, CROP_SZ), dtype=np.uint8) if need_mask_ctrl else None
            need_rmf = fr in fr_set_eval
            for j in range(M):
                crops[j] = pad_u8[vs[j]:vs[j] + CROP_SZ, us[j]:us[j] + CROP_SZ]
                if need_rmf or need_mask_ctrl:
                    cm = pad_mask[vs[j]:vs[j] + CROP_SZ, us[j]:us[j] + CROP_SZ]
                    if need_rmf:
                        rmf_vals.append(float(cm[outside_hole_px].mean()))
                    if mcrops is not None:
                        mcrops[j] = cm * 255
            if r_blind > 0:
                crops[:, hole_px] = 128
                if mcrops is not None:
                    mcrops[:, hole_px] = 0
            buf_frs.append(fr)
            buf_crops.append(crops)
            if mcrops is not None:
                buf_mcrops.append(mcrops)
            if len(buf_frs) * M >= 1024:
                _flush()
        _flush()
        provider.clear()

    Z = np.empty((T, M), dtype=np.float32)
    Z_mask = np.empty((T, M), dtype=np.float32) if need_mask_ctrl else None
    for ti, fr in enumerate(frames):
        fr_i = int(fr)
        f0 = np.hstack([
            frame_feats[("L", fr_i)].astype(np.float32),
            frame_feats[("R", fr_i)].astype(np.float32),
        ])
        blocks = [f0] if include_f0 else []
        for lg in lags:
            fl = np.hstack([
                frame_feats[("L", fr_i - int(lg))].astype(np.float32),
                frame_feats[("R", fr_i - int(lg))].astype(np.float32),
            ])
            blocks.append(f0 - fl)
        Z[ti] = linear_fn(np.hstack(blocks))

        if need_mask_ctrl and Z_mask is not None:
            mf0 = np.hstack([
                frame_mask_feats[("L", fr_i)].astype(np.float32),
                frame_mask_feats[("R", fr_i)].astype(np.float32),
            ])
            mblocks = [mf0] if include_f0 else []
            for lg in lags:
                mfl = np.hstack([
                    frame_mask_feats[("L", fr_i - int(lg))].astype(np.float32),
                    frame_mask_feats[("R", fr_i - int(lg))].astype(np.float32),
                ])
                mblocks.append(mf0 - mfl)
            Z_mask[ti] = mask_linear_fn(np.hstack(mblocks))

    frame_feats.clear()
    frame_mask_feats.clear()
    mean_rmf = float(np.mean(rmf_vals)) if rmf_vals else 0.0
    return Z, mean_rmf, Z_mask


def build_or_load_cache(ds: SUSTech1123Adapter, raw2d_pack: dict, output_dir: Path, force_rebuild: bool = False) -> dict:
    """Compute (or load SHA-256 & sample-key verified cached) OOF gains + marked-scene grid pseudo-observations."""
    MODEL_R56_NPZ = output_dir / "locked_model_r56.npz"
    MODEL_ZDC_NPZ = output_dir / "locked_model_zerodc.npz"
    TRACES_ZDC_NPZ = output_dir / "zerodc_multilag_traces.npz"
    GRID_CACHE_NPZ = output_dir / "visual_physics_grid_cache.npz"
    exp_sig = expected_grid_cache_signature(MODEL_R56_NPZ, MODEL_ZDC_NPZ, TRACES_ZDC_NPZ, ds)
    for paths, offsets in (((MODEL_R56_NPZ,), (0, 4)), ((MODEL_ZDC_NPZ, TRACES_ZDC_NPZ), (0, 4, 8, 12, 16))):
        digest = locked_inputs(ds, offsets)
        for path in paths:
            with np.load(path) as data:
                if "input_digest" not in data or str(data["input_digest"]) != digest:
                    raise ValueError(f"Rebuild stale or unsigned locked inputs: {path}")
    if not force_rebuild and GRID_CACHE_NPZ.exists():
        with np.load(GRID_CACHE_NPZ, allow_pickle=False) as d:
            loaded = {k: d[k] for k in d.files}
        if verify_grid_cache_signature(loaded, exp_sig):
            print(f"[缓存] 已校验模型/标定/样本身份 SHA-256 指纹并加载网格缓存: {GRID_CACHE_NPZ}", flush=True)
            return loaded
        raise ValueError("Grid identity changed. Rebuild models and grid in a fresh output directory.")

    t0 = time.time()
    print("[步骤 1/2] 构建规则有标记场景网格 (训练窗 + 波浪测试窗 + 静水窗) & 校验冻结视觉模型...", flush=True)
    grid_spec = build_physical_dense_grid(
        ds.c0, ds.e1, ds.e2,
        GRID_U_BOUNDS, GRID_V_BOUNDS, GRID_STEP_MM,
        {"L": ds.project_left, "R": ds.project_right},
        ("L", "R"), ds.w0, ds.h0, 1.0, 1.0, ds.w0, ds.h0, margin_px=20,
    )
    xy_grid = grid_spec.xy_valid_mm.astype(np.float64)
    xyz_grid = ds.c0[None, :] + xy_grid[:, 0:1] * ds.e1[None, :] + xy_grid[:, 1:2] * ds.e2[None, :]
    grid_uv = {"L": ds.project_left(xyz_grid), "R": ds.project_right(xyz_grid)}

    train_grid_frs = [
        f for f in range(TRAIN_GRID_FR_START, TRAIN_GRID_FR_END + 1, TRAIN_GRID_FR_STEP)
        if all((f - off) in ds.map_l and (f - off) in ds.map_r for off in (0, 4, 8, 12, 16))
    ]
    wave_frs = [
        f for f in range(WAVE_FR_START, WAVE_FR_END + 1, WAVE_FR_STEP)
        if all((f - off) in ds.map_l and (f - off) in ds.map_r for off in (0, 4, 8, 12, 16))
    ]
    still_frs = [
        f for f in range(STILL_FR_START, STILL_FR_END + 1, STILL_FR_STEP)
        if all((f - off) in ds.map_l and (f - off) in ds.map_r for off in (0, 4, 8, 12, 16))
    ]
    train_grid_t = (np.asarray(train_grid_frs, dtype=np.float64) + 937.0) / 50.0
    wave_t = (np.asarray(wave_frs, dtype=np.float64) + 937.0) / 50.0
    still_t = (np.asarray(still_frs, dtype=np.float64) + 937.0) / 50.0
    print(
        f"  规则有标记场景网格: M={len(xy_grid)} 格点 ({grid_spec.valid_mask_2d.shape}) | "
        f"训练窗 T={len(train_grid_frs)} 帧 ({train_grid_t[0]:.2f}-{train_grid_t[-1]:.2f}s) | "
        f"波浪窗 T={len(wave_frs)} 帧 ({wave_t[0]:.2f}-{wave_t[-1]:.2f}s) | "
        f"静水窗 T={len(still_frs)} 帧 ({still_t[0]:.2f}-{still_t[-1]:.2f}s)",
        flush=True,
    )

    extractor = StreamingDinoExtractor()
    runner = CropDinoRunner(extractor, layers=("L6",))
    y_tr = ds.df_tr14["eta_mm"].to_numpy(np.float64)
    clus_tr = map_sustech_clusters(ds.df_tr14, raw2d_pack)
    clus_te = map_sustech_clusters(ds.df_primary, raw2d_pack)

    payload: dict[str, np.ndarray] = {
        "cache_signature_json": np.array(json.dumps(exp_sig, sort_keys=True)),
        "xy_grid_mm": xy_grid.astype(np.float32),
        "grid_uv_L": grid_uv["L"].astype(np.float64),
        "grid_uv_R": grid_uv["R"].astype(np.float64),
        "u_axis_mm": grid_spec.u_axis_mm.astype(np.float32),
        "v_axis_mm": grid_spec.v_axis_mm.astype(np.float32),
        "valid_mask_2d": grid_spec.valid_mask_2d,
        "train_grid_frs": np.asarray(train_grid_frs, dtype=np.int32),
        "train_grid_t": train_grid_t.astype(np.float64),
        "wave_frs": np.asarray(wave_frs, dtype=np.int32),
        "wave_t": wave_t.astype(np.float64),
        "still_frs": np.asarray(still_frs, dtype=np.int32),
        "still_t": still_t.astype(np.float64),
        "test_frame": ds.df_primary["frame"].to_numpy(np.int32),
        "test_seg_id": ds.df_primary["seg_id"].to_numpy(np.int32),
        "test_cluster_id": clus_te.astype(np.int32),
        "test_u_mm": ds.df_primary["u_mm"].to_numpy(np.float64),
        "test_v_mm": ds.df_primary["v_mm"].to_numpy(np.float64),
    }

    # --- Route 1: R=56 [f0, d4] locked_model_r56.npz ---
    print(f"\n[路线 1] R=56 [f0, d4] (locked_model_r56.npz): {len(np.unique(clus_tr))} 物理簇 OOF 增益 + 训练/波浪/静水网格 + MASK_ONLY 对照...", flush=True)
    with np.load(MODEL_R56_NPZ) as ck56:
        bgs_56 = {
            "L": (ck56["bg_L"].astype(np.float32), float(ck56["dscale_L"])),
            "R": (ck56["bg_R"].astype(np.float32), float(ck56["dscale_R"])),
        }
        w56 = ck56["w"].astype(np.float32)
        mu56 = ck56["mu"].astype(np.float32)
        sd56 = ck56["sd_safe"].astype(np.float32)
        act56 = ck56["active"].astype(np.float32)
        ym56 = float(ck56["ym"])
        mw56 = ck56["mask_w"].astype(np.float32)
        mmu56 = ck56["mask_mu"].astype(np.float32)
        msd56 = ck56["mask_sd_safe"].astype(np.float32)
        mact56 = ck56["mask_active"].astype(np.float32)
        mym56 = float(ck56["mask_ym"])
        ref_pred_56 = align_predictions_by_sample_keys(
            ck56["test_frame"], ck56["test_seg_id"], ck56["test_u_mm"], ck56["test_v_mm"],
            ck56["test_eta_pred"], ds.df_primary,
        )
        ref_mask_pred_56 = align_predictions_by_sample_keys(
            ck56["test_frame"], ck56["test_seg_id"], ck56["test_u_mm"], ck56["test_v_mm"],
            ck56["test_eta_mask_pred"], ds.df_primary,
        )

    def _lin_r56(X: np.ndarray) -> np.ndarray:
        return (((X - mu56) / sd56) * act56) @ w56 + ym56

    def _lin_mask_r56(X: np.ndarray) -> np.ndarray:
        return (((X - mmu56) / msd56) * mact56) @ mw56 + mym56

    prov56 = PaddedFrameProvider(ds, bgs_56)
    t_r1 = time.time()
    X_tr_56 = extract_df_multilag_design(ds, prov56, runner, ds.df_tr14, r_blind=56, include_f0=True, lags=(4,))
    oof56 = compute_decoder_oof_gain(X_tr_56, y_tr, clus_tr, decoder_kind="group_cv")
    del X_tr_56
    gc.collect()
    print(f"  [R56 Cluster OOF 增益] OOF RMSE={oof56['oof_RMSE']:.2f} mm, R2={oof56['oof_R2']:+.3f}, "
          f"slope={oof56['oof_slope']:.3f} => g_std={oof56['g_std_oof']:.3f}, g_inv_slope={oof56['g_inv_slope_oof']:.3f} ({time.time() - t_r1:.1f}s)",
          flush=True)

    t_g1 = time.time()
    Z_tr_56, _, _ = predict_grid_multilag(
        ds, prov56, runner, train_grid_frs, grid_uv, r_blind=56, include_f0=True, lags=(4,), linear_fn=_lin_r56
    )
    Z_wave_56, rmf_wave_56, Z_wave_mask_56 = predict_grid_multilag(
        ds, prov56, runner, wave_frs, grid_uv, r_blind=56, include_f0=True, lags=(4,),
        linear_fn=_lin_r56, mask_linear_fn=_lin_mask_r56,
    )
    Z_still_56, rmf_still_56, _ = predict_grid_multilag(
        ds, prov56, runner, still_frs, grid_uv, r_blind=56, include_f0=True, lags=(4,), linear_fn=_lin_r56
    )
    print(f"  [R56 网格完成] train={Z_tr_56.shape} (std={Z_tr_56.std():.2f}), wave={Z_wave_56.shape} (std={Z_wave_56.std():.2f}), "
          f"mask_ctrl_std={Z_wave_mask_56.std():.2f}, rmf={rmf_wave_56:.4f} ({time.time() - t_g1:.1f}s)", flush=True)

    payload.update({
        "r56_test_pred_b0": ref_pred_56.astype(np.float32),
        "r56_test_pred_mask_b0": ref_mask_pred_56.astype(np.float32),
        "r56_oof_pred": oof56["oof_pred"],
        "r56_oof_meta": np.array([
            oof56["oof_RMSE"], oof56["oof_R2"], oof56["oof_r"],
            oof56["oof_AmpR"], oof56["oof_slope"], oof56["g_std_oof"], oof56["g_inv_slope_oof"],
        ], dtype=np.float64),
        "r56_Z_train": Z_tr_56.astype(np.float32),
        "r56_Z_wave": Z_wave_56.astype(np.float32),
        "r56_Z_wave_mask": Z_wave_mask_56.astype(np.float32),
        "r56_Z_still": Z_still_56.astype(np.float32),
        "r56_grid_rmf": np.float64(rmf_wave_56),
        "r56_still_rmf": np.float64(rmf_still_56),
    })

    # --- Route 2: R=88 StrictZeroDC (4,8,12,16) locked_model_zerodc.npz ---
    print(f"\n[路线 2] R=88 StrictZeroDC (4,8,12,16): {len(np.unique(clus_tr))} 物理簇 OOF 增益 + 训练/波浪/静水网格 + MASK_ONLY 对照...",
          flush=True)
    with np.load(MODEL_ZDC_NPZ) as ckz:
        bgs_z = {
            "L": (ckz["bg_L"].astype(np.float32), float(ckz["dscale_L"])),
            "R": (ckz["bg_R"].astype(np.float32), float(ckz["dscale_R"])),
        }
        w88 = ckz["R88_w"].astype(np.float32)
        rms88 = ckz["R88_rms_safe"].astype(np.float32)
        act88 = ckz["R88_active"].astype(np.float32)
        lags88 = tuple(int(x) for x in ckz["R88_lags"].tolist())
        mw88 = ckz["R88_mask_w"].astype(np.float32)
        mrms88 = ckz["R88_mask_rms_safe"].astype(np.float32)
        mact88 = ckz["R88_mask_active"].astype(np.float32)
        ref_mask_pred_88 = align_predictions_by_sample_keys(
            ckz["test_frame"], ckz["test_seg_id"], ckz["test_u_mm"], ckz["test_v_mm"],
            ckz["R88_mask_pred_te"], ds.df_primary,
        )
    with np.load(TRACES_ZDC_NPZ) as tr_z:
        ref_pred_88 = align_predictions_by_sample_keys(
            tr_z["test_frame"], tr_z["test_seg_id"], tr_z["test_u_mm"], tr_z["test_v_mm"],
            tr_z["pred_te_R88_strict"], ds.df_primary,
        )

    def _lin_r88(X: np.ndarray) -> np.ndarray:
        return ((X / rms88) * act88) @ w88

    def _lin_mask_r88(X: np.ndarray) -> np.ndarray:
        return ((X / mrms88) * mact88) @ mw88

    prov88 = PaddedFrameProvider(ds, bgs_z)
    t_r2 = time.time()
    X_te_88_chk = extract_df_multilag_design(
        ds, prov88, runner, ds.df_primary, r_blind=88, include_f0=False, lags=lags88
    )
    pred_88_chk = _lin_r88(X_te_88_chk).astype(np.float64)
    max_diff_88 = float(np.max(np.abs(pred_88_chk - ref_pred_88)))
    print(f"  [R88 数值一致性校验] max|recomputed - archived| = {max_diff_88:.6f} mm", flush=True)
    if max_diff_88 > 1e-2:
        raise RuntimeError(f"R88 consistency mismatch: max_diff={max_diff_88:.4f} mm")
    del X_te_88_chk

    X_tr_88 = extract_df_multilag_design(
        ds, prov88, runner, ds.df_tr14, r_blind=88, include_f0=False, lags=lags88
    )
    oof88 = compute_decoder_oof_gain(X_tr_88, y_tr, clus_tr, decoder_kind="strict_zero")
    del X_tr_88
    gc.collect()
    print(f"  [R88 Cluster OOF 增益] OOF RMSE={oof88['oof_RMSE']:.2f} mm, R2={oof88['oof_R2']:+.3f}, "
          f"slope={oof88['oof_slope']:.3f} => g_std={oof88['g_std_oof']:.3f}, g_inv_slope={oof88['g_inv_slope_oof']:.3f} ({time.time() - t_r2:.1f}s)",
          flush=True)

    t_g2 = time.time()
    Z_tr_88, _, _ = predict_grid_multilag(
        ds, prov88, runner, train_grid_frs, grid_uv, r_blind=88, include_f0=False, lags=lags88, linear_fn=_lin_r88
    )
    Z_wave_88, rmf_wave_88, Z_wave_mask_88 = predict_grid_multilag(
        ds, prov88, runner, wave_frs, grid_uv, r_blind=88, include_f0=False, lags=lags88,
        linear_fn=_lin_r88, mask_linear_fn=_lin_mask_r88,
    )
    Z_still_88, rmf_still_88, _ = predict_grid_multilag(
        ds, prov88, runner, still_frs, grid_uv, r_blind=88, include_f0=False, lags=lags88, linear_fn=_lin_r88
    )
    print(f"  [R88 网格完成] train={Z_tr_88.shape} (std={Z_tr_88.std():.2f}), wave={Z_wave_88.shape} (std={Z_wave_88.std():.2f}), "
          f"mask_ctrl_std={Z_wave_mask_88.std():.2f} | 静水 mean={Z_still_88.mean():+.2f} mm, RMSE0={np.sqrt(np.mean(Z_still_88**2)):.2f} mm "
          f"({time.time() - t_g2:.1f}s)", flush=True)

    payload.update({
        "r88_test_pred_b0": ref_pred_88.astype(np.float32),
        "r88_test_pred_mask_b0": ref_mask_pred_88.astype(np.float32),
        "r88_oof_pred": oof88["oof_pred"],
        "r88_oof_meta": np.array([
            oof88["oof_RMSE"], oof88["oof_R2"], oof88["oof_r"],
            oof88["oof_AmpR"], oof88["oof_slope"], oof88["g_std_oof"], oof88["g_inv_slope_oof"],
        ], dtype=np.float64),
        "r88_Z_train": Z_tr_88.astype(np.float32),
        "r88_Z_wave": Z_wave_88.astype(np.float32),
        "r88_Z_wave_mask": Z_wave_mask_88.astype(np.float32),
        "r88_Z_still": Z_still_88.astype(np.float32),
        "r88_grid_rmf": np.float64(rmf_wave_88),
        "r88_still_rmf": np.float64(rmf_still_88),
    })

    payload["payload_sha256"] = np.array(grid_payload_digest(payload))
    np.savez_compressed(GRID_CACHE_NPZ, **payload)
    print(f"[缓存已落盘 (含 SHA-256 签名)] {GRID_CACHE_NPZ} (总视觉推理耗时 {time.time() - t0:.1f}s)", flush=True)
    del extractor, runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def predict_spacetime_gaussian_smoother(
    xy_grid_mm: np.ndarray,
    wave_t: np.ndarray,
    Z_wave: np.ndarray,
    query_xyt: np.ndarray,
    sigma_xy: float = GAUSS_SIGMA_XY_MM,
    sigma_t: float = GAUSS_SIGMA_T_S,
) -> np.ndarray:
    """Separable local spatio-temporal Gaussian kernel regression on the marked-scene grid."""
    du = query_xyt[:, 0:1] - xy_grid_mm[None, :, 0]
    dv = query_xyt[:, 1:2] - xy_grid_mm[None, :, 1]
    W_sp = np.exp(-0.5 * (du * du + dv * dv) / (sigma_xy * sigma_xy))
    W_sp /= np.maximum(W_sp.sum(axis=1, keepdims=True), 1e-12)

    dt = query_xyt[:, 2:3] - wave_t[None, :]
    W_tm = np.exp(-0.5 * (dt * dt) / (sigma_t * sigma_t))
    W_tm[W_tm <= 1e-6] = 0.
    W_tm /= np.maximum(W_tm.sum(axis=1, keepdims=True), 1e-12)

    tmp = W_tm @ Z_wave
    return np.sum(tmp * W_sp, axis=1)


def compute_grid_smoother_shrinkage(
    xy_grid_mm: np.ndarray,
    wave_t: np.ndarray,
    Z_wave: np.ndarray,
    sigma_xy: float = GAUSS_SIGMA_XY_MM,
    sigma_t: float = GAUSS_SIGMA_T_S,
    sample_cap: int = 4096,
) -> float:
    """Measure Gaussian smoother's empirical std attenuation purely on unlabeled grid Z_wave (zero GT)."""
    T, M = Z_wave.shape
    uu = np.broadcast_to(xy_grid_mm[None, :, 0], (T, M)).ravel()
    vv = np.broadcast_to(xy_grid_mm[None, :, 1], (T, M)).ravel()
    tt = np.broadcast_to(wave_t[:, None], (T, M)).ravel()
    z_flat = Z_wave.ravel()
    if len(z_flat) > sample_cap:
        idx = np.linspace(0, len(z_flat) - 1, sample_cap, dtype=int)
    else:
        idx = np.arange(len(z_flat), dtype=int)
    q_grid = np.column_stack([uu[idx], vv[idx], tt[idx]])
    z_smooth = predict_spacetime_gaussian_smoother(xy_grid_mm, wave_t, Z_wave, q_grid, sigma_xy, sigma_t)
    raw_std = float(np.std(z_flat[idx]))
    sm_std = float(np.std(z_smooth))
    if raw_std < 1e-8 or sm_std < 1e-8:
        return 1.0
    return float(sm_std / raw_std)


def query_geometry_stencil(query_uv, grid_uv, radius, margin=SUSTECH_HALO_PX):
    """Predefined region around the query in each image. No target measurements."""
    keep = np.ones(len(grid_uv["L"]), dtype=bool)
    for side in ("L", "R"):
        dx, dy = np.abs(grid_uv[side] - query_uv[side]).T
        keep &= ((np.hypot(dx, dy) < radius - margin)
                 | (dx > HALF + margin) | (dy > HALF + margin))
    return keep


def training_envelope(df_train, pack, offsets):
    """Bound imaged displacement from a plane query for each signed frame lag.

    Use both extrema of training tracks only, expanded by the maximum compact
    component extent (10 px) and the mask dilation on either axis. Test motion
    may exceed the training envelope. Observed intersections are audited separately.
    """
    reach = int(np.ceil(50 * GAUSS_SIGMA_T_S * np.sqrt(-2 * np.log(1e-6))))
    lo, hi = int(df_train.frame.min()), int(df_train.frame.max())
    pad = 10 + SUSTECH_1123_MASK.dilate_px // 2
    boxes = {}
    for j, side in enumerate(("L", "R")):
        tracks = pack["track_uv"][side]
        samples = [(pack["seg_to_lr"][r.seg_id][j], int(r.frame), getattr(r, "u_"+side), getattr(r, "v_"+side))
                   for r in df_train.itertuples(index=False)]
        by_lag = {}
        for lag in range(-reach-max(offsets), reach+1):
            xy = [(pt[0]-u, pt[1]-v) for tid, fr, u, v in samples if lo <= fr+lag <= hi
                  and (pt := tracks.get((tid, fr+lag))) is not None]
            if xy:
                by_lag[lag] = np.array([np.min(xy, axis=0)-pad, np.max(xy, axis=0)+pad])
        for shift in range(-reach, reach+1):
            if all(shift-off in by_lag for off in offsets):
                lags = np.array([by_lag[shift-off] for off in offsets])
                boxes[side, shift] = np.array([lags[:, 0].min(0), lags[:, 1].max(0)])
    return boxes


def envelope_stencil(query, grid, radius, boxes, shifts):
    """Every possible pixel in each box must be in the disk or outside the crop."""
    keep = np.ones((len(shifts), len(grid["L"])), bool)
    for side in ("L", "R"):
        if not len(shifts):
            break
        limits = np.array([boxes.get((side, s), np.full((2, 2), np.nan)) for s in shifts])
        relative = query[side] - grid[side]
        lo = relative[None] + limits[:, 0, None, :]
        hi = relative[None] + limits[:, 1, None, :]
        outside = ((hi < -HALF) | (lo >= HALF)).any(axis=2)
        within = np.sum(np.maximum(lo**2, hi**2), axis=2) <= radius**2
        keep &= outside | within
    return keep


def audit_grid_stencils(df, w0, h0, pack, xy_grid, uv_l, uv_r, wave_frs, wave_t,
                        visual, mask_only, radius, offsets, wrong_time=None, *, boxes=None):
    """Compute paired controls. Every nonzero-weight node is audited at every lag.

    Unknown denotes at least one missing track or ambiguous component. A known
    overlap takes precedence when classifying a node. Flags also report missing
    evidence independently. No valid support yields NaN, never a B0 fallback.
    """
    grid = {s: np.clip(np.round(uv), 0, [w0-1, h0-1]).astype(int)
            for s, uv in (("L", uv_l), ("R", uv_r))}
    pixels = pack["footprints"]
    cached_hits = {}
    results = []
    for row in df.itertuples(index=False):
        query = {s: np.array([getattr(row, "u_"+s), getattr(row, "v_"+s)]) for s in ("L", "R")}
        fixed = query_geometry_stencil(query, grid, radius)
        spatial = np.exp(-0.5 * np.sum((xy_grid - [row.u_mm, row.v_mm])**2, axis=1) / GAUSS_SIGMA_XY_MM**2)
        times = {"sync": row.t_s}
        if wrong_time is not None:
            times["wrong_time"] = row.t_s + (wrong_time[row.frame] - row.frame) / 50.
        for timing, t in times.items():
            temporal = np.exp(-0.5 * ((wave_t-t) / GAUSS_SIGMA_T_S)**2)
            active = np.flatnonzero(temporal > 1e-6)
            weights = temporal[active, None] * spatial
            exposed = np.zeros(weights.shape, bool)
            missing = np.zeros(len(active), bool)
            ambiguous = np.zeros(len(active), bool)
            lr = pack["seg_to_lr"].get(row.seg_id, (None, None))
            for j, ti in enumerate(active):
                for side, tid in zip(("L", "R"), lr):
                    for off in offsets:
                        fr = int(wave_frs[ti]) - off
                        key = side, tid, fr
                        if (tid, fr) not in pack["track_uv"][side]:
                            missing[j] = True
                        elif pixels.get(key) is None:
                            ambiguous[j] = True
                        else:
                            if key not in cached_hits:
                                cached_hits[key] = footprint_hits_crop(pixels[key], grid[side], radius)
                            exposed[j] |= cached_hits[key]
            unknown = (missing | ambiguous)[:, None] & ~exposed
            clean = ~(unknown | exposed)
            templates = [("Full", True), ("Query", fixed), ("Observed", clean)]
            if boxes is not None:
                base = row.frame if timing == "sync" else wrong_time[row.frame]
                guarded = envelope_stencil(query, grid, radius, boxes, wave_frs[active]-base)
                templates.append(("Guarded", guarded))
            for template, allowed in templates:
                w = weights * allowed
                total = w.sum()
                supported = total > 1e-8
                normalized = w / total if supported else np.zeros_like(w)
                results.append(dict(
                    frame=row.frame, seg_id=row.seg_id, u_mm=row.u_mm, v_mm=row.v_mm,
                    timing=timing, template=template, query_time=t, supported=bool(supported),
                    fallback=False, n_nodes=int(np.count_nonzero(normalized)),
                    weight_sum=total, retained=total/max(weights.sum(), 1e-12),
                    overlap_weight=normalized[exposed].sum(), unknown_weight=normalized[unknown].sum(),
                    missing_track_weight=normalized[missing].sum(),
                    ambiguous_component_weight=normalized[ambiguous].sum(),
                    visual=float((normalized * visual[active]).sum()) if supported else np.nan,
                    mask_only=float((normalized * mask_only[active]).sum()) if supported else np.nan,
                ))
    return pd.DataFrame(results)


def report_stencils(ds, pack, xy_grid, uv_l, uv_r, wave_frs, wave_t, visual, mask_only,
                    radius, offsets, pred_b0, gain, slope, out, provenance):
    """Publish per-query support and paired ablations on the same supported samples."""
    df = ds.df_primary
    y = df.eta_mm.to_numpy()
    groups = map_sustech_clusters(df, pack)
    attach_sustech_footprints(ds, pack, df, offsets, frames=np.union1d(wave_frs, df.frame))
    single = audit_sustech_raw2d_multiframe(df, ds.w0, ds.h0, pack, radius, offsets)
    boxes = training_envelope(ds.df_tr14, pack, offsets)
    detail = audit_grid_stencils(df, ds.w0, ds.h0, pack, xy_grid, uv_l, uv_r, wave_frs,
                                 wave_t, visual, mask_only, radius, offsets, ds.test_wt_perm, boxes=boxes)
    detail["provenance"] = provenance
    n_variants = len(detail) // len(df)
    detail["b0_footprint"] = np.repeat(np.select(
        [single["mask_footprint_pass"], single["mask_footprint_breach"]],
        ["pass", "overlap"], default="unknown"), n_variants)
    detail["b0"] = np.repeat(pred_b0, n_variants)
    detail["eta_mm"] = np.repeat(y, n_variants)
    detail["cluster"] = np.repeat(groups, n_variants)
    # Audit the entire fixed prediction after inference. Do not remove selected
    # nodes using the target and renormalize the remaining weights for this score.
    guarded = detail[(detail.template == "Guarded") & (detail.timing == "sync")].copy()
    guarded["status"] = np.select(
        [~guarded.supported, guarded.overlap_weight > 0, guarded.unknown_weight > 0],
        ["unsupported", "overlap", "unknown"], default="checked")
    accepted = guarded.status == "checked"
    for channel in ("visual", "mask_only"):
        guarded[channel] = guarded[channel].where(accepted)
    guarded["b0"] = guarded.b0.where(accepted & (guarded.b0_footprint == "pass"))
    guarded.to_csv(out / f"r{radius}_guarded_checked.csv", index=False)
    detail.to_csv(out / f"r{radius}_stencil_predictions.csv", index=False)
    rows = []
    comparisons = {}
    by = {(tpl, timing): g.reset_index(drop=True)
          for (tpl, timing), g in detail.groupby(["template", "timing"])}
    templates = ("Full", "Query", "Guarded", "Observed")
    common = np.logical_and.reduce([by[name, "sync"].supported.to_numpy() for name in templates])
    for template in templates:
        sync = by[template, "sync"]
        wt = by[template, "wrong_time"]
        valid = sync.supported.to_numpy()
        subsets = {"supported": valid,
                   "overlap": valid & (sync.overlap_weight.to_numpy() > 0),
                   "unknown_only": valid & (sync.overlap_weight.to_numpy() == 0) & (sync.unknown_weight.to_numpy() > 0),
                   "all_checked": valid & (sync.overlap_weight.to_numpy() == 0) & (sync.unknown_weight.to_numpy() == 0),
                   "both_times": valid & wt.supported.to_numpy(),
                   "common_templates": common,
                   "checked_with_b0": valid & (sync.overlap_weight.to_numpy() == 0)
                                      & (sync.unknown_weight.to_numpy() == 0) & single["mask_footprint_pass"],
                   "unsupported": ~valid}
        for subset, sel in subsets.items():
            row = dict(template=template, subset=subset, n=int(sel.sum()), provenance=provenance,
                       n_clusters=len(np.unique(groups[sel])), vp=gain, slope=slope)
            rows.append(row)
            if not sel.any():
                continue
            row["b0_rmse"] = float(np.sqrt(np.mean((pred_b0[sel]-y[sel])**2)))
            if subset == "unsupported":
                continue
            for timing, source in (("sync", sync), ("wrong_time", wt)):
                if timing == "wrong_time" and subset != "both_times":
                    continue
                for channel in ("visual", "mask_only"):
                    for stage, factor in (("raw", 1.), ("vp", gain), ("vp_slope", gain*slope)):
                        pred = source[channel].to_numpy()[sel] * factor
                        key = f"{timing}_{channel}_{stage}"
                        row[key+"_rmse"] = float(np.sqrt(np.mean((pred-y[sel])**2)))
                        if sel.sum() >= 3:
                            row[key+"_r2"] = compute_metrics(pred, y[sel])["R2"]
            if subset in ("supported", "checked_with_b0") and row["n_clusters"] >= 2:
                a = sync.visual.to_numpy()[sel] * gain*slope
                for label, b in (("b0", pred_b0), ("mask", sync.mask_only.to_numpy()*gain*slope)):
                    suffix = "" if subset == "supported" else "_checked"
                    comparisons[template+"_vs_"+label+suffix] = paired_cluster_bootstrap(y[sel], a, b[sel], groups[sel])
    pd.DataFrame(rows).to_csv(out / f"r{radius}_stencil_summary.csv", index=False)
    summary = dict(provenance=provenance, paired_vp_slope=comparisons,
                   n_b0_footprint={k: single["n_footprint_"+k] for k in ("pass", "breach", "unknown")},
                   b0_metrics=summarize_swallow_subsets(y, pred_b0, single),
                   n_fallback=0, temporal_cutoff=1e-6,
                   train_boxes_px={f"{side}_{lag}": lim.tolist() for (side, lag), lim in boxes.items()},
                   interpretation="Observed uses target tracks. Query uses plane projections. Full uses all spatial nodes. "
                                  "Guarded uses a training-only displacement envelope for every contributing time and lag. "
                                  "Compact components only; missing evidence excluded from Observed. Other cues may remain.")
    (out / f"r{radius}_stencil_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return by["Query", "sync"], summary


def fit_field_model(
    xy_grid_mm: np.ndarray,
    wave_t: np.ndarray,
    Z_wave: np.ndarray,
    lambda_phys: float,
    c_init: float,
    learn_c: bool,
    sigmas: tuple[float, float, float] = PINN_SIGMAS,
    epochs: int = PINN_EPOCHS,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[PINNWaveV2, dict[str, tuple[float, float]]]:
    """Train PINNWaveV2 (or isomorphic no-PDE Fourier-MLP when lambda_phys == 0.0) on grid."""
    T, M = Z_wave.shape
    uu = np.broadcast_to(xy_grid_mm[None, :, 0], (T, M)).ravel()
    vv = np.broadcast_to(xy_grid_mm[None, :, 1], (T, M)).ravel()
    tt = np.broadcast_to(wave_t[:, None], (T, M)).ravel()
    pts = np.column_stack([uu, vv, tt]).astype(np.float32)
    eta = Z_wave.ravel()[:, None].astype(np.float32)

    bounds = {
        "x": (float(xy_grid_mm[:, 0].min()), float(xy_grid_mm[:, 0].max())),
        "y": (float(xy_grid_mm[:, 1].min()), float(xy_grid_mm[:, 1].max())),
        "t": (float(wave_t.min()), float(wave_t.max())),
    }
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PINNWaveV2(
        bounds=bounds,
        hidden_layers=3,
        hidden_units=64,
        num_freqs=128,
        sigmas=sigmas,
        learn_B=True,
        c_init=c_init,
        learn_c=learn_c,
    )
    model = train_pinn(
        model,
        torch.from_numpy(pts),
        torch.from_numpy(eta),
        bounds=bounds,
        epochs=epochs,
        lr=1e-3,
        lambda_phys=lambda_phys,
        n_colloc=PINN_N_COLLOC,
        mode="shallow",
        warmup_frac=0.35,
        log_every=1500,
        device=device,
        seed=seed,
    )
    model.eval()
    return model, bounds


@torch.no_grad()
def eval_model_at_xyt(model: PINNWaveV2, xyt: np.ndarray, device: str = "cuda") -> np.ndarray:
    t_in = torch.from_numpy(np.asarray(xyt, dtype=np.float32))
    outs = []
    for i in range(0, len(t_in), 8192):
        outs.append(model.predict(t_in[i:i + 8192].to(device)).cpu().numpy())
    return np.concatenate(outs, axis=0).ravel().astype(np.float64)


def evaluate_prediction_row(
    route_name: str,
    method_name: str,
    df_te: pd.DataFrame,
    y_te: np.ndarray,
    clus_te: np.ndarray,
    raw2d_audit_te: dict,
    pred: np.ndarray,
    ds: SUSTech1123Adapter,
    extra: dict | None = None,
) -> dict:
    m = compute_metrics(pred, y_te)
    ci = cluster_bootstrap_metrics(y_te, pred, clus_te, n_boot=2000, seed=2026)
    diag = compute_extended_diagnostics(df_te, y_te, pred, ds.sides, ds.w0, ds.h0)
    sub_sw = summarize_swallow_subsets(y_te, pred, raw2d_audit_te)
    row = {
        "route": route_name,
        "method": method_name,
        "n_clusters_te": int(ci["n_clusters"]),
        "RMSE": float(m["RMSE"]),
        "R2": float(m["R2"]),
        "r": float(m["r"]),
        "AmpR": float(m["AmpR"]),
        "R2_ci_lo": float(ci["R2_ci_lo"]),
        "R2_ci_hi": float(ci["R2_ci_hi"]),
        "RMSE_ci_lo": float(ci["RMSE_ci_lo"]),
        "RMSE_ci_hi": float(ci["RMSE_ci_hi"]),
        "scope": "single_point" if method_name.startswith(("M0", "B0", "B1")) else "marked_scene_grid",
        **({"center_margin_N": sub_sw["verified_safe_N"],
            **{k: v for k, v in sub_sw.items() if k.startswith("footprint_")}}
           if method_name.startswith(("M0", "B0", "B1")) else {}),
        "slope": float(diag["slope"]),
        "ext_RMSE": float(diag["ext_RMSE"]),
        "ext_AmpR": float(diag["ext_AmpR"]),
        "frame_mean_R2": float(diag["frame_mean_R2"]),
        "within_frame_spatial_R2": float(diag["within_frame_spatial_R2"]),
        "interior_R2": float(diag["interior_R2"]),
        "interior_RMSE": float(diag["interior_RMSE"]),
    }
    if extra:
        row.update(extra)
    return row


def run_route_study(
    route_tag: str,
    route_label: str,
    r_blind: int,
    offsets: Sequence[int],
    pred_b0: np.ndarray,
    pred_mask_b0: np.ndarray,
    oof_meta: np.ndarray,
    Z_train: np.ndarray,
    train_grid_t: np.ndarray,
    Z_wave: np.ndarray,
    Z_wave_mask: np.ndarray,
    wave_frs: np.ndarray,
    grid_rmf: float,
    xy_grid_mm: np.ndarray,
    grid_uv_L: np.ndarray,
    grid_uv_R: np.ndarray,
    wave_t: np.ndarray,
    ds: SUSTech1123Adapter,
    raw2d_pack: dict,
    c_train_mm_s: float,
    device: str,
    output_dir: Path,
    Z_still: np.ndarray | None = None,
    still_t: np.ndarray | None = None,
) -> dict:
    """Execute B0-B4 ladder + MASK_ONLY grid control + fixed query + frozen train gain."""
    df_te = ds.df_primary
    y_te = df_te["eta_mm"].to_numpy(np.float64)
    clus_te = map_sustech_clusters(df_te, raw2d_pack)
    attach_sustech_footprints(ds, raw2d_pack, df_te, offsets)
    raw2d_audit_te = audit_sustech_raw2d_multiframe(
        df_te, ds.w0, ds.h0, raw2d_pack, r_blind, offsets=offsets, halo_px=SUSTECH_HALO_PX
    )
    xyt_te = np.column_stack([
        df_te["u_mm"].to_numpy(np.float64),
        df_te["v_mm"].to_numpy(np.float64),
        df_te["t_s"].to_numpy(np.float64),
    ])

    oof_rmse, oof_r2, oof_r, oof_ampr, oof_slope, g_std, g_inv_slope = [float(x) for x in oof_meta]
    # Freeze Gaussian variance-preservation gain strictly on 14.1-20.0s training-window grid (zero test/still adaptation)
    emp_shrink_train = compute_grid_smoother_shrinkage(xy_grid_mm, train_grid_t, Z_train)
    vp_gain_frozen = 1.0 / emp_shrink_train
    emp_shrink_wave = compute_grid_smoother_shrinkage(xy_grid_mm, wave_t, Z_wave)
    vp_gain_wave_diag = 1.0 / emp_shrink_wave
    print(f"\n{'=' * 102}", flush=True)
    print(
        f"[{route_label}] Cluster OOF(14.1-20s): RMSE={oof_rmse:.2f} mm, R2={oof_r2:+.3f}, "
        f"g_std={g_std:.3f}, g_inv_slope={g_inv_slope:.3f} | "
        f"Frozen Train Gauss shrink={emp_shrink_train:.4f} (vp_gain_frozen={vp_gain_frozen:.3f}, wave_diag={vp_gain_wave_diag:.3f})",
        flush=True,
    )
    print(f"{'=' * 102}", flush=True)

    preds: dict[str, np.ndarray] = {}
    rows: list[dict] = []

    # M0 & M2a: Same-grid MASK_ONLY silhouette control
    preds["M0_MaskOnly_SinglePt"] = pred_mask_b0.astype(np.float64)
    pred_mask_gauss = predict_spacetime_gaussian_smoother(xy_grid_mm, wave_t, Z_wave_mask, xyt_te)
    preds["M2a_Grid_MaskOnly_VarPres"] = pred_mask_gauss * vp_gain_frozen

    # B0: Raw frozen blind-hole DINOv3
    preds["B0_Raw_Visual"] = pred_b0.astype(np.float64)
    # B1: Pure statistical OOF gain (no spatial smoothing)
    preds["B1a_Raw_x_gStd"] = pred_b0 * g_std
    preds["B1b_Raw_x_gSlope"] = pred_b0 * g_inv_slope

    query, stencil_audit = report_stencils(
        ds, raw2d_pack, xy_grid_mm, grid_uv_L, grid_uv_R, wave_frs, wave_t, Z_wave, Z_wave_mask,
        r_blind, offsets, pred_b0, vp_gain_frozen, g_inv_slope, output_dir, "v4_signed_grid")
    if not query.supported.all():
        raise ValueError("Missing fixed-query support; see the separate stencil support report.")
    preds["B2_Query_Raw"] = query.visual.to_numpy()
    preds["B2_Query_VP"] = query.visual.to_numpy() * vp_gain_frozen
    preds["M2_Query_VP"] = query.mask_only.to_numpy() * vp_gain_frozen
    preds["B2_Query_x_gStd"] = preds["B2_Query_VP"] * g_std
    preds["B2_Query_x_gSlope"] = preds["B2_Query_VP"] * g_inv_slope

    # B2a: Full-grid local spatio-temporal Gaussian kernel smoother (using frozen training-grid vp_gain)
    pred_gauss = predict_spacetime_gaussian_smoother(xy_grid_mm, wave_t, Z_wave, xyt_te)
    pred_gauss_vp = pred_gauss * vp_gain_frozen
    preds["B2a_Grid_Gauss_Raw"] = pred_gauss
    preds["B2a_Grid_Gauss_VarPres"] = pred_gauss_vp
    preds["B2a_VarPres_x_gStd"] = pred_gauss_vp * g_std
    preds["B2a_VarPres_x_gSlope"] = pred_gauss_vp * g_inv_slope

    # B2b: Isomorphic unregularized Fourier-MLP (lambda_phys = 0.0, 3 seeds)
    mlp_seed_preds = []
    mlp_model_s0 = None
    for sd in PINN_SEEDS:
        print(f"  -> 训练 B2b_NoPDE_MLP (lam=0.0, seed={sd})...", flush=True)
        m_mlp, _ = fit_field_model(
            xy_grid_mm, wave_t, Z_wave, lambda_phys=0.0,
            c_init=PINN_C_INIT, learn_c=False, seed=sd, device=device,
        )
        p_s = eval_model_at_xyt(m_mlp, xyt_te, device=device)
        mlp_seed_preds.append(p_s)
        if sd == 0:
            mlp_model_s0 = m_mlp
    preds["B2b_NoPDE_MLP"] = mlp_seed_preds[0]
    preds["B2b_NoPDE_MLP_x_gStd"] = mlp_seed_preds[0] * g_std
    preds["B2b_NoPDE_MLP_x_gSlope"] = mlp_seed_preds[0] * g_inv_slope

    # B3: 2D Wave-Equation PINN (learn_c=True from biased c_init=1500, lam=1.0, 3 seeds)
    pinn_seed_preds = []
    pinn_seed_c = []
    pinn_model_s0 = None
    for sd in PINN_SEEDS:
        print(f"  -> 训练 B3_PINN_LearnC (lam=1.0, c_init={PINN_C_INIT:.0f}, seed={sd})...", flush=True)
        m_pinn, _ = fit_field_model(
            xy_grid_mm, wave_t, Z_wave, lambda_phys=1.0,
            c_init=PINN_C_INIT, learn_c=True, seed=sd, device=device,
        )
        p_s = eval_model_at_xyt(m_pinn, xyt_te, device=device)
        pinn_seed_preds.append(p_s)
        pinn_seed_c.append(float(m_pinn.c.item()))
        if sd == 0:
            pinn_model_s0 = m_pinn

    preds["B3_PINN_LearnC"] = pinn_seed_preds[0]
    preds["B4a_PINN_x_gStd"] = pinn_seed_preds[0] * g_std
    preds["B4b_PINN_x_gSlope"] = pinn_seed_preds[0] * g_inv_slope

    # Sensitivity checks (single seed=0): stronger PDE weight & fixed training wave speed
    print(f"  -> 训练 B3s_PINN_LearnC_lam5 (lam=5.0, c_init={PINN_C_INIT:.0f}, seed=0)...", flush=True)
    m_pinn_s, _ = fit_field_model(
        xy_grid_mm, wave_t, Z_wave, lambda_phys=5.0,
        c_init=PINN_C_INIT, learn_c=True, seed=0, device=device,
    )
    c_lam5 = float(m_pinn_s.c.item())
    p_lam5 = eval_model_at_xyt(m_pinn_s, xyt_te, device=device)
    preds["B3s_PINN_lam5"] = p_lam5
    preds["B4s_PINN_lam5_x_gStd"] = p_lam5 * g_std
    preds["B4s_PINN_lam5_x_gSlope"] = p_lam5 * g_inv_slope

    print(f"  -> 训练 B3f_PINN_FixedC (lam=1.0, c_fixed=c_train={c_train_mm_s:.1f}, seed=0)...", flush=True)
    m_pinn_f, _ = fit_field_model(
        xy_grid_mm, wave_t, Z_wave, lambda_phys=1.0,
        c_init=c_train_mm_s, learn_c=False, seed=0, device=device,
    )
    p_fixc = eval_model_at_xyt(m_pinn_f, xyt_te, device=device)
    preds["B3f_PINN_FixedC"] = p_fixc
    preds["B4f_PINN_FixedC_x_gStd"] = p_fixc * g_std
    preds["B4f_PINN_FixedC_x_gSlope"] = p_fixc * g_inv_slope

    c_map = {
        "B3_PINN_LearnC": pinn_seed_c[0],
        "B4a_PINN_x_gStd": pinn_seed_c[0],
        "B4b_PINN_x_gSlope": pinn_seed_c[0],
        "B3s_PINN_lam5": c_lam5,
        "B4s_PINN_lam5_x_gStd": c_lam5,
        "B4s_PINN_lam5_x_gSlope": c_lam5,
        "B3f_PINN_FixedC": c_train_mm_s,
        "B4f_PINN_FixedC_x_gStd": c_train_mm_s,
        "B4f_PINN_FixedC_x_gSlope": c_train_mm_s,
    }
    gain_map = {
        "M2a_Grid_MaskOnly_VarPres": vp_gain_frozen,
        "B1a_Raw_x_gStd": g_std,
        "B1b_Raw_x_gSlope": g_inv_slope,
        "B2_Query_VP": vp_gain_frozen,
        "M2_Query_VP": vp_gain_frozen,
        "B2_Query_x_gStd": vp_gain_frozen * g_std,
        "B2_Query_x_gSlope": vp_gain_frozen * g_inv_slope,
        "B2a_Grid_Gauss_VarPres": vp_gain_frozen,
        "B2a_VarPres_x_gStd": vp_gain_frozen * g_std,
        "B2a_VarPres_x_gSlope": vp_gain_frozen * g_inv_slope,
        "B2b_NoPDE_MLP_x_gStd": g_std,
        "B2b_NoPDE_MLP_x_gSlope": g_inv_slope,
        "B4a_PINN_x_gStd": g_std,
        "B4b_PINN_x_gSlope": g_inv_slope,
        "B4s_PINN_lam5_x_gStd": g_std,
        "B4s_PINN_lam5_x_gSlope": g_inv_slope,
        "B4f_PINN_FixedC_x_gStd": g_std,
        "B4f_PINN_FixedC_x_gSlope": g_inv_slope,
    }
    for mname, p_arr in preds.items():
        row = evaluate_prediction_row(
            route_tag, mname, df_te, y_te, clus_te, raw2d_audit_te, p_arr, ds,
            extra={
                "gain_factor": gain_map.get(mname, 1.0),
                "c_rec_mm_s": c_map.get(mname, float("nan")),
                "grid_mean_rmf": grid_rmf,
            },
        )
        rows.append(row)
        print(
            f"  {mname:<28s} | All={row['RMSE']:5.2f} "
            f"R2={row['R2']:+.3f} [{row['R2_ci_lo']:+.2f},{row['R2_ci_hi']:+.2f}] | "
            f"Ext20 AmpR={row['ext_AmpR']:.3f} | SpR2={row['within_frame_spatial_R2']:+.3f}",
            flush=True,
        )

    def _seed_stats(plist: list[np.ndarray], g: float = 1.0) -> dict:
        rmses = [float(compute_metrics(p * g, y_te)["RMSE"]) for p in plist]
        r2s = [float(compute_metrics(p * g, y_te)["R2"]) for p in plist]
        rs = [float(compute_metrics(p * g, y_te)["r"]) for p in plist]
        return {
            "RMSE_mean": float(np.mean(rmses)), "RMSE_std": float(np.std(rmses)),
            "R2_mean": float(np.mean(r2s)), "R2_std": float(np.std(r2s)),
            "r_mean": float(np.mean(rs)), "r_std": float(np.std(rs)),
            "per_seed_RMSE": rmses, "per_seed_R2": r2s,
        }

    seed_summary = {
        "B2b_NoPDE_MLP": _seed_stats(mlp_seed_preds, 1.0),
        "B2b_NoPDE_MLP_x_gStd": _seed_stats(mlp_seed_preds, g_std),
        "B2b_NoPDE_MLP_x_gSlope": _seed_stats(mlp_seed_preds, g_inv_slope),
        "B3_PINN_LearnC": _seed_stats(pinn_seed_preds, 1.0),
        "B4a_PINN_x_gStd": _seed_stats(pinn_seed_preds, g_std),
        "B4b_PINN_x_gSlope": _seed_stats(pinn_seed_preds, g_inv_slope),
        "B3_PINN_c_mm_s_per_seed": pinn_seed_c,
        "B3_PINN_c_mean_mm_s": float(np.mean(pinn_seed_c)),
        "B3_PINN_c_std_mm_s": float(np.std(pinn_seed_c)),
    }
    print(f"  [3-种子稳定性] NoPDE_MLP R2={seed_summary['B2b_NoPDE_MLP']['R2_mean']:+.3f}±{seed_summary['B2b_NoPDE_MLP']['R2_std']:.3f} | "
          f"PINN R2={seed_summary['B3_PINN_LearnC']['R2_mean']:+.3f}±{seed_summary['B3_PINN_LearnC']['R2_std']:.3f} | "
          f"PINN c={seed_summary['B3_PINN_c_mean_mm_s']:.1f}±{seed_summary['B3_PINN_c_std_mm_s']:.1f} mm/s "
          f"(训练真值参照 c_tr={c_train_mm_s:.1f} mm/s; 对照仅作诊断)", flush=True)

    paired_tests = {
        "B2_Query_VP_vs_B0_Raw": paired_cluster_bootstrap(y_te, preds["B2_Query_VP"], preds["B0_Raw_Visual"], clus_te),
        "B2_Query_gSlope_vs_B0_Raw": paired_cluster_bootstrap(y_te, preds["B2_Query_x_gSlope"], preds["B0_Raw_Visual"], clus_te),
        "B2_Query_VP_vs_M2_Query": paired_cluster_bootstrap(y_te, preds["B2_Query_VP"], preds["M2_Query_VP"], clus_te),
        "B2a_FullGrid_vs_B2_Query": paired_cluster_bootstrap(y_te, preds["B2a_Grid_Gauss_VarPres"], preds["B2_Query_VP"], clus_te),
        "B3_PINN_vs_B0_Raw": paired_cluster_bootstrap(y_te, preds["B3_PINN_LearnC"], preds["B0_Raw_Visual"], clus_te),
        "B3_PINN_vs_B2a_VarPres": paired_cluster_bootstrap(y_te, preds["B3_PINN_LearnC"], preds["B2a_Grid_Gauss_VarPres"], clus_te),
        "B3_PINN_vs_B2b_MLP": paired_cluster_bootstrap(y_te, preds["B3_PINN_LearnC"], preds["B2b_NoPDE_MLP"], clus_te),
        "B4b_PINN_vs_B2a_VP_gSlope": paired_cluster_bootstrap(y_te, preds["B4b_PINN_x_gSlope"], preds["B2a_VarPres_x_gSlope"], clus_te),
        "B4f_FixedC_vs_B2a_VP_gSlope": paired_cluster_bootstrap(y_te, preds["B4f_PINN_FixedC_x_gSlope"], preds["B2a_VarPres_x_gSlope"], clus_te),
    }
    print(f"  [配对物理粒子簇 Cluster Bootstrap 显著性 (K={len(np.unique(clus_te))})]", flush=True)
    for k_pt, v_pt in paired_tests.items():
        print(f"    {k_pt:<28s}: dR2={v_pt['delta_R2']:+.4f} "
              f"[{v_pt['delta_R2_ci_lo']:+.4f}, {v_pt['delta_R2_ci_hi']:+.4f}], "
              f"P(dR2>0)={v_pt['p_delta_R2_gt_0']:.1%}", flush=True)

    still_audit = None
    if Z_still is not None and still_t is not None:
        print(f"  -> 运行静水窗 ({still_t[0]:.2f}-{still_t[-1]:.2f}s) 规则网格参考对照 (统一使用训练窗冻结增益 + 自适应增益双报告)...", flush=True)
        still_sigmas = (0.4, 0.5, 2.5)
        m_st_pinn, _ = fit_field_model(
            xy_grid_mm, still_t, Z_still, lambda_phys=1.0,
            c_init=pinn_seed_c[0], learn_c=False, sigmas=still_sigmas,
            epochs=1500, seed=0, device=device,
        )
        T_st, M_st = Z_still.shape
        uu_st = np.broadcast_to(xy_grid_mm[None, :, 0], (T_st, M_st)).ravel()
        vv_st = np.broadcast_to(xy_grid_mm[None, :, 1], (T_st, M_st)).ravel()
        tt_st = np.broadcast_to(still_t[:, None], (T_st, M_st)).ravel()
        xyt_st = np.column_stack([uu_st, vv_st, tt_st]).astype(np.float32)
        Z_st_pinn = eval_model_at_xyt(m_st_pinn, xyt_st, device=device).reshape(T_st, M_st)
        Z_st_gauss_raw = predict_spacetime_gaussian_smoother(xy_grid_mm, still_t, Z_still, xyt_st).reshape(T_st, M_st)
        Z_st_gauss_frozen_vp = Z_st_gauss_raw * vp_gain_frozen
        emp_shrink_still = compute_grid_smoother_shrinkage(xy_grid_mm, still_t, Z_still)
        vp_gain_still_self = 1.0 / emp_shrink_still
        Z_st_gauss_self_vp = Z_st_gauss_raw * vp_gain_still_self
        still_audit = {
            "reference_plane_note": (
                "Elevation plane is fitted on 16-20s training anchors under the Nov-19 stereo calibration; "
                "still-water RMSE0 measures output deviation from zero (noise floor / DC offset), "
                "not an independent Nov-23 absolute wave-gauge elevation error."
            ),
            "vp_gain_frozen_from_train_grid": float(vp_gain_frozen),
            "vp_gain_still_self_adaptive": float(vp_gain_still_self),
            "raw_mean_mm": float(Z_still.mean()),
            "raw_RMSE0_mm": float(np.sqrt(np.mean(Z_still ** 2))),
            "B2a_Gauss_Raw_RMSE0_mm": float(np.sqrt(np.mean(Z_st_gauss_raw ** 2))),
            "B2a_VarPres_FrozenTrainGain_RMSE0_mm": float(np.sqrt(np.mean(Z_st_gauss_frozen_vp ** 2))),
            "B2a_VarPres_FrozenTrainGain_gStd_RMSE0_mm": float(np.sqrt(np.mean((Z_st_gauss_frozen_vp * g_std) ** 2))),
            "B2a_VarPres_StillSelfAdaptive_RMSE0_mm": float(np.sqrt(np.mean(Z_st_gauss_self_vp ** 2))),
            "B3_PINN_mean_mm": float(Z_st_pinn.mean()),
            "B3_PINN_RMSE0_mm": float(np.sqrt(np.mean(Z_st_pinn ** 2))),
            "B4a_PINN_gStd_RMSE0_mm": float(np.sqrt(np.mean((Z_st_pinn * g_std) ** 2))),
            "B4b_PINN_gSlope_RMSE0_mm": float(np.sqrt(np.mean((Z_st_pinn * g_inv_slope) ** 2))),
        }
        print(
            f"  [静水 {still_t[0]:.2f}-{still_t[-1]:.2f}s 网格对照] Raw RMSE0={still_audit['raw_RMSE0_mm']:.2f} mm | "
            f"B2a(FrozenTrainGain)={still_audit['B2a_VarPres_FrozenTrainGain_RMSE0_mm']:.2f} mm "
            f"(SelfAdaptive={still_audit['B2a_VarPres_StillSelfAdaptive_RMSE0_mm']:.2f} mm) | "
            f"B3_PINN={still_audit['B3_PINN_RMSE0_mm']:.2f} mm",
            flush=True,
        )

    sub_late = df_te[(df_te["t_s"] >= 30.8) & (df_te["t_s"] <= 34.2)]
    fr_scores = sub_late.groupby("frame").agg(
        n=("eta_mm", "count"), amp=("eta_mm", lambda s: float(np.max(np.abs(s))))
    )
    fr_scores["score"] = fr_scores["n"] * 2.0 + fr_scores["amp"]
    rep_fr = int(fr_scores["score"].idxmax())
    rep_t = (rep_fr + 937.0) / 50.0
    ti_rep = int(np.argmin(np.abs(wave_t - rep_t)))
    xyt_rep = np.column_stack([xy_grid_mm[:, 0], xy_grid_mm[:, 1], np.full(len(xy_grid_mm), wave_t[ti_rep])])
    z_rep_raw = Z_wave[ti_rep].astype(np.float64)
    z_rep_mlp = eval_model_at_xyt(mlp_model_s0, xyt_rep, device=device)
    z_rep_pinn = eval_model_at_xyt(pinn_model_s0, xyt_rep, device=device)
    z_rep_b4a = z_rep_pinn * g_std
    z_rep_gauss_vp = predict_spacetime_gaussian_smoother(xy_grid_mm, wave_t, Z_wave, xyt_rep) * vp_gain_frozen * g_std

    return {
        "rows": rows,
        "preds": preds,
        "oof": {
            "oof_RMSE": oof_rmse, "oof_R2": oof_r2, "oof_r": oof_r,
            "oof_AmpR": oof_ampr, "oof_slope": oof_slope,
            "g_std_oof": g_std, "g_inv_slope_oof": g_inv_slope,
            "gauss_emp_train_grid_shrink": emp_shrink_train,
            "gauss_varpres_frozen_train_gain": vp_gain_frozen,
            "gauss_emp_wave_grid_shrink_diag": emp_shrink_wave,
        },
        "stencil_audit": stencil_audit,
        "seed_summary": seed_summary,
        "paired_tests": paired_tests,
        "still_audit": still_audit,
        "rep_frame": {
            "frame": rep_fr, "t_s": float(wave_t[ti_rep]),
            "z_raw": z_rep_raw, "z_mlp": z_rep_mlp, "z_pinn": z_rep_pinn,
            "z_b4a": z_rep_b4a, "z_gauss_vp_gstd": z_rep_gauss_vp,
        },
    }


def render_fig6_coupling(
    res_r56: dict,
    res_r88: dict,
    ds: SUSTech1123Adapter,
    cache: dict,
    c_train_mm_s: float,
    out_png: Path,
) -> None:
    """Render audited 300 DPI Figure 6 comparing fair Variance-Preserved Gaussian vs 2D PINN."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 7.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15.6, 9.6), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], wspace=0.28, hspace=0.36)

    # --- Panel A: Fair B0-B4 RMSE & Extreme AmpR dual summary (incl. MASK_ONLY & fixed query) ---
    axA = fig.add_subplot(gs[0, 0:2])
    key_methods = [
        ("M2_Query_VP", "M2_Query\nMask Ctrl"),
        ("B0_Raw_Visual", "B0\nSingle-Pt"),
        ("B2_Query_VP", "B2_Query\nFixed Query"),
        ("B2_Query_x_gSlope", "B2_Query*\ngSlp(Query)"),
        ("B2a_Grid_Gauss_VarPres", "B2a_Grid\nFullGauss"),
        ("B2a_VarPres_x_gSlope", "B2a_Grid*\ngSlp(Full)"),
        ("B2b_NoPDE_MLP_x_gStd", "B2b_MLP*\ngStd"),
        ("B3_PINN_LearnC", "B3_PINN\nLearnC"),
        ("B4f_PINN_FixedC_x_gSlope", "B4f_PINN*\nFixedC*gSlp"),
    ]
    r56_map = {r["method"]: r for r in res_r56["rows"]}
    r88_map = {r["method"]: r for r in res_r88["rows"]}
    x = np.arange(len(key_methods))
    w = 0.36
    rmse_56 = [r56_map[k]["RMSE"] for k, _ in key_methods]
    rmse_88 = [r88_map[k]["RMSE"] for k, _ in key_methods]
    ext_56 = [r56_map[k]["ext_AmpR"] for k, _ in key_methods]

    b1 = axA.bar(x - w / 2, rmse_56, w, color="#2B6CB0", alpha=0.90, zorder=3, label="R=56 [f0,d4] RMSE (mm)")
    b2 = axA.bar(x + w / 2, rmse_88, w, color="#2F855A", alpha=0.88, zorder=3, label="R=88 StrictZeroDC RMSE (mm)")
    axA.axhline(r56_map["B0_Raw_Visual"]["RMSE"], color="#2B6CB0", ls="--", lw=0.9, alpha=0.45, zorder=1)
    axA.axhline(r88_map["B0_Raw_Visual"]["RMSE"], color="#2F855A", ls=":", lw=0.9, alpha=0.45, zorder=1)

    for rect in b1:
        h = rect.get_height()
        axA.text(rect.get_x() + rect.get_width() / 2, h + 0.28, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=6.7, color="#1A365D", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.78),
                 zorder=5)
    for rect in b2:
        h = rect.get_height()
        axA.text(rect.get_x() + rect.get_width() / 2, h + 0.28, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=6.7, color="#1C4532",
                 bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.78),
                 zorder=5)

    axA_r = axA.twinx()
    axA_r.spines["top"].set_visible(False)
    axA_r.plot(x, ext_56, color="#C53030", marker="o", lw=1.8, ms=5.0, zorder=6, label="R=56 |eta|>=20mm AmpR (right)")
    axA_r.axhline(1.0, color="#C53030", ls="-.", lw=0.85, alpha=0.35, zorder=1)
    axA_r.set_ylabel("Extreme |eta|>=20 mm AmpR", color="#C53030")
    axA_r.tick_params(axis="y", colors="#C53030")
    axA_r.set_ylim(-0.65, 1.15)

    axA.set_xticks(x)
    axA.set_xticklabels([lbl for _, lbl in key_methods], fontsize=7.4)
    axA.set_ylabel("Held-Out Test RMSE (mm, cluster holdout)")
    ymax = max(max(rmse_56), max(rmse_88))
    axA.set_ylim(0, ymax * 1.42)
    axA.set_title("A. Grid Aggregation Audit: Fixed Query & MASK_ONLY Control vs Full Grid")
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA_r.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)

    # --- Panel B: Parity scatter & honest residual shrinkage disclosure ---
    axB = fig.add_subplot(gs[0, 2])
    y_te = ds.df_primary["eta_mm"].to_numpy(np.float64)
    p_b0 = res_r56["preds"]["B0_Raw_Visual"]
    p_query = res_r56["preds"]["B2_Query_x_gSlope"]
    p_b4a = res_r56["preds"]["B4a_PINN_x_gStd"]

    axB.scatter(y_te, p_b0, s=7, alpha=0.20, color="#718096", edgecolors="none",
                label=f"B0 Single-Pt (slp={r56_map['B0_Raw_Visual']['slope']:.2f}, R2={r56_map['B0_Raw_Visual']['R2']:+.3f})")
    axB.scatter(y_te, p_query, s=8, alpha=0.30, color="#00897B", edgecolors="none",
                label=f"B2_Query Fixed (slp={r56_map['B2_Query_x_gSlope']['slope']:.2f}, R2={r56_map['B2_Query_x_gSlope']['R2']:+.3f})")
    xs_line = np.linspace(-42, 42, 100)
    axB.plot(xs_line, xs_line, "k--", lw=1.1, alpha=0.75, label="Ideal 1:1")
    for p_arr, col, ls, lbl in [
        (p_b0, "#4A5568", ":", None),
        (p_query, "#00897B", "-.", None),
        (p_b4a, "#2B6CB0", "-", f"B4a FullGrid PINN (slp={r56_map['B4a_PINN_x_gStd']['slope']:.2f}, R2={r56_map['B4a_PINN_x_gStd']['R2']:+.3f})"),
    ]:
        s_f, b_f = np.polyfit(y_te, p_arr, 1)
        axB.plot(xs_line, s_f * xs_line + b_f, color=col, ls=ls, lw=1.7, label=lbl)
    axB.set_xlim(-42, 42)
    axB.set_ylim(-42, 42)
    axB.set_aspect("equal", "box")
    axB.set_xlabel("Held-Out Stereo GT eta (mm)")
    axB.set_ylabel("Predicted eta (mm)")
    axB.set_title("B. Parity with Held-Out Stereo Labels")
    axB.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.1)
    axB.grid(alpha=0.22)

    # --- Panel C: Longest held-out track (#115) time series ---
    axC = fig.add_subplot(gs[1, 0:2])
    df_te = ds.df_primary
    seg_counts = df_te["seg_id"].value_counts()
    top_seg = int(seg_counts.index[0])
    m_seg = (df_te["seg_id"].to_numpy(int) == top_seg)
    t_seg = df_te["t_s"].to_numpy(np.float64)[m_seg]
    order = np.argsort(t_seg)
    t_seg = t_seg[order]
    y_seg = y_te[m_seg][order]
    b0_seg = res_r56["preds"]["B0_Raw_Visual"][m_seg][order]
    query_seg = res_r56["preds"]["B2_Query_x_gSlope"][m_seg][order]
    b4a_seg = res_r56["preds"]["B4a_PINN_x_gStd"][m_seg][order]

    axC.plot(t_seg, y_seg, "k-", lw=2.0, label="Held-Out Stereo GT")
    axC.plot(t_seg, b0_seg, color="#A0AEC0", lw=1.1, ls=":", label="B0 Raw Single-Point (R=56)")
    axC.plot(t_seg, query_seg, color="#00897B", lw=1.8, ls="--", label="B2_Query Fixed Gauss * g_slp")
    axC.plot(t_seg, b4a_seg, color="#2B6CB0", lw=1.6, alpha=0.85, label="B4a Full-Grid PINN * g_std (Unmasked Neighbor Rim)")
    axC.axhline(20.0, color="#CBD5E0", lw=0.8, ls="--")
    axC.axhline(-20.0, color="#CBD5E0", lw=0.8, ls="--")
    axC.set_ylim(-27.5, 32.0)
    axC.set_xlabel("Time t (s)")
    axC.set_ylabel("Surface Elevation eta (mm)")
    c_rec_56 = res_r56["seed_summary"]["B3_PINN_c_mean_mm_s"]
    axC.set_title(
        f"C. Longest Held-Out Track (seg_id={top_seg}, N={len(t_seg)}) | "
        f"PINN LearnC={c_rec_56:.0f} mm/s (Train reference {c_train_mm_s:.0f} mm/s)"
    )
    axC.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.5)
    axC.grid(alpha=0.22)

    # --- Panel D: 2D marked-scene grid snapshot (all 5 GT markers clearly visible, zero legend occlusion) ---
    axD = fig.add_subplot(gs[1, 2])
    rep = res_r56["rep_frame"]
    u_ax = cache["u_axis_mm"]
    v_ax = cache["v_axis_mm"]
    vmask = cache["valid_mask_2d"]
    fld_b4a = np.full(vmask.shape, np.nan, dtype=np.float64)
    fld_b4a[vmask] = rep["z_b4a"]
    vmax = 35.0
    im = axD.pcolormesh(u_ax, v_ax, fld_b4a, cmap="RdBu_r", shading="auto", vmin=-vmax, vmax=vmax, zorder=1)
    pts_f = df_te[df_te["frame"] == rep["frame"]]
    frame_rmse_txt = ""
    if len(pts_f):
        axD.scatter(
            pts_f["u_mm"], pts_f["v_mm"], c=pts_f["eta_mm"],
            cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=56, edgecolors="k", lw=1.1, zorder=6,
            label=f"Held-out GT (N={len(pts_f)})",
        )
        m_f = (df_te["frame"].to_numpy(int) == rep["frame"])
        rmse_f = float(np.sqrt(np.mean((res_r56["preds"]["B4a_PINN_x_gStd"][m_f] - y_te[m_f]) ** 2)))
        frame_rmse_txt = f" (GT RMSE={rmse_f:.1f} mm)"
    cb = fig.colorbar(im, ax=axD, fraction=0.048, pad=0.03)
    cb.set_label("eta (mm)")
    axD.set_xlim(float(u_ax.min()) - 25.0, float(u_ax.max()) + 25.0)
    axD.set_ylim(float(v_ax.min()) - 25.0, float(v_ax.max()) + 25.0)
    axD.set_xlabel("u (mm)")
    axD.set_ylabel("v (mm)")
    axD.set_aspect("equal", "box")
    axD.set_title(f"D. B4a Field @ t={rep['t_s']:.2f}s{frame_rmse_txt}")
    if len(pts_f):
        # Upper-right quadrant (u>20, v>260) has zero GT markers on this frame -> zero occlusion
        axD.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.suptitle(
        "Marked-Scene Grid Aggregation (Frozen Blind-Hole DINOv3 -> Variance-Preserved Gaussian vs 2D Wave PINN)",
        fontsize=11.6, fontweight="bold", y=0.985,
    )
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[图表已生成] {out_png}", flush=True)


def audit_legacy_grid(ds, pack, output_dir):
    """Read-only sensitivity analysis. Never accept or upgrade v3 as a signed v4 grid."""
    cv2.setNumThreads(1)
    with np.load(GRID_CACHE_NPZ) as data:
        cache = dict(data)
    old = expected_grid_cache_signature(ds=ds, legacy=True)
    if not verify_grid_cache_signature(cache, old):
        raise ValueError("Legacy grid signature mismatch")
    provenance = "legacy_v3_grid_original_frame_and_feature_identity_unverified"
    (output_dir / "legacy_inputs.json").write_text(json.dumps(dict(
        provenance=provenance, legacy_signature=old, cache_sha256=sha256_file(GRID_CACHE_NPZ),
        current_inputs=expected_grid_cache_signature(ds=ds)), indent=2), encoding="utf8")
    for radius, offsets in ((56, (0, 4)), (88, (0, 4, 8, 12, 16))):
        tag = f"r{radius}_"
        b0 = align_predictions_by_sample_keys(
            cache["test_frame"], cache["test_seg_id"], cache["test_u_mm"], cache["test_v_mm"],
            cache[tag+"test_pred_b0"], ds.df_primary)
        xy = cache["xy_grid_mm"].astype(float)
        gain = 1 / compute_grid_smoother_shrinkage(xy, cache["train_grid_t"], cache[tag+"Z_train"].astype(float))
        _, summary = report_stencils(ds, pack, xy, cache["grid_uv_L"], cache["grid_uv_R"],
                                     cache["wave_frs"], cache["wave_t"], cache[tag+"Z_wave"],
                                     cache[tag+"Z_wave_mask"], radius, offsets, b0, gain,
                                     cache[tag+"oof_meta"][-1], output_dir, provenance)
        print(radius, provenance, summary["n_b0_footprint"], flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-legacy-cache", action="store_true",
                        help="CPU-only diagnostic of historical predictions. Original raw inputs unverified.")
    args = parser.parse_args()
    STUDY_DIR = args.output_dir
    t0 = time.time()
    check_study_output(STUDY_DIR)
    device = "cuda" if not args.audit_legacy_cache and torch.cuda.is_available() else "cpu"
    ds = SUSTech1123Adapter()
    raw2d_pack = load_sustech_raw2d_and_clusters(ds)
    if args.audit_legacy_cache:
        return audit_legacy_grid(ds, raw2d_pack, STUDY_DIR)
    print(f"[环境] device={device} | PINN sigmas={PINN_SIGMAS}, epochs={PINN_EPOCHS}, c_init={PINN_C_INIT}",
          flush=True)

    stereo_ref = fit_training_plane_wave(ds.df_tr14)
    c_train_mm_s = float(stereo_ref["c_m_s"] * 1000.0)
    print(f"[训练集 14.1-20s 物理参照] f={stereo_ref['f_hz']:.3f} Hz, lam={stereo_ref['lambda_m']:.3f} m, "
          f"c_train={c_train_mm_s:.1f} mm/s", flush=True)

    cache = build_or_load_cache(ds, raw2d_pack=raw2d_pack, output_dir=STUDY_DIR)
    xy_grid_mm = cache["xy_grid_mm"].astype(np.float64)
    grid_uv_L = cache["grid_uv_L"].astype(np.float64)
    grid_uv_R = cache["grid_uv_R"].astype(np.float64)
    train_grid_t = cache["train_grid_t"].astype(np.float64)
    wave_frs = cache["wave_frs"].astype(np.int32)
    wave_t = cache["wave_t"].astype(np.float64)
    still_t = cache["still_t"].astype(np.float64)

    p_b0_56 = align_predictions_by_sample_keys(
        cache["test_frame"], cache["test_seg_id"], cache["test_u_mm"], cache["test_v_mm"],
        cache["r56_test_pred_b0"], ds.df_primary,
    )
    p_mask_56 = align_predictions_by_sample_keys(
        cache["test_frame"], cache["test_seg_id"], cache["test_u_mm"], cache["test_v_mm"],
        cache["r56_test_pred_mask_b0"], ds.df_primary,
    )
    p_b0_88 = align_predictions_by_sample_keys(
        cache["test_frame"], cache["test_seg_id"], cache["test_u_mm"], cache["test_v_mm"],
        cache["r88_test_pred_b0"], ds.df_primary,
    )
    p_mask_88 = align_predictions_by_sample_keys(
        cache["test_frame"], cache["test_seg_id"], cache["test_u_mm"], cache["test_v_mm"],
        cache["r88_test_pred_mask_b0"], ds.df_primary,
    )

    res_r56 = run_route_study(
        route_tag="R56_f0d4",
        route_label="Route 1: R=56 [f0, d4] (Cluster GroupCV Ridge)",
        r_blind=56,
        offsets=(0, 4),
        pred_b0=p_b0_56,
        pred_mask_b0=p_mask_56,
        oof_meta=cache["r56_oof_meta"],
        Z_train=cache["r56_Z_train"].astype(np.float64),
        train_grid_t=train_grid_t,
        Z_wave=cache["r56_Z_wave"].astype(np.float64),
        Z_wave_mask=cache["r56_Z_wave_mask"].astype(np.float64),
        wave_frs=wave_frs,
        grid_rmf=float(cache["r56_grid_rmf"]),
        xy_grid_mm=xy_grid_mm,
        grid_uv_L=grid_uv_L,
        grid_uv_R=grid_uv_R,
        wave_t=wave_t,
        ds=ds,
        raw2d_pack=raw2d_pack,
        c_train_mm_s=c_train_mm_s,
        device=device,
        Z_still=cache["r56_Z_still"].astype(np.float64),
        still_t=still_t,
        output_dir=STUDY_DIR,
    )

    res_r88 = run_route_study(
        route_tag="R88_StrictZeroDC",
        route_label="Route 2: R=88 StrictZeroDC (4,8,12,16)",
        r_blind=88,
        offsets=(0, 4, 8, 12, 16),
        pred_b0=p_b0_88,
        pred_mask_b0=p_mask_88,
        oof_meta=cache["r88_oof_meta"],
        Z_train=cache["r88_Z_train"].astype(np.float64),
        train_grid_t=train_grid_t,
        Z_wave=cache["r88_Z_wave"].astype(np.float64),
        Z_wave_mask=cache["r88_Z_wave_mask"].astype(np.float64),
        wave_frs=wave_frs,
        grid_rmf=float(cache["r88_grid_rmf"]),
        xy_grid_mm=xy_grid_mm,
        grid_uv_L=grid_uv_L,
        grid_uv_R=grid_uv_R,
        wave_t=wave_t,
        ds=ds,
        raw2d_pack=raw2d_pack,
        c_train_mm_s=c_train_mm_s,
        device=device,
        Z_still=cache["r88_Z_still"].astype(np.float64),
        still_t=still_t,
        output_dir=STUDY_DIR,
    )

    all_rows = res_r56["rows"] + res_r88["rows"]
    csv_path = STUDY_DIR / "visual_physics_coupling_summary.csv"
    pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    meta = {
        "protocol": "v4_guarded_and_observed_controls",
        "gain_scope": "Grouped, nested decoder CV on locked outer-training projections and background.",
        "cache_signature": json.loads(str(cache["cache_signature_json"])),
        "grid": {
            "u_bounds_mm": list(GRID_U_BOUNDS),
            "v_bounds_mm": list(GRID_V_BOUNDS),
            "step_mm": GRID_STEP_MM,
            "n_nodes": int(len(xy_grid_mm)),
            "train_n_frames": int(len(train_grid_t)),
            "train_t_range_s": [float(train_grid_t[0]), float(train_grid_t[-1])],
            "wave_n_frames": int(len(wave_t)),
            "wave_t_range_s": [float(wave_t[0]), float(wave_t[-1])],
            "still_n_frames": int(len(still_t)),
            "still_t_range_s": [float(still_t[0]), float(still_t[-1])],
        },
        "pinn_config": {
            "sigmas": list(PINN_SIGMAS),
            "epochs": PINN_EPOCHS,
            "n_colloc": PINN_N_COLLOC,
            "c_init_mm_s": PINN_C_INIT,
            "seeds": list(PINN_SEEDS),
            "gauss_sigma_xy_mm": GAUSS_SIGMA_XY_MM,
            "gauss_sigma_t_s": GAUSS_SIGMA_T_S,
        },
        "stereo_train_ref": stereo_ref,
        "R56_f0d4": {
            "oof": res_r56["oof"],
            "stencil_audit": res_r56["stencil_audit"],
            "seed_summary": res_r56["seed_summary"],
            "paired_tests": res_r56["paired_tests"],
            "still_audit": res_r56["still_audit"],
        },
        "R88_StrictZeroDC": {
            "oof": res_r88["oof"],
            "stencil_audit": res_r88["stencil_audit"],
            "seed_summary": res_r88["seed_summary"],
            "paired_tests": res_r88["paired_tests"],
            "still_audit": res_r88["still_audit"],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_path = STUDY_DIR / "visual_physics_coupling_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    fig_path = STUDY_DIR / "fig6_visual_physics_coupling.png"
    render_fig6_coupling(res_r56, res_r88, ds, cache, c_train_mm_s, fig_path)
    print(f"\n[全部完成] CSV -> {csv_path}\n          META -> {meta_path}\n          FIG6 -> {fig_path} "
          f"(总耗时 {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
