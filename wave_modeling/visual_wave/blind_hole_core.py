"""Shared blind-hole extraction, strict group-CV decoders, and swallow-audit primitives.

Centralizes common logic across the blind-hole verification scripts (KISS / DRY):
  - Native-resolution mask & causal unmasked median background fitting
  - Centered 256x256 blind-hole pixel & 16x16 ViT ring-pooling masks
  - Batch frozen DINOv3 ring extractor & exact post-hole GPU/CPU 30-dim pixel stats
  - Fair 2f_causal regularized Offset_oracle baselines (Ridge + shallow RegGBDT)
  - Track-grouped K-fold CV decoders (GroupCVRidge, GroupCVPCARidge, ZeroInterceptRidge)
  - Full-rate trajectory lookups & honest swallow-rate auditing (NaN when unpaired)
  - Track-level cluster bootstrap CIs and spatio-temporal diagnostics
"""
from __future__ import annotations

import gc
import hashlib
import pickle
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor

from wave_modeling.visual_wave.decoders import (
    RidgeDecoder,
    _fit_pca_basis,
    _solve_ridge_torch,
    _standardize_apply,
    _standardize_fit,
    compute_metrics,
)
from wave_modeling.visual_wave.features import StreamingDinoExtractor
from wave_modeling.visual_wave.preprocess import MaskConfig, SUSTECH_1123_MASK

CROP_SZ = 256
HALF = CROP_SZ // 2
PATCH = 16
GRID_N = CROP_SZ // PATCH  # 16
K_NN = 3
SUSTECH_HALO_PX = 10.8  # 10 mm marker radius (~5.3 px) + dilate_px=11 radius (5.5 px)


def check_study_output(out, *reserved):
    historical = Path(__file__).resolve().parent / "outputs" / "blind_hole_study"
    if out.resolve() == historical.resolve():
        raise ValueError("Use an independent directory; historical blind-hole outputs are read-only here.")
    for name in reserved:
        if (out / name).exists():
            raise FileExistsError(f"Refusing to replace {out / name}; choose another output directory.")
    out.mkdir(parents=True, exist_ok=True)


def study_output_dir(*reserved):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    out = parser.parse_args().output_dir
    check_study_output(out, *reserved)
    return out


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sustech_input_digest(ds, frames):
    """Hash actual ordered frame identities and file bytes, weights, config, tracks and code."""
    from wave_modeling.visual_wave.features import DEFAULT_DINO_PATH

    frames = sorted(set(frames))
    digest = hashlib.sha256()

    def add(key, path):
        digest.update(f"{key}={sha256_file(path)}\n".encode())

    for side, mapping in (("L", ds.map_l), ("R", ds.map_r)):
        for fr in frames:
            add(f"{side}:{fr}", mapping[fr])
    for name in ("left_tracks.npz", "right_tracks.npz", "reliable_points.csv"):
        add(name, ds.base_dir / "size10" / name)
    add("points16", ds.base_dir / "use_cases" / "local_field" / "measured_stereo_points_16to20.csv")
    for path in sorted(DEFAULT_DINO_PATH.iterdir()):
        if path.suffix in {".json", ".safetensors", ".bin"}:
            add(path.name, path)
    for name in ("blind_hole_core", "datasets", "features", "preprocess", "decoders",
                 "run_blind_hole_study", "eval_zerodc_multilag"):
        add(name, Path(__file__).with_name(name + ".py"))
    for name in ('K1', 'D1', 'K2', 'D2', 'R', 'T'):
        digest.update(name.encode() + ds.calib[name].tobytes())
    digest.update(repr(SUSTECH_1123_MASK).encode())
    digest.update(repr(sorted(ds.test_wt_perm.items())).encode())
    for df in (ds.df_tr14, ds.df_tr16, ds.df_primary):
        digest.update(df.to_numpy(dtype="<f8").tobytes())
    return digest.hexdigest()


def locked_inputs(ds, offsets):
    frames = {int(fr)-off for df in (ds.df_tr14, ds.df_tr16, ds.df_primary)
              for fr in df.frame.unique() for off in offsets}
    return sustech_input_digest(ds, frames)


def build_native_mask(gray: np.ndarray, cfg: MaskConfig) -> np.ndarray:
    """Build native-resolution marker/bright mask matching preprocess.py thresholds."""
    k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.tophat_ksize, cfg.tophat_ksize))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_th)
    raw_mask = ((th > cfg.tophat_thresh) | (gray > cfg.bright_thresh)).astype(np.uint8) * 255
    if cfg.dilate_px > 1:
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.dilate_px, cfg.dilate_px))
        raw_mask = cv2.dilate(raw_mask, k_dil)
    return raw_mask > 0


def fit_native_bg(ds, side: str, train_frames: Sequence[int], cfg: MaskConfig) -> tuple[np.ndarray, float]:
    """Fit causal unmasked median background & dynamic scale strictly on training frames."""
    u_frs = sorted({int(f) for f in train_frames})
    if len(u_frs) > 160:
        idx = np.linspace(0, len(u_frs) - 1, 160, dtype=int)
        u_frs = [u_frs[i] for i in idx]
    stack = np.empty((len(u_frs), ds.h0, ds.w0), dtype=np.float32)
    masks = np.empty((len(u_frs), ds.h0, ds.w0), dtype=bool)
    for i, fr in enumerate(u_frs):
        g = ds.read_raw(side, fr)
        m = build_native_mask(g, cfg)
        gf = g.astype(np.float32)
        gf[m] = np.nan
        stack[i] = gf
        masks[i] = m
    bg = np.nanmedian(stack, axis=0)
    gmed = float(np.nanmedian(bg))
    if not np.isfinite(gmed):
        gmed = 128.0
    bg = np.where(np.isfinite(bg), bg, gmed).astype(np.float32)

    valid_vals = (stack - bg[None, :, :])[~masks]
    valid_vals = valid_vals[np.isfinite(valid_vals)]
    d_std = float(np.std(valid_vals)) if len(valid_vals) else 1.0
    d_scale = max(d_std * 3.5, 1.5)
    del stack, masks, valid_vals
    gc.collect()
    return bg, d_scale


def fit_bg_from_cache(
    raw_cache: dict[tuple[str, int], np.ndarray],
    mask_cache: dict[tuple[str, int], np.ndarray],
    side: str,
    train_frames: Sequence[int],
) -> tuple[np.ndarray, float]:
    """Fit causal unmasked median background & dynamic scale from RAM-cached training frames."""
    u_frs = sorted({int(f) for f in train_frames})
    if len(u_frs) > 160:
        idx = np.linspace(0, len(u_frs) - 1, 160, dtype=int)
        u_frs = [u_frs[i] for i in idx]
    h0, w0 = raw_cache[(side, u_frs[0])].shape
    stack = np.empty((len(u_frs), h0, w0), dtype=np.float32)
    masks = np.empty((len(u_frs), h0, w0), dtype=bool)
    for i, fr in enumerate(u_frs):
        gf = raw_cache[(side, fr)].astype(np.float32)
        m = mask_cache[(side, fr)]
        gf[m] = np.nan
        stack[i] = gf
        masks[i] = m
    bg = np.nanmedian(stack, axis=0)
    gmed = float(np.nanmedian(bg))
    if not np.isfinite(gmed):
        gmed = 128.0
    bg = np.where(np.isfinite(bg), bg, gmed).astype(np.float32)
    valid_vals = (stack - bg[None, :, :])[~masks]
    valid_vals = valid_vals[np.isfinite(valid_vals)]
    d_std = float(np.std(valid_vals)) if len(valid_vals) else 1.0
    d_scale = max(d_std * 3.5, 1.5)
    del stack, masks, valid_vals
    gc.collect()
    return bg, d_scale


def make_hole_and_ring_masks(r_blind: int) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Precompute pixel hole mask, pixel feature sub-regions, and 16x16 ViT ring masks.

    Note: A 3x3 Sobel kernel centered at pixel (x, y) reads neighbors at Chebyshev distance 1
    (Euclidean radius up to sqrt(2) ~= 1.41 px). Setting ``in_lo = r_blind + 4`` guarantees
    zero inside-hole pixels ever touch outside-hole pixel statistics or Sobel gradients.
    """
    yy, xx = np.ogrid[:CROP_SZ, :CROP_SZ]
    r_px = np.hypot(xx - HALF, yy - HALF)
    hole_px = r_px <= float(r_blind) if r_blind > 0 else np.zeros((CROP_SZ, CROP_SZ), dtype=bool)

    if r_blind > 0:
        in_lo, in_hi = float(r_blind + 4), float(r_blind + 52)
    else:
        in_lo, in_hi = 0.0, 44.0
    px_regions = {
        "in": (r_px >= in_lo) & (r_px < in_hi),
        "out": r_px >= in_hi,
        "q0": (~hole_px) & (yy < HALF) & (xx < HALF),
        "q1": (~hole_px) & (yy < HALF) & (xx >= HALF),
        "q2": (~hole_px) & (yy >= HALF) & (xx < HALF),
        "q3": (~hole_px) & (yy >= HALF) & (xx >= HALF),
    }

    ty = (np.arange(GRID_N) + 0.5) * PATCH
    tx = (np.arange(GRID_N) + 0.5) * PATCH
    r_tok = np.hypot(tx[None, :] - HALF, ty[:, None] - HALF)
    if r_blind > 0:
        tok_in = (r_tok >= float(r_blind + 8)) & (r_tok < float(r_blind + 56))
        tok_out = r_tok >= float(r_blind + 56)
    else:
        tok_in = r_tok < 40.0
        tok_out = r_tok >= 40.0
    if not tok_in.any():
        tok_in = r_tok >= float(r_blind)
    if not tok_out.any():
        tok_out = ~tok_in
    return hole_px, px_regions, tok_in, tok_out


def extract_pixel_crop_feats(crop_u8: np.ndarray, px_regions: dict[str, np.ndarray]) -> np.ndarray:
    """Compute 30-dim multi-region brightness/std/Sobel stats on one 256x256 blind-holed crop."""
    g = crop_u8.astype(np.float32) - 127.5
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    out = np.empty(len(px_regions) * 5, dtype=np.float32)
    k = 0
    for m in px_regions.values():
        gv = g[m]
        out[k] = float(gv.mean())
        out[k + 1] = float(gv.std())
        out[k + 2] = float(gx[m].mean())
        out[k + 3] = float(gy[m].mean())
        out[k + 4] = float(gmag[m].mean())
        k += 5
    return out


class GPUPixelStatsExtractor:
    """Exact blind-holed 30-dim pixel stats (mean/std/Sobel) executed on GPU per batch.

    Applies Sobel strictly AFTER the static blind hole is stamped on each 256x256 crop
    and pools over ``r >= R_blind + 4`` so zero inside-hole pixels bleed into gradients.
    """

    def __init__(self, px_regions: dict[str, np.ndarray], device: torch.device) -> None:
        self.device = device
        W = np.stack([m.ravel().astype(np.float32) / float(m.sum()) for m in px_regions.values()], axis=1)
        self.W = torch.from_numpy(W).to(device)  # (65536, 6)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32, device=device)
        self.kx = kx.view(1, 1, 3, 3)
        self.ky = ky.view(1, 1, 3, 3)

    @torch.inference_mode()
    def forward_crops(self, crops_u8: np.ndarray, batch_size: int = 256) -> np.ndarray:
        n = len(crops_u8)
        out = np.empty((n, 30), dtype=np.float32)
        for i in range(0, n, batch_size):
            b = torch.from_numpy(crops_u8[i:i + batch_size]).to(self.device, dtype=torch.float32) - 127.5
            b4 = b.unsqueeze(1)
            b_pad = F.pad(b4, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(b_pad, self.kx).reshape(len(b), -1)
            gy = F.conv2d(b_pad, self.ky).reshape(len(b), -1)
            gm = torch.hypot(gx, gy)
            gf = b.reshape(len(b), -1)
            mean_g = gf @ self.W
            std_g = ((gf * gf) @ self.W - mean_g * mean_g).clamp(min=0.0).sqrt()
            mean_x = gx @ self.W
            mean_y = gy @ self.W
            mean_m = gm @ self.W
            feat = torch.stack([mean_g, std_g, mean_x, mean_y, mean_m], dim=2).reshape(len(b), 30)
            out[i:i + len(b)] = feat.cpu().numpy()
        return out


class CropDinoRunner:
    """Batch frozen DINOv3 extractor on 256x256 crops with outside-hole ring pooling."""

    def __init__(self, extractor: StreamingDinoExtractor, layers: Sequence[str] = ("L6", "L12")) -> None:
        self.ext = extractor
        self.layers = tuple(layers)

    @torch.inference_mode()
    def forward_crops(
        self,
        crops_u8: np.ndarray,
        tok_in_t: torch.Tensor,
        tok_out_t: torch.Tensor,
        batch_size: int = 128,
    ) -> dict[str, np.ndarray]:
        """Run (N, 256, 256) uint8 crops -> {layer: (N, 2*768) float16}."""
        n = len(crops_u8)
        c_dim = self.ext.embed_dim
        out_feats = {lay: np.empty((n, 2 * c_dim), dtype=np.float16) for lay in self.layers}
        w_in = tok_in_t.float()
        w_in = (w_in / w_in.sum())[None, None, :, :]
        w_out = tok_out_t.float()
        w_out = (w_out / w_out.sum())[None, None, :, :]

        for i in range(0, n, batch_size):
            batch = crops_u8[i:i + batch_size]
            grids = self.ext._forward_batch(batch, self.layers)
            for lay in self.layers:
                grid = grids[lay][0]  # (B, C, 16, 16) float32 on GPU
                f_in = (grid * w_in).sum(dim=(2, 3))
                f_out = (grid * w_out).sum(dim=(2, 3))
                out_feats[lay][i:i + len(batch)] = torch.cat([f_in, f_out], dim=1).to(torch.float16).cpu().numpy()
            del grids
        return out_feats


def extract_crop_offset_oracle_row(
    c_mask: np.ndarray,
    u_raw: float,
    v_raw: float,
    w0: int,
    h0: int,
    k_nn: int = K_NN,
) -> np.ndarray:
    """Extract nearest K_NN mask centroids strictly from the already blind-holed 256x256 crop.

    Runs ``connectedComponentsWithStats`` directly on ``c_mask`` (where inside-hole pixels
    have already been zeroed and outside-crop pixels do not exist), guaranteeing 100%
    pixel-identical visibility with ``MASK_ONLY`` and ``BlindDINO``.
    """
    row = np.full(3 * k_nn + 2, 1e4, dtype=np.float64)
    row[-2] = float(u_raw) / float(w0)
    row[-1] = float(v_raw) / float(h0)
    m_bin = (np.asarray(c_mask) > 0).astype(np.uint8)
    if not m_bin.any():
        return row
    n_cc, _, _, cc = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
    if n_cc > 1:
        pts = cc[1:]
        dx = pts[:, 0] - float(HALF)
        dy = pts[:, 1] - float(HALF)
        dd = np.hypot(dx, dy)
        order = np.argsort(dd)[:k_nn]
        for j, idx_j in enumerate(order):
            row[3 * j] = float(dx[idx_j])
            row[3 * j + 1] = float(dy[idx_j])
            row[3 * j + 2] = float(dd[idx_j])
    return row


def fit_eval_fair_offset_oracles(
    Xtr_2f: np.ndarray,
    y_tr: np.ndarray,
    tr_frames: np.ndarray,
    Xte_2f: np.ndarray,
    Xwt_2f: np.ndarray | None = None,
    tr_groups: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Fair 2f_causal regularized Offset_oracle baselines (Ridge + shallow regularized GBDT)."""
    Xtr_lin = np.where(Xtr_2f > 500.0, 0.0, Xtr_2f)
    Xte_lin = np.where(Xte_2f > 500.0, 0.0, Xte_2f)
    if tr_groups is not None and len(np.unique(tr_groups)) >= 5:
        dec_r = GroupCVRidgeDecoder(n_splits=5).fit(Xtr_lin, y_tr, tr_groups)
    else:
        dec_r = RidgeDecoder().fit(Xtr_lin, y_tr, tr_frames)
    p_te_r = dec_r.predict(Xte_lin)
    p_wt_r = dec_r.predict(np.where(Xwt_2f > 500.0, 0.0, Xwt_2f)) if Xwt_2f is not None else None

    gbdt = HistGradientBoostingRegressor(
        max_iter=80, learning_rate=0.05, max_leaf_nodes=7, l2_regularization=20.0, random_state=0
    )
    gbdt.fit(Xtr_2f, y_tr)
    p_te_g = gbdt.predict(Xte_2f)
    p_wt_g = gbdt.predict(Xwt_2f) if Xwt_2f is not None else None
    return {
        "1a_Offset_oracle_2f_Ridge": (p_te_r, p_wt_r),
        "1b_Offset_oracle_2f_RegGBDT": (p_te_g, p_wt_g),
    }


def make_group_folds(groups: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic greedy-balanced group K-fold (zero shared track IDs between train/val)."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    if len(uniq) < n_splits:
        raise ValueError(f"Group K-fold needs at least {n_splits} distinct groups, got {len(uniq)}.")
    order = np.argsort(-counts, kind="mergesort")
    fold_bins: list[list] = [[] for _ in range(n_splits)]
    fold_sizes = [0] * n_splits
    for idx in order:
        tgt = int(np.argmin(fold_sizes))
        fold_bins[tgt].append(uniq[idx])
        fold_sizes[tgt] += int(counts[idx])
    folds = []
    for f in range(n_splits):
        va_m = np.isin(groups, fold_bins[f])
        folds.append((~va_m, va_m))
    return folds


class GroupCVRidgeDecoder:
    """Closed-form GPU Ridge with strict track-grouped 5-fold CV (zero track overlap)."""

    def __init__(
        self,
        alphas: Sequence[float] = (
            1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0,
        ),
        n_splits: int = 5,
        device: str | torch.device | None = None,
    ) -> None:
        self.alphas = tuple(float(a) for a in alphas)
        self.n_splits = int(n_splits)
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self._state: dict = {}
        self.info: dict = {}

    @torch.inference_mode()
    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, groups: np.ndarray) -> "GroupCVRidgeDecoder":
        X = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(self.device)
        y = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(self.device)
        folds = make_group_folds(groups, n_splits=self.n_splits)

        sse_by_a = {a: 0.0 for a in self.alphas}
        for tr_np, va_np in folds:
            tr_m = torch.from_numpy(tr_np).to(self.device)
            va_m = torch.from_numpy(va_np).to(self.device)
            A_in, mu_in, sd_in, act_in = _standardize_fit(X[tr_m])
            A_va = _standardize_apply(X[va_m], mu_in, sd_in, act_in)
            ym_in = y[tr_m].mean()
            y_in = y[tr_m] - ym_in
            y_va = y[va_m] - ym_in
            dual = A_in.shape[0] < A_in.shape[1]
            gram = A_in @ A_in.T if dual else A_in.T @ A_in
            rhs = y_in if dual else A_in.T @ y_in
            vdes = A_va @ A_in.T if dual else A_va
            for a in self.alphas:
                sys_m = gram.clone()
                sys_m.diagonal().add_(a)
                pv = vdes @ torch.linalg.solve(sys_m, rhs)
                sse_by_a[a] += float(((pv - y_va) ** 2).sum().item())

        best_a = min(self.alphas, key=lambda a: sse_by_a[a])
        cv_rmse = float(np.sqrt(sse_by_a[best_a] / max(len(y_tr), 1)))
        Xs, mu, sd_safe, active = _standardize_fit(X)
        ym = y.mean()
        w = _solve_ridge_torch(Xs, y - ym, best_a)
        self._state = {"w": w, "mu": mu, "sd_safe": sd_safe, "active": active, "ym": ym, "alpha": best_a}
        self.info = {"best_alpha": best_a, "val_rmse": cv_rmse}
        return self

    @torch.inference_mode()
    def predict(self, X_te: np.ndarray) -> np.ndarray:
        s = self._state
        X = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(self.device)
        Xs = _standardize_apply(X, s["mu"], s["sd_safe"], s["active"])
        return (Xs @ s["w"] + s["ym"]).cpu().numpy()


class GroupCVPCARidgeDecoder:
    """Truncated PCA + Ridge with strict track-grouped 5-fold CV & expanded (k, alpha) grid."""

    def __init__(
        self,
        k_grid: Sequence[int] = (64, 128, 256, 512),
        alphas: Sequence[float] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0),
        n_splits: int = 5,
        device: str | torch.device | None = None,
    ) -> None:
        self.k_grid = tuple(int(k) for k in k_grid)
        self.alphas = tuple(float(a) for a in alphas)
        self.n_splits = int(n_splits)
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self._state: dict = {}
        self.info: dict = {}

    @torch.inference_mode()
    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, groups: np.ndarray) -> "GroupCVPCARidgeDecoder":
        X = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(self.device)
        y = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(self.device)
        folds = make_group_folds(groups, n_splits=self.n_splits)

        sse: dict[tuple[int, float], float] = {(k, a): 0.0 for k in self.k_grid for a in self.alphas}
        for tr_np, va_np in folds:
            tr_m = torch.from_numpy(tr_np).to(self.device)
            va_m = torch.from_numpy(va_np).to(self.device)
            X_in, mu_in, sd_in, act_in = _standardize_fit(X[tr_m])
            X_va = _standardize_apply(X[va_m], mu_in, sd_in, act_in)
            ym_in = y[tr_m].mean()
            y_in = y[tr_m] - ym_in
            y_va = y[va_m] - ym_in
            k_max = min(max(self.k_grid), X_in.shape[0] - 1, X_in.shape[1])
            V_in = _fit_pca_basis(X_in, k_max=k_max, seed=42)
            Z_in_all = X_in @ V_in
            Z_va_all = X_va @ V_in
            for k in self.k_grid:
                k_eff = min(k, V_in.shape[1])
                Zk_in = Z_in_all[:, :k_eff]
                z_sd = Zk_in.std(dim=0, keepdim=True).clamp(min=1e-4)
                Zk_in_n = Zk_in / z_sd
                Zk_va_n = Z_va_all[:, :k_eff] / z_sd
                for a in self.alphas:
                    w = _solve_ridge_torch(Zk_in_n, y_in, a)
                    pv = Zk_va_n @ w
                    sse[(k, a)] += float(((pv - y_va) ** 2).sum().item())

        best_k, best_a = min(sse.keys(), key=lambda ka: sse[ka])
        cv_rmse = float(np.sqrt(sse[(best_k, best_a)] / max(len(y_tr), 1)))
        Xs, mu, sd_safe, active = _standardize_fit(X)
        ym = y.mean()
        k_eff = min(best_k, Xs.shape[0] - 1, Xs.shape[1])
        V_full = _fit_pca_basis(Xs, k_max=k_eff, seed=42)
        Z_full = Xs @ V_full
        z_sd_full = Z_full.std(dim=0, keepdim=True).clamp(min=1e-4)
        w = _solve_ridge_torch(Z_full / z_sd_full, y - ym, best_a)
        self._state = {
            "mu": mu, "sd_safe": sd_safe, "active": active,
            "V": V_full, "z_sd": z_sd_full, "w": w, "ym": ym,
        }
        self.info = {"best_k": int(k_eff), "best_alpha": float(best_a), "val_rmse": cv_rmse}
        return self

    @torch.inference_mode()
    def predict(self, X_te: np.ndarray) -> np.ndarray:
        s = self._state
        X = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(self.device)
        Xs = _standardize_apply(X, s["mu"], s["sd_safe"], s["active"])
        Z = (Xs @ s["V"]) / s["z_sd"]
        return (Z @ s["w"] + s["ym"]).cpu().numpy()


class ZeroInterceptRidgeDecoder:
    """Mathematically strict zero-DC Ridge for temporal difference features.

    Scales features strictly by RMS (NO mean subtraction) and fits zero-intercept
    ridge weights ``y_hat = ((X / rms_safe) * active) @ w``.
    Guarantees ``X == 0 => y_hat == 0.000 mm`` identically regardless of training-target mean.
    """

    def __init__(
        self,
        alphas: Sequence[float] = (
            1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0,
        ),
        n_splits: int = 5,
        eps: float = 1e-2,
        device: str | torch.device | None = None,
    ) -> None:
        self.alphas = tuple(float(a) for a in alphas)
        self.n_splits = int(n_splits)
        self.eps = float(eps)
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self._state: dict = {}
        self.info: dict = {}

    def _rms_fit(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rms = torch.sqrt((X * X).mean(dim=0, keepdim=True))
        active = (rms > self.eps).float()
        rms_safe = torch.where(rms > self.eps, rms, torch.ones_like(rms))
        return (X / rms_safe) * active, rms_safe, active

    @torch.inference_mode()
    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, groups: np.ndarray) -> "ZeroInterceptRidgeDecoder":
        X = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(self.device)
        y = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(self.device)
        folds = make_group_folds(groups, n_splits=self.n_splits)

        sse_by_a = {a: 0.0 for a in self.alphas}
        for tr_np, va_np in folds:
            tr_m = torch.from_numpy(tr_np).to(self.device)
            va_m = torch.from_numpy(va_np).to(self.device)
            A_in, rms_in, act_in = self._rms_fit(X[tr_m])
            A_va = (X[va_m] / rms_in) * act_in
            y_in = y[tr_m]
            y_va = y[va_m]
            dual = A_in.shape[0] < A_in.shape[1]
            gram = A_in @ A_in.T if dual else A_in.T @ A_in
            rhs = y_in if dual else A_in.T @ y_in
            vdes = A_va @ A_in.T if dual else A_va
            for a in self.alphas:
                sys_m = gram.clone()
                sys_m.diagonal().add_(a)
                pv = vdes @ torch.linalg.solve(sys_m, rhs)
                sse_by_a[a] += float(((pv - y_va) ** 2).sum().item())

        best_a = min(self.alphas, key=lambda a: sse_by_a[a])
        cv_rmse = float(np.sqrt(sse_by_a[best_a] / max(len(y_tr), 1)))
        Xs, rms_safe, active = self._rms_fit(X)
        w = _solve_ridge_torch(Xs, y, best_a)
        self._state = {"w": w, "rms_safe": rms_safe, "active": active, "alpha": best_a}
        self.info = {"best_alpha": best_a, "val_rmse": cv_rmse}
        return self

    @torch.inference_mode()
    def predict(self, X_te: np.ndarray) -> np.ndarray:
        s = self._state
        X = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(self.device)
        Xs = (X / s["rms_safe"]) * s["active"]
        return (Xs @ s["w"]).cpu().numpy()


def cluster_bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Track-level cluster bootstrap 95% CIs for R2, RMSE, and Pearson r."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    idx_by_c = [np.flatnonzero(clusters == c) for c in uniq]
    k = len(uniq)
    rng = np.random.default_rng(seed)
    r2s = np.empty(n_boot, dtype=np.float64)
    rmses = np.empty(n_boot, dtype=np.float64)
    rs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([idx_by_c[i] for i in rng.integers(0, k, size=k)])
        m = compute_metrics(y_pred[idx], y_true[idx])
        r2s[b], rmses[b], rs[b] = m["R2"], m["RMSE"], m["r"]
    return {
        "n_clusters": int(k),
        "R2_ci_lo": float(np.percentile(r2s, 2.5)),
        "R2_ci_hi": float(np.percentile(r2s, 97.5)),
        "RMSE_ci_lo": float(np.percentile(rmses, 2.5)),
        "RMSE_ci_hi": float(np.percentile(rmses, 97.5)),
        "r_ci_lo": float(np.percentile(rs, 2.5)),
        "r_ci_hi": float(np.percentile(rs, 97.5)),
    }


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired track-level cluster bootstrap for (A - B) R2 gain & (B - A) RMSE reduction."""
    y_true = np.asarray(y_true, dtype=np.float64)
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    idx_by_c = [np.flatnonzero(clusters == c) for c in uniq]
    k = len(uniq)
    rng = np.random.default_rng(seed)
    dr2 = np.empty(n_boot, dtype=np.float64)
    drmse = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([idx_by_c[i] for i in rng.integers(0, k, size=k)])
        ma = compute_metrics(pred_a[idx], y_true[idx])
        mb = compute_metrics(pred_b[idx], y_true[idx])
        dr2[b] = ma["R2"] - mb["R2"]
        drmse[b] = mb["RMSE"] - ma["RMSE"]
    ma0 = compute_metrics(pred_a, y_true)
    mb0 = compute_metrics(pred_b, y_true)
    return {
        "n_clusters": int(k),
        "delta_R2": float(ma0["R2"] - mb0["R2"]),
        "delta_R2_ci_lo": float(np.percentile(dr2, 2.5)),
        "delta_R2_ci_hi": float(np.percentile(dr2, 97.5)),
        "p_delta_R2_gt_0": float((dr2 > 0).mean()),
        "delta_RMSE": float(mb0["RMSE"] - ma0["RMSE"]),
        "delta_RMSE_ci_lo": float(np.percentile(drmse, 2.5)),
        "delta_RMSE_ci_hi": float(np.percentile(drmse, 97.5)),
    }


def compute_extended_diagnostics(
    df_te: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sides: Sequence[str],
    w0: int,
    h0: int,
    extreme_thresh_mm: float = 20.0,
) -> dict[str, float]:
    """Compute extreme-amplitude shrinkage, within-frame temporal/spatial split, and border-pad split."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    slope = float(np.polyfit(y_true, y_pred, 1)[0]) if np.std(y_true) > 1e-8 else float("nan")
    ext = np.abs(y_true) >= float(extreme_thresh_mm)
    if ext.sum() >= 5:
        ext_rmse = float(np.sqrt(np.mean((y_pred[ext] - y_true[ext]) ** 2)))
        ext_ampr = float(np.mean(np.abs(y_pred[ext])) / (np.mean(np.abs(y_true[ext])) + 1e-8))
    else:
        ext_rmse, ext_ampr = float("nan"), float("nan")

    tmp = pd.DataFrame({"frame": df_te["frame"].to_numpy(int), "y": y_true, "p": y_pred})
    cnt = tmp.groupby("frame").size()
    multi = tmp[tmp["frame"].isin(cnt[cnt >= 3].index)].copy()
    if len(multi) >= 15:
        fm = multi.groupby("frame")[["y", "p"]].mean()
        m_t = compute_metrics(fm["p"].to_numpy(), fm["y"].to_numpy())
        ys = multi["y"] - multi.groupby("frame")["y"].transform("mean")
        ps = multi["p"] - multi.groupby("frame")["p"].transform("mean")
        m_s = compute_metrics(ps.to_numpy(), ys.to_numpy())
        time_r2, time_r, sp_r2, sp_r, sp_ampr = m_t["R2"], m_t["r"], m_s["R2"], m_s["r"], m_s["AmpR"]
    else:
        time_r2 = time_r = sp_r2 = sp_r = sp_ampr = float("nan")

    is_pad = np.zeros(len(df_te), dtype=bool)
    for s in sides:
        u = df_te[f"u_{s}"].to_numpy(np.float64)
        v = df_te[f"v_{s}"].to_numpy(np.float64)
        is_pad |= (u < HALF) | (u > w0 - HALF) | (v < HALF) | (v > h0 - HALF)
    m_in = compute_metrics(y_pred[~is_pad], y_true[~is_pad]) if (~is_pad).sum() >= 10 else {"R2": np.nan, "RMSE": np.nan}
    m_pd = compute_metrics(y_pred[is_pad], y_true[is_pad]) if is_pad.sum() >= 10 else {"R2": np.nan, "RMSE": np.nan}

    return {
        "slope": slope,
        "ext_N": int(ext.sum()),
        "ext_RMSE": ext_rmse,
        "ext_AmpR": ext_ampr,
        "frame_mean_R2": float(time_r2),
        "frame_mean_r": float(time_r),
        "within_frame_spatial_R2": float(sp_r2),
        "within_frame_spatial_r": float(sp_r),
        "within_frame_spatial_AmpR": float(sp_ampr),
        "pad_frac": float(is_pad.mean()),
        "interior_N": int((~is_pad).sum()),
        "interior_R2": float(m_in["R2"]),
        "interior_RMSE": float(m_in["RMSE"]),
        "padded_N": int(is_pad.sum()),
        "padded_R2": float(m_pd["R2"]),
        "padded_RMSE": float(m_pd["RMSE"]),
    }


def load_sustech_raw2d_and_clusters(ds) -> dict:
    """Load raw 2D left/right camera tracks and union-find physical trajectory clusters for SUSTech.

    Merges ``segment_id`` values that share either ``left_track_id`` or ``right_track_id`` across
    ``reliable_points.csv`` and ``measured_stereo_points_16to20.csv`` (yielding 53 training clusters
    in ``tr14`` and 12 independent test clusters in ``df_primary``, with zero cross-split overlap).
    """
    rel = pd.read_csv(ds.base_dir / "size10" / "reliable_points.csv")
    m16_p = ds.base_dir / "use_cases" / "local_field" / "measured_stereo_points_16to20.csv"
    frames_src = [rel[["segment_id", "left_track_id", "right_track_id"]]]
    if m16_p.is_file():
        m16 = pd.read_csv(m16_p)
        if {"segment_id", "left_track_id", "right_track_id"}.issubset(m16.columns):
            frames_src.append(m16[["segment_id", "left_track_id", "right_track_id"]])
    all_pairs = pd.concat(frames_src, ignore_index=True).drop_duplicates()

    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def _find(x: tuple[str, int]) -> tuple[str, int]:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: tuple[str, int], b: tuple[str, int]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seg_to_lr: dict[int, tuple[int, int]] = {}
    for row in all_pairs.itertuples(index=False):
        sid = int(row.segment_id)
        lid = int(row.left_track_id)
        rid = int(row.right_track_id)
        if sid in seg_to_lr and seg_to_lr[sid] != (lid, rid):
            raise ValueError(f"Ambiguous SUSTech track identity for segment {sid}")
        seg_to_lr[sid] = (lid, rid)
        _union(("S", sid), ("L", lid))
        _union(("S", sid), ("R", rid))

    root_to_min_seg: dict[tuple[str, int], int] = {}
    for sid in sorted(seg_to_lr.keys()):
        rt = _find(("S", sid))
        if rt not in root_to_min_seg or sid < root_to_min_seg[rt]:
            root_to_min_seg[rt] = sid
    seg_to_cluster = {sid: root_to_min_seg[_find(("S", sid))] for sid in seg_to_lr}

    # Indirect left/right links can join otherwise disjoint 2D ID sets.
    training = {seg_to_cluster[s] for df in (ds.df_tr14, ds.df_tr16) for s in df.seg_id.unique()}
    testing = {seg_to_cluster[s] for s in ds.df_primary.seg_id.unique()}
    if training & testing:
        raise ValueError("SUSTech holdout shares physical clusters with training")
    track_uv: dict[str, dict[tuple[int, int], tuple[float, float]]] = {"L": {}, "R": {}}
    frame_pts: dict[str, dict[int, np.ndarray]] = {"L": {}, "R": {}}
    for side, fname in [("L", "left_tracks.npz"), ("R", "right_tracks.npz")]:
        npz_p = ds.base_dir / "size10" / fname
        with np.load(npz_p) as d:
            frs = d["frame"].astype(int)
            tids = d["track_id"].astype(int)
            xs = d["x"].astype(np.float64)
            ys = d["y"].astype(np.float64)
        t_map = track_uv[side]
        by_fr: dict[int, list[tuple[float, float, float]]] = {}
        for i in range(len(frs)):
            fr_i = int(frs[i])
            tid_i = int(tids[i])
            xi, yi = float(xs[i]), float(ys[i])
            if (tid_i, fr_i) in t_map or not np.isfinite([xi, yi]).all():
                raise ValueError(f"Ambiguous SUSTech observation: {side} {tid_i}, {fr_i}")
            t_map[(tid_i, fr_i)] = (xi, yi)
            by_fr.setdefault(fr_i, []).append((float(tid_i), xi, yi))
        frame_pts[side] = {f: np.asarray(rows, dtype=np.float64) for f, rows in by_fr.items()}

    return {
        "seg_to_cluster": seg_to_cluster,
        "seg_to_lr": seg_to_lr,
        "track_uv": track_uv,
        "frame_pts": frame_pts,
    }


def map_sustech_clusters(df: pd.DataFrame, raw2d_pack: dict) -> np.ndarray:
    """Map SUSTech ``df['seg_id']`` to physical trajectory cluster IDs."""
    s2c = raw2d_pack["seg_to_cluster"]
    return np.array([int(s2c[int(s)]) for s in df["seg_id"].to_numpy(int)], dtype=int)


def component_footprint(gray, x, y, cfg=SUSTECH_1123_MASK):
    """Pixels (x,y) in the complete dilated bright component, or None if ambiguous.

    The compact-component criteria match the review witness. We retain overlapping
    pixels too, so the footprint contains the entire mask difference. It cannot
    bound unthresholded reflections, split components or a misidentified track.
    """
    xc, yc = round(x), round(y)
    # Opening reads up to k-1 pixels beyond each output pixel. The component
    # and its immediate neighbours must be away from the local image boundary.
    half = 12 + cfg.tophat_ksize + cfg.dilate_px
    h, w = gray.shape
    if not (half <= xc < w - half and half <= yc < h - half):
        return None
    roi = gray[yc-half:yc+half+1, xc-half:xc+half+1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.tophat_ksize,) * 2)
    th = cv2.morphologyEx(roi, cv2.MORPH_TOPHAT, kernel)
    raw = ((th > cfg.tophat_thresh) | (roi > cfg.bright_thresh)).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(raw)
    idx = labels[half, half]
    if idx == 0 or not 30 <= stats[idx, cv2.CC_STAT_AREA] <= 150:
        return None
    dx, dy = xc - half - x, yc - half - y
    if np.hypot(*(centers[idx] + (dx, dy))) > 1.0:
        return None
    component = (labels == idx).astype(np.uint8)
    yy, xx = np.nonzero(component)
    if np.hypot(xx + dx, yy + dy).max() > 10:
        return None
    dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.dilate_px,) * 2)
    yy, xx = np.nonzero(cv2.dilate(component, dil))
    return np.column_stack((xx + xc - half, yy + yc - half))


def footprint_hits_crop(pixels, centers, radius):
    """Exact intersection with the half-open 256-square crop outside the closed hole."""
    centers = np.asarray(centers).reshape(-1, 2)
    lo, hi = pixels.min(axis=0), pixels.max(axis=0)
    candidate = ((lo < centers + HALF) & (hi >= centers - HALF)).all(axis=1)
    # The whole bounding rectangle is inside the disk if all corners are.
    far = np.maximum(abs(lo - centers), abs(hi - centers))
    if radius > 0:
        candidate &= (far ** 2).sum(axis=1) > radius ** 2
    hits = np.zeros(len(centers), bool)
    if candidate.any():
        dx, dy = (pixels[:, None, :] - centers[candidate]).transpose(2, 0, 1)
        hits[candidate] = ((dx >= -HALF) & (dx < HALF) & (dy >= -HALF) & (dy < HALF)
                           & ((dx * dx + dy * dy > radius ** 2) | (radius <= 0))).any(axis=0)
    return hits


def attach_sustech_footprints(ds, pack, df, offsets, *, frames=None, raw_cache=None):
    """Attach observed component pixels. Missing evidence stays unknown."""
    footprint_map = pack.setdefault("footprints", {})
    if frames is None:
        frames = df["frame"].unique()
    needed = sorted({int(f) - int(off) for f in frames for off in offsets})
    for si, side in enumerate(("L", "R")):
        ids = {pack["seg_to_lr"][sid][si] for sid in df["seg_id"].unique()
               if sid in pack["seg_to_lr"]}
        for fr in needed:
            img = None
            for tid, x, y in pack["frame_pts"][side].get(fr, ()):
                key = (side, int(tid), fr)
                if tid not in ids or key in footprint_map:
                    continue
                if img is None:
                    img = ds.read_raw(side, fr) if raw_cache is None else raw_cache[side, fr]
                footprint_map[key] = component_footprint(img, x, y)
    return footprint_map


def audit_sustech_raw2d_multiframe(
    df: pd.DataFrame,
    w0: int,
    h0: int,
    raw2d_pack: dict,
    r_blind: int,
    offsets: Sequence[int],
    halo_px: float = SUSTECH_HALO_PX,
    frame_perm: dict[int, int] | None = None,
) -> dict:
    """Audit blind-hole coverage across ALL input frames using raw 2D left/right tracks & rounded crop centers.

    The legacy "verified_safe" fields describe only a center-margin test.
    The separate footprint fields require observed bright components; no
    component data means unknown, even if a center-margin check passes.

    Partitions all ``N`` samples into three mutually exclusive, exhaustive categories:
      - ``verified_safe``: every (side, lag) input frame has a raw 2D track record and all lie within ``< R_blind - halo_px``
      - ``halo_breach``: at least one known raw 2D position reaches ``>= R_blind - halo_px`` (or ``r_blind <= 0``)
      - ``unverified_missing``: no known position breaches ``R_blind - halo_px``, but >=1 input frame lacks a raw 2D record
    """
    n = len(df)
    r_safe = max(float(r_blind) - float(halo_px), 0.0)
    mask_safe = np.zeros(n, dtype=bool)
    mask_breach = np.zeros(n, dtype=bool)
    footprints = raw2d_pack.get("footprints", {})
    fp_unknown = np.zeros(n, dtype=bool)
    fp_breach = np.zeros(n, dtype=bool)
    mask_center_breach = np.zeros(n, dtype=bool)
    mask_unknown = np.zeros(n, dtype=bool)
    max_known_dist = np.full(n, np.nan, dtype=np.float64)

    segs = df["seg_id"].to_numpy(int)
    frs = df["frame"].to_numpy(int)
    uL = df["u_L"].to_numpy(np.float64)
    vL = df["v_L"].to_numpy(np.float64)
    uR = df["u_R"].to_numpy(np.float64)
    vR = df["v_R"].to_numpy(np.float64)

    seg_to_lr = raw2d_pack["seg_to_lr"]
    tL = raw2d_pack["track_uv"]["L"]
    tR = raw2d_pack["track_uv"]["R"]
    offs = tuple(int(o) for o in offsets)

    for i in range(n):
        lr = seg_to_lr.get(int(segs[i]))
        if lr is None:
            mask_unknown[i] = fp_unknown[i] = True
            continue
        lid, rid = lr
        ucL = int(np.clip(round(float(uL[i])), 0, w0 - 1))
        vcL = int(np.clip(round(float(vL[i])), 0, h0 - 1))
        ucR = int(np.clip(round(float(uR[i])), 0, w0 - 1))
        vcR = int(np.clip(round(float(vR[i])), 0, h0 - 1))
        base_fr = int(frame_perm[int(frs[i])]) if frame_perm is not None else int(frs[i])

        has_missing = False
        d_max = -1.0
        for off in offs:
            q_fr = base_fr - off
            pL = tL.get((lid, q_fr))
            pR = tR.get((rid, q_fr))
            for side, tid, point, uc, vc in (("L", lid, pL, ucL, vcL), ("R", rid, pR, ucR, vcR)):
                pixels = footprints.get((side, tid, q_fr))
                if point is None or pixels is None:
                    fp_unknown[i] = True
                elif footprint_hits_crop(pixels, [[uc, vc]], r_blind)[0]:
                    fp_breach[i] = True
            if pL is None or pR is None:
                has_missing = True
            if pL is not None:
                d_max = max(d_max, float(np.hypot(pL[0] - ucL, pL[1] - vcL)))
            if pR is not None:
                d_max = max(d_max, float(np.hypot(pR[0] - ucR, pR[1] - vcR)))

        if d_max >= 0.0:
            max_known_dist[i] = d_max
        if r_blind <= 0 or (d_max >= 0.0 and d_max >= r_safe):
            mask_breach[i] = True
            if r_blind <= 0 or (d_max >= 0.0 and d_max >= float(r_blind)):
                mask_center_breach[i] = True
        elif has_missing or d_max < 0.0:
            mask_unknown[i] = True
        else:
            mask_safe[i] = True

    fp_unknown &= ~fp_breach
    fp_pass = ~(fp_unknown | fp_breach)
    valid_d = max_known_dist[np.isfinite(max_known_dist)]
    return {
        "n_total": int(n),
        "footprint_rule": "compact dilated component intersection; no optical guarantee",
        "n_footprint_pass": int(fp_pass.sum()),
        "n_footprint_breach": int(fp_breach.sum()),
        "n_footprint_unknown": int(fp_unknown.sum()),
        "mask_footprint_pass": fp_pass,
        "mask_footprint_breach": fp_breach,
        "mask_footprint_unknown": fp_unknown,
        "n_verified_safe": int(mask_safe.sum()),
        "n_halo_breach": int(mask_breach.sum()),
        "n_center_breach": int(mask_center_breach.sum()),
        "n_unverified_missing": int(mask_unknown.sum()),
        "frac_verified_safe_total": float(mask_safe.mean()) if n > 0 else float("nan"),
        "frac_halo_breach_total": float(mask_breach.mean()) if n > 0 else float("nan"),
        "frac_unverified_total": float(mask_unknown.mean()) if n > 0 else float("nan"),
        "max_known_px": float(valid_d.max()) if len(valid_d) else float("nan"),
        "p95_known_px": float(np.percentile(valid_d, 95)) if len(valid_d) else float("nan"),
        "mask_verified_safe": mask_safe,
        "mask_halo_breach": mask_breach,
        "mask_unverified_missing": mask_unknown,
        "max_known_dist_arr": max_known_dist,
    }


def summarize_swallow_subsets(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    audit_res: dict,
) -> dict[str, float]:
    """Compute RMSE and R2 separately on All, Verified-Safe, Halo-Breach, and Unverified subsets."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    def _sub(m: np.ndarray) -> tuple[int, float, float]:
        cnt = int(m.sum())
        if cnt == 0:
            return 0, float("nan"), float("nan")
        rmse = float(np.sqrt(np.mean((y_pred[m] - y_true[m]) ** 2)))
        r2 = float(compute_metrics(y_pred[m], y_true[m])["R2"]) if cnt >= 3 else float("nan")
        return cnt, rmse, r2

    fp = {}
    for status in ("pass", "breach", "unknown"):
        key = "footprint_" + status
        count, rmse, r2 = _sub(audit_res["mask_" + key])
        fp.update({key + "_N": count, key + "_RMSE": rmse, key + "_R2": r2})
    n_all, rmse_all, r2_all = _sub(np.ones(len(y_true), dtype=bool))
    n_s, rmse_s, r2_s = _sub(audit_res["mask_verified_safe"])
    n_b, rmse_b, r2_b = _sub(audit_res["mask_halo_breach"])
    n_u, rmse_u, r2_u = _sub(audit_res["mask_unverified_missing"])
    return {
        **fp,
        "all_N": n_all, "all_RMSE": rmse_all, "all_R2": r2_all,
        "verified_safe_N": n_s, "verified_safe_RMSE": rmse_s, "verified_safe_R2": r2_s,
        "halo_breach_N": n_b, "halo_breach_RMSE": rmse_b, "halo_breach_R2": r2_b,
        "unverified_N": n_u, "unverified_RMSE": rmse_u, "unverified_R2": r2_u,
    }


def build_sustech_full_lookup(ds) -> dict[tuple[int, int], dict[str, tuple[float, float]]]:
    """Build complete (seg_id, frame) -> real marker (u_L, v_L, u_R, v_R) lookup from reliable_points.csv."""
    rel = pd.read_csv(ds.base_dir / "size10" / "reliable_points.csv")
    xyz = rel[["x_mm", "y_mm", "z_mm"]].to_numpy(np.float64)
    uvL = ds.project_left(xyz)
    uvR = ds.project_right(xyz)
    segs = rel["segment_id"].to_numpy(int)
    frs = rel["frame"].to_numpy(int)
    lookup: dict[tuple[int, int], dict[str, tuple[float, float]]] = {}
    for i in range(len(rel)):
        lookup[(int(segs[i]), int(frs[i]))] = {
            "L": (float(uvL[i, 0]), float(uvL[i, 1])),
            "R": (float(uvR[i, 0]), float(uvR[i, 1])),
        }
    return lookup


def build_forliu_full_lookup(
    ds, include_b23: bool = True
) -> dict[tuple[int, int], dict[str, tuple[float, float]]]:
    """Build full-frame (global_tid, frame) -> real marker UV lookup across For Liu blocks."""
    blocks: list[tuple[int, list[np.ndarray], int]] = [(1, ds.b1_tracks_raw, 0)]
    if include_b23:
        for bid, rel_p, off in [
            (2, Path("recognition/full_stereo/block_101537_103268/tracks_3d.pkl"), 1536),
            (3, Path("recognition/full_stereo/block_103269_105000/tracks_3d.pkl"), 3268),
        ]:
            pkl_p = ds.fl_data / rel_p
            if pkl_p.is_file():
                with pkl_p.open("rb") as stream:
                    blocks.append((bid, pickle.load(stream), off))

    lookup: dict[tuple[int, int], dict[str, tuple[float, float]]] = {}
    for bid, tracks, off in blocks:
        for tid, tr in enumerate(tracks):
            if len(tr) < 30:
                continue
            gfr = tr[:, 0].astype(int) + off
            xyz = tr[:, 1:4].astype(np.float64)
            uvL = ds.project_left(xyz)
            uvR = ds.project_right(xyz)
            gtid = bid * 100000 + tid
            for k in range(len(gfr)):
                lookup[(gtid, int(gfr[k]))] = {
                    "L": (float(uvL[k, 0]), float(uvL[k, 1])),
                    "R": (float(uvR[k, 0]), float(uvR[k, 1])),
                }
    return lookup


def build_sjtu_full_lookup_and_ids(
    ds, *dfs: pd.DataFrame
) -> tuple[dict[tuple[int, int], dict[str, tuple[float, float]]], list[pd.DataFrame]]:
    """Recover true 3D trajectory IDs & full-rate raw right-view marker projections for SJTU splits.

    Note: ``SJTURegularAdapter`` deduplicates debiased points without storing ``seg_id`` or raw
    undebiased ``eta``. Matching ``(frame, round(u_mm, 2), round(v_mm, 2))`` back to the canonical
    3D trajectories recovers exact full-rate (1-frame step) raw 3D positions ``xyz(t)`` and ``xyz(t-dt)``
    including each track's constant vertical offset before debiasing.
    """
    from particle_processing.archive_pairs import load_pair
    from wave_modeling.eval_c_block_bootstrap import clusters_from_ids

    # Refuse absent or mismatched IDs. Perform filtering on the verified archive,
    # without re-opening a path that may since have been replaced.
    raw_all_trajs, raw_ids = load_pair(ds.pkl_path, "_ids")
    kept = [i for i, t in enumerate(raw_all_trajs) if len(t) >= 20]
    trajs = [np.asarray(raw_all_trajs[i], dtype=np.float64) for i in kept]
    tid_to_cluster = clusters_from_ids(raw_ids, kept)

    lookup: dict[tuple[int, int], dict[str, tuple[float, float]]] = {}
    uv_to_tid: dict[tuple[int, int, int], int] = {}

    for tid, tr in enumerate(trajs):
        frs = np.round(tr[:, 0]).astype(int)
        xyz = tr[:, 1:4].astype(np.float64)
        d = xyz - ds.c0[None, :]
        u_mm = d @ ds.e1
        v_mm = d @ ds.e2
        uvR = ds.project_right(xyz)
        for k in range(len(frs)):
            fr_i = int(frs[k])
            lookup[(tid, fr_i)] = {"R": (float(uvR[k, 0]), float(uvR[k, 1]))}
            key = (fr_i, int(round(float(u_mm[k]) * 100.0)), int(round(float(v_mm[k]) * 100.0)))
            if key in uv_to_tid and uv_to_tid[key] != tid:
                uv_to_tid[key] = -1
                continue
            uv_to_tid[key] = tid

    out_dfs: list[pd.DataFrame] = []
    for df in dfs:
        dfc = df.copy()
        frs = dfc["frame"].to_numpy(int)
        us = dfc["u_mm"].to_numpy(np.float64)
        vs = dfc["v_mm"].to_numpy(np.float64)
        seg_ids = np.full(len(dfc), -1, dtype=int)
        cluster_ids = np.full(len(dfc), -1, dtype=int)
        for i in range(len(dfc)):
            ku = int(round(float(us[i]) * 100.0))
            kv = int(round(float(vs[i]) * 100.0))
            hit = uv_to_tid.get((int(frs[i]), ku, kv))
            if hit is None:
                # Allow a rounding boundary only when the match is unique.
                candidates = {uv_to_tid[k] for du in (-1, 0, 1) for dv in (-1, 0, 1)
                              if (k := (int(frs[i]), ku + du, kv + dv)) in uv_to_tid}
                if len(candidates) != 1:
                    # Deduplicated grid cells may average several unrelated particles.
                    continue
                hit = candidates.pop()
            if hit >= 0:
                seg_ids[i] = hit
                cluster_ids[i] = int(tid_to_cluster[hit])
        dfc["seg_id"] = seg_ids
        dfc["cluster_id"] = cluster_ids
        out_dfs.append(dfc)
    return lookup, out_dfs


def compute_swallow_stats(
    df: pd.DataFrame,
    sides: Sequence[str],
    proj_fns: dict,
    c0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    n_unit: np.ndarray,
    ycol: str,
    n_scale: float,
    r_blind: int,
    id_col: str,
    dt_frames: int,
    halo_px: float = 0.0,
    full_lookup: dict[tuple[int, int], dict[str, tuple[float, float]]] | None = None,
    w0: int | None = None,
    h0: int | None = None,
) -> dict[str, float]:
    """Audit fraction of samples whose real marker center (and dilated halo) lies strictly inside R_blind.

    Evaluates against rounded integer crop centers ``(uc, vc)`` when ``w0, h0`` are supplied,
    returns ``NaN`` (never a misleading ``0.0``) when no ``t - dt`` trajectory pairs exist, and
    additionally reports exhaustive 3-way counts (``verified_both_safe``, ``halo_breach``, ``unverified_missing``)
    over the full ``len(df)`` denominator.
    """
    n_total = len(df)
    r_safe = max(float(r_blind) - float(halo_px), 0.0)

    def _crop_center(s: str, idx_i: int) -> tuple[float, float]:
        ur = float(df[f"u_{s}"].iloc[idx_i])
        vr = float(df[f"v_{s}"].iloc[idx_i])
        if w0 is not None and h0 is not None:
            return float(int(np.clip(round(ur), 0, w0 - 1))), float(int(np.clip(round(vr), 0, h0 - 1)))
        return float(round(ur)), float(round(vr))

    n_both_safe = 0
    n_breach = 0
    n_unknown = 0

    if full_lookup is not None and id_col in df.columns:
        ids = df[id_col].to_numpy(int)
        frs = df["frame"].to_numpy(int)
        d0_vals = []
        dm_vals = []
        for idx_i in range(n_total):
            centers = {s: _crop_center(s, idx_i) for s in sides}
            if ids[idx_i] < 0:
                n_unknown += 1
                continue
            hit0 = full_lookup.get((int(ids[idx_i]), int(frs[idx_i])))
            hitm = full_lookup.get((int(ids[idx_i]), int(frs[idx_i] - dt_frames)))
            d0_i = None
            dm_i = None
            if hit0 is not None:
                d0_i = max(float(np.hypot(hit0[s][0] - centers[s][0], hit0[s][1] - centers[s][1])) for s in sides)
                d0_vals.append(d0_i)
            if hitm is not None:
                dm_i = max(float(np.hypot(hitm[s][0] - centers[s][0], hitm[s][1] - centers[s][1])) for s in sides)
                dm_vals.append(dm_i)
            known = [d for d in (d0_i, dm_i) if d is not None]
            if r_blind <= 0 or any(d >= r_safe for d in known):
                n_breach += 1
            elif hit0 is None or hitm is None:
                n_unknown += 1
            else:
                n_both_safe += 1
        d0_max = np.asarray(d0_vals, dtype=np.float64)
        dm_arr = np.asarray(dm_vals, dtype=np.float64)
    else:
        xyz_p = c0[None, :] + df["u_mm"].to_numpy()[:, None] * e1[None, :] + df["v_mm"].to_numpy()[:, None] * e2[None, :]
        xyz = xyz_p + (df[ycol].to_numpy() / n_scale)[:, None] * n_unit[None, :]
        d0_max = np.zeros(n_total, dtype=np.float64)
        real_uv = {}
        for s in sides:
            uv_r = proj_fns[s](xyz)
            real_uv[s] = uv_r
            c_u = np.round(df[f"u_{s}"].to_numpy())
            c_v = np.round(df[f"v_{s}"].to_numpy())
            if w0 is not None and h0 is not None:
                c_u = np.clip(c_u, 0, w0 - 1)
                c_v = np.clip(c_v, 0, h0 - 1)
            d0 = np.hypot(uv_r[:, 0] - c_u, uv_r[:, 1] - c_v)
            d0_max = np.maximum(d0_max, d0)

        dm_vals = []
        lookup = {}
        has_id = id_col in df.columns
        if has_id:
            ids = df[id_col].to_numpy()
            frs = df["frame"].to_numpy(int)
            for idx_i in range(n_total):
                lookup[(ids[idx_i], int(frs[idx_i]))] = idx_i
        for idx_i in range(n_total):
            d0_i = float(d0_max[idx_i])
            dm_i = None
            if has_id:
                prev_i = lookup.get((df[id_col].iloc[idx_i], int(df["frame"].iloc[idx_i]) - dt_frames))
                if prev_i is not None:
                    centers = {s: _crop_center(s, idx_i) for s in sides}
                    dm_i = max(
                        float(np.hypot(real_uv[s][prev_i, 0] - centers[s][0], real_uv[s][prev_i, 1] - centers[s][1]))
                        for s in sides
                    )
                    dm_vals.append(dm_i)
            known = [d0_i] + ([dm_i] if dm_i is not None else [])
            if r_blind <= 0 or any(d >= r_safe for d in known):
                n_breach += 1
            elif dm_i is None:
                n_unknown += 1
            else:
                n_both_safe += 1
        dm_arr = np.asarray(dm_vals, dtype=np.float64)

    has_d0 = len(d0_max) > 0
    has_dm = len(dm_arr) > 0
    return {
        "n_total": int(n_total),
        "n_verified_both_safe": int(n_both_safe),
        "n_halo_breach": int(n_breach),
        "n_unverified_missing": int(n_unknown),
        "frac_verified_both_safe_total": float(n_both_safe / n_total) if n_total > 0 else float("nan"),
        "d0_n": int(len(d0_max)),
        "d0_max_px": float(d0_max.max()) if has_d0 else float("nan"),
        "d0_p95_px": float(np.percentile(d0_max, 95)) if has_d0 else float("nan"),
        "frac_d0_in_hole": (float((d0_max < r_blind).mean()) if r_blind > 0 else 0.0) if has_d0 else float("nan"),
        "frac_d0_safe": (float((d0_max < r_safe).mean()) if r_safe > 0 else 0.0) if has_d0 else float("nan"),
        "dm_n": int(len(dm_arr)),
        "dm_max_px": float(dm_arr.max()) if has_dm else float("nan"),
        "dm_p95_px": float(np.percentile(dm_arr, 95)) if has_dm else float("nan"),
        "frac_dm_in_hole": (float((dm_arr < r_blind).mean()) if r_blind > 0 else 0.0) if has_dm else float("nan"),
        "frac_dm_safe": (float((dm_arr < r_safe).mean()) if r_safe > 0 else 0.0) if has_dm else float("nan"),
    }
