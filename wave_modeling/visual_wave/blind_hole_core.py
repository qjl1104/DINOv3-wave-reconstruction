"""Shared leak-free blind-hole extraction, strict group-CV decoders, and swallow-audit primitives.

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
from wave_modeling.visual_wave.preprocess import MaskConfig

CROP_SZ = 256
HALF = CROP_SZ // 2
PATCH = 16
GRID_N = CROP_SZ // PATCH  # 16
K_NN = 3
SUSTECH_HALO_PX = 10.8  # 10 mm marker radius (~5.3 px) + dilate_px=11 radius (5.5 px)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def extract_offset_oracle_row(
    cc_pts: np.ndarray,
    uc: int,
    vc: int,
    r_blind: int,
    u_raw: float,
    v_raw: float,
    w0: int,
    h0: int,
    k_nn: int = K_NN,
) -> np.ndarray:
    """Extract nearest K_NN outside-hole mask centroids inside the 256x256 window + normalized uv."""
    row = np.full(3 * k_nn + 2, 1e4, dtype=np.float64)
    row[-2] = float(u_raw) / float(w0)
    row[-1] = float(v_raw) / float(h0)
    if len(cc_pts):
        dx = cc_pts[:, 0] - float(uc)
        dy = cc_pts[:, 1] - float(vc)
        dd = np.hypot(dx, dy)
        keep = (np.abs(dx) <= float(HALF)) & (np.abs(dy) <= float(HALF))
        if r_blind > 0:
            keep &= dd > float(r_blind)
        if np.any(keep):
            dxk, dyk, ddk = dx[keep], dy[keep], dd[keep]
            order = np.argsort(ddk)[:k_nn]
            for j, idx_j in enumerate(order):
                row[3 * j] = dxk[idx_j]
                row[3 * j + 1] = dyk[idx_j]
                row[3 * j + 2] = ddk[idx_j]
    return row


def fit_eval_fair_offset_oracles(
    Xtr_2f: np.ndarray,
    y_tr: np.ndarray,
    tr_frames: np.ndarray,
    Xte_2f: np.ndarray,
    Xwt_2f: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Fair 2f_causal regularized Offset_oracle baselines (Ridge + shallow regularized GBDT)."""
    Xtr_lin = np.where(Xtr_2f > 500.0, 0.0, Xtr_2f)
    Xte_lin = np.where(Xte_2f > 500.0, 0.0, Xte_2f)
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
    from wave_modeling.run_real_pinn import load_trajectories

    trajs = load_trajectories(str(ds.pkl_path), min_len=20)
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
            uv_to_tid[key] = tid

    out_dfs: list[pd.DataFrame] = []
    for df in dfs:
        dfc = df.copy()
        frs = dfc["frame"].to_numpy(int)
        us = dfc["u_mm"].to_numpy(np.float64)
        vs = dfc["v_mm"].to_numpy(np.float64)
        seg_ids = np.full(len(dfc), -1, dtype=int)
        for i in range(len(dfc)):
            ku = int(round(float(us[i]) * 100.0))
            kv = int(round(float(vs[i]) * 100.0))
            hit = uv_to_tid.get((int(frs[i]), ku, kv))
            if hit is None:
                # 0.01 mm rounding boundary tolerance fallback
                for du in (-1, 0, 1):
                    for dv in (-1, 0, 1):
                        hit = uv_to_tid.get((int(frs[i]), ku + du, kv + dv))
                        if hit is not None:
                            break
                    if hit is not None:
                        break
            if hit is not None:
                seg_ids[i] = hit
        dfc["seg_id"] = seg_ids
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
) -> dict[str, float]:
    """Audit fraction of samples whose real marker center (and dilated halo) lies strictly inside R_blind.

    Returns ``NaN`` (never a misleading ``0.0``) when no ``t - dt`` trajectory pairs can be matched.
    """
    if full_lookup is not None and id_col in df.columns:
        ids = df[id_col].to_numpy(int)
        frs = df["frame"].to_numpy(int)
        d0_vals = []
        dm_vals = []
        for idx_i in range(len(df)):
            if ids[idx_i] < 0:
                continue
            hit0 = full_lookup.get((int(ids[idx_i]), int(frs[idx_i])))
            if hit0 is not None:
                d0_vals.append(max(
                    float(np.hypot(hit0[s][0] - df[f"u_{s}"].iloc[idx_i], hit0[s][1] - df[f"v_{s}"].iloc[idx_i]))
                    for s in sides
                ))
            hitm = full_lookup.get((int(ids[idx_i]), int(frs[idx_i] - dt_frames)))
            if hitm is not None:
                dm_vals.append(max(
                    float(np.hypot(hitm[s][0] - df[f"u_{s}"].iloc[idx_i], hitm[s][1] - df[f"v_{s}"].iloc[idx_i]))
                    for s in sides
                ))
        d0_max = np.asarray(d0_vals, dtype=np.float64)
        dm_arr = np.asarray(dm_vals, dtype=np.float64)
    else:
        xyz_p = c0[None, :] + df["u_mm"].to_numpy()[:, None] * e1[None, :] + df["v_mm"].to_numpy()[:, None] * e2[None, :]
        xyz = xyz_p + (df[ycol].to_numpy() / n_scale)[:, None] * n_unit[None, :]
        d0_max = np.zeros(len(df), dtype=np.float64)
        real_uv = {}
        for s in sides:
            uv_r = proj_fns[s](xyz)
            real_uv[s] = uv_r
            d0 = np.hypot(uv_r[:, 0] - df[f"u_{s}"].to_numpy(), uv_r[:, 1] - df[f"v_{s}"].to_numpy())
            d0_max = np.maximum(d0_max, d0)

        dm_vals = []
        if id_col in df.columns:
            lookup = {}
            ids = df[id_col].to_numpy()
            frs = df["frame"].to_numpy(int)
            for idx_i in range(len(df)):
                lookup[(ids[idx_i], int(frs[idx_i]))] = idx_i
            for idx_i in range(len(df)):
                prev_i = lookup.get((ids[idx_i], int(frs[idx_i] - dt_frames)))
                if prev_i is not None:
                    dm = max(
                        float(np.hypot(real_uv[s][prev_i, 0] - df[f"u_{s}"].iloc[idx_i],
                                       real_uv[s][prev_i, 1] - df[f"v_{s}"].iloc[idx_i]))
                        for s in sides
                    )
                    dm_vals.append(dm)
        dm_arr = np.asarray(dm_vals, dtype=np.float64)

    r_safe = max(float(r_blind) - float(halo_px), 0.0)
    has_d0 = len(d0_max) > 0
    has_dm = len(dm_arr) > 0
    return {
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
