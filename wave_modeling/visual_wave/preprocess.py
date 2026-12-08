"""Marker masking, 16-aligned downsampling, and causal dynamic-background subtraction.

All background statistics (static median and scale) are strictly estimated on
training frames only, and masked pixels are filled with neutral zero-delta (127.5)
rather than TELEA Voronoi inpainting so marker-footprint texture cannot leak.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import warnings

import cv2
import numpy as np


@dataclass(frozen=True)
class MaskConfig:
    tophat_ksize: int
    tophat_thresh: int
    bright_thresh: int
    dilate_px: int
    scale: float = 0.5


# Verified per-dataset tight mask presets (native resolution -> 16-aligned grid)
SUSTECH_1123_MASK = MaskConfig(
    tophat_ksize=21, tophat_thresh=18, bright_thresh=175, dilate_px=11, scale=0.5
)
FORLIU_MASK = MaskConfig(
    tophat_ksize=25, tophat_thresh=18, bright_thresh=110, dilate_px=7, scale=0.5
)
# Tight mask for dense foam on SJTU 2560x1600 right raw view (avoids over-dilation)
SJTU_RIGHT_MASK = MaskConfig(
    tophat_ksize=21, tophat_thresh=15, bright_thresh=120, dilate_px=9, scale=0.3125
)


def compute_aligned_size(h0: int, w0: int, scale: float) -> tuple[int, int]:
    """Return 16-divisible (nh, nw) matching ViT patch size 16."""
    nh = (int(round(h0 * scale)) // 16) * 16
    nw = (int(round(w0 * scale)) // 16) * 16
    return max(nh, 16), max(nw, 16)


def mask_and_downscale(gray: np.ndarray, cfg: MaskConfig) -> tuple[np.ndarray, np.ndarray]:
    """Build tight marker/highlight mask on native image and AREA-downsample.

    Returns:
        g_small: (nh, nw) float32 downsampled grayscale image.
        m_bin: (nh, nw) bool marker mask (True = masked out).
    """
    h0, w0 = gray.shape
    k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.tophat_ksize, cfg.tophat_ksize))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_th)
    raw_mask = ((th > cfg.tophat_thresh) | (gray > cfg.bright_thresh)).astype(np.uint8) * 255
    if cfg.dilate_px > 1:
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.dilate_px, cfg.dilate_px))
        raw_mask = cv2.dilate(raw_mask, k_dil)

    nh, nw = compute_aligned_size(h0, w0, cfg.scale)
    g_small = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    m_small = cv2.resize(raw_mask, (nw, nh), interpolation=cv2.INTER_AREA)
    return g_small, (m_small > 0)


class CausalBackgroundModel:
    """Strictly causal background subtraction fitted ONLY on training frames."""

    def __init__(self) -> None:
        self.fixed_bg: Optional[np.ndarray] = None
        self.d_std: float = 1.0
        self.d_scale: float = 1.5

    def fit(self, g_train: np.ndarray, m_train: np.ndarray) -> "CausalBackgroundModel":
        """Fit per-pixel unmasked median background and dynamic range on train frames."""
        g_tr = g_train.astype(np.float32, copy=True)
        g_tr[m_train] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            fixed_bg = np.nanmedian(g_tr, axis=0)
        global_med = float(np.nanmedian(fixed_bg))
        if not np.isfinite(global_med):
            global_med = float(np.median(g_train))
        self.fixed_bg = np.where(np.isfinite(fixed_bg), fixed_bg, global_med).astype(np.float32)

        d_tr = g_train - self.fixed_bg[None, :, :]
        valid = ~m_train
        d_std = float(np.std(d_tr[valid])) if np.any(valid) else float(np.std(d_tr))
        self.d_std = d_std
        self.d_scale = max(d_std * 3.5, 1.5)
        return self

    def _to_u8(self, delta: np.ndarray) -> np.ndarray:
        return np.clip((delta / self.d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)

    def transform_frame(
        self,
        g_small: np.ndarray,
        m_bin: np.ndarray,
        mode: str = "delta_fixed",
        static_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Transform a single downsampled frame for dense inference without stacking."""
        if mode == "mask_only":
            return m_bin.astype(np.uint8) * 255
        if self.fixed_bg is None:
            raise RuntimeError("CausalBackgroundModel must be fitted before transform_frame().")
        delta = g_small - self.fixed_bg
        delta[m_bin] = 0.0
        if mode == "delta_static_union" and static_mask is not None:
            delta[static_mask] = 0.0
        return self._to_u8(delta)

    def build_mask_only(self, m_stack: np.ndarray) -> np.ndarray:
        return m_stack.astype(np.uint8) * 255

    def build_delta_fixed(self, g_stack: np.ndarray, m_stack: np.ndarray) -> np.ndarray:
        if self.fixed_bg is None:
            raise RuntimeError("CausalBackgroundModel must be fitted first.")
        out = np.empty(g_stack.shape, dtype=np.uint8)
        for i in range(len(g_stack)):
            di = g_stack[i] - self.fixed_bg
            di[m_stack[i]] = 0.0
            out[i] = self._to_u8(di)
        return out

    def build_delta_static_union(
        self, g_stack: np.ndarray, m_stack: np.ndarray, union_indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Zero out the union of masks across ``union_indices`` (zero mask motion in eval)."""
        if self.fixed_bg is None:
            raise RuntimeError("CausalBackgroundModel must be fitted first.")
        static_m = np.any(m_stack[union_indices], axis=0)
        out = np.empty(g_stack.shape, dtype=np.uint8)
        for i in range(len(g_stack)):
            di = g_stack[i] - self.fixed_bg
            di[static_m] = 0.0
            di[m_stack[i]] = 0.0
            out[i] = self._to_u8(di)
        return out, static_m, float(static_m.mean())

    def build_delta_sliding(
        self,
        g_stack: np.ndarray,
        m_stack: np.ndarray,
        frame_ids: np.ndarray,
        window_frames: int = 300,
        min_frames: int = 15,
        min_valid: float = 5.0,
    ) -> np.ndarray:
        """Causal past-window sliding mean background via vectorized prefix sums."""
        if self.fixed_bg is None:
            raise RuntimeError("CausalBackgroundModel must be fitted first.")
        T, nh, nw = g_stack.shape
        valid_f = (~m_stack).astype(np.float32)
        g_zero = np.where(m_stack, 0.0, g_stack).astype(np.float32)
        cs_g = np.concatenate([np.zeros((1, nh, nw), np.float32), np.cumsum(g_zero, axis=0)], axis=0)
        cs_c = np.concatenate([np.zeros((1, nh, nw), np.float32), np.cumsum(valid_f, axis=0)], axis=0)
        del valid_f, g_zero

        out = np.empty((T, nh, nw), dtype=np.uint8)
        f_arr = np.asarray(frame_ids, dtype=np.int64)
        for i, fr in enumerate(f_arr):
            lo_idx = int(np.searchsorted(f_arr, fr - window_frames, side="left"))
            if (i + 1 - lo_idx) < min_frames:
                bg_loc = self.fixed_bg
            else:
                cnt_w = cs_c[i + 1] - cs_c[lo_idx]
                sum_w = cs_g[i + 1] - cs_g[lo_idx]
                bg_loc = np.where(cnt_w >= min_valid, sum_w / np.maximum(cnt_w, 1.0), self.fixed_bg)
            di = g_stack[i] - bg_loc
            di[m_stack[i]] = 0.0
            out[i] = self._to_u8(di)
        return out
