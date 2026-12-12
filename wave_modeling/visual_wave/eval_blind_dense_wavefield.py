"""Dense marked-scene reconstruction, still-water control and virtual gauge diagnostics.

Frequency support is counted independently in the transition and test windows.
Absence of a tracked center in the annulus cannot exclude untracked bright pixels.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wave_modeling.visual_wave.datasets import (  # noqa: E402
    SUSTech1123Adapter,
    build_physical_dense_grid,
)
from wave_modeling.visual_wave.features import StreamingDinoExtractor  # noqa: E402
from wave_modeling.visual_wave.preprocess import SUSTECH_1123_MASK  # noqa: E402
from wave_modeling.visual_wave.blind_hole_core import (  # noqa: E402
    CROP_SZ,
    HALF,
    SUSTECH_HALO_PX,
    CropDinoRunner,
    build_native_mask,
    check_study_output,
    load_sustech_raw2d_and_clusters,
    locked_inputs,
    sha256_file,
    make_hole_and_ring_masks,
)

STUDY_DIR = PKG_DIR / "outputs" / "blind_hole_study"
MODEL_NPZ = STUDY_DIR / "locked_model_r56.npz"
BATCH_SIZE = 256


def fit_training_plane_wave(df_tr) -> dict[str, float]:
    """Fit a single traveling plane wave strictly on 14.1-20s training stereo points."""
    u = df_tr["u_mm"].to_numpy(np.float64) / 1000.0  # meters
    v = df_tr["v_mm"].to_numpy(np.float64) / 1000.0
    t = df_tr["t_s"].to_numpy(np.float64)
    y = df_tr["eta_mm"].to_numpy(np.float64)

    # Coarse grid search over (f, theta, wavelength) to avoid local minima
    best_sse = np.inf
    best_p = (1.45, 0.0, 0.80)
    for f in np.linspace(1.2, 1.7, 11):
        w = 2.0 * np.pi * f
        for lam in np.linspace(0.55, 1.15, 7):
            k = 2.0 * np.pi / lam
            for th in np.linspace(-np.pi, np.pi, 16, endpoint=False):
                ph = k * (u * np.cos(th) + v * np.sin(th)) - w * t
                A = np.c_[np.cos(ph), np.sin(ph), np.ones_like(ph)]
                c, *_ = np.linalg.lstsq(A, y, rcond=None)
                sse = float(np.sum((A @ c - y) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best_p = (f, th, lam)

    f0, th0, lam0 = best_p
    k0 = 2.0 * np.pi / lam0
    kx0, ky0, w0 = k0 * np.cos(th0), k0 * np.sin(th0), 2.0 * np.pi * f0

    def _res(p):
        kx, ky, w = p
        ph = kx * u + ky * v - w * t
        A = np.c_[np.cos(ph), np.sin(ph), np.ones_like(ph)]
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        return A @ c - y

    opt = least_squares(_res, [kx0, ky0, w0], method="lm")
    kx, ky, w = opt.x
    k_mag = float(np.hypot(kx, ky))
    f_fit = float(abs(w) / (2.0 * np.pi))
    lam_fit = float(2.0 * np.pi / k_mag)
    c_fit = float(f_fit * lam_fit)
    # Make direction point along wave propagation (where phase kx*u + ky*v - w*t = const moves forward)
    sign_w = 1.0 if w >= 0 else -1.0
    du = float(sign_w * kx / k_mag)
    dv = float(sign_w * ky / k_mag)
    ph = kx * u + ky * v - w * t
    A = np.c_[np.cos(ph), np.sin(ph), np.ones_like(ph)]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    amp = float(np.hypot(coef[0], coef[1]))
    rmse = float(np.sqrt(np.mean((A @ coef - y) ** 2)))
    return {
        "f_hz": f_fit,
        "lambda_m": lam_fit,
        "c_m_s": c_fit,
        "dir_u": du,
        "dir_v": dv,
        "amp_mm": amp,
        "train_fit_rmse_mm": rmse,
    }


class LockedBlindPredictor:
    """Predictor reusing locked_model_r56.npz."""

    def __init__(self, model_path: Path, extractor: StreamingDinoExtractor) -> None:
        with np.load(model_path) as ck:
            self.r_blind = int(ck["r_blind"])
            self.dt_frames = int(ck["dt_frames"])
            self.w = ck["w"].astype(np.float32)
            self.mu = ck["mu"].astype(np.float32)
            self.sd_safe = ck["sd_safe"].astype(np.float32)
            self.active = ck["active"].astype(np.float32)
            self.ym = float(ck["ym"])
            self.bgs = {
                "L": (ck["bg_L"].astype(np.float32), float(ck["dscale_L"])),
                "R": (ck["bg_R"].astype(np.float32), float(ck["dscale_R"])),
            }
        self.hole_px, _, tok_in_np, tok_out_np = make_hole_and_ring_masks(self.r_blind)
        self.outside_hole_px = ~self.hole_px
        self.tok_in_t = torch.from_numpy(tok_in_np).to(extractor.device)
        self.tok_out_t = torch.from_numpy(tok_out_np).to(extractor.device)
        self.runner = CropDinoRunner(extractor, layers=("L6",))
        self._frame_pad_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def _get_padded_delta_and_mask(self, ds: SUSTech1123Adapter, side: str, fr: int) -> tuple[np.ndarray, np.ndarray]:
        key = (side, int(fr))
        if key not in self._frame_pad_cache:
            if len(self._frame_pad_cache) > 120:
                self._frame_pad_cache.clear()
            gray = ds.read_raw(side, int(fr))
            m_bin = build_native_mask(gray, SUSTECH_1123_MASK)
            bg, d_scale = self.bgs[side]
            delta = gray.astype(np.float32) - bg
            delta[m_bin] = 0.0
            u8 = np.clip((delta / d_scale) * 127.5 + 127.5, 0.0, 255.0).astype(np.uint8)
            pad_u8 = cv2.copyMakeBorder(u8, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=128)
            pad_m = cv2.copyMakeBorder(m_bin.astype(np.uint8), HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)
            self._frame_pad_cache[key] = (pad_u8, pad_m)
        return self._frame_pad_cache[key]

    def predict_frames_at_points(
        self,
        ds: SUSTech1123Adapter,
        frames: Sequence[int],
        uv_per_side: dict[str, np.ndarray],
        return_max_rmf: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict (T, M) eta_mm for M physical points across T frames (plus optional max outside-hole mask frac)."""
        T = len(frames)
        M = len(uv_per_side["L"])
        C = self.runner.ext.embed_dim
        feats_t = {s: np.empty((T, M, 2 * C), dtype=np.float16) for s in ("L", "R")}
        feats_m = {s: np.empty((T, M, 2 * C), dtype=np.float16) for s in ("L", "R")}
        max_rmf = np.zeros((T, M), dtype=np.float32)

        for side in ("L", "R"):
            us = np.clip(np.round(uv_per_side[side][:, 0]).astype(int), 0, ds.w0 - 1)
            vs = np.clip(np.round(uv_per_side[side][:, 1]).astype(int), 0, ds.h0 - 1)
            uniq_frs = sorted({int(fr) for fr in frames} | {int(fr) - self.dt_frames for fr in frames})
            fr_feats: dict[int, np.ndarray] = {}
            fr_rmf: dict[int, np.ndarray] = {}
            buf_frs: list[int] = []
            buf_crops: list[np.ndarray] = []

            def _flush():
                if not buf_frs:
                    return
                arr = np.concatenate(buf_crops, axis=0)
                out = self.runner.forward_crops(arr, self.tok_in_t, self.tok_out_t, batch_size=BATCH_SIZE)["L6"]
                for k, fr_k in enumerate(buf_frs):
                    fr_feats[fr_k] = out[k * M:(k + 1) * M]
                buf_frs.clear()
                buf_crops.clear()

            for fr in uniq_frs:
                pad, pad_m = self._get_padded_delta_and_mask(ds, side, fr)
                crops = np.empty((M, CROP_SZ, CROP_SZ), dtype=np.uint8)
                rmf_row = np.empty(M, dtype=np.float32)
                for j in range(M):
                    crops[j] = pad[vs[j]:vs[j] + CROP_SZ, us[j]:us[j] + CROP_SZ]
                    cm = pad_m[vs[j]:vs[j] + CROP_SZ, us[j]:us[j] + CROP_SZ]
                    rmf_row[j] = float(cm[self.outside_hole_px].mean())
                fr_rmf[fr] = rmf_row
                if self.r_blind > 0:
                    crops[:, self.hole_px] = 128
                buf_frs.append(fr)
                buf_crops.append(crops)
                if len(buf_frs) * M >= 1024:
                    _flush()
            _flush()

            for ti, fr in enumerate(frames):
                fr_i = int(fr)
                feats_t[side][ti] = fr_feats[fr_i]
                feats_m[side][ti] = fr_feats[fr_i - self.dt_frames]
                max_rmf[ti] = np.maximum(max_rmf[ti], np.maximum(fr_rmf[fr_i], fr_rmf[fr_i - self.dt_frames]))
            fr_feats.clear()
            fr_rmf.clear()

        L0 = feats_t["L"].reshape(T * M, -1).astype(np.float32)
        R0 = feats_t["R"].reshape(T * M, -1).astype(np.float32)
        Lm = feats_m["L"].reshape(T * M, -1).astype(np.float32)
        Rm = feats_m["R"].reshape(T * M, -1).astype(np.float32)
        f0 = np.hstack([L0, R0])
        fm = np.hstack([Lm, Rm])
        X = np.hstack([f0, f0 - fm])
        Xs = ((X - self.mu) / self.sd_safe) * self.active
        pred = (Xs @ self.w + self.ym).reshape(T, M)
        if return_max_rmf:
            return pred, max_rmf
        return pred


def analyze_hovmoller_physics(H: np.ndarray, s_m: np.ndarray, t_s: np.ndarray) -> dict[str, float]:
    """Compute dominant frequency & cross-spectral phase speed/wavelength from H(T, S)."""
    dt = float(np.median(np.diff(t_s)))
    fs = 1.0 / dt
    # 1. Median temporal spectrum across all spatial gauges (zero-padded 4096 + parabolic peak)
    n_fft = 4096
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    win = np.hanning(len(t_s))[:, None]
    Hc = H - H.mean(axis=0, keepdims=True)
    spec = np.abs(np.fft.rfft(Hc * win, n=n_fft, axis=0))
    mean_spec = spec.mean(axis=1)
    band = (freqs >= 0.5) & (freqs <= 2.5)
    b_idx = np.flatnonzero(band)
    k_pk = int(b_idx[np.argmax(mean_spec[b_idx])])
    if 0 < k_pk < len(mean_spec) - 1:
        y0, y1, y2 = mean_spec[k_pk - 1], mean_spec[k_pk], mean_spec[k_pk + 1]
        denom = (y0 - 2.0 * y1 + y2)
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        f_pk = float(freqs[k_pk] + delta * (freqs[1] - freqs[0]))
    else:
        f_pk = float(freqs[k_pk])

    # 2. Complex demodulation at f_pk -> spatial phase phi(s) -> slope dk/ds
    # cos(k*s - w*t) = 0.5*(e^{i(ks-wt)} + e^{-i(ks-wt)}); multiplying by e^{+iwt} isolates e^{+iks}.
    osc_pos = np.exp(+2j * np.pi * f_pk * t_s)[:, None] * win
    Z_pos = (Hc * osc_pos).sum(axis=0)
    phi_pos = np.unwrap(np.angle(Z_pos))
    k_slope, phi0 = np.polyfit(s_m, phi_pos, 1)
    phi_pred = k_slope * s_m + phi0
    r2_phase = 1.0 - float(np.sum((phi_pos - phi_pred) ** 2) / (np.sum((phi_pos - phi_pos.mean()) ** 2) + 1e-12))
    lam_vis = float(2.0 * np.pi / abs(k_slope)) if abs(k_slope) > 1e-6 else float("nan")
    c_vis = float(f_pk * lam_vis) if np.isfinite(lam_vis) else float("nan")
    return {
        "f_vis_hz": f_pk,
        "k_rad_m": float(k_slope),
        "lambda_vis_m": lam_vis,
        "c_vis_m_s": c_vis,
        "phase_line_r2": r2_phase,
        "spatial_mean_rms_mm": float(np.sqrt(np.mean(Hc ** 2))),
        "fs_hz": fs,
    }


def audit_test_wavefield_reflection(df_te, stereo_ref: dict[str, float]) -> dict[str, float]:
    """Audit whether the 26-36.2 s test GT wavefield exhibits decay & wall-reflection standing wave."""
    free_fit = fit_training_plane_wave(df_te)
    u_m = df_te["u_mm"].to_numpy(np.float64) / 1000.0
    v_m = df_te["v_mm"].to_numpy(np.float64) / 1000.0
    t_s = df_te["t_s"].to_numpy(np.float64)
    y = df_te["eta_mm"].to_numpy(np.float64)
    s_orig = stereo_ref["dir_u"] * u_m + stereo_ref["dir_v"] * v_m

    f_te = float(free_fit["f_hz"])
    w = 2.0 * np.pi * f_te
    lam_dw = 9.81 / (2.0 * np.pi * f_te ** 2)
    k = 2.0 * np.pi / lam_dw
    A_fwd = np.c_[np.cos(k * s_orig - w * t_s), np.sin(k * s_orig - w * t_s), np.ones_like(t_s)]
    c_fwd, *_ = np.linalg.lstsq(A_fwd, y, rcond=None)
    p_fwd = A_fwd @ c_fwd
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
    fwd_r2 = 1.0 - float(np.sum((p_fwd - y) ** 2)) / ss_tot
    fwd_rmse = float(np.sqrt(np.mean((p_fwd - y) ** 2)))

    A_sw = np.c_[
        np.cos(k * s_orig - w * t_s), np.sin(k * s_orig - w * t_s),
        np.cos(k * s_orig + w * t_s), np.sin(k * s_orig + w * t_s),
        np.ones_like(t_s),
    ]
    c_sw, *_ = np.linalg.lstsq(A_sw, y, rcond=None)
    p_sw = A_sw @ c_sw
    sw_r2 = 1.0 - float(np.sum((p_sw - y) ** 2)) / ss_tot
    sw_rmse = float(np.sqrt(np.mean((p_sw - y) ** 2)))
    amp_fwd = float(np.hypot(c_sw[0], c_sw[1]))
    amp_bwd = float(np.hypot(c_sw[2], c_sw[3]))
    return {
        "free_fit_f_hz": f_te,
        "free_fit_lambda_m": float(free_fit["lambda_m"]),
        "free_fit_amp_mm": float(free_fit["amp_mm"]),
        "free_fit_rmse_mm": float(free_fit["train_fit_rmse_mm"]),
        "orig_axis_fwd_R2": fwd_r2,
        "orig_axis_fwd_RMSE_mm": fwd_rmse,
        "orig_axis_standing_R2": sw_r2,
        "orig_axis_standing_RMSE_mm": sw_rmse,
        "amp_fwd_mm": amp_fwd,
        "amp_bwd_mm": amp_bwd,
        "reflection_ratio": float(amp_bwd / max(amp_fwd, 1e-6)),
    }


def center_margin_screen(ds, raw2d_pack, line_uv, wave_frs, radius, lag):
    # Audit per-(frame, gauge) raw 2D tracked-particle presence outside blind hole across BOTH views & lags (0, 4)
    r_safe = max(float(radius) - float(SUSTECH_HALO_PX), 0.0)
    box_safe = float(HALF) + float(SUSTECH_HALO_PX)
    T_w, M_w = len(wave_frs), len(line_uv["L"])
    has_raw2d_outside_hole = np.zeros((T_w, M_w), dtype=bool)
    for side in ("L", "R"):
        g_uc = np.clip(np.round(line_uv[side][:, 0]).astype(np.float64), 0, ds.w0 - 1)
        g_vc = np.clip(np.round(line_uv[side][:, 1]).astype(np.float64), 0, ds.h0 - 1)
        fpts_map = raw2d_pack["frame_pts"][side]
        for ti, fr in enumerate(wave_frs):
            for off in (0, lag):
                pts = fpts_map.get(int(fr) - off)
                if pts is None or not len(pts):
                    continue
                dx = np.abs(pts[:, 1:2] - g_uc[None, :])
                dy = np.abs(pts[:, 2:3] - g_vc[None, :])
                dd = np.hypot(dx, dy)
                hit_node = np.any((dd >= r_safe) & (dx <= box_safe) & (dy <= box_safe), axis=0)
                has_raw2d_outside_hole[ti] |= hit_node

    zero_track_cell_mask = ~has_raw2d_outside_hole
    return zero_track_cell_mask


def frequency_support(H, t, candidate, no_bright):
    """Report candidate and frequency-effective support, separately for each time window."""
    def counts(mask):
        used = t[mask.any(axis=1)]
        return dict(cells=int(mask.sum()), frames=len(used), gauges=int(mask.any(axis=0).sum()),
                    first_s=float(used.min()) if len(used) else None,
                    last_s=float(used.max()) if len(used) else None,
                    span_s=float(np.ptp(used)) if len(used) else None)

    windows = {"all": (t >= 20) & (t <= 36.2), "transition": (t >= 20) & (t < 26),
               "test": (t >= 26) & (t <= 36.2)}
    result = {}
    for name, win in windows.items():
        mask = candidate & win[:, None]
        used = mask & (mask.sum(axis=0) >= 15)
        f = None
        if used.sum() >= 50:
            frequencies = np.linspace(.5, 2.5, 2001)
            spectrum = np.zeros_like(frequencies)
            for j in np.flatnonzero(used.any(axis=0)):
                sel = used[:, j]
                y = H[sel, j]
                spectrum += abs(np.exp(-2j*np.pi*frequencies[:, None]*t[sel]) @ (y-y.mean())) / len(y)
            if np.isfinite(spectrum).all() and spectrum.max() > 0:
                f = float(frequencies[spectrum.argmax()])
        result[name] = dict(candidate=counts(mask), effective=counts(used),
                            no_bright=counts(mask & no_bright), peak_hz=f,
                            min_per_gauge=15, min_effective_cells=50,
                            pooled_effective_by_window={k: counts(used & sel[:, None]) for k, sel in windows.items()})
    return result


def audit_legacy_dense(ds, out):
    """Recount support of archived predictions without loading the visual encoder."""
    path = STUDY_DIR / "dense_wavefield_r56.npz"
    with np.load(path) as d:
        xyz = ds.c0 + d["u_line"][:, None]*ds.e1 + d["v_line"][:, None]*ds.e2
        uv = {"L": ds.project_left(xyz), "R": ds.project_right(xyz)}
        frs = d["wave_frs"]
        candidate = center_margin_screen(ds, load_sustech_raw2d_and_clusters(ds), uv, frs, 56, 4)
        no_bright = candidate.copy()
        outside = ~make_hole_and_ring_masks(56)[0]
        for i, j in zip(*np.nonzero(candidate)):
            for side in uv:
                u, v = np.round(uv[side][j]).astype(int)
                for off in (0, 4):
                    image = ds.read_raw(side, int(frs[i])-off)
                    mask = build_native_mask(image, SUSTECH_1123_MASK)
                    crop = np.pad(mask, HALF)[v:v+CROP_SZ, u:u+CROP_SZ]
                    if crop[outside].any():
                        no_bright[i, j] = False
                        break
                if not no_bright[i, j]:
                    break
        result = frequency_support(d["H_wave"], d["wave_t"], candidate, no_bright)
    meta = dict(provenance="legacy_dense_original_frame_identity_unverified", sha256=sha256_file(path),
                frequency_support=result)
    (out / "legacy_dense_support.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(json.dumps(meta), flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-legacy-cache", action="store_true")
    args = parser.parse_args()
    STUDY_DIR = args.output_dir
    check_study_output(STUDY_DIR)
    ds = SUSTech1123Adapter()
    if args.audit_legacy_cache:
        return audit_legacy_dense(ds, STUDY_DIR)
    MODEL_NPZ = STUDY_DIR / "locked_model_r56.npz"
    with np.load(MODEL_NPZ) as ck:
        if "input_digest" not in ck or str(ck["input_digest"]) != locked_inputs(ds, (0, 4)):
            raise ValueError("R56 model unsigned or stale; rebuild in the same output directory.")
    t0 = time.time()
    extractor = StreamingDinoExtractor()
    pred_engine = LockedBlindPredictor(MODEL_NPZ, extractor)

    # 1. Fit stereo-particle reference wave strictly on 14.1-20s training tracks
    #    and audit the 26-36.2s test GT wavefield for decay & wall reflection.
    stereo_ref = fit_training_plane_wave(ds.df_tr14)
    test_gt_wave = audit_test_wavefield_reflection(ds.df_primary, stereo_ref)
    print("[参考波参数 (仅 14.1-20s 训练双目粒子拟合)]", json.dumps(stereo_ref, indent=2), flush=True)
    print("[测试窗 26-36.2s GT 物理场诊断 (衰减/反射驻波核查)]", json.dumps(test_gt_wave, indent=2), flush=True)

    # 2. Build 25-node virtual gauge transect along propagation direction inside core overlap region
    # Center around (-45, 75) mm; check valid projection in both cameras
    du, dv = stereo_ref["dir_u"], stereo_ref["dir_v"]
    s_cand = np.linspace(-260.0, 260.0, 27)  # mm along propagation axis
    u_line = -45.0 + s_cand * du
    v_line = 75.0 + s_cand * dv
    xyz_line = ds.c0[None, :] + u_line[:, None] * ds.e1[None, :] + v_line[:, None] * ds.e2[None, :]
    uvL_line = ds.project_left(xyz_line)
    uvR_line = ds.project_right(xyz_line)
    ok_line = (
        (uvL_line[:, 0] >= 40) & (uvL_line[:, 0] < ds.w0 - 40)
        & (uvL_line[:, 1] >= 40) & (uvL_line[:, 1] < ds.h0 - 40)
        & (uvR_line[:, 0] >= 40) & (uvR_line[:, 0] < ds.w0 - 40)
        & (uvR_line[:, 1] >= 40) & (uvR_line[:, 1] < ds.h0 - 40)
    )
    s_mm = s_cand[ok_line]
    u_line, v_line = u_line[ok_line], v_line[ok_line]
    line_uv = {"L": uvL_line[ok_line], "R": uvR_line[ok_line]}
    print(f"[虚拟浪高仪剖面] {len(s_mm)} 点，沿传播向跨度 {s_mm[-1] - s_mm[0]:.0f} mm "
          f"(dir=({du:+.2f}, {dv:+.2f}))", flush=True)

    # 3. Check A: Still-water zero-marker null control (0.4 - 3.8 s, aligned strictly with Scheme A)
    still_frs = [f for f in range(-917, -746, 4) if f in ds.map_l and (f - 4) in ds.map_l
                 and f in ds.map_r and (f - 4) in ds.map_r]
    still_t = (np.asarray(still_frs) + 937) / 50.0
    t_a = time.time()
    H_still = pred_engine.predict_frames_at_points(ds, still_frs, line_uv)
    still_node_std = float(np.median(H_still.std(axis=0)))
    still_all_std = float(H_still.std())
    still_mean = float(H_still.mean())
    print(f"[检验 A: 静水零粒子阴性对照 0.4-3.8s] {len(still_frs)} 帧 ({time.time() - t_a:.1f}s) | "
          f"格点时序 std 中位={still_node_std:.2f} mm, 总体 std={still_all_std:.2f} mm, mean={still_mean:+.2f} mm",
          flush=True)

    # 4. Check C: Continuous 20.0 - 36.2 s Hovmoller (frames 63..873 step 2 -> 25 Hz, 406 frames)
    import pandas as pd

    raw2d_pack = load_sustech_raw2d_and_clusters(ds)
    rel_all = pd.read_csv(ds.base_dir / "size10" / "reliable_points.csv")
    wave_frs = [f for f in range(63, 874, 2) if f in ds.map_l and (f - 4) in ds.map_l
                and f in ds.map_r and (f - 4) in ds.map_r]
    wave_t = (np.asarray(wave_frs) + 937) / 50.0
    t_c = time.time()
    H_wave, max_rmf_wave = pred_engine.predict_frames_at_points(ds, wave_frs, line_uv, return_max_rmf=True)
    wave_node_std = float(np.median(H_wave.std(axis=0)))
    wave_all_std = float(H_wave.std())

    sel_gap = (wave_t >= 20.0) & (wave_t < 26.0)
    sel_te = (wave_t >= 26.0) & (wave_t <= 36.2)
    gap_frs_set = set(np.asarray(wave_frs)[sel_gap].tolist())
    rel_gap = rel_all[rel_all["frame"].isin(gap_frs_set)]
    n_gap_stereo_frames = int(rel_gap["frame"].nunique())
    n_gap_stereo_pts = int(len(rel_gap))

    T_w, M_w = H_wave.shape
    zero_track_cell_mask = center_margin_screen(
        ds, raw2d_pack, line_uv, wave_frs, pred_engine.r_blind, pred_engine.dt_frames)
    zero_track_and_bright_cell_mask = zero_track_cell_mask & (max_rmf_wave == 0.0)
    zero_track_all_gauges_frame_mask = np.all(zero_track_cell_mask, axis=1)

    Hc_full = H_wave - H_wave.mean(axis=0, keepdims=True)
    zt_rms = float(np.sqrt(np.mean(Hc_full[zero_track_cell_mask] ** 2))) if zero_track_cell_mask.any() else None
    zbm_rms = (float(np.sqrt(np.mean(Hc_full[zero_track_and_bright_cell_mask] ** 2)))
               if zero_track_and_bright_cell_mask.any() else None)
    support = frequency_support(H_wave, wave_t, zero_track_cell_mask, zero_track_and_bright_cell_mask)
    center_margin_subset = {
        "n_total_wave_cells": int(T_w * M_w),
        "n_zero_raw2d_track_cells": int(zero_track_cell_mask.sum()),
        "frac_zero_raw2d_track_cells": float(zero_track_cell_mask.mean()),
        "n_zero_track_all25gauges_frames": int(zero_track_all_gauges_frame_mask.sum()),
        "n_zero_track_and_zero_brightmask_cells": int(zero_track_and_bright_cell_mask.sum()),
        "frac_zero_track_and_zero_brightmask_cells": float(zero_track_and_bright_cell_mask.mean()),
        "zero_track_cell_rms_mm": zt_rms,
        "zero_track_and_brightmask_cell_rms_mm": zbm_rms,
        "frequency_support": support,
    }

    phys_all = analyze_hovmoller_physics(H_wave, s_mm / 1000.0, wave_t)
    phys_gap = analyze_hovmoller_physics(H_wave[sel_gap], s_mm / 1000.0, wave_t[sel_gap])
    phys_gap["n_sampled_frames"] = int(sel_gap.sum())
    phys_gap["n_frames_with_reliable_stereo_pts"] = n_gap_stereo_frames
    phys_gap["n_reliable_stereo_pts"] = n_gap_stereo_pts
    phys_gap["n_zero_track_all25gauges_frames_in_gap"] = int((zero_track_all_gauges_frame_mask & sel_gap).sum())
    phys_gap["frac_zero_raw2d_track_cells_in_gap"] = float(zero_track_cell_mask[sel_gap].mean())
    phys_te = analyze_hovmoller_physics(H_wave[sel_te], s_mm / 1000.0, wave_t[sel_te])

    print(f"[检验 C: 20-36.2s 虚拟测点 Hovmoller] {len(wave_frs)} 帧 ({time.time() - t_c:.1f}s)", flush=True)
    print(f"  波浪段时序 std 中位={wave_node_std:.2f} mm (vs 静水 {still_node_std:.2f} mm -> 信噪比 {wave_node_std / max(still_node_std, 1e-6):.1f}x)",
          flush=True)
    print(f"  全段 20-36.2s: f={phys_all['f_vis_hz']:.3f} Hz, lambda={phys_all['lambda_vis_m']:.3f} m, "
          f"c={phys_all['c_vis_m_s']:.3f} m/s, phase_R2={phys_all['phase_line_r2']:.3f}", flush=True)
    print(f"  未标注稀标记过渡窗 20-26.0s ({n_gap_stereo_frames}/{int(sel_gap.sum())} 帧含双目点, 共 {n_gap_stereo_pts} 点): "
          f"f={phys_gap['f_vis_hz']:.3f} Hz, lambda={phys_gap['lambda_vis_m']:.3f} m, c={phys_gap['c_vis_m_s']:.3f} m/s", flush=True)
    print("  [二维中心余量筛查，各窗独立频率支持]", json.dumps(support), flush=True)
    print(f"  测试窗 26-36.2s: f={phys_te['f_vis_hz']:.3f} Hz, lambda={phys_te['lambda_vis_m']:.3f} m, "
          f"c={phys_te['c_vis_m_s']:.3f} m/s, phase_R2={phys_te['phase_line_r2']:.3f}", flush=True)

    # 5. Check B: Two opposite-phase sparse frames full 2D dense wavefield (20 mm grid)
    sub_late = ds.df_primary[(ds.df_primary["t_s"] >= 30.8) & (ds.df_primary["t_s"] <= 34.2)]
    fr_scores = sub_late.groupby("frame").agg(
        n=("eta_mm", "count"), amp=("eta_mm", lambda s: float(np.max(np.abs(s))))
    )
    fr_scores["score"] = fr_scores["n"] * 2.0 + fr_scores["amp"]
    rep_fr1 = int(fr_scores["score"].idxmax())
    rep_fr2 = rep_fr1 + 17  # ~0.34 s ~ half period at 1.45 Hz (T ~ 0.69 s)
    if rep_fr2 not in ds.map_l or rep_fr2 not in ds.map_r:
        rep_fr2 = rep_fr1 - 17

    grid_spec = build_physical_dense_grid(
        ds.c0, ds.e1, ds.e2,
        u_bounds=(-300.0, 220.0), v_bounds=(-160.0, 360.0), step_mm=20.0,
        project_fns={"L": ds.project_left, "R": ds.project_right},
        sides=("L", "R"), w0=ds.w0, h0=ds.h0, sx=1.0, sy=1.0, nw=ds.w0, nh=ds.h0, margin_px=40,
    )
    # Build pixel-coordinate projection for the dense valid grid nodes
    xyz_dense = (
        ds.c0[None, :]
        + grid_spec.xy_valid_mm[:, 0:1] * ds.e1[None, :]
        + grid_spec.xy_valid_mm[:, 1:2] * ds.e2[None, :]
    )
    dense_uv = {"L": ds.project_left(xyz_dense), "R": ds.project_right(xyz_dense)}
    t_b = time.time()
    Z_dense = pred_engine.predict_frames_at_points(ds, [rep_fr1, rep_fr2], dense_uv)
    field1 = np.full(grid_spec.valid_mask_2d.shape, np.nan, dtype=np.float64)
    field2 = np.full(grid_spec.valid_mask_2d.shape, np.nan, dtype=np.float64)
    field1[grid_spec.valid_mask_2d] = Z_dense[0]
    field2[grid_spec.valid_mask_2d] = Z_dense[1]

    def _frame_gt_rmse(fr_i: int, fld: np.ndarray) -> tuple[int, float]:
        pts = ds.df_primary[ds.df_primary["frame"] == fr_i]
        errs = []
        for _, rr in pts.iterrows():
            iu = int(np.argmin(np.abs(grid_spec.u_axis_mm - rr["u_mm"])))
            iv = int(np.argmin(np.abs(grid_spec.v_axis_mm - rr["v_mm"])))
            if np.isfinite(fld[iv, iu]):
                errs.append(float(fld[iv, iu] - rr["eta_mm"]))
        return len(errs), float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan")

    n_gt1, rmse_gt1 = _frame_gt_rmse(rep_fr1, field1)
    n_gt2, rmse_gt2 = _frame_gt_rmse(rep_fr2, field2)
    print(
        f"[检验 B: 双代表稀疏帧 2D 稠密波面] fr1={rep_fr1} (t={(rep_fr1+937)/50:.2f}s, GT N={n_gt1}, RMSE={rmse_gt1:.2f} mm), "
        f"fr2={rep_fr2} (t={(rep_fr2+937)/50:.2f}s, GT N={n_gt2}, RMSE={rmse_gt2:.2f} mm) | "
        f"{len(xyz_dense)} 有效格点 ({time.time() - t_b:.1f}s)",
        flush=True,
    )

    np.savez_compressed(
        STUDY_DIR / "dense_wavefield_r56.npz",
        s_mm=s_mm, u_line=u_line, v_line=v_line,
        still_frs=np.asarray(still_frs, dtype=np.int32), still_t=still_t, H_still=H_still,
        wave_frs=np.asarray(wave_frs, dtype=np.int32), wave_t=wave_t, H_wave=H_wave,
        center_margin_screen=zero_track_cell_mask, max_rmf_wave=max_rmf_wave,
        rep_fr1=np.int32(rep_fr1), rep_fr2=np.int32(rep_fr2),
        u_axis_mm=grid_spec.u_axis_mm, v_axis_mm=grid_spec.v_axis_mm,
        field1=field1, field2=field2,
    )

    summary = {
        "stereo_train_ref": stereo_ref,
        "test_gt_wavefield_audit": test_gt_wave,
        "null_control_still_0_4s": {
            "n_frames": len(still_frs),
            "t_range_s": [float(still_t[0]), float(still_t[-1])],
            "node_temporal_std_med_mm": still_node_std,
            "total_std_mm": still_all_std,
            "mean_mm": still_mean,
            "rmse_to_zero_mm": float(np.sqrt(np.mean(H_still ** 2))),
        },
        "wave_20_36s": {
            "n_frames": len(wave_frs),
            "node_temporal_std_med_mm": wave_node_std,
            "total_std_mm": wave_all_std,
            "snr_wave_over_still": float(wave_node_std / max(still_node_std, 1e-6)),
            "all_20_36s": phys_all,
            "unlabeled_sparse_gap_20_26s": phys_gap,
            "center_margin_subset": center_margin_subset,
            "test_window_26_36s": phys_te,
        },
        "dense_rep_frames": {
            "fr1": rep_fr1, "t1_s": (rep_fr1 + 937) / 50.0, "fr1_gt_n": n_gt1, "fr1_gt_rmse_mm": rmse_gt1,
            "fr2": rep_fr2, "t2_s": (rep_fr2 + 937) / 50.0, "fr2_gt_n": n_gt2, "fr2_gt_rmse_mm": rmse_gt2,
            "n_valid_nodes": int(len(xyz_dense)),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (STUDY_DIR / "dense_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\n[完成] 稠密波场与物理核验全部落盘 -> {STUDY_DIR} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
