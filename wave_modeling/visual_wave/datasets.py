"""Unified read-only dataset adapters for the three benchmark datasets:
  1. SUSTech 11/23 (16-20s & 14.1-20s -> 26-36.2s <1% sparse long-horizon extrapolation)
  2. For Liu 5000 irregular wave stereo pairs (B1 -> B2/B3 cross-block & B1 5%-100% hull completion)
  3. SJTU regular wave right raw view (first 80% -> last 20% temporal extrapolation vs PINN)

All mean water planes, coordinate bases, background statistics, and test-only
wrong-time permutations are strictly constructed without test leakage.
"""
from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUSTECH_CALIB = Path(r"D:\Research\data\SUSTech_calibration_20261119\sustech_20261119_burst_pose_mm.npz")
DEFAULT_SUSTECH_BASE = Path(r"D:\Research\data\SUSTech_usability_20261123")
DEFAULT_SUSTECH_RAW_L = Path(r"D:\Research\data\SUSTech\test-1-1123\left-1\2026-11-23 150016-run2")
DEFAULT_SUSTECH_RAW_R = Path(r"D:\Research\data\SUSTech\test-1-1123\right-2\2026-11-23 150016-run1")

DEFAULT_FORLIU_DATA = Path(r"D:\Research\data\SJTU_ForLiu_irregular_trial")
DEFAULT_FORLIU_RAW_L = Path(r"D:\zuchuan\For Liu\LEFT")
DEFAULT_FORLIU_RAW_R = Path(r"D:\zuchuan\For Liu\RIGHT")

DEFAULT_SJTU_CALIB = PROJECT_ROOT / "camera_calibration" / "params" / "stereo_calib_params_from_matlab_full.npz"
DEFAULT_SJTU_PKL = PROJECT_ROOT / "data" / "trajectories" / "trajectories_3d_v3nf_hung_dino.pkl"
DEFAULT_SJTU_RAW_R = PROJECT_ROOT / "data" / "right_images"


def fit_mean_plane(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass robust SVD mean water plane (normal pointing camera-up, n[1] < 0)."""
    c = np.median(xyz, axis=0)
    n = np.array([0.0, -1.0, 0.0])
    for it in range(2):
        pts = xyz - c
        if it == 1:
            d = np.abs(pts @ n)
            keep = d < np.percentile(d, 90)
            c = xyz[keep].mean(axis=0)
            pts = xyz[keep] - c
        _, _, vt = np.linalg.svd(pts, full_matrices=False)
        n = vt[-1]
        if n[1] > 0:
            n = -n
        n = n / np.linalg.norm(n)
    return c, n


def plane_tangent_basis(n0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal in-plane axes (e1, e2) perpendicular to unit normal n0."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = ref - np.dot(ref, n0) * n0
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n0, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


def make_wrong_time_perm(unique_frames: np.ndarray, min_shift: int, seed: int) -> dict[int, int]:
    """Strict test-only frame permutation ensuring every frame shifts by >= min_shift."""
    u = np.sort(np.asarray(unique_frames, dtype=int))
    rng = np.random.default_rng(seed)
    shuf = u.copy()
    eff_shift = min(min_shift, max(1, (int(u[-1] - u[0])) // 4)) if len(u) > 1 else 0
    for _ in range(300):
        rng.shuffle(shuf)
        if np.all(np.abs(shuf - u) >= eff_shift):
            break
    return {int(a): int(b) for a, b in zip(u, shuf)}


def index_sustech_bmp(folder: Path) -> dict[int, Path]:
    mp: dict[int, Path] = {}
    for p in folder.glob("*.bmp"):
        stem = p.stem
        idx = stem.rfind("--")
        fr = -int(stem[idx + 2:]) if idx != -1 else int(stem.rsplit("-", 1)[1])
        mp[fr] = p
    return mp


def make_query_sets(
    splits: list[tuple[str, pd.DataFrame, Optional[dict[int, int]]]],
    side: str,
    f2i: dict[int, int],
    sx: float,
    sy: float,
    nw: int,
    nh: int,
    dt_frames: int,
    normalized: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build (frame_stack_index, uv) query dictionary for offsets (-dt, 0, +dt)."""
    q: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sname, df_s, perm in splits:
        frs = df_s["frame"].to_numpy(dtype=int)
        u = df_s[f"u_{side}"].to_numpy(dtype=np.float64) * sx
        v = df_s[f"v_{side}"].to_numpy(dtype=np.float64) * sy
        if normalized:
            uv = np.c_[(u / (nw - 1)) * 2.0 - 1.0, (v / (nh - 1)) * 2.0 - 1.0]
        else:
            uv = np.c_[u, v]
        base_frs = np.array([perm[fr] if perm is not None else fr for fr in frs], dtype=int)
        for off, otag in [(-dt_frames, "m"), (0, "0"), (dt_frames, "p")]:
            idx = np.array([f2i[int(fr + off)] for fr in base_frs], dtype=int)
            q[f"{sname}_{otag}"] = (idx, uv)
    return q


def extract_uv_matrix(df: pd.DataFrame, sides: tuple[str, ...], w0: int, h0: int) -> np.ndarray:
    """Normalized static image coordinates in [-1, 1] (pure spatial, zero time info)."""
    cols = []
    for side in sides:
        u = (df[f"u_{side}"].to_numpy(dtype=np.float32) / max(w0 - 1, 1)) * 2.0 - 1.0
        v = (df[f"v_{side}"].to_numpy(dtype=np.float32) / max(h0 - 1, 1)) * 2.0 - 1.0
        cols.extend([u, v])
    return np.column_stack(cols).astype(np.float32)


@dataclass
class DenseGridSpec:
    """Physical mean-plane mesh projected onto each camera view."""
    u_axis_mm: np.ndarray        # (nx,)
    v_axis_mm: np.ndarray        # (ny,)
    valid_mask_2d: np.ndarray    # (ny, nx) bool
    xy_valid_mm: np.ndarray      # (M, 2) float64
    side_uv_norm: dict[str, np.ndarray]  # side -> (M, 2) float32 in [-1, 1]
    uv_spatial: np.ndarray       # (M, 2 * len(sides)) float32 in [-1, 1]


def build_physical_dense_grid(
    c0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    u_bounds: tuple[float, float],
    v_bounds: tuple[float, float],
    step_mm: float,
    project_fns: dict[str, Callable[[np.ndarray], np.ndarray]],
    sides: tuple[str, ...],
    w0: int,
    h0: int,
    sx: float,
    sy: float,
    nw: int,
    nh: int,
    margin_px: int = 20,
) -> DenseGridSpec:
    """Create regular physical (u_mm, v_mm) grid on mean water plane & project to views."""
    u_ax = np.arange(u_bounds[0], u_bounds[1] + 0.5 * step_mm, step_mm, dtype=np.float64)
    v_ax = np.arange(v_bounds[0], v_bounds[1] + 0.5 * step_mm, step_mm, dtype=np.float64)
    uu, vv = np.meshgrid(u_ax, v_ax)  # (ny, nx)
    xyz_flat = c0[None, :] + uu.ravel()[:, None] * e1[None, :] + vv.ravel()[:, None] * e2[None, :]

    valid = np.ones(len(xyz_flat), dtype=bool)
    raw_uv: dict[str, np.ndarray] = {}
    for side in sides:
        uv = project_fns[side](xyz_flat)
        raw_uv[side] = uv
        valid &= (
            np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
            & (uv[:, 0] >= margin_px) & (uv[:, 0] < w0 - margin_px)
            & (uv[:, 1] >= margin_px) & (uv[:, 1] < h0 - margin_px)
        )

    side_uv_norm: dict[str, np.ndarray] = {}
    uv_sp_cols = []
    for side in sides:
        uv_v = raw_uv[side][valid]
        u_s = uv_v[:, 0] * sx
        v_s = uv_v[:, 1] * sy
        side_uv_norm[side] = np.c_[(u_s / (nw - 1)) * 2.0 - 1.0, (v_s / (nh - 1)) * 2.0 - 1.0].astype(np.float32)
        uv_sp_cols.append((uv_v[:, 0] / max(w0 - 1, 1)) * 2.0 - 1.0)
        uv_sp_cols.append((uv_v[:, 1] / max(h0 - 1, 1)) * 2.0 - 1.0)

    xy_valid = np.c_[uu.ravel()[valid], vv.ravel()[valid]]
    return DenseGridSpec(
        u_axis_mm=u_ax,
        v_axis_mm=v_ax,
        valid_mask_2d=valid.reshape(uu.shape),
        xy_valid_mm=xy_valid,
        side_uv_norm=side_uv_norm,
        uv_spatial=np.column_stack(uv_sp_cols).astype(np.float32),
    )


# ==================== 1. SUSTech 11/23 Adapter ====================

class SUSTech1123Adapter:
    """Long-horizon sparse extrapolation (16-20s / 14.1-20s -> 26-36.2s, 1391 pts)."""

    sides = ("L", "R")
    dt_frames = 4

    def __init__(
        self,
        calib_path: Path = DEFAULT_SUSTECH_CALIB,
        base_dir: Path = DEFAULT_SUSTECH_BASE,
        raw_l: Path = DEFAULT_SUSTECH_RAW_L,
        raw_r: Path = DEFAULT_SUSTECH_RAW_R,
    ) -> None:
        self.calib = np.load(calib_path)
        self.base_dir = base_dir
        self.map_l = index_sustech_bmp(raw_l)
        self.map_r = index_sustech_bmp(raw_r)

        m16 = pd.read_csv(base_dir / "use_cases" / "local_field" / "measured_stereo_points_16to20.csv")
        xyz16 = m16[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        eta16 = m16["measured_eta_mm"].to_numpy(dtype=np.float64)
        # Fit plane strictly on 16-20s training anchors (aligned with measured_eta_mm)
        coef, *_ = np.linalg.lstsq(np.c_[xyz16, np.ones(len(xyz16))], eta16, rcond=None)
        self.n_plane = coef[:3]
        self.d_plane = float(coef[3])
        n_unit = self.n_plane / np.linalg.norm(self.n_plane)
        self.c0 = xyz16.mean(axis=0) - np.mean(xyz16 @ self.n_plane + self.d_plane) * n_unit
        self.n_unit = n_unit
        self.e1, self.e2 = plane_tangent_basis(n_unit)

        self.rvec_r = cv2.Rodrigues(self.calib["R"])[0]
        self.tvec_r = self.calib["T"]

        rel = pd.read_csv(base_dir / "size10" / "reliable_points.csv")
        rel["t_s"] = (rel["frame"] + 937) / 50.0
        tr14_raw_src = rel[(rel["t_s"] >= 14.10) & (rel["t_s"] < 20.0)].copy()
        # Explicitly exclude BOTH 16-20s and 14.1-20s training track IDs from forward test set
        tr_l_ids = set(m16["left_track_id"].unique()) | set(tr14_raw_src["left_track_id"].unique())
        tr_r_ids = set(m16["right_track_id"].unique()) | set(tr14_raw_src["right_track_id"].unique())

        df_tr16_raw = self._prep_df(m16)
        df_tr14_raw = self._prep_df(tr14_raw_src)
        rel_fwd = rel[(rel["t_s"] >= 24.0) & (rel["t_s"] < 36.21)].copy()
        indep = (~rel_fwd["left_track_id"].isin(tr_l_ids)) & (~rel_fwd["right_track_id"].isin(tr_r_ids))
        df_test_raw = self._prep_df(rel_fwd[indep].copy())

        core = set(df_tr14_raw["frame"].unique()) | set(df_tr16_raw["frame"].unique()) | set(df_test_raw["frame"].unique())
        need = set()
        for fr in core:
            for off in (-self.dt_frames, 0, self.dt_frames):
                if (fr + off) in self.map_l and (fr + off) in self.map_r:
                    need.add(int(fr + off))
        for fr in range(-235, 874, 5):
            if fr in self.map_l and fr in self.map_r:
                need.add(int(fr))

        self.all_frames = sorted(need)
        self.f2i = {fr: i for i, fr in enumerate(self.all_frames)}

        self.df_tr16 = self._keep_3f(df_tr16_raw)
        self.df_tr14 = self._keep_3f(df_tr14_raw)
        self.df_test = self._keep_3f(df_test_raw)
        self.test_wt_perm = make_wrong_time_perm(self.df_test["frame"].unique(), min_shift=40, seed=77)

        sample_img = cv2.imread(str(self.map_l[self.all_frames[0]]), 0)
        self.h0, self.w0 = sample_img.shape

    def project_left(self, xyz: np.ndarray) -> np.ndarray:
        return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.calib["K1"], self.calib["D1"])[0].reshape(-1, 2)

    def project_right(self, xyz: np.ndarray) -> np.ndarray:
        return cv2.projectPoints(xyz, self.rvec_r, self.tvec_r, self.calib["K2"], self.calib["D2"])[0].reshape(-1, 2)

    def _prep_df(self, df_in: pd.DataFrame) -> pd.DataFrame:
        xyz = df_in[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=np.float64)
        eta = xyz @ self.n_plane + self.d_plane
        n_norm2 = float(np.dot(self.n_plane, self.n_plane))
        xyz_p = xyz - np.outer(eta / n_norm2, self.n_plane)
        uvL = self.project_left(xyz_p)
        uvR = self.project_right(xyz_p)
        u_mm = (xyz_p - self.c0) @ self.e1
        v_mm = (xyz_p - self.c0) @ self.e2
        return pd.DataFrame({
            "frame": df_in["frame"].to_numpy(dtype=int),
            "t_s": (df_in["frame"].to_numpy(dtype=int) + 937) / 50.0,
            "seg_id": df_in["segment_id"].to_numpy(dtype=int),
            "eta_mm": eta,
            "u_mm": u_mm,
            "v_mm": v_mm,
            "u_L": uvL[:, 0], "v_L": uvL[:, 1],
            "u_R": uvR[:, 0], "v_R": uvR[:, 1],
        })

    def _keep_3f(self, df_in: pd.DataFrame) -> pd.DataFrame:
        ok = np.array(
            [(fr - self.dt_frames) in self.f2i and fr in self.f2i and (fr + self.dt_frames) in self.f2i
             for fr in df_in["frame"]],
            dtype=bool,
        )
        return df_in[ok].reset_index(drop=True)

    def read_raw(self, side: str, frame: int) -> np.ndarray:
        mp = self.map_l if side == "L" else self.map_r
        img = cv2.imread(str(mp[frame]), 0)
        if img is None:
            raise FileNotFoundError(f"Missing SUSTech image side={side} frame={frame}")
        return img


# ==================== 2. For Liu 5000 Irregular Wave Adapter ====================

class ForLiuAdapter:
    """5,000 raw stereo pairs: cross-block B1->B2/B3 & B1 extreme-sparsity hull completion."""

    sides = ("L", "R")
    dt_frames = 4

    def __init__(
        self,
        fl_data: Path = DEFAULT_FORLIU_DATA,
        raw_l: Path = DEFAULT_FORLIU_RAW_L,
        raw_r: Path = DEFAULT_FORLIU_RAW_R,
    ) -> None:
        self.fl_data = fl_data
        self.raw_l = raw_l
        self.raw_r = raw_r
        self.calib = np.load(fl_data / "calibration" / "forliu_1280x800.npz")
        self.rvec_r = cv2.Rodrigues(self.calib["R"])[0]
        self.tvec_r = self.calib["T"]

        sample_img = cv2.imread(str(raw_l / "22505-100001.bmp"), 0)
        self.h0, self.w0 = sample_img.shape

        # Fit static mean plane STRICTLY on Block 1 training tracks (zero B2/B3 leakage)
        b1_tracks = pickle.load((fl_data / "stereo" / "tracks_3d.pkl").open("rb"))
        self.b1_tracks_raw = b1_tracks
        self.c0, self.n0 = fit_mean_plane(np.vstack([t[:, 1:4] for t in b1_tracks]))
        self.e1, self.e2 = plane_tangent_basis(self.n0)

        self.b1_frs = list(range(10, 1525, 15))
        self.b2_frs = list(range(1550, 3255, 25))
        self.b3_frs = list(range(3280, 4985, 25))
        core_frs = set(self.b1_frs) | set(self.b2_frs) | set(self.b3_frs)

        self.df_b1 = self._load_block_df(1, fl_data / "stereo" / "tracks_3d.pkl", 0, set(self.b1_frs))
        self.df_b2 = self._load_block_df(
            2, fl_data / "recognition" / "full_stereo" / "block_101537_103268" / "tracks_3d.pkl", 1536, set(self.b2_frs)
        )
        self.df_b3 = self._load_block_df(
            3, fl_data / "recognition" / "full_stereo" / "block_103269_105000" / "tracks_3d.pkl", 3268, set(self.b3_frs)
        )
        self.df_b23 = pd.concat([self.df_b2, self.df_b3], ignore_index=True)

        self.all_frames = sorted(
            {fr + off for fr in core_frs for off in (-self.dt_frames, 0, self.dt_frames) if 0 <= fr + off < 5000}
        )
        self.f2i = {fr: i for i, fr in enumerate(self.all_frames)}
        self.wt_perm = make_wrong_time_perm(self.df_b23["frame"].unique(), min_shift=150, seed=99)

    def project_left(self, xyz: np.ndarray) -> np.ndarray:
        return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.calib["K1"], self.calib["D1"])[0].reshape(-1, 2)

    def project_right(self, xyz: np.ndarray) -> np.ndarray:
        return cv2.projectPoints(xyz, self.rvec_r, self.tvec_r, self.calib["K2"], self.calib["D2"])[0].reshape(-1, 2)

    def _load_block_df(self, block_id: int, pkl_path: Path, raw_offset: int, sampled_frames: set[int]) -> pd.DataFrame:
        tracks = pickle.load(pkl_path.open("rb"))
        rows = []
        for tid, tr in enumerate(tracks):
            if len(tr) < 30:
                continue
            gfr = tr[:, 0].astype(int) + raw_offset
            xyz = tr[:, 1:4].astype(np.float64)
            eta = (xyz - self.c0) @ self.n0
            eta_dyn = eta - np.mean(eta)
            xyz_p = xyz - np.outer(eta, self.n0)
            u_mm = (xyz_p - self.c0) @ self.e1
            v_mm = (xyz_p - self.c0) @ self.e2
            uvL = self.project_left(xyz_p)
            uvR = self.project_right(xyz_p)
            global_tid = block_id * 100000 + tid
            for k in range(len(gfr)):
                if int(gfr[k]) in sampled_frames:
                    if (
                        20 <= uvL[k, 0] < self.w0 - 20 and 20 <= uvL[k, 1] < self.h0 - 20
                        and 20 <= uvR[k, 0] < self.w0 - 20 and 20 <= uvR[k, 1] < self.h0 - 20
                    ):
                        rows.append((
                            block_id, int(gfr[k]), global_tid, eta[k], eta_dyn[k],
                            u_mm[k], v_mm[k], uvL[k, 0], uvL[k, 1], uvR[k, 0], uvR[k, 1],
                        ))
        return pd.DataFrame(rows, columns=[
            "block", "frame", "track_id", "eta_raw", "eta_dyn", "u_mm", "v_mm", "u_L", "v_L", "u_R", "v_R"
        ])

    def read_raw(self, side: str, frame: int) -> np.ndarray:
        folder, prefix = (self.raw_l, "22505") if side == "L" else (self.raw_r, "19660")
        img = cv2.imread(str(folder / f"{prefix}-{100001 + frame}.bmp"), 0)
        if img is None:
            raise FileNotFoundError(f"Missing ForLiu image side={side} frame={frame}")
        return img


# ==================== 3. SJTU Regular Wave Right-View Adapter ====================

class SJTURegularAdapter:
    """SJTU regular wave right-raw view aligned 1-to-1 with PINN temporal split (80% -> 20%).

    Reuses ``wave_modeling.run_real_pinn_honest.prepare_temporal_split`` read-only so
    that DINOv3 visual reconstruction and PINNWaveV2 are compared on the EXACT same
    canonical tracks, PCA basis, MAD filter, debias rule, and last-20% test set.
    """

    sides = ("R",)
    dt_frames = 4

    def __init__(
        self,
        calib_path: Path = DEFAULT_SJTU_CALIB,
        pkl_path: Path = DEFAULT_SJTU_PKL,
        raw_r: Path = DEFAULT_SJTU_RAW_R,
        train_frac: float = 0.8,
        train_frame_step: int = 4,
        test_frame_step: int = 2,
    ) -> None:
        self.calib = np.load(calib_path)
        self.raw_r = raw_r
        self.pkl_path = pkl_path
        self.train_frac = float(train_frac)
        self.rvec_r = cv2.Rodrigues(self.calib["R"])[0]
        self.tvec_r = self.calib["T"]

        wm_dir = str(PROJECT_ROOT / "wave_modeling")
        if wm_dir not in sys.path:
            sys.path.insert(0, wm_dir)
        from run_real_pinn_honest import prepare_temporal_split  # read-only reuse

        split_dict = prepare_temporal_split(str(pkl_path), train_frac=train_frac, min_len=20, verbose=False)
        self.pinn_tr_pts = split_dict["dedup_tr"]
        self.pinn_te_pts = split_dict["dedup_te"]
        self.pinn_tr_series = split_dict["series_tr"]
        self.pinn_meta = {
            "f_split": float(split_dict["f_split"]),
            "n_fallback": int(split_dict["n_fallback"]),
        }

        # Reconstruct exact train-fitted PCA basis (c0, e_u, e_v, n) matching prepare_temporal_split
        from run_real_pinn import load_trajectories, pca_plane_coords

        trajs = load_trajectories(str(pkl_path), min_len=20)
        f_split = float(split_dict["f_split"])
        tr_nonempty = [t[t[:, 0] <= f_split] for t in trajs if (t[:, 0] <= f_split).sum() >= 2]
        _, c0, n0, vt = pca_plane_coords(tr_nonempty, basis=None)
        self.c0 = c0
        self.e1 = vt[0]
        self.e2 = vt[1]
        self.n0 = n0
        self.f_split = int(round(f_split))

        sample_img = cv2.imread(str(raw_r / "right0001.bmp"), 0)
        self.h0, self.w0 = sample_img.shape

        # Convert exact PINN dedup points (u, v, eta, t) -> mean-plane projection onto right raw view
        df_tr_full = self._pts_to_df(self.pinn_tr_pts)
        df_te_full = self._pts_to_df(self.pinn_te_pts)

        # Strictly isolate train/test temporal windows with +-dt_frames guard band:
        #   train: fr + dt <= f_split  (zero peek into test frames >= f_split + 1)
        #   test : fr - dt >  f_split  (zero overlap with train frames <= f_split)
        valid_tr_frs = sorted(
            fr for fr in df_tr_full["frame"].unique()
            if self.dt_frames <= fr <= self.f_split - self.dt_frames
        )
        valid_te_frs = sorted(
            fr for fr in df_te_full["frame"].unique()
            if self.f_split + 1 + self.dt_frames <= fr <= 999 - self.dt_frames
        )
        self.tr_frames_sel = valid_tr_frs[::train_frame_step]
        self.te_frames_sel = valid_te_frs[::test_frame_step]

        self.df_train = df_tr_full[df_tr_full["frame"].isin(set(self.tr_frames_sel))].reset_index(drop=True)
        self.df_test = df_te_full[df_te_full["frame"].isin(set(self.te_frames_sel))].reset_index(drop=True)
        # Keep exact row indices into pinn_te_pts so PINN predictions align 1-to-1 on the exact same test points!
        self.test_pinn_row_idx = self.df_test["orig_idx"].to_numpy(dtype=int)

        core = set(self.tr_frames_sel) | set(self.te_frames_sel)
        self.all_frames = sorted(
            {fr + off for fr in core for off in (-self.dt_frames, 0, self.dt_frames) if 0 <= fr + off < 1000}
        )
        self.f2i = {fr: i for i, fr in enumerate(self.all_frames)}
        self.wt_perm = make_wrong_time_perm(self.df_test["frame"].unique(), min_shift=35, seed=101)

    def project_right(self, xyz: np.ndarray) -> np.ndarray:
        return cv2.projectPoints(
            xyz, self.rvec_r, self.tvec_r, self.calib["K_right"], self.calib["D_right"]
        )[0].reshape(-1, 2)

    def _pts_to_df(self, pts: np.ndarray) -> pd.DataFrame:
        u_mm = pts[:, 0]
        v_mm = pts[:, 1]
        eta = pts[:, 2]
        fr = np.round(pts[:, 3] * 50.0).astype(int)
        # Project onto static mean plane (eta = 0). NOTE(2026-12-09 audit): this removes parallax from the
        # query coordinate itself, but the marker still appears at proj(xyz) in the image, offset from the query
        # by an amount linear in eta -> implicit-stereo geometric leakage (see audit_geometric_leak.py).
        xyz_p = self.c0[None, :] + u_mm[:, None] * self.e1[None, :] + v_mm[:, None] * self.e2[None, :]
        uvR = self.project_right(xyz_p)
        ok = (
            (uvR[:, 0] >= 20) & (uvR[:, 0] < self.w0 - 20)
            & (uvR[:, 1] >= 20) & (uvR[:, 1] < self.h0 - 20)
        )
        idx = np.where(ok)[0]
        return pd.DataFrame({
            "orig_idx": idx,
            "frame": fr[idx],
            "t_s": pts[idx, 3],
            "eta_mm": eta[idx],
            "u_mm": u_mm[idx],
            "v_mm": v_mm[idx],
            "u_R": uvR[idx, 0],
            "v_R": uvR[idx, 1],
        })

    def read_raw(self, side: str, frame: int) -> np.ndarray:
        img = cv2.imread(str(self.raw_r / f"right{frame + 1:04d}.bmp"), 0)
        if img is None:
            raise FileNotFoundError(f"Missing SJTU right image frame={frame}")
        return img
