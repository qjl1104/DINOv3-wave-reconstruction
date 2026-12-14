"""Unified read-only dataset adapters for the three benchmark datasets:
  1. SUSTech 11/23 (16–20 s and 14.1–20 s training; 26–36.2 s held-out markers)
  2. For Liu 5000 irregular wave stereo pairs (B1 -> B2/B3 cross-block & B1 5%-100% hull completion)
  3. SJTU regular wave right raw view (first 80% -> last 20% temporal extrapolation vs PINN)

Sparse B1 settings fit their own training plane and share one test cohort per seed.
All three datasets query marker-conditioned geometry; see audit_geometric_leak.py.
"""
from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from wave_modeling.production_paths import PKL

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_OUTPUTS = Path(__file__).resolve().parent / "outputs" / "train_pool_score"
DEFAULT_SUSTECH_CALIB = Path(r"D:\Research\data\SUSTech_calibration_20261119\sustech_20261119_burst_pose_mm.npz")
DEFAULT_SUSTECH_BASE = Path(r"D:\Research\data\SUSTech_usability_20261123")
# This is the acquisition recorded in size10/stereo_summary.json.
DEFAULT_SUSTECH_RAW_L = Path(r"D:\Research\data\SUSTech\test-1-1123-20cm\left-1\2026-11-23 150016")
DEFAULT_SUSTECH_RAW_R = Path(r"D:\Research\data\SUSTech\test-1-1123-20cm\right-2\2026-11-23 150016")

DEFAULT_FORLIU_DATA = Path(r"D:\Research\data\SJTU_ForLiu_irregular_trial")
DEFAULT_FORLIU_RAW_L = Path(r"D:\zuchuan\For Liu\LEFT")
DEFAULT_FORLIU_RAW_R = Path(r"D:\zuchuan\For Liu\RIGHT")

DEFAULT_SJTU_CALIB = PROJECT_ROOT / "camera_calibration" / "params" / "stereo_calib_params_from_matlab_full.npz"
DEFAULT_SJTU_PKL = Path(PKL)
DEFAULT_SJTU_RAW_R = PROJECT_ROOT / "data" / "right_images"


class BenchmarkInputError(ValueError):
    """Benchmark artifacts are incomplete or belong to another experiment."""


def benchmark_output_dir(pkl_path: Path, out_dir: Path | None = None) -> Path:
    """Keep runs on alternate SJTU trajectories separate from production results."""
    if out_dir is not None:
        return out_dir
    if pkl_path.resolve() == DEFAULT_SJTU_PKL.resolve():
        return BENCHMARK_OUTPUTS
    from wave_modeling.run_real_pinn import file_sha256
    return BENCHMARK_OUTPUTS / f"sjtu_{file_sha256(pkl_path)[:12]}"


def fit_mean_plane(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass robust SVD mean water plane (normal pointing camera-up, n[1] < 0)."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3 or not np.isfinite(xyz).all():
        raise ValueError("A mean plane needs at least three finite XYZ points.")
    c = np.median(xyz, axis=0)
    n = np.array([0.0, -1.0, 0.0])
    for it in range(2):
        pts = xyz - c
        if it == 1:
            d = np.abs(pts @ n)
            cutoff = np.percentile(d, 90)
            keep = d < cutoff
            if keep.sum() < 3:
                keep = d <= cutoff  # include tied residuals for an exactly coplanar cloud
            if keep.sum() < 3:
                keep = np.ones(len(xyz), dtype=bool)
            c = xyz[keep].mean(axis=0)
            pts = xyz[keep] - c
        if np.linalg.matrix_rank(pts - pts.mean(axis=0)) < 2:
            raise ValueError("A mean plane needs non-collinear XYZ points.")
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
    u = np.unique(np.asarray(unique_frames, dtype=int))
    if not len(u) or min_shift <= 0:
        raise ValueError("A wrong-time control needs test frames and a positive minimum shift.")
    gap = np.abs(u[:, None] - u[None, :])
    costs = np.random.default_rng(seed).random(gap.shape)
    costs[gap < min_shift] = np.inf
    try:
        src, dst = linear_sum_assignment(costs)
    except ValueError as exc:
        raise ValueError(f"No test-frame permutation satisfies min_shift={min_shift}.") from exc
    return dict(zip(u[src].tolist(), u[dst].tolist()))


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
        self.raw_l, self.raw_r = raw_l, raw_r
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
        self.df_primary = self.df_test.loc[self.df_test["t_s"].between(26.0, 36.2)].copy()
        self.test_wt_perm = make_wrong_time_perm(self.df_primary["frame"].unique(), min_shift=40, seed=77)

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

def _forliu_group_table(folder: Path, tracks: list) -> pd.DataFrame:
    """Check the group partition against both ordered segments and the stereo ID graph."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    meta = pd.read_csv(folder / "matched_segments.csv").set_index("segment").sort_index()
    ids = pd.read_csv(folder / "track_groups.csv").set_index("track_id").sort_index()
    expected = pd.RangeIndex(len(tracks))
    if not meta.index.equals(expected) or not ids.index.equals(expected):
        raise ValueError(f"ForLiu segment IDs do not cover the trajectory archive: {folder}")
    meta["group_id"] = ids.group_id
    for col in ("left_id", "right_id", "group_id"):
        if not pd.api.types.is_integer_dtype(meta[col]) or (meta[col] < 0).any():
            raise ValueError(f"Invalid ForLiu {col}: {folder}")
    shape = [(len(t), t[0, 0], t[-1, 0]) for t in tracks]
    if not np.array_equal(meta[["observations", "start_frame", "end_frame"]].to_numpy(), shape):
        raise ValueError(f"ForLiu segment metadata mismatches trajectories: {folder}")
    left, right = pd.factorize(meta.left_id)[0], pd.factorize(meta.right_id)[0]
    right += left.max() + 1
    n = right.max() + 1
    graph = csr_matrix((np.ones(len(meta)), (left, right)), shape=(n, n))
    _, components = connected_components(graph, directed=False)
    if not np.array_equal(pd.factorize(components[left])[0], pd.factorize(meta.group_id)[0]):
        raise ValueError(f"ForLiu group_id conflicts with stereo identities: {folder}")
    return meta


class _TrackReader(pickle.Unpickler):
    """Only need .id and .points from the script-local Track class."""
    def find_class(self, module, name):
        if (module, name) == ("rematch_rectified", "Track"):
            from types import SimpleNamespace
            return SimpleNamespace
        return super().find_class(module, name)


def _forliu_clean_points(folder, meta, col):
    with (folder / f"clean_{col}.pkl").open("rb") as stream:
        tracks = _TrackReader(stream).load()
    # Jump cuts retain a common ID on disjoint frame ranges.
    points = {}
    wanted = set(meta[f"{col}_id"])
    for t in tracks:
        if t.id in wanted:
            obs = points.setdefault(t.id, {})
            if obs.keys() & t.points.keys():
                raise ValueError(f"Ambiguous {col} observation in {folder}")
            obs.update(t.points)
    return points


def verify_forliu_stereo(tracks, meta, observations, calib):
    """Re-triangulate every row. Equal-length segments can have identical frame spans."""
    keys = [(tid, int(frame)) for tid, track in enumerate(tracks) for frame in track[:, 0]]
    rays = []
    for tag, col in (("1", "left"), ("2", "right")):
        point_map = observations[col]
        ids = meta[col + "_id"].to_numpy()
        try:
            xy = np.asarray([point_map[ids[i]][fr] for i, fr in keys], dtype=np.float64)
        except KeyError as exc:
            raise ValueError(f"Missing ForLiu {col} observation for 3D segment") from exc
        rays.append(cv2.undistortPoints(xy.reshape(-1, 1, 2), calib["K"+tag], calib["D"+tag],
                                        R=calib["R"+tag]).reshape(-1, 2))
    baseline = np.linalg.solve(calib["P2"][:, :3], calib["P2"][:, 3])
    hom = cv2.triangulatePoints(np.c_[np.eye(3), np.zeros(3)], np.c_[np.eye(3), baseline],
                                rays[0].T, rays[1].T)
    xyz = (hom[:3] / hom[3]).T @ calib["R1"]
    stored = np.vstack(tracks)
    if (not np.array_equal(stored[:, 0], np.asarray(keys)[:, 1])
            or not np.allclose(xyz, stored[:, 1:4], rtol=0, atol=1e-5)):
        raise ValueError("ForLiu trajectories do not match raw stereo observations")


def load_forliu_identities(folder: Path, tracks: list, *, raw_out=None) -> pd.DataFrame:
    meta = _forliu_group_table(folder, tracks)
    if folder.name == "stereo":
        root, clean = folder.parent, folder.parent / "front" / "first_1536"
    else:
        root, clean = folder.parents[2], folder / "working"
    raw = {col: _forliu_clean_points(clean, meta, col) for col in ("left", "right")}
    with np.load(root / "calibration" / "forliu_1280x800.npz") as calib:
        verify_forliu_stereo(tracks, meta, raw, calib)
    if raw_out is not None:
        raw_out.update(raw)
    return meta


@dataclass
class ForLiuSparseSplit:
    seed: int
    fraction: float
    pool_size: int
    selected_groups: int
    center: np.ndarray
    normal: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    train: pd.DataFrame
    test: pd.DataFrame
    score_normal: np.ndarray
    min_observations: int = 2

    @property
    def selected_tracks(self) -> int:
        """Legacy name for the number of selected sampling units, now groups."""
        return self.selected_groups

    def counts(self) -> dict:
        return {
            "pool_groups": self.pool_size, "selected_groups": self.selected_groups,
            "realized_pct": 100 * self.selected_groups / self.pool_size,
            "n_train_groups": self.train.group_id.nunique(), "n_train_tracks": self.train.track_id.nunique(),
            "n_train_anchors": len(self.train), "n_train_frames": self.train.frame.nunique(),
            "n_test_groups": self.test.group_id.nunique(), "n_test_tracks": self.test.track_id.nunique(),
            "n_test_frames": self.test.frame.nunique(),
        }

    def score_predictions(self, predictions: np.ndarray, rows: pd.DataFrame | None = None) -> np.ndarray:
        """Express local dynamic heights in the seed's fixed scoring frame."""
        if rows is None:
            rows = self.test
        return (predictions * np.dot(self.normal, self.score_normal)
                + rows["score_tangent"].to_numpy())


def eligible_b1_rows(rows: pd.DataFrame, minimum: int) -> pd.DataFrame:
    """Count distinct sampled, stereo-visible times before plane projection."""
    if minimum not in (1, 2) or rows.duplicated(["track_id", "frame"]).any():
        raise ValueError("Invalid B1 observation threshold or duplicate track times")
    counts = rows.groupby("track_id")["frame"].transform("size")
    return rows.assign(n_center=counts).loc[counts >= minimum].copy()


class ForLiuAdapter:
    """5,000 raw stereo pairs: cross-block B1->B2/B3 & B1 extreme-sparsity hull completion."""

    sides = ("L", "R")
    dt_frames = 4

    def __init__(
        self,
        fl_data: Path = DEFAULT_FORLIU_DATA,
        raw_l: Path = DEFAULT_FORLIU_RAW_L,
        raw_r: Path = DEFAULT_FORLIU_RAW_R,
        *,
        sparse_only: bool = False,
    ) -> None:
        self.fl_data = fl_data
        self.raw_l = raw_l
        self.raw_r = raw_r
        with np.load(fl_data / "calibration" / "forliu_1280x800.npz") as calib:
            self.calib = dict(calib)
        self.rvec_r = cv2.Rodrigues(self.calib["R"])[0]
        self.tvec_r = self.calib["T"]

        sample_img = cv2.imread(str(raw_l / "22505-100001.bmp"), 0)
        self.h0, self.w0 = sample_img.shape

        # Fit static mean plane STRICTLY on Block 1 training tracks (zero B2/B3 leakage)
        with (fl_data / "stereo" / "tracks_3d.pkl").open("rb") as stream:
            b1_tracks = pickle.load(stream)
        self.b1_tracks_raw = b1_tracks
        if b1_tracks:
            self.b1_raw2d = {}
            self.b1_meta = load_forliu_identities(fl_data / "stereo", b1_tracks, raw_out=self.b1_raw2d)
        self.b1_frs = list(range(10, 1525, 15))
        if sparse_only:
            return  # sparse_splits fits each plane using only its retained B1 anchors
        self.c0, self.n0 = fit_mean_plane(np.vstack([t[:, 1:4] for t in b1_tracks]))
        self.e1, self.e2 = plane_tangent_basis(self.n0)

        self.b2_frs = list(range(1550, 3255, 25))
        self.b3_frs = list(range(3280, 4985, 25))
        core_frs = set(self.b1_frs) | set(self.b2_frs) | set(self.b3_frs)

        self.df_b1 = self._load_block_df(1, fl_data / "stereo" / "tracks_3d.pkl", 0, set(self.b1_frs))
        self.df_b1["group_id"] = self.b1_meta.group_id.to_numpy()[self.df_b1.track_id - 100000]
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
        with pkl_path.open("rb") as stream:
            tracks = pickle.load(stream)
        rows = []
        for tid, tr in enumerate(tracks):
            if len(tr) < 30:
                continue
            gfr = tr[:, 0].astype(int) + raw_offset
            xyz = tr[:, 1:4].astype(np.float64)
            eta = (xyz - self.c0) @ self.n0
            # Offline reference target for cross-block evaluation. The cross-block
            # score measures track-centered dynamics, not instantaneous absolute height.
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

    def raw_track_lookup(self, blocks=(1,)):
        """Original camera coordinates. Identities are local to each block."""
        lookup = {}
        for bid in blocks:
            if bid == 1:
                offset, meta, raw = 0, self.b1_meta, self.b1_raw2d
            else:
                name, offset = {2: ("block_101537_103268", 1536), 3: ("block_103269_105000", 3268)}[bid]
                stereo = self.fl_data / "recognition" / "full_stereo" / name
                raw = {}
                with (stereo / "tracks_3d.pkl").open("rb") as stream:
                    meta = load_forliu_identities(stereo, pickle.load(stream), raw_out=raw)
            for side, col in (("L", "left"), ("R", "right")):
                points = raw[col]
                for tid, tid_2d in meta[f"{col}_id"].items():
                    for frame, uv in points[tid_2d].items():
                        key = (bid * 100000 + tid, int(frame) + offset)
                        lookup.setdefault(key, {})[side] = uv
        return lookup

    def sparse_splits(self, seed: int, fractions=(0.05, 0.10, 0.25, 1.0), *,
                      legacy_singletons: bool = False) -> list[ForLiuSparseSplit]:
        """B1 same-window experiment with independent geometry per retained track set.

        Eligibility uses raw camera observations and the fixed sample times, before
        plane fitting. Only available sampled points participate in fitting and
        per-track temporal centering. The entire training pool defines the
        scoring normal even when a run requests only one sparse fraction.
        Group draws precede the visibility and length checks to preserve the
        historical sampling pool. Singletons have no within-track variation.
        Keep them only when auditing the historical v4 archive.
        """
        fractions = tuple(fractions)
        if not fractions or any(not 0 < f <= 1 for f in fractions):
            raise ValueError("Sparse fractions must be in (0, 1].")
        samples = []
        for tid, tr in enumerate(self.b1_tracks_raw):
            if len(tr) < 30:
                continue
            obs = tr[np.isin(tr[:, 0], self.b1_frs), :4]
            if len(obs):
                samples.append(np.column_stack((np.full(len(obs), 100000 + tid), obs)))
        if not samples:
            raise ValueError("No eligible ForLiu B1 tracks at the sampled times.")
        raw = pd.DataFrame(np.vstack(samples), columns=["track_id", "frame", "x", "y", "z"])
        raw = raw.astype({"track_id": int, "frame": int})
        # Assign IDs before any geometry-dependent visibility filter.
        if hasattr(self, "fl_data") or hasattr(self, "b1_meta"):
            raw["group_id"] = self.b1_meta.group_id.to_numpy()[raw.track_id - 100000]
        else:
            # In-memory synthetic fixtures have no archive and one segment per marker.
            raw["group_id"] = raw.track_id
        gids = np.random.default_rng(seed).permutation(np.sort(raw.group_id.unique()))
        def in_view(uv):
            return ((uv[:, 0] >= 20) & (uv[:, 0] < self.w0 - 20)
                    & (uv[:, 1] >= 20) & (uv[:, 1] < self.h0 - 20))
        xyz_cols = ["x", "y", "z"]
        xyz = raw[xyz_cols].to_numpy()
        raw = raw.loc[in_view(self.project_left(xyz)) & in_view(self.project_right(xyz))].copy()
        minimum = 1 if legacy_singletons else 2
        raw = eligible_b1_rows(raw, minimum)
        # Keep original row indices throughout to align held-out samples between settings.
        mean_xyz = raw.groupby("track_id")[xyz_cols].transform("mean")
        raw[["dx", "dy", "dz"]] = raw[xyz_cols].to_numpy() - mean_xyz.to_numpy()
        n_test = int(0.25 * len(gids))
        test = raw[raw.group_id.isin(gids[:n_test])]
        pool = gids[n_test:]
        def fit_setting(frac):
            count = round(len(pool) * frac)
            train = raw[raw.group_id.isin(pool[:count])]
            try:
                anchors = train.groupby("track_id")[xyz_cols].mean().to_numpy()
                if len(anchors) < 3 or np.linalg.matrix_rank(anchors - anchors.mean(axis=0)) < 2:
                    raise ValueError("A spatial mean plane needs three non-collinear track locations.")
                center, normal = fit_mean_plane(train[xyz_cols].to_numpy())
            except ValueError as exc:
                raise ValueError(f"ForLiu seed {seed}, fraction {frac:g}, {count}/{len(pool)} "
                                 f"selected tracks, {len(train)} visible samples: {exc}") from exc
            return count, train, center, normal
        settings = {frac: fit_setting(frac) for frac in fractions}
        full_pool = settings[1.0] if 1.0 in settings else fit_setting(1.0)
        score_normal = full_pool[3]
        splits = []
        for frac in fractions:
            count, train, center, normal = settings[frac]
            e1, e2 = plane_tangent_basis(normal)
            def project_rows(rows):
                positions = rows[xyz_cols].to_numpy() - center
                offsets = rows[["dx", "dy", "dz"]].to_numpy()
                heights = positions @ normal
                feet = positions + center - np.outer(heights, normal)
                left, right = self.project_left(feet), self.project_right(feet)
                out = rows[["track_id", "group_id", "frame", "n_center"]].copy()
                out["eta_raw"] = heights
                out["eta_dyn"] = offsets @ normal
                out["u_mm"], out["v_mm"] = positions @ e1, positions @ e2
                out["u_L"], out["v_L"] = left.T
                out["u_R"], out["v_R"] = right.T
                out["score_truth"] = offsets @ score_normal
                # Tangential component comes only from mean-plane query coordinates.
                out["score_tangent"] = ((offsets @ e1) * (e1 @ score_normal)
                                        + (offsets @ e2) * (e2 @ score_normal))
                return out.loc[in_view(left) & in_view(right)]
            splits.append(ForLiuSparseSplit(seed, frac, len(pool), count, center, normal, e1, e2,
                                            project_rows(train), project_rows(test), score_normal, minimum))
        common = test.index
        for split in splits:
            common = common.intersection(split.test.index, sort=False)
        if common.empty:
            raise ValueError(f"No common visible ForLiu B1 test points for seed {seed}.")
        for split in splits:
            split.test = split.test.loc[common].reset_index(drop=True)
            split.train = split.train.reset_index(drop=True)
            if set(split.train.group_id) & set(split.test.group_id):
                raise ValueError(f"ForLiu group leakage for seed {seed}")
        return splits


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
        legacy_temporal_targets: bool = False,
    ) -> None:
        self.calib = np.load(calib_path)
        self.raw_r = raw_r
        self.pkl_path = Path(pkl_path).resolve()
        if not self.pkl_path.is_file():
            raise FileNotFoundError(f"SJTU trajectories missing at {self.pkl_path}. Supply the desired "
                                    "3D trajectory pickle with --sjtu-pkl.")
        self.train_frac = float(train_frac)
        self.rvec_r = cv2.Rodrigues(self.calib["R"])[0]
        self.tvec_r = self.calib["T"]

        from wave_modeling.run_real_pinn_honest import prepare_temporal_split
        from wave_modeling.run_real_pinn import file_sha256

        split_dict = prepare_temporal_split(str(pkl_path), train_frac=train_frac, min_len=20, verbose=False)
        self.pinn_tr_pts = split_dict["dedup_tr"]
        self.pinn_te_pts = split_dict["dedup_te_all" if legacy_temporal_targets else "dedup_te"]
        if not len(self.pinn_te_pts):
            raise ValueError("No test point with a training-period elevation reference")
        self.pinn_tr_series = split_dict["series_tr"]
        self.pinn_meta = {
            "f_split": float(split_dict["f_split"]),
            "n_fallback": int(split_dict["n_fallback"]),
            "temporal_counts": split_dict["temporal_counts"],
            "target": "legacy_pooled" if legacy_temporal_targets else "training_median_only",
        }

        self.c0 = split_dict["c0"]
        self.e1, self.e2, self.n0 = split_dict["vt"]
        self.f_split = int(np.floor(split_dict["f_split"]))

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
        cohort = self.df_test[["orig_idx", "frame", "u_mm", "v_mm", "eta_mm"]].to_numpy(dtype="<f8")
        self.provenance = {
            "trajectory_path": str(self.pkl_path),
            "trajectory_sha256": file_sha256(self.pkl_path),
            "temporal_target": self.pinn_meta["target"],
            "calibration_sha256": file_sha256(calib_path),
            "cohort_sha256": hashlib.sha256(cohort.tobytes()).hexdigest(),
            "N": len(self.df_test),
        }

    def verify_result_rows(self, rows: pd.DataFrame) -> None:
        for key in ("trajectory_sha256", "calibration_sha256", "cohort_sha256", "N", "temporal_target"):
            if key == "temporal_target" and self.provenance[key] == "legacy_pooled" and key not in rows:
                continue
            if rows.empty or key not in rows or not rows[key].eq(self.provenance[key]).all():
                raise BenchmarkInputError(f"SJTU result {key} missing or mismatched for {self.pkl_path}.")

    def verify_prediction_cache(self, cache, cache_path, checkpoint_path, height_sign=1):
        """Bind figure/control inputs to the evaluated trajectories, rows and model weights."""
        from wave_modeling.run_real_pinn import file_sha256
        checkpoint_hash = file_sha256(checkpoint_path)
        # Pre-split archives contain pooled targets; replay them only in the explicit legacy mode.
        target = cache["temporal_target"].item() if "temporal_target" in cache else "legacy_pooled"
        if target != self.provenance["temporal_target"]:
            raise BenchmarkInputError("SJTU temporal_target mismatch. Use --legacy-temporal-targets only for archived plots.")
        if "trajectory_sha256" in cache:
            for key in ("trajectory_sha256", "calibration_sha256", "cohort_sha256", "N"):
                if key not in cache or cache[key].item() != self.provenance[key]:
                    raise ValueError(f"SJTU prediction cache {key} mismatches the selected trajectories.")
            if "checkpoint_sha256" not in cache or cache["checkpoint_sha256"].item() != checkpoint_hash:
                raise ValueError("SJTU checkpoint does not match the prediction cache.")
        else:
            # The original, pre-signature export used the opposite height convention.
            # These exact archived files were replayed on the archived trajectory set.
            archived = (
                "603029249b408f0332db4753a9a9eb84ebfbcb5a73d6ebb43f1e16c6e5bdc195",
                "bca2887ef026f37d64d3f383a2ba328765cbf6b3d90666edc47e74b3a67e0982",
                "72c3711526c1f41d1405b0c4022eb2eac6d884ee0c1fa5b3880d17b88d94e493",
                "39dd3711121a1377e24a76aea31da060294a110d725cbc2d2ec64fd5cda1b8ec",
            )
            if (self.provenance["trajectory_sha256"], self.provenance["calibration_sha256"],
                    file_sha256(cache_path), checkpoint_hash) != archived:
                raise ValueError("Unsigned SJTU prediction cache has no verified pairing with these inputs. "
                                 "Regenerate it with --datasets sjtu --sjtu-pkl.")
        for col in ("frame", "u_mm", "v_mm"):
            np.testing.assert_array_equal(cache[col], self.df_test[col].to_numpy())
        np.testing.assert_allclose(height_sign * cache["y_te"], self.df_test.eta_mm.to_numpy(), atol=1e-5)
        return checkpoint_hash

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
