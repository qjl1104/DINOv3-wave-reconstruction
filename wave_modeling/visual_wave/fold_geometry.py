"""Train-only geometry and ridge selection for visual-wave benchmark folds."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch

from .blind_hole_core import GroupCVRidgeDecoder, make_group_folds, map_sustech_clusters
from .datasets import eligible_b1_rows, fit_mean_plane, plane_tangent_basis
from .decoders import _standardize_fit, _standardize_apply, _solve_ridge_torch


@dataclass
class GeometryFold:
    key: str
    rows: pd.DataFrame
    train: np.ndarray
    valid: np.ndarray
    center: np.ndarray
    normal: np.ndarray
    held_tangents: np.ndarray | None = None

    def __post_init__(self):
        groups = self.rows.group_id.to_numpy()
        if self.train.sum() < 3 or not self.valid.any():
            raise ValueError("Empty or undersized geometry fold")
        if np.intersect1d(groups[self.train], groups[self.valid]).size:
            raise ValueError("Training and validation share a trajectory cluster")

    def audit(self):
        groups = self.rows.group_id.to_numpy()
        return dict(key=self.key, train=int(self.train.sum()), valid=int(self.valid.sum()),
                    train_groups=np.unique(groups[self.train]).tolist(),
                    valid_groups=np.unique(groups[self.valid]).tolist(),
                    center=self.center.tolist(), normal=self.normal.tolist())


def _project(ds, identity, xyz, offsets, fit_xyz, key, train, valid):
    center, normal = fit_mean_plane(fit_xyz)
    e1, e2 = plane_tangent_basis(normal)
    rows = identity.reset_index(drop=True).copy()
    pos = xyz - center
    rows["eta_raw"] = pos @ normal
    rows["eta_dyn"] = (pos if offsets is None else offsets) @ normal
    rows["u_mm"], rows["v_mm"] = pos @ e1, pos @ e2
    feet = xyz - np.outer(pos @ normal, normal)
    for side, project in (("L", ds.project_left), ("R", ds.project_right)):
        uv = project(feet)
        if not np.isfinite(uv).all():
            raise ValueError(f"{key} has nonfinite projections")
        rows[f"u_{side}"], rows[f"v_{side}"] = uv.T
    return GeometryFold(key, rows, train, valid, center, normal)


def forliu_folds(ds, setting=None, prefix="b1"):
    """Rebuild B1 folds from raw tracks, before any outer plane visibility filter.

    Sparse runs use sampled in-view observations for both centering and fitting.
    Cross-block runs use entire tracks for centering and all training observations
    for plane fitting. Shared B1 images are an unlabelled, same-window input.
    """
    samples = []
    group_ids = (ds.b1_meta.group_id.to_numpy() if hasattr(ds, "b1_meta")
                 else np.arange(len(ds.b1_tracks_raw)) + 100000)
    for tid, track in enumerate(ds.b1_tracks_raw):
        if len(track) < 30:
            continue
        obs = track[np.isin(track[:, 0], ds.b1_frs), :4]
        if len(obs):
            samples.append(np.column_stack((np.full(len(obs), tid + 100000), obs)))
    raw = pd.DataFrame(np.vstack(samples), columns=["track_id", "frame", "x", "y", "z"])
    raw = raw.astype({"track_id": int, "frame": int})
    raw["group_id"] = group_ids[raw.track_id - 100000]
    xyz_cols = ["x", "y", "z"]
    if setting is not None:
        ids = np.random.default_rng(setting.seed).permutation(np.sort(raw.group_id.unique()))
        pool = ids[int(0.25 * len(ids)):]
        selected = pool[:setting.selected_groups]
        if (len(pool) != setting.pool_size or not set(setting.train.group_id).issubset(selected)
                or not set(setting.test.group_id).issubset(ids[:len(ids) - len(pool)])):
            raise ValueError("Outer B1 groups do not match raw sampling identities")
        raw = raw.loc[raw.group_id.isin(selected)]
        xyz = raw[xyz_cols].to_numpy()
        keep = np.ones(len(raw), dtype=bool)
        for project in (ds.project_left, ds.project_right):
            u, v = project(xyz).T
            keep &= (20 <= u) & (u < ds.w0 - 20) & (20 <= v) & (v < ds.h0 - 20)
        raw = eligible_b1_rows(raw.loc[keep], setting.min_observations)
        if set(raw.group_id) != set(setting.train.group_id):
            raise ValueError("Inner and outer B1 training groups differ after visibility checks")
        means = raw.groupby("track_id")[xyz_cols].transform("mean").to_numpy()
    else:
        means = np.stack([t[:, 1:4].mean(axis=0) for t in ds.b1_tracks_raw])[raw.track_id - 100000]
    xyz = raw[xyz_cols].to_numpy()
    groups = raw.group_id.to_numpy()
    folds = []
    for j, (tr, va) in enumerate(make_group_folds(groups)):
        if setting is None:
            keep = ~np.isin(group_ids, groups[va])
            fit_xyz = np.vstack([t[:, 1:4] for t, use in zip(ds.b1_tracks_raw, keep) if use])
        else:
            anchors = raw.loc[tr].groupby("track_id")[xyz_cols].mean().to_numpy()
            if len(anchors) < 3 or np.linalg.matrix_rank(anchors - anchors.mean(axis=0)) < 2:
                raise ValueError("Inner B1 training geometry needs three non-collinear tracks")
            fit_xyz = xyz[tr]
        fold = _project(ds, raw[["track_id", "frame", "group_id"]], xyz, xyz - means,
                        fit_xyz, f"{prefix}_fold{j}", tr, va)
        # For OOF residuals only, map fold-local predictions onto the outer
        # anchor normal AFTER fitting. Never use the outer normal for tuning.
        if setting is not None:
            fold.held_tangents = (xyz - means)[va] - np.outer(fold.rows.eta_dyn[va], fold.normal)
        folds.append(fold)
    return folds


def sustech_fold(ds, key, raw2d):
    """Purged forward holdout. Fit the local plane on earlier, disjoint clusters."""
    if key == "tr16":
        raw = pd.read_csv(ds.base_dir / "use_cases" / "local_field" / "measured_stereo_points_16to20.csv")
    elif key == "tr14":
        raw = pd.read_csv(ds.base_dir / "size10" / "reliable_points.csv")
        t = (raw.frame + 937) / 50.
        raw = raw.loc[(t >= 14.10) & (t < 20.)]
    else:
        raise ValueError(key)
    raw = ds._keep_3f(raw.rename(columns={"segment_id": "seg_id"}))
    ids = raw[["seg_id", "frame"]].copy()
    if not ids.equals(getattr(ds, "df_" + key)[["seg_id", "frame"]].reset_index(drop=True)):
        raise ValueError("SUSTech validation rows and source identities differ")
    ids["group_id"] = groups = map_sustech_clusters(ids, raw2d)
    frames = ids.frame.to_numpy()
    unique = np.unique(frames)
    valid = frames > unique[int(.75 * len(unique))]
    if not valid.any():
        raise ValueError("Too few SUSTech frames for a forward holdout")
    train = (frames < frames[valid].min() - 2 * ds.dt_frames) & ~np.isin(groups, groups[valid])
    xyz = raw[["x_mm", "y_mm", "z_mm"]].to_numpy(dtype=float)
    if train.sum() < 3 or np.unique(groups[train]).size < 3:
        raise ValueError("Insufficient disjoint SUSTech training clusters")
    active = train | valid
    return _project(ds, ids[active], xyz[active], None, xyz[train], key + "_fold",
                    train[active], valid[active])


class GeometryRidge(GroupCVRidgeDecoder):
    """Select alpha on reprojected fold-local heights, then refit on the outer training set."""

    @torch.inference_mode()
    def fit(self, X, y, folds, features, *, oof_setting=None):
        scores = np.zeros(len(self.alphas))
        count = 0
        held = []
        for fold in folds:
            x = torch.as_tensor(features(fold), dtype=torch.float32, device=self.device)
            z = torch.as_tensor(fold.rows.eta_dyn.to_numpy(copy=True), dtype=torch.float32, device=self.device)
            if len(x) != len(z):
                raise ValueError("Feature and fold row counts differ")
            tr = torch.as_tensor(fold.train, device=self.device)
            va = torch.as_tensor(fold.valid, device=self.device)
            a, mu, sd, active = _standardize_fit(x[tr])
            b = _standardize_apply(x[va], mu, sd, active)
            mean = z[tr].mean()
            target = z[tr] - mean
            dual = a.shape[0] < a.shape[1]
            gram = a @ a.T if dual else a.T @ a
            rhs = target if dual else a.T @ target
            design = b @ a.T if dual else b
            for i, alpha in enumerate(self.alphas):
                matrix = gram.clone()
                matrix.diagonal().add_(alpha)
                pred = design @ torch.linalg.solve(matrix, rhs) + mean
                scores[i] += float(((pred - z[va]) ** 2).sum())
                # Predeclared alpha prevents even indirect tuning on a held anchor.
                if oof_setting is not None and alpha == 1000.:
                    out = fold.rows.loc[fold.valid, ["track_id", "frame"]].copy()
                    out["prediction"] = (fold.held_tangents + np.outer(pred.cpu().numpy(), fold.normal)) @ oof_setting.normal
                    held.append(out)
            count += int(fold.valid.sum())
        if not count or not np.isfinite(scores).all():
            raise ValueError("Missing or invalid fold validation errors")
        best = self.alphas[np.argmin(scores)]
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        if isinstance(y, np.ndarray) and not y.flags.writeable:
            y = y.copy()
        y = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        a, mu, sd, active = _standardize_fit(X)
        mean = y.mean()
        self._state = dict(w=_solve_ridge_torch(a, y - mean, best), mu=mu, sd_safe=sd,
                           active=active, ym=mean, alpha=best)
        self.info = dict(best_alpha=best, val_rmse=float(np.sqrt(scores.min() / count)),
                         validation_rows=count, folds=len(folds))
        if oof_setting is not None:
            keys = ["track_id", "frame"]
            joined = oof_setting.train[keys].merge(pd.concat(held), on=keys, how="left", validate="1:1")
            if not np.isfinite(joined.prediction).all():
                raise ValueError("Missing out-of-fold predictions for B1 anchor identities")
            self.oof = joined.prediction.to_numpy()
            self.info["oof_fixed_alpha"] = 1000.
        return self
