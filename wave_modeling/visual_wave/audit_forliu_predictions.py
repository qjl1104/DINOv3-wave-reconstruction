"""Verify v4/v5 B1 predictions and compare methods on identical visibility strata.

Run with python -m wave_modeling.visual_wave.audit_forliu_predictions
--input-dir <finished run> --output-dir <new audit directory>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import ForLiuAdapter
from .fold_geometry import forliu_folds
from .eval_forliu_blind_sparse import (
    FRACTIONS, OFFSETS, R_BLIND, SEEDS, component_extent, preload_forliu_b1,
)


def classify(values, radius):
    """Any observed breach dominates missing data. All observations must pass for inside."""
    return np.where((values >= radius).any(axis=(1, 2)), "breach",
                    np.where(np.isfinite(values).all(axis=(1, 2)), "inside", "unknown"))


def visibility(ds, frame, lookup, masks):
    distances = np.full((len(frame), 3, 2), np.nan)
    extents = distances.copy()
    for axis, side in enumerate(ds.sides):
        centers = np.clip(np.rint(frame[[f"u_{side}", f"v_{side}"]].to_numpy()).astype(int),
                          0, [ds.w0-1, ds.h0-1])
        for i, (tid, fr) in enumerate(zip(frame.track_id, frame.frame)):
            for j, lag in enumerate(OFFSETS):
                uv = lookup.get((tid, fr-lag), {}).get(side)
                if uv is None or not np.isfinite(uv).all():
                    continue
                d = np.linalg.norm(uv - centers[i])
                distances[i, j, axis] = d
                extents[i, j, axis] = d if d >= R_BLIND else component_extent(
                    masks[side, fr-lag], centers[i], uv, R_BLIND)
    result = frame[["frame", "track_id", "group_id"]].copy()
    for n in (1, 2, 3):
        result[f"center_{n}f"] = classify(distances[:, :n], R_BLIND)
        result[f"connected_mask_{n}f"] = classify(extents[:, :n], R_BLIND)
    return result


def verify(pred, setting, shared, source):
    test = setting.test
    if test.duplicated(["frame", "track_id"]).any():
        raise ValueError("Duplicate test observations")
    for name in ("frame", "track_id", "group_id", "score_truth"):
        np.testing.assert_array_equal(pred[name], test[name].to_numpy(), err_msg=name)
    if "n_center" in pred:
        np.testing.assert_array_equal(pred["n_center"], test.n_center.to_numpy())
    np.testing.assert_array_equal(pred["supported"], test.frame.isin(shared).to_numpy())
    if len(source) != 11 or source.method.duplicated().any():
        raise ValueError("Incomplete B1 method table")
    for row in source.itertuples():
        actual = stats(pred[row.method], pred["score_truth"], pred["supported"])
        np.testing.assert_allclose(actual[0], row.Common_RMSE, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(actual[1], row.Common_R2, rtol=1e-9, atol=1e-10)
        if not row.method.startswith("0_"):
            wt = stats(pred["WT_" + row.method], pred["score_truth"], pred["supported"])
            np.testing.assert_allclose(wt[0], row.WT_RMSE, rtol=1e-9, atol=1e-10)


def stats(p, y, keep):
    if not keep.any():
        return np.nan, np.nan
    if not np.isfinite(p[keep]).all():
        raise ValueError("Missing prediction on the common cohort")
    err = p[keep] - y[keep]
    ss = np.sum((y[keep] - y[keep].mean()) ** 2)
    return float(np.sqrt(np.mean(err ** 2))), float(1 - np.sum(err ** 2) / ss) if ss > 0 else np.nan


def verify_raw_partitions(ds, setting, recorded, folds, prefix):
    """Recreate both levels from raw stereo identities, not from reported group counts."""
    if recorded["seed"] != setting.seed or recorded["fraction"] != setting.fraction:
        raise ValueError("Incorrect outer seed or fraction")
    for column, frame in (("train_groups", setting.train), ("test_groups", setting.test)):
        if sorted(frame.group_id.unique()) != sorted(recorded[column]):
            raise ValueError(f"Incorrect {column} for raw B1 partition")
    for name in ("center", "normal", "score_normal"):
        np.testing.assert_allclose(getattr(setting, name), recorded[name], atol=1e-10, rtol=0)
    for fold, actual in zip(forliu_folds(ds, setting, prefix), folds, strict=True):
        expected = fold.audit()
        for key in ("key", "train", "valid", "train_groups", "valid_groups"):
            if actual[key] != expected[key]:
                raise ValueError(f"Incorrect {key} for raw B1 fold {fold.key}")
        for key in ("center", "normal"):
            np.testing.assert_allclose(expected[key], actual[key], atol=1e-10, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    stem = args.input_dir / "forliu_blind_sparse"
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        parser.error("A new audit output directory is required.")
    manifest = {}

    def source(suffix):
        path = stem.with_name(stem.name + suffix)
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    meta = json.loads(source("_meta.json").read_text(encoding="utf8"))
    legacy = meta["version"] == "v4_fold_geometry"
    if (meta["version"] not in ("v4_fold_geometry", "v5_min_two") or meta["r_blind"] != R_BLIND
            or (not legacy and meta.get("min_center_observations") != 2)
            or meta["seeds"] != list(SEEDS) or meta["fractions"] != list(FRACTIONS)):
        raise ValueError("Expected a complete v4 or v5 B1 run")
    scores = pd.read_csv(source("_by_seed.csv"))
    audit = {(row["seed"], row["fraction"]): row for row in meta["swallow_audit"]}
    folds = {(r["seed"], r["fraction"]): r["folds"] for r in meta["fold_audit"]}
    expected = {(s, f) for s in SEEDS for f in FRACTIONS}
    if (set(audit) != expected or set(folds) != expected or len(meta["swallow_audit"]) != len(expected)
            or len(meta["fold_audit"]) != len(expected)):
        raise ValueError("Missing or duplicate B1 settings")
    ds = ForLiuAdapter(sparse_only=True)
    lookup = ds.raw_track_lookup()
    frames = sorted({fr-off for fr in ds.b1_frs for off in OFFSETS})
    raw, masks = preload_forliu_b1(ds, frames)
    del raw
    cohort_rows, metric_rows = [], []
    for seed in SEEDS:
        settings = ds.sparse_splits(seed, fractions=FRACTIONS, legacy_singletons=legacy)
        shared = set.intersection(*(set(s.train.frame.unique()) for s in settings))
        visible = [visibility(ds, s.test, lookup, masks) for s in settings]
        for frame in visible[1:]:
            pd.testing.assert_frame_equal(frame[["frame", "track_id", "group_id"]],
                                          visible[0][["frame", "track_id", "group_id"]])
        for i, (setting, frame) in enumerate(zip(settings, visible, strict=True)):
            pct = round(100*setting.fraction)
            recorded = audit[seed, setting.fraction]
            verify_raw_partitions(ds, setting, recorded, folds[seed, setting.fraction], str(i))
            source_rows = scores[(scores.seed == seed) & (scores.sparsity_pct == pct)]
            with np.load(source(f"_predictions_{seed}_{pct}.npz"), allow_pickle=False) as archive:
                pred = dict(archive)
            if not legacy and "n_center" not in pred:
                raise ValueError("Missing B1 observation counts")
            verify(pred, setting, shared, source_rows)
            frame["n_center"] = setting.test.n_center
            frame["supported"] = pred["supported"]
            frame["in_hull"] = pred["in_hull"]
            frame["seed"], frame["sparsity_pct"] = seed, pct
            for n, scope in enumerate(("lag0", "two_frames", "three_frames"), start=1):
                for name in ("center", "connected_mask"):
                    status = frame[f"{name}_{n}f"].to_numpy()
                    expected = recorded["test_audit"][scope][name]
                    if any(int((status == key).sum()) != expected[key] for key in ("inside", "breach", "unknown")):
                        raise ValueError(f"Visibility counts disagree for seed {seed}, {pct}%, {scope}, {name}")
                statuses = frame[f"connected_mask_{n}f"].to_numpy()
                common = np.logical_and.reduce([v[f"connected_mask_{n}f"].to_numpy() == "inside" for v in visible])
                frame[f"inside_all_densities_{n}f"] = common
                strata = {key: statuses == key for key in ("inside", "breach", "unknown")}
                strata["inside_all_densities"] = common
                counts = frame.n_center.to_numpy()
                strata.update({"one_to_three": counts <= 3, "four_plus": counts >= 4})
                for stratum, subset in strata.items():
                    keep = pred["supported"] & subset
                    for method in source_rows.method:
                        rmse, r2 = stats(pred[method], pred["score_truth"], keep)
                        wrmse, wr2 = (stats(pred["WT_" + method], pred["score_truth"], keep)
                                      if "WT_" + method in pred else (np.nan, np.nan))
                        metric_rows.append(dict(seed=seed, sparsity_pct=pct, audit_frames=n,
                                                stratum=stratum, method=method, n_all=int(subset.sum()),
                                                n_common=int(keep.sum()), groups=int(frame.loc[keep, "group_id"].nunique()),
                                                RMSE=rmse, R2=r2, WT_RMSE=wrmse, WT_R2=wr2))
            cohort_rows.append(frame)
        print(f"Verified seed {seed}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(cohort_rows).to_csv(out / "visibility.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / "metrics_by_seed.csv", index=False)
    summary = metrics.groupby(["sparsity_pct", "audit_frames", "stratum", "method"]).agg(
        n_seed_points=("n_common", "sum"), valid_seeds=("RMSE", "count"),
        RMSE=("RMSE", "mean"), R2=("R2", "mean"), WT_RMSE=("WT_RMSE", "mean"), WT_R2=("WT_R2", "mean"))
    summary.to_csv(out / "summary.csv")
    (out / "audit.json").write_text(json.dumps(dict(
        source_sha256=manifest,
        scope="Stereo connected masks at actual t then t-4 then t-8. Select the same audit_frames for comparisons.",
        status="Any center or component breach wins. Otherwise unknown if any observation is unresolved.",
        metrics="Anchor-supported points only. WT uses the same actual-time subset. Equal-weight means over valid seeds.",
        limitations="Centers and touching components cannot rule out glare, split masks, or unknown marker identity. "
                    "Same-window marker-conditioned interpolation, no independent wave-height reference."
    ), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
