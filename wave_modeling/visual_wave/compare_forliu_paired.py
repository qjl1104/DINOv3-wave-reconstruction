"""Audit raw For Liu B1 identities, inputs and paired relative-height errors.

The new fit is scored on precisely the same normal as v4. Reprojection is
applied only to errors after prediction. All means are equal-weight over seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit_forliu_predictions import verify_raw_partitions
from .datasets import ForLiuAdapter
from .eval_forliu_blind_sparse import FRACTIONS, OFFSETS, SEEDS
from .features import DEFAULT_DINO_PATH

ARCHIVE = Path(__file__).resolve().parents[1] / "validation" / "20261212"
METHODS = {
    "geometry": "0_Delaunay (+NN out-hull)",
    "anchor_dino": "5b_GaussianBlend (Anchor+BlindDINO)",
    "anchor_pixel": "5a_GaussianBlend (Anchor+Pixel)",
    "dino": "4c_BlindDINO L6+12 (R=64, 2f)",
    "pixel": "3_Pixel_Delta (R=64, 2f)",
}


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
        return result.hexdigest()


def check_inputs(ds):
    """Ensure image pairs, weights, calibration and track identities match v4."""
    signatures = json.loads((ARCHIVE / "run_inputs_sha256.json").read_text("utf8"))["sha256"]
    files = {name: ds.fl_data / name for name in (
        "stereo/tracks_3d.pkl", "stereo/matched_segments.csv", "stereo/track_groups.csv",
        "calibration/forliu_1280x800.npz", "front/first_1536/clean_left.pkl",
        "front/first_1536/clean_right.pkl")}
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        files[f"weights/{name}"] = DEFAULT_DINO_PATH / name
    for side, base, prefix in (("L", ds.raw_l, "22505"), ("R", ds.raw_r, "19660")):
        for t in ds.b1_frs:
            for lag in OFFSETS[:2]:
                files[f"{side}/{t-lag}"] = base / f"{prefix}-{100001 + t - lag}.bmp"
    for name, path in files.items():
        if digest(path) != signatures[name]:
            raise ValueError(f"B1 reference input changed: {name}")
    return len(files)


def validate_predictions(pack, setting, shared):
    cols = ["frame", "track_id", "group_id", "score_truth"]
    if setting.min_observations == 2:
        cols.append("n_center")
    for col in cols:
        np.testing.assert_array_equal(pack[col], setting.test[col].to_numpy(), err_msg=col)
    np.testing.assert_array_equal(pack["supported"], setting.test.frame.isin(shared).to_numpy())


def centering_sensitivity(ds, full_pool, shared):
    """Offline label sensitivity to time subsampling, never an input to either estimator."""
    test = full_pool.test
    shifts = np.empty(len(test))
    for track_id, group in test.groupby("track_id"):
        tr = ds.b1_tracks_raw[track_id - 100000]
        loc = pd.Index(tr[:, 0]).get_indexer(group.frame)
        if (loc < 0).any():
            raise ValueError("Missing full-track time for held B1 observation")
        xyz = tr[:, 1:4].astype(float)
        ref = (xyz[loc] - xyz.mean(axis=0)) @ full_pool.score_normal
        shifts[group.index] = group.score_truth.to_numpy() - ref
    counts = test.n_center.to_numpy()
    for label, mask in (("singleton", counts == 1), ("2-3", (counts >= 2) & (counts <= 3)), ("4+", counts >= 4)):
        kept = mask & test.frame.isin(shared).to_numpy()
        yield dict(seed=full_pool.seed, stratum=label, points=int(kept.sum()),
                   tracks=int(test.loc[kept, "track_id"].nunique()),
                   center_shift_rms_mm=float(np.sqrt(np.mean(shifts[kept]**2))) if kept.any() else None)


def rmse(err):
    if not len(err) or not np.isfinite(err).all():
        raise ValueError("Missing paired B1 errors")
    return float(np.sqrt(np.mean(err**2)))


def paired_metrics(old, new, old_pred, new_pred, rerun):
    """Pair by physical keys, before selecting common-coverage or length strata."""
    keys = ["frame", "track_id", "group_id", "n_center"]
    def supported(s, p):
        df = s.test.loc[p["supported"], keys]
        return df.assign(index=df.index)
    a, b = supported(old, old_pred), supported(new, new_pred)
    join = a.merge(b, on=keys, suffixes=("_old", "_new"), validate="1:1")
    ia, ib = join["index_old"].to_numpy(), join["index_new"].to_numpy()
    if not len(ia) or (join.n_center < 2).any():
        raise ValueError("Empty or singleton B1 comparison")
    # score_predictions predicts along the local normal and adds the measured
    # tangential offset in the scoring frame. Consequently the scoring error is
    # the local prediction error times the dot product of the two normals.
    source = new.normal @ new.score_normal
    if abs(source) < .5:
        raise ValueError("The B1 scoring and local planes are too different")
    scale = (new.normal @ old.score_normal) / source
    for method, key in METHODS.items():
        old_err = old_pred[key] - old_pred["score_truth"]
        new_err = new_pred[method] - new_pred["score_truth"]
        b_score = rmse(new_err[new_pred["supported"]])
        np.testing.assert_allclose(b_score, rerun["common_rmse_mm"][method], rtol=1e-10)
        for group, idx in (("paired", join.n_center >= 2), ("2-3", join.n_center <= 3), ("4+", join.n_center >= 4)):
            mask = idx.to_numpy()
            before = rmse(old_err[ia[mask]])
            after = rmse(new_err[ib[mask]] * scale)
            yield dict(seed=new.seed, pct=round(100*new.fraction), method=method, stratum=group,
                       n=int(mask.sum()), old_mm=before, new_mm=after, delta_mm=after-before,
                       old_n=len(a), new_n=len(b), old_all_mm=rmse(old_err[old_pred["supported"]]),
                       new_all_mm=b_score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--paired-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a fresh output directory")
    old_hash = json.loads((ARCHIVE / "forliu_visibility_audit.json").read_text("utf8"))["source_sha256"]
    data = ForLiuAdapter(sparse_only=True)
    checked = check_inputs(data)
    archive = json.loads((ARCHIVE / "forliu_blind_sparse_meta.json").read_text("utf8"))
    outer = {(r["seed"], r["fraction"]): r for r in archive["swallow_audit"]}
    folds = {(r["seed"], r["fraction"]): r["folds"] for r in archive["fold_audit"]}
    rows, hashes, sensitivity, counts = [], {}, [], []
    for seed in SEEDS:
        original = data.sparse_splits(seed, FRACTIONS, legacy_singletons=True)
        refit = data.sparse_splits(seed, FRACTIONS)
        old_shared = set.intersection(*(set(s.train.frame) for s in original))
        new_shared = set.intersection(*(set(s.train.frame) for s in refit))
        sensitivity.extend(centering_sensitivity(data, original[-1], old_shared))
        for i, (old, new) in enumerate(zip(original, refit, strict=True)):
            key = f"{seed}_{round(100*new.fraction)}"
            before = args.reference_dir / f"forliu_blind_sparse_predictions_{key}.npz"
            after = args.paired_dir / f"predictions_{key}.npz"
            fit = args.paired_dir / f"fit_{key}.json"
            for f in (before, after, fit):
                hashes[f.name] = digest(f)
            if old_hash[before.name] != hashes[before.name]:
                raise ValueError("Unexpected archived B1 prediction file")
            rerun = json.loads(fit.read_text("utf8"))
            verify_raw_partitions(data, old, outer[seed, old.fraction], folds[seed, old.fraction], str(i))
            verify_raw_partitions(data, new, rerun, rerun["folds"], key)
            counts.append(dict(seed=seed, fraction=new.fraction, **new.counts(),
                               old_train_anchors=len(old.train), old_test=len(old.test), new_test=len(new.test)))
            with np.load(before, allow_pickle=False) as p, np.load(after, allow_pickle=False) as q:
                validate_predictions(p, old, old_shared)
                validate_predictions(q, new, new_shared)
                rows.extend(paired_metrics(old, new, dict(p), dict(q), rerun))
    scores = pd.DataFrame(rows)
    summary = scores.groupby(["pct", "method", "stratum"]).agg(
        n=("n", "sum"), seeds=("seed", "nunique"), old_mm=("old_mm", "mean"),
        new_mm=("new_mm", "mean"), delta_mm=("delta_mm", "mean"))
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "paired_by_seed.csv", index=False)
    summary.to_csv(out / "paired_summary.csv")
    pd.DataFrame(sensitivity).to_csv(out / "centering_sensitivity.csv", index=False)
    (out / "paired_audit.json").write_text(json.dumps(dict(
        checked_inputs=checked, checked_against="validation/20261212/run_inputs_sha256.json",
        files_sha256=hashes, folds_per_run=len(SEEDS)*len(FRACTIONS)*5, settings=counts,
        pairing="Shared supported frame/track/group keys with identical centering count. "
                "Both errors use the archived training-pool normal. New label cohorts exclude singletons.",
        centering="Difference of sampled and all-observation per-track means on v4 supported test points. "
                  "Offline sensitivity diagnostic only. Full tracks are not independent gauge truth.",
        scope="Three seeds of B1 relative heights with visible markers. Repeated points across seeds. "
              "No gauge reference, time extrapolation, wrong-time or pure-appearance test."
    ), indent=2), encoding="utf8")
    print(summary.to_string())


if __name__ == "__main__":
    main()
