"""Refit the B1 geometry, pixel and DINO baselines with at least two observations.

The same source groups and seed order as v4 are sampled. Only observed, nonzero
degrees of freedom in a track are eligible for training or testing. Rerun from
raw images, without a stored descriptor cache or any held-out visual targets.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .datasets import ForLiuAdapter
from .decoders import GaussianBlendFusion
from .eval_forliu_blind_sparse import (
    FRACTIONS, OFFSETS, SEEDS, CropDinoRunner, StreamingDinoExtractor,
    build_feat, extract_seed_crops_blind, fit_bg_from_cache, preload_forliu_b1,
)
from .fold_geometry import GeometryRidge, forliu_folds


def refit(setting, folds, pack, key, sides):
    """Run exactly the same two-frame ridge and anchor fusion as the full benchmark."""
    train, test = setting.train, setting.test
    y = train.eta_dyn.to_numpy(copy=True)
    info, predictions = {}, {}
    for kind, name in (("dino", "dino"), ("pixel", "pixel")):
        def features(split):
            return build_feat(pack, kind, "masked_delta", sides, ("L6", "L12"), True, (4,), split)
        decoder = GeometryRidge().fit(features(key + "_train"), y, folds, lambda f: features(f.key))
        predictions[name] = decoder.predict(features(key + "_test"))
        info[name] = decoder.info
    fusion = GaussianBlendFusion(sigma_mm=250.)
    for name in ("geometry", "anchor_dino", "anchor_pixel"):
        predictions[name] = np.full(len(test), np.nan)
    for fr, query in test.groupby("frame"):
        rows = query.index.to_numpy()
        has_anchor = train.frame.to_numpy() == fr
        if not has_anchor.any():
            continue
        xy = train.loc[has_anchor, ["u_mm", "v_mm"]].to_numpy()
        q = query[["u_mm", "v_mm"]].to_numpy()
        for method in ("dino", "pixel"):
            blended, geometry, _ = fusion.fuse_frame(xy, y[has_anchor], q, predictions[method][rows])
            predictions["anchor_" + method][rows] = blended
            predictions["geometry"][rows] = geometry
    return info, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose a fresh output directory")
    start = time.monotonic()
    ds = ForLiuAdapter(sparse_only=True)
    by_seed = {seed: ds.sparse_splits(seed, FRACTIONS) for seed in SEEDS}
    raw, masks = preload_forliu_b1(ds, [fr - off for fr in ds.b1_frs for off in OFFSETS[:2]])
    backgrounds = {side: fit_bg_from_cache(raw, masks, side, ds.b1_frs) for side in ds.sides}
    runner = CropDinoRunner(StreamingDinoExtractor(), layers=("L6", "L12"))
    records = []
    # Pool exact integer crop coordinates within each batch, including across seeds.
    for indices in ((0, 1, 2), (3,)):
        jobs, queries = {}, {}
        for seed, settings in by_seed.items():
            shared = set.intersection(*(set(s.train.frame) for s in settings))
            for i in indices:
                setting = settings[i]
                key = f"{seed}_{round(100*setting.fraction)}"
                folds = forliu_folds(ds, setting, key)
                queries.update({f.key: (f.rows, None) for f in folds})
                queries[key + "_train"] = (setting.train, None)
                queries[key + "_test"] = (setting.test, None)
                jobs[key] = setting, folds, shared
        print("Raw image extraction", indices, time.monotonic() - start, flush=True)
        pack = extract_seed_crops_blind(ds, raw, masks, backgrounds, queries, runner, paired_only=True)
        for key, (s, folds, shared) in jobs.items():
            models, pred = refit(s, folds, pack, key, ds.sides)
            keep = s.test.frame.isin(shared).to_numpy()
            obs = s.test[["track_id", "group_id", "frame", "n_center", "score_truth"]]
            data = {k: obs[k].to_numpy() for k in obs}
            metrics = {}
            for method, values in pred.items():
                data[method] = s.score_predictions(values)
                err = data[method][keep] - data["score_truth"][keep]
                metrics[method] = float(np.sqrt(np.mean(err**2)))
            np.savez_compressed(out / f"predictions_{key}.npz", supported=keep, **data)
            row = dict(seed=s.seed, fraction=s.fraction, **s.counts(), test=len(obs), common=int(keep.sum()),
                       train_groups=sorted(set(s.train.group_id)), test_groups=sorted(set(s.test.group_id)),
                       center=s.center.tolist(), normal=s.normal.tolist(), score_normal=s.score_normal.tolist(),
                       folds=[f.audit() for f in folds], models=models, common_rmse_mm=metrics)
            records.append(row)
            (out / f"fit_{key}.json").write_text(json.dumps(row, allow_nan=False, indent=2), encoding="utf8")
            print(key, time.monotonic() - start, metrics, flush=True)
        del pack
        gc.collect()
        if runner.ext.device.type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame([dict(seed=s["seed"], fraction=s["fraction"], n=s["common"], **s["common_rmse_mm"])
                  for s in records]).to_csv(out / "by_seed.csv", index=False)


if __name__ == "__main__":
    main()
