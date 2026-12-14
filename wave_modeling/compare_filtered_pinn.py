"""Change only the SJTU training subset. Never remove a point from the original test.

The reference checkpoint fixes the training-only 3D coordinate basis, direction,
normalization box, cluster split and labels. Recompute each training offset.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from particle_processing.archive_pairs import load_pair
from . import run_real_pinn as run
from .eval_pinn_holdout import centered_prediction
from .pinn_v2 import PINNWaveV2, train_pinn


def subset_indices(before, after, ids, new_ids):
    if len(before) != len(after) or len(before) != len(ids) or not np.array_equal(ids, new_ids):
        raise ValueError("Changed stereo source identity or order")
    for a, b in zip(before, after):
        a, b = np.asarray(a), np.asarray(b)
        if not np.array_equal(a[np.isin(a[:, 0], b[:, 0])], b):
            raise ValueError("Changed original observations")
    return np.flatnonzero([len(t) >= run.SPLIT["min_len"] for t in before])


def pde_check(model, n=30000):
    """Physical units, uniform volume, relative to the RMS time acceleration."""
    model = model.cpu().double().eval()
    rng = torch.Generator().manual_seed(0)
    q = model.lo + (model.hi-model.lo)*torch.rand(n, 3, generator=rng, dtype=torch.double)
    sq = np.zeros(2)
    for part in q.split(1024):
        part.requires_grad_()
        y = model.predict(part)
        t1 = torch.autograd.grad(y.sum(), part, create_graph=True)[0][:, 2]
        tt = torch.autograd.grad(t1.sum(), part)[0][:, 2]
        residual = model.physics_residual(part).detach().ravel()*model.eta_scale
        sq += [float(residual.square().sum()), float(tt.square().sum())]
    return dict(points=n, relative_rms=float(np.sqrt(sq[0]/sq[1])) if sq[1] else None)


def score(model, test, series, rot):
    q = test[:, [0, 1, 3]].copy()
    q[:, :2] = q[:, :2] @ rot.T
    model.eval().cpu()
    with torch.no_grad():
        pred = torch.cat([model.predict(x) for x in torch.tensor(q, dtype=torch.float32).split(4096)]).numpy().ravel()
    err = pred - test[:, 2]
    return dict(c_mm_s=model.c.item(), rmse_mm=float(np.mean(err**2)**.5),
                length=run.length_metrics(series, err),
                centered_rmse_mm=float(np.mean((centered_prediction(series, pred)-test[:, 2])**2)**.5),
                pde=pde_check(model)), pred


def paired_interval(test, series, groups, pred0, pred1):
    """Fixed models, resampling held-out clusters only. Negative means lower error."""
    if len(groups) != len(series):
        raise ValueError("Cannot map the nonempty holdout segments to clusters")
    cells = run.dedup_groups(np.vstack(series))
    keys = np.unique(np.c_[cells, np.repeat(groups, list(map(len, series)))], axis=0)
    if not np.array_equal(keys[:, 0], np.arange(len(test))):
        raise ValueError("A deduplicated cell joins multiple test clusters")
    _, cluster = np.unique(keys[:, 1], return_inverse=True)
    count = np.bincount(cluster)
    if len(count) < 2:
        raise ValueError("At least two test clusters required")
    draws = np.random.default_rng(20261214).integers(len(count), size=(2000, len(count)))
    def rmse(pred):
        sse = np.bincount(cluster, weights=(test[:, 2]-pred)**2)
        return np.sqrt(sse[draws].sum(axis=1)/count[draws].sum(axis=1))
    diff = rmse(pred1)-rmse(pred0)
    return dict(test_clusters=len(count), replicates=len(diff),
                after_minus_before_mm=np.percentile(diff, [2.5, 97.5]).tolist())


def compare(before, after, checkpoint, folder, *, refit_direction=False):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use a new or empty output directory for each comparison")
    original, ids = load_pair(before, "_ids")
    cleaned, ids_new = load_pair(after, "_ids")
    eligible = subset_indices(original, cleaned, ids, ids_new)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    basis = run.checkpoint_basis(ck, before)
    config = run.training_config(split_mode="cluster")
    if ck["training_config"] != config:
        raise ValueError("Reference requires standard cluster holdout configuration")
    ref = run.prepare_data_split(before, **run.SPLIT, split_mode="cluster", basis=basis)
    _, tr, te, g, info = run.split_trajectories(before, **run.SPLIT, split_mode="cluster")
    if info != ck["split_info"] or info["shared_clusters"] or not np.array_equal(te, ref["te_idx"]):
        raise ValueError("Holdout changed")
    test, series = ref["dedup_te"], ref["series_te"]
    original_model = PINNWaveV2(ck["bounds"], **ck["arch"])
    original_model.load_state_dict(ck["model"])
    old, pred0 = score(original_model, test, series, ck["rot"])
    if abs(old["rmse_mm"] - ck["rmse_test"]) > .001:
        raise ValueError("Reference predictions changed")
    keep = tr[[len(cleaned[i]) >= run.SPLIT["min_len"] for i in eligible[tr]]]
    train = [np.asarray(cleaned[i], float) for i in eligible[keep]]
    d = run.prepare_training_tracks(train, basis=basis)
    groups = g[keep][d["kept_train"]]
    if len(np.intersect1d(groups, g[te])):
        raise ValueError("Contaminated holdout")
    rot = ck["rot"]
    if refit_direction:
        measured = run.measure_direction(d["series_tr"], cluster_ids=groups)
        if measured is None:
            raise ValueError("Unresolved direction after filtering")
        _, (nx, ny) = measured
        rot = np.array([[nx, ny], [-ny, nx]])
    train_pts = d["dedup_tr"]
    train_pts[:, :2] = train_pts[:, :2] @ rot.T
    bounds = ck["bounds"]
    torch.manual_seed(config["model_seed"])
    model = PINNWaveV2(bounds, c_init=config["c_init"], **config["arch"])
    train_pinn(model, torch.tensor(train_pts[:, [0, 1, 3]], dtype=torch.float32),
               torch.tensor(train_pts[:, 2:3], dtype=torch.float32), bounds,
               **config["train"], device=run.DEVICE)
    folder.mkdir(exist_ok=True, parents=True)
    target_hash = hashlib.sha256(test.astype("<f8").tobytes()).hexdigest()
    torch.save(dict(model=model.state_dict(), bounds=bounds, rot=rot, basis=basis,
                    config=config, target_sha256=target_hash,
                    reference_sha256=run.file_sha256(checkpoint), source_sha256=run.file_sha256(after),
                    training_indices=eligible[keep]), folder/"paired_train_only.pt")
    new, pred1 = score(model, test, series, rot)
    np.savez_compressed(folder/"paired_points.npz", test=test, before=pred0, after=pred1,
                        train_idx=eligible[keep], test_idx=eligible[te])
    return dict(original_split=info, test_points=len(test), target_sha256=target_hash,
                reference_checkpoint_sha256=run.file_sha256(checkpoint),
                paired_model_sha256=run.file_sha256(folder/"paired_train_only.pt"),
                paired_points_sha256=run.file_sha256(folder/"paired_points.npz"),
                paired_ci95=paired_interval(test, series, g[te], pred0, pred1),
                frozen_training_geometry=["pca", "bounds"] + ([] if refit_direction else ["rotation"]),
                baseline_sha256=run.file_sha256(before), filtered_sha256=run.file_sha256(after),
                baseline_training_points=len(ref["dedup_tr"]), filtered_training_points=len(train_pts),
                retained_training_clusters=len(np.unique(groups)), before=old, after=new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-direction", action="store_true")
    for arg in ("before", "after", "checkpoint", "output-dir"):
        parser.add_argument("--"+arg, required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.before, args.after, args.checkpoint, args.output_dir, refit_direction=args.refit_direction)
    output = json.dumps(result, indent=2, allow_nan=False)
    (args.output_dir/"paired.json").write_text(output+"\n", encoding="utf8")
    print(output)
