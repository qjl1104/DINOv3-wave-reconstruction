"""Reproduce fixed-target holdouts, with spatial support and short-arc controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

from .field_support import (SUPPORT_MM, frame_trees, interpolation_support, payload_digest,
                            point_distances, support_scores)
from .pinn_v2 import PINNWaveV2
from .run_real_pinn import (FPS, PKL, checkpoint_basis, dedup_groups, file_sha256,
                            group_means, harmonic_offset, length_metrics, prepare_data_split)


def truncation_experiment(series, frequency, lengths=(20, 30, 40, 50, 62)):
    """Compare each estimated DC level with the full held-out segment median.

    Use non-overlapping windows of actual observations and retain gaps in time.
    Only tracks with at least four approximate periods supply a reference.
    The reference is internal and the windows are not independent replicates.
    """
    result = []
    for size in lengths:
        offsets = []
        tracks = 0
        for s in series:
            if len(s) < np.ceil(4 * FPS / frequency):
                continue
            s = s[np.argsort(s[:, 3])]
            tracks += 1
            ref = np.median(s[:, 2])
            for i in range(0, len(s) - size + 1, size):
                part = s[i:i+size]
                estimate, ok = harmonic_offset(part, frequency)
                offsets.append((np.median(part[:, 2])-ref, estimate-ref, not ok))
        if offsets:
            median, harmonic, fallback = np.array(offsets).T
            result.append(dict(observations=size, windows=len(offsets), tracks=tracks,
                               median_rmse_mm=float(np.sqrt(np.mean(median**2))),
                               harmonic_rmse_mm=float(np.sqrt(np.mean(harmonic**2))),
                               fallback=int(fallback.sum())))
    return result


def centered_prediction(series, prediction):
    """Secondary score in the same relative convention as the target.

    Compute predicted offsets from predictions only. Duplicate cells still
    count once, even where different tracks meet in a cell.
    """
    groups = dedup_groups(np.vstack(series))
    raw = prediction[groups]
    start = 0
    for track in series:
        part = raw[start:start+len(track)]
        part -= np.median(part)
        start += len(track)
    return group_means(raw[:, None], groups).ravel()


def evaluate(folder, trajectories=PKL):
    path = folder / "pinn_real.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    basis = checkpoint_basis(ck, trajectories)
    config = ck["training_config"]
    data = prepare_data_split(trajectories, **config["split"], split_mode=config["split_mode"],
                              basis=basis, verbose=False)
    if ck["split_info"] != data["split_info"] or ck["holdout_target"] != "segment_median":
        raise ValueError("Holdout identity or target convention changed")
    tr, te = data["dedup_tr"], data["dedup_te"]
    target_hash = hashlib.sha256(te.astype("<f8").tobytes()).hexdigest()
    for pts in (tr, te):
        pts[:, :2] = pts[:, :2] @ ck["rot"].T
    model = PINNWaveV2(ck["bounds"], **ck["arch"])
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    queries = te[:, [0, 1, 3]]
    with torch.no_grad():
        pred = torch.cat([model.predict(chunk) for chunk in
                          torch.tensor(queries, dtype=torch.float32).split(4096)]).numpy().ravel()
    series = data["series_te"]
    centered = centered_prediction(series, pred)
    distances = point_distances(frame_trees(tr, FPS), te, FPS)
    export = folder / "final_field.npz"
    with np.load(export, allow_pickle=False) as field:
        if (str(field["content_sha256"]) != payload_digest(field)
                or str(field["checkpoint_sha256"]) != file_sha256(path)
                or str(field["trajectory_sha256"]) != file_sha256(trajectories)):
            raise ValueError("Unpaired model and grid")
        axes = [field[k] for k in ("xi", "zeta", "t")]
        # Preserve the legacy all-query metric as an explicit extrapolation diagnostic.
        support = field["coverage_train_t"]
        inside, corners = interpolation_support(axes, support, queries)
        nearby = distances < SUPPORT_MM
        valid = nearby & corners
        interp = RegularGridInterpolator(axes, field["eta"], bounds_error=False, fill_value=None)
        strict = interp(queries[valid])
        grid = interp(queries)
        historical = field["coverage"]
        coverage = dict(radius_mm=SUPPORT_MM, training_fraction=float(support.mean()),
                        old_spatial_cells=int(historical.sum()),
                        unsupported_fraction_inside_old=float((~support[historical]).mean()),
                        outside_training_box=int((~inside).sum()),
                        nearby_outside_box=int((nearby & ~inside).sum()),
                        nearby_unsupported_node=int((nearby & inside & ~corners).sum()),
                        strict_points=int(valid.sum()))
    scores = {}
    scores["grid_supported"] = dict(
        n=len(strict), excluded=int((~valid).sum()),
        rmse_mm=float(np.sqrt(np.mean((strict-te[valid, 2])**2))) if len(strict) else None)
    for name, pred_y in (("direct", pred), ("grid_raw", grid), ("prediction_median_removed", centered)):
        err = pred_y - te[:, 2]
        scores[name] = dict(by_distance=support_scores(distances, err),
                            by_length=length_metrics(series, err))
    if abs(scores["direct"]["by_distance"]["all"]["rmse_mm"] - ck["rmse_test"]) > 0.001:
        raise ValueError("Could not reproduce checkpoint holdout score")
    return dict(split=ck["split_info"], training_debias=config["debias_mode"],
                trajectory_sha256=ck["trajectory_sha256"], target_sha256=target_hash,
                checkpoint_sha256=file_sha256(path), grid_sha256=file_sha256(export),
                test_label=ck["holdout_target"], training_frequency_hz=ck["train_f_l_hz"],
                training_adjustment=ck["debias_info"], c_mm_s=ck["c_rec"], r2=ck["r2_test"],
                coverage=coverage, scores=scores,
                truncation=truncation_experiment(series, ck["train_f_l_hz"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pkl", default=PKL, type=Path)
    args = parser.parse_args()
    records = {}
    for mode in ("cluster", "segment"):
        keys = [f"{mode}_{debias}" for debias in ("median", "harmonic")]
        for key in keys:
            result = evaluate(args.output_dir / key, args.pkl)
            if key != result["split"]["mode"] + "_" + result["training_debias"]:
                raise ValueError("Mislabeled checkpoint directory")
            records[key] = result
        if records[keys[0]]["target_sha256"] != records[keys[1]]["target_sha256"]:
            raise ValueError("Ablations must use identical test observations and labels")
    (args.output_dir / "pinn_holdouts.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
