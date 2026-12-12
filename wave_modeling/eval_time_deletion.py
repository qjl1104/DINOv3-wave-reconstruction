"""Jointly refit the wave parameters after omitting one continuous interval in every track."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from .eval_c_block_bootstrap import build_pairs_from_tracks, load_tracks_with_clusters
    from .run_real_pinn import FPS, PKL, file_sha256, load_trajectories
else:
    from eval_c_block_bootstrap import build_pairs_from_tracks, load_tracks_with_clusters
    from run_real_pinn import FPS, PKL, file_sha256, load_trajectories


def omit_interval(tracks, first, last):
    """Keep original absolute frames and split at the removed interval, even for long tracks."""
    retained = []
    for track in tracks:
        for mask in (track[:, 0] < first, track[:, 0] > last):
            if mask.sum() >= 30:
                retained.append(track[mask])
    return retained


def measure(args):
    pkl, interval = args
    raw, labels = load_tracks_with_clusters(pkl)
    tracks, groups = [], []
    for i, track in enumerate(raw):
        if len(track) < 30:
            continue
        track = np.asarray(track, dtype=float)
        parts = [track] if interval is None else omit_interval([track], *interval)
        tracks.extend(parts)
        # Deleting a time interval must not create extra independent markers.
        groups.extend([i if labels is None else labels[i]] * len(parts))
    row = dict(omitted_frames=interval, n_segments=len(tracks), n_points=sum(map(len, tracks)))
    if not tracks:
        return dict(row, status="no_segments")
    result = build_pairs_from_tracks(tracks, cluster_ids=groups)
    row["slowness_unit"] = "source_segment" if labels is None else "particle_cluster"
    row["slowness_check"] = result.get("slowness_check")
    row["n_pairs"] = len(result["pairs"]["I"])
    if not result["ok"]:
        return dict(row, status=result["status"], reason=result.get("reason"))
    if not len(result["pk_bp"]) or not result["euler"]["n_drift"]:
        return dict(row, status="insufficient_frequency_observations")
    return dict(row, status="ok", c_E_mm_s=result["c_E"], f_E_hz=result["euler"]["f_E"],
                f_L_hz=result["f_L"], wavelength_mm=result["lam"],
                frequency_estimator="hilbert" if result["euler"]["n_hilbert"] else "doppler")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pkl", nargs="?", default=PKL)
    parser.add_argument("--periods", type=float, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    if args.periods <= 0 or args.workers < 1:
        parser.error("periods and workers must be positive")
    source_hash = file_sha256(args.pkl)
    ref = measure((args.pkl, None))
    if ref["status"] != "ok":
        parser.error(f"Full recording does not identify the reference wave: {ref}")
    tracks = load_trajectories(args.pkl, min_len=30)
    first = int(min(t[:, 0].min() for t in tracks))
    last = int(max(t[:, 0].max() for t in tracks))
    target = max(1, round(args.periods * FPS / ref["f_E_hz"]))
    if last - first + 1 <= target:
        parser.error("Recording must be longer than the omitted interval")
    starts = list(range(first, last - target + 2, target))
    if starts[-1] + target - 1 < last:
        starts.append(last - target + 1)
    jobs = [(args.pkl, [s, s + target - 1]) for s in starts]
    if args.workers == 1:
        rows = [measure(job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(measure, jobs))
    valid = [row["c_E_mm_s"] for row in rows if row["status"] == "ok"]
    if file_sha256(args.pkl) != source_hash:
        raise RuntimeError("Trajectory source changed during the deletion analysis")
    report = dict(method="synchronized interval deletion, within-record sensitivity",
                  pkl=str(args.pkl), trajectory_sha256=source_hash,
                  target_frames=target, full=ref, deletions=rows,
                  n_valid=len(valid), n_windows=len(rows),
                  speed_range_mm_s=[min(valid), max(valid)] if valid else None,
                  max_abs_change_mm_s=max(abs(c-ref["c_E_mm_s"]) for c in valid) if valid else None)
    body = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")
    print(body)


if __name__ == "__main__":
    main()
