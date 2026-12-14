"""Verify measured-row provenance and report conditional 3D motion diagnostics.

Usage: python particle_processing/audit_stereo_selection.py baseline.pkl filtered.pkl
The gap and local midpoint diagnostics are internal consistency measures.
The selection itself constrains them. They do not measure absolute accuracy.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .archive_pairs import file_sha256, load_pair, sidecar_path
    from .rematch_rectified import load_point_residuals
    from .stereo_continuity import DY_LIMIT_PX, LINK_PAD_MM, STEP_MM, select_observations
else:
    from archive_pairs import file_sha256, load_pair, sidecar_path
    from rematch_rectified import load_point_residuals
    from stereo_continuity import DY_LIMIT_PX, LINK_PAD_MM, STEP_MM, select_observations


def summarize(tracks):
    steps, errors, gaps = [], [], []
    for track in tracks:
        dt = np.diff(track[:, 0])
        one = dt == 1
        ds = np.diff(track[:, 1:], axis=0)
        steps.extend(np.linalg.norm(ds[one], axis=1))
        # Predict the middle observation using only its two immediate neighbours.
        # Exclude all gaps and never use the predicted value as a measurement.
        errors.extend(np.linalg.norm(np.diff(ds, axis=0)[one[1:] & one[:-1]], axis=1) / 2)
        gaps.extend(dt[~one])
    steps = np.asarray(steps)
    frames = np.concatenate([t[:, 0] for t in tracks]) if tracks else np.empty(0)
    return dict(segments=len(tracks), points=len(frames), frames=len(np.unique(frames)),
                adjacent=len(steps), over15=int((steps > 15).sum()), over30=int((steps > 30).sum()),
                step_percentile_50_95_99_max_mm=np.percentile(steps, [50, 95, 99, 100]).tolist()
                if len(steps) else None, gaps=len(gaps), longest_missing_frames=int(max(gaps, default=1) - 1),
                midpoint_count=len(errors),
                midpoint_rms_mm=float(np.sqrt(np.mean(np.square(errors)))) if errors else None)


def verify_selection(source, selected):
    source, selected = Path(source), Path(selected)
    before, ids = load_pair(source, "_ids")
    after, selected_ids = load_pair(selected, "_ids")
    if ids != selected_ids or len(before) != len(after):
        raise ValueError("Segment order or reference IDs changed")
    load_point_residuals(selected)
    side = selected.with_name(selected.stem + "_dy.npz")
    with np.load(side, allow_pickle=False) as data:
        offsets = data["source_offsets"]
        keep, merged = data["source_keep"], data["source_suspect_merge"]
        dy, frame = data["source_dy_corrected_px"], data["source_frame"]
        if not np.array_equal(offsets, np.cumsum([0] + list(map(len, before)))):
            raise ValueError("Original segment lengths do not match selection masks")
        hashes = {k: str(data[k]) for k in data.files if k.endswith("_sha256")}
    for i, (track, result) in enumerate(zip(before, after)):
        r = slice(offsets[i], offsets[i + 1])
        if not np.array_equal(track[:, 0], frame[r]) or not np.array_equal(track[keep[r]], result):
            raise ValueError(f"Changed frame or coordinate at segment {i}")
        if not np.array_equal(select_observations(track, dy[r], merged[r]), keep[r]):
            raise ValueError(f"Cannot replay selection at segment {i}")
        delta = np.diff(result, axis=0)
        if np.any(np.linalg.norm(delta[:, 1:], axis=1) > STEP_MM * delta[:, 0] + LINK_PAD_MM + 1e-9):
            raise ValueError(f"Inconsistent selected links at segment {i}")
    rejected = int((~keep).sum())
    epi = int((abs(dy) > DY_LIMIT_PX).sum())
    return before, after, dict(
        source_sha256=file_sha256(source), selected_ids_sha256=file_sha256(sidecar_path(selected, "_ids")),
        selection_sidecar_sha256=file_sha256(side), fingerprints=hashes, original_segments=len(before),
        source_points=len(keep), retained=int(keep.sum()), rejected=rejected,
        rejected_epipolar=epi, rejected_path=rejected - epi, suspect_merge=int(merged.sum()),
        rejected_suspect_merge=int((merged & ~keep).sum()), empty_segments=sum(not len(t) for t in after))


def compare(source, selected):
    before, after, result = verify_selection(source, selected)
    result["diagnostics"] = "Selection-conditioned motion consistency, no external truth"
    result["selection_rule"] = dict(step_mm_per_frame=STEP_MM, link_padding_mm=LINK_PAD_MM,
                                    vertical_residual_limit_px=DY_LIMIT_PX)
    for n in (20, 30, 200):
        initial = [i for i, t in enumerate(before) if len(t) >= n]
        common = [i for i, t in enumerate(after) if len(t) >= n]
        result[f"minimum_{n}"] = dict(
            original=summarize([before[i] for i in initial]),
            common_before=summarize([before[i] for i in common]),
            common_after=summarize([after[i] for i in common]),
            after_on_original_ids=summarize([after[i] for i in initial]))
    return result


def gate_sensitivity(source, selected):
    """Vary the screen in memory. Every row uses the same estimator and raw IDs."""
    from unittest.mock import patch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wave_modeling"))
    from eval_c_block_bootstrap import build_pairs_from_tracks, clusters_from_ids
    from eval_short_windows import describe
    import diag_hovmoller_xcorr as phase

    selector = sys.modules[select_observations.__module__]
    tracks, _, audit = verify_selection(source, selected)
    ids = load_pair(source, "_ids")[1]
    groups = clusters_from_ids(ids, np.arange(len(ids)))
    with np.load(selected.with_name(selected.stem + "_dy.npz")) as data:
        split = data["source_offsets"][1:-1]
        dy, merged, retained = [np.split(data[key], split) for key in
                                ("source_dy_corrected_px", "source_suspect_merge", "source_keep")]
    rows = []
    for name, gate in (("unfiltered", None), ("dy_only", None), ("dy_path_no_merge", 6.),
                       ("full", 6.), ("stricter", 5.), ("looser", 7.), ("very_loose", 8.)):
        if name == "unfiltered":
            masks = [np.ones(len(t), bool) for t in tracks]
        elif name == "dy_only":
            masks = [abs(d) <= DY_LIMIT_PX for d in dy]
        else:
            with patch.multiple(selector, STEP_MM=gate, LINK_PAD_MM=gate):
                masks = [select_observations(t, d, np.zeros_like(m) if name == "dy_path_no_merge" else m)
                         for t, d, m in zip(tracks, dy, merged)]
        changed = sum(int(np.sum(m != base)) for m, base in zip(masks, retained))
        if name == "full" and changed:
            raise ValueError("Cannot reproduce default selection")
        cohort = [t[m] for t, m in zip(tracks, masks)]
        result = build_pairs_from_tracks(cohort, cluster_ids=groups)
        rows.append(dict(variant=name, step_mm=gate, padding_mm=gate, n_changed_vs_default=changed,
                         n_retained=sum(map(len, cohort)), **describe(result),
                         metrics_ge30=summarize([t for t in cohort if len(t) >= 30])))
    return dict(trajectory_sha256=audit["source_sha256"], audit_sha256=audit["selection_sidecar_sha256"],
                selector_sha256=file_sha256(selector.__file__), phase_sha256=file_sha256(phase.__file__), runs=rows)


def compare_sweeps(source, selected, window_reports):
    """Replay two 1% experiments, separating estimator and point selection changes.

    source is the original sparse_phase.json. selected contains segments/ and
    matched/ sweeps. window_reports are two eval_short_windows --sparse reports
    generated with the old and current estimators on the same original inputs.
    """
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "wave_modeling"))
    import eval_c_block_bootstrap as bt
    from eval_short_windows import describe
    import diag_hovmoller_xcorr as phase

    reports = [json.loads(f.read_text(encoding="utf8")) for f in window_reports]
    inputs = [{item["pkl"]: item for item in report["sparse"]} for report in reports]
    files = [Path(m.__file__) for m in (bt, phase)]
    hashes = {p.name: file_sha256(p) for p in files}
    if any(reports[1]["source_sha256"][name] != digest for name, digest in hashes.items()):
        raise ValueError("Rerun the current estimator on original sparse data first")
    results = []
    for entry in json.loads(source.read_text(encoding="utf8")):
        orig = root / entry["source"].replace("\\", "/")
        mode = "matched" if "thinparticle" in orig.name else "segments"
        dst = selected / mode / orig.name
        before, after, audit = verify_selection(orig, dst)
        legacy, current = (data[orig.name] for data in inputs)
        for record in (legacy, current):
            if (record["trajectory_sha256"] != audit["source_sha256"]
                    or record["ids_sha256"] != file_sha256(sidecar_path(orig, "_ids"))):
                raise ValueError(f"Unpaired reference report for {orig}")
        if (legacy["status"] != entry["status"] or
                (entry["speed"] is not None and abs(legacy["speed_mm_s"] - entry["speed"]) > .001)):
            raise ValueError(f"Archived result not reproduced for {orig}")
        cs = bt.build_pairs_full(dst)
        filtered = describe(cs)
        if cs["ok"]:
            groups = bt.particle_clusters(dst, cs["src_idx"])
            draws, _ = bt.bootstrap_segment_joint(
                cs["tau_u_L"], cs["f_L"], cs["frags"], cs["n"], cs["pairs"],
                len(groups), bt.N_BOOT_SEG, bt.SEED_SEG, groups)
            filtered.update(bt.interval_summary(draws, bt.N_BOOT_SEG))
        results.append(dict(mode=mode, pkl=orig.name, points_before=sum(map(len, before)),
                            points_after=sum(map(len, after)), selected_sha256=file_sha256(dst),
                            selection_sidecar_sha256=audit["selection_sidecar_sha256"],
                            legacy=legacy, estimator_only=current, filtered=filtered))
    if hashes != {p.name: file_sha256(p) for p in files}:
        raise ValueError("Estimator changed during replay")
    return dict(source_sha256=hashes, runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("selected", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sensitivity", action="store_true", help="Replay seven gate variants")
    mode.add_argument("--sparse", nargs=2, type=Path, metavar=("OLD", "CURRENT"),
                        help="Compare old/current short-window reports on archived sparse inputs "
                             "with the filtered sweeps. Pass sparse_phase.json and the sweep parent as paths.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.sparse:
        result = compare_sweeps(args.source, args.selected, args.sparse)
    elif args.sensitivity:
        result = gate_sensitivity(args.source, args.selected)
    else:
        result = compare(args.source, args.selected)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
