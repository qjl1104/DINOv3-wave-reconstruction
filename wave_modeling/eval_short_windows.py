"""Re-estimate each short clip from its own observations, plus synthetic controls.

For an A/B comparison run twice with the same input. Use --source-dir to
select the wave_modeling directory of a trusted reference checkout.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def synthetic(n, frequency, wavelength, fps=50.):
    """Four fixed gauges sample a travelling wave of known speed, in mm/s."""
    t = np.arange(n) / fps
    series = []
    for x, y in ((0, 0), (600, 0), (0, 600), (600, 600)):
        phase = 2*np.pi*(frequency*t - (.5*x + np.sqrt(3)/2*y)/wavelength)
        series.append(np.column_stack((np.full_like(t, x), np.full_like(t, y),
                                       40*np.cos(phase), t)))
    return series


def describe(result):
    row = dict(status=result["status"], reason=result.get("reason"),
               method=result.get("frequency_method", "legacy_fft"),
               slowness_check=result.get("slowness_check"),
               n_pairs=len(result["pairs"]["I"]), n_segments=len(result["frags"]))
    if result["ok"]:
        row.update(f_L_hz=result["f_L"], f_E_hz=result["euler"]["f_E"],
                   drift_mm_s=result["euler"]["U_drift"], speed_mm_s=result["c_E"],
                   wavelength_mm=result["lam"], residual_ms=result["res_rms_E_ms"])
    return row


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pkl", type=Path)
    parser.add_argument("--source-dir", type=Path, default=here)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sparse", action="store_true",
                        help="Also repeat the ten archived 1%% density experiments, from repository root")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output file")
    src = args.source_dir.resolve()
    sys.path.insert(0, str(here.parent))
    sys.path.insert(0, str(src))
    import eval_c_block_bootstrap as bt
    import diag_hovmoller_xcorr as phase
    from run_real_pinn import file_sha256
    modules = [Path(m.__file__).resolve() for m in (bt, phase)]
    if any(m.parent != src for m in modules):
        parser.error("Both spectral modules must exist in --source-dir")
    source = {m.name: file_sha256(m) for m in modules + [Path(__file__)]}

    def signatures(pkl):
        return dict(trajectory_sha256=file_sha256(pkl),
                    ids_sha256=file_sha256(bt.sidecar_path(pkl, "_ids")))

    hashes = signatures(args.pkl)
    raw, labels = bt.load_tracks_with_clusters(args.pkl)
    tracks = [np.asarray(tr, dtype=float) for tr in raw]
    real, controls, sparse = [], [], []
    for start, length in ((0, 100), (0, 110), (300, 110), (600, 110),
                          (300, 150), (600, 200), (0, 300)):
        clips = [s[(s[:, 0] >= start) & (s[:, 0] < start + length)] for s in tracks]
        result = bt.build_pairs_from_tracks(clips, cluster_ids=labels)
        real.append(dict(first=start, frames=length, **describe(result)))
        print(real[-1], flush=True)
    if signatures(args.pkl) != hashes:
        raise ValueError("Trajectory files changed during evaluation")
    for n in (75, 90, 100, 101, 110, 125, 150, 167, 200, 300, 399, 400, 500, 1000):
        for f, wavelength in ((.8, 2500.), (.67, 3200.), (1.04, 2300.)):
            result = phase.compute_cross_spectral(synthetic(n, f, wavelength, phase.FPS))
            controls.append(dict(frames=n, true_hz=f, true_mm_s=f*wavelength, **describe(result)))
    if args.sparse:
        paths = json.loads((here / "validation/20261212/sparse_phase.json").read_text(encoding="utf8"))
        for item in paths:
            pkl = Path(item["source"].replace("\\", "/"))
            result = bt.build_pairs_full(pkl)
            row = dict(pkl=pkl.name, **signatures(pkl), **describe(result))
            if result["ok"]:
                groups = bt.particle_clusters(pkl, result["src_idx"])
                samples, _ = bt.bootstrap_segment_joint(
                    result["tau_u_L"], result["f_L"], result["frags"], result["n"],
                    result["pairs"], len(groups), bt.N_BOOT_SEG, bt.SEED_SEG, groups)
                row.update(bt.interval_summary(samples, bt.N_BOOT_SEG))
            sparse.append(row)
    if any(file_sha256(m) != source[m.name] for m in modules):
        raise ValueError("Spectral modules changed during evaluation")
    report = dict(pkl=args.pkl.name, **hashes, source_sha256=source,
                  real=real, synthetic=controls, sparse=sparse)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False, ensure_ascii=False)


if __name__ == "__main__":
    main()
