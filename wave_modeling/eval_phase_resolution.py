"""Paired propagation controls for the two slowness reference radii.

The original 0..99 seeds and 10000-series pilot informed the screen choice.
The 20000-series checks transfer using disjoint random seeds.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import diag_hovmoller_xcorr as phase
    from .run_real_pinn import file_sha256
else:
    import diag_hovmoller_xcorr as phase
    from run_real_pinn import file_sha256


def trial(args):
    case, seed = args
    rng = np.random.default_rng(seed)
    t = np.arange(case["frames"]) / phase.FPS
    speed = case["hz"] * case["wavelength_mm"]
    rows = [[], []]
    for x in 500.*np.arange(case["side"]):
        for y in 500.*np.arange(case["side"]):
            r = case["ar1"]
            noise = rng.normal(size=len(t))
            if r:
                for k in range(1, len(t)):
                    noise[k] = r*noise[k-1] + np.sqrt(1-r*r)*noise[k]
            keep = rng.random(len(t)) >= case["missing"] if case["missing"] else slice(None)
            for target, lag in zip(rows, (0., (.8*x+.6*y)/speed)):
                height = 40*np.cos(2*np.pi*case["hz"]*(t-lag)) + case["sigma_mm"]*noise
                target.append(np.c_[np.full_like(t, x), np.full_like(t, y), height, t][keep])
    verdicts = []
    for samples in rows:
        result = phase.compute_cross_spectral(samples)
        check = result.get("slowness_check")
        if check is None:
            verdicts.append((False, False))
            continue
        if result["ok"] != check["resolved_99"]:
            raise ValueError("Unexpected disagreement between the estimator and its resolution screen")
        verdicts.append((check["resolved_95"], check["resolved_99"]))
    return verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = file_sha256(phase.__file__)
    report = dict(phase_sha256=digest, script_sha256=file_sha256(__file__),
                  fps=phase.FPS, amplitude_mm=40., spacing_mm=500., direction=[.8, .6], cases=[])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for frames, hz, wl, side, sigma, ar1, missing, first in (
            (110, .79, 2500/.79, 3, 1., 0., 0., 0),
            (1000, .79, 2500/.79, 3, 1., 0., 0., 0),
            (110, .79, 2500/.79, 3, 1., 0., 0., 10000),
            (1000, .79, 2500/.79, 3, 1., 0., 0., 11000),
            (120, .67, 3200., 3, 2., .65, .15, 12000),
            (166, 1.04, 2350., 4, 3., .4, .25, 13000),
            (110, .84, 2600., 2, 2., .4, .05, 14000),
            (110, .79, 2500/.79, 3, 1., 0., 0., 20000),
            (1000, .79, 2500/.79, 3, 1., 0., 0., 21000),
            (120, .67, 3200., 3, 2., .65, .15, 22000),
            (166, 1.04, 2350., 4, 3., .4, .25, 23000),
            (110, .84, 2600., 2, 2., .4, .05, 24000),
        ):
            case = dict(frames=frames, hz=hz, wavelength_mm=wl, side=side, sigma_mm=sigma,
                        ar1=ar1, missing=missing, first_seed=first, trial_count=100,
                        held_out=first >= 20000)
            trials = list(pool.map(trial, ((case, seed) for seed in range(first, first+100)),
                                   chunksize=4))
            sync, travelling = np.asarray(trials).sum(axis=0)
            for i, label in enumerate(("95", "99")):
                case[label] = dict(false_positive=int(sync[i]), detected=int(travelling[i]))
            report["cases"].append(case)
            print(case, flush=True)
    if file_sha256(phase.__file__) != digest:
        raise ValueError("Phase module changed during the test")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
