"""Independent diagnostics on unfiltered SJTU observations, in mm and seconds.

Use the same track judge for the coordinate frame, direction and frequencies.
The orbit and Eulerian second harmonic are dependent kinematic checks.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .eval_c_block_bootstrap import build_pairs_from_tracks, compute_cross_spectral, load_tracks_with_clusters
from .run_real_pinn import FPS, PKL, file_sha256, pca_plane_coords, prepare_training_tracks


def harmonic(phase, t, values, order=2):
    cols = [np.ones_like(phase), t-t.mean()]
    for i in range(1, order+1):
        cols.extend([np.cos(i*phase), np.sin(i*phase)])
    design = np.column_stack(cols)
    beta, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank < len(cols):
        raise ValueError("Unresolved harmonic design")
    return beta[2::2] - 1j*beta[3::2], beta


def orbit(s, n, fl, fe, k):
    t = s[:, 3]
    x, y, z = s[:, :2] @ n, s[:, :2] @ [-n[1], n[0]], s[:, 2]
    xyz = np.c_[x, y, z]
    lag = 2*np.pi*fl*t
    co, _ = harmonic(lag, t, xyz)
    ax, ay, az = co[0]
    if min(abs(ax), abs(az)) < 1e-8:
        raise ValueError("Undefined orbit phase for zero horizontal or vertical oscillation")
    (a1, a2), _ = harmonic(2*np.pi*fe*t-k*x, t, z)
    # Remove every higher harmonic in particle coordinates before transforming.
    _, b = harmonic(lag, t, xyz, order=1)
    xx, _, zz = (np.c_[np.ones(len(t)), t-t.mean(), np.cos(lag), np.sin(lag)] @ b).T
    (_, control), _ = harmonic(2*np.pi*fe*t-k*xx, t, zz)
    return dict(along_mm=abs(ax), transverse_mm=abs(ay), vertical_mm=abs(az),
                amplitude_ratio=abs(ax/az), signed_phase_deg=np.angle(ax/az, deg=True),
                lagrangian_a2_mm=abs(co[1, 2]), euler_a1_mm=abs(a1), euler_a2_mm=abs(a2),
                first_order_control_a2_mm=abs(control), drift_with_orbit_mm_s=b[1, 0])


def step_stats(tracks):
    delta = [np.linalg.norm(np.diff(t[:, 1:4], axis=0)[np.diff(t[:, 0]) == 1], axis=1)
             for t in tracks]
    steps = np.concatenate(delta) if delta else np.empty(0)
    return dict(steps=len(steps), over15=int((steps > 15).sum()), over30=int((steps > 30).sum()),
                max_mm=float(steps.max()) if len(steps) else None,
                affected=int(sum(np.any(d > 15) for d in delta)))


def check_sjtu(path, reference, *, legacy=False):
    raw, clusters = load_tracks_with_clusters(path)
    tracks = [np.asarray(s, float) for s in raw if len(s) >= 30]
    if clusters is None:
        raise ValueError("SJTU production audit requires the particle ID sidecar")
    if legacy:
        data = prepare_training_tracks(tracks)
        labels = clusters[[len(s) >= 30 for s in raw]][data["kept_train"]]
        cs = compute_cross_spectral(data["series_tr"], cluster_ids=labels, reference_20261209=True)
    else:
        cs = build_pairs_from_tracks(raw, cluster_ids=clusters)
    out = dict(trajectory_sha256=file_sha256(path), segments=len(tracks), observations=sum(map(len, tracks)),
               adjacent=step_stats(tracks), phase_status=cs["status"], estimator=cs["frequency_method"],
               contributing_pairs=len(cs["pairs"]["I"]), slowness_check=cs.get("slowness_check"))
    if not cs["ok"]:
        return dict(out, reason=cs.get("reason", cs["status"]))
    series = pca_plane_coords(tracks)[0]
    fe, fl, k = cs["euler"]["f_E"], cs["f_L"], cs["k"]
    rows = [orbit(s, cs["n"], fl, fe, k) for s in series if len(s) >= 200]
    out.update(long_segments=len(rows), f_l_hz=fl, f_e_hz=fe, c_mm_s=cs["c_E"],
               wavelength_mm=cs["lam"], phase_rms_ms=cs["res_rms_E_ms"],
               stokes_c_mm_s=cs["ref"]["c_stokes"], stokes_input_amplitude_mm=cs["amp_med"],
               drift_mm_s=cs["euler"]["U_drift"])
    if not rows:
        return out
    med = {key: float(np.median([r[key] for r in rows])) for key in rows[0]}
    gauge = reference["gauge_50s_stats"]["frequency_Hz"]
    amp = reference["theory_values"]["amplitude_mm"]
    out.update(median=med, gauge_frequency_hz=gauge, frequency_difference_hz=fe-gauge,
               expected_euler_a2_mm=0.5*k*med["euler_a1_mm"]**2,
               nominal_amplitude_mm=amp, ideal_drift_mm_s=2*np.pi*fe*k*amp**2,
               stokes_difference_mm_s=cs["c_E"]-cs["ref"]["c_stokes"],
               circular_phase_error_deg=abs(med["signed_phase_deg"]+90),
               transverse_fraction=med["transverse_mm"]/med["along_mm"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=Path(PKL))
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ref = Path(__file__).resolve().parents[1]/"data/reference/yan2021_gauge/yan2021_reference_values.json"
    reference = json.loads(ref.read_text(encoding="utf8"))
    results = dict(reference_sha256=file_sha256(ref), fps=FPS,
                   before=check_sjtu(args.before, reference, legacy=True),
                   estimator_only=check_sjtu(args.before, reference),
                   after=check_sjtu(args.after, reference))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(results, indent=2, allow_nan=False)
    (args.output_dir/"sjtu_physics.json").write_text(payload+"\n", encoding="utf8")
    print(payload)


if __name__ == "__main__":
    main()
