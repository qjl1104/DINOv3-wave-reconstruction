"""Test marked-scene SUSTech grids against stereo and mode controls.

Run with the same visual encoder source tree that exported the signed grid.
All fitting uses simultaneous images. Only the reference axis and nominal
control frequency use the earlier stereo training window. Test heights enter
only the final scores and the separately reported descriptive stereo fits.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d

from .dispersive import GRAVITY, fit_modes, grid_diagnostics, linear_limit, uniform_times, wavenumber
from .visual_wave.eval_blind_dense_wavefield import fit_training_plane_wave
from .visual_wave.eval_visual_physics_coupling import (
    SUSTech1123Adapter, build_or_load_cache, load_sustech_raw2d_and_clusters,
    map_sustech_clusters, paired_cluster_bootstrap, sha256_file,
)


def metrics(observed, predicted, groups=None):
    err = np.asarray(predicted, float)-np.asarray(observed, float)
    if not np.isfinite(err).all() or not err.size:
        raise ValueError("Invalid comparison")
    out = dict(n=err.size, bias_mm=float(err.mean()), rmse_mm=float(np.sqrt(np.mean(err**2))))
    if groups is not None:
        labels = np.unique(groups)
        out["clusters"] = len(labels)
        out["equal_cluster_rmse_mm"] = float(np.sqrt(np.mean([np.mean(err[groups == g]**2) for g in labels])))
    return out


def still_control(still, t):
    """A single offset fitted before a decorrelation gap spanning the longest lag."""
    fit = t <= 1.68
    check = t >= 2.16
    if not fit.any() or not check.any() or not np.isfinite(still).all():
        raise ValueError("Need independent earlier and later still-water samples")
    offset = float(still[fit].mean())
    later = still[check]
    return offset, dict(calibration_frames=int(fit.sum()), evaluation_frames=int(check.sum()),
                        offset_mm=offset, full_raw=metrics(0., still),
                        raw_later=metrics(0., later), corrected_later=metrics(0., later-offset))


def anchor_low_frequencies(t, signal, anchor):
    """Offline marked-scene fusion. Approximate DC from the zero-intercept model.

    The symmetric 1 s Gaussian largely excludes the >=0.5 Hz band. Apply
    separately in each recording, never between the still and wave windows.
    """
    dt = uniform_times(t)
    if (signal.shape != anchor.shape or len(t) != len(signal)
            or not np.isfinite(signal).all() or not np.isfinite(anchor).all()):
        raise ValueError("Misaligned visual control arrays")
    return signal + gaussian_filter1d(anchor-signal, 1./dt, axis=0, mode="reflect")


def aperture_control(xy, t, frequency, direction):
    """Check phase recovery on the actual aperture without a visual decoder."""
    if frequency is None:
        return dict(status="skipped_unresolved_frequency", recovered=None, nodes=len(xy), frames=len(t))
    k = float(wavenumber(frequency, np.inf))
    angle = 2*np.pi*frequency*(t[:, None]-t[0])
    phase = k*((xy-xy.mean(axis=0))@direction)
    clean = np.cos(angle-phase)
    result = grid_diagnostics(xy, t, clean)
    return dict(input_deep_speed_m_s=2*np.pi*frequency/k, recovered=result,
                nodes=len(xy), frames=len(t), extent_m=np.ptp(xy, axis=0).tolist())


def compare_grid(cache, tag, df, clusters, reference, depth_m, fields):
    xy = cache["xy_grid_mm"].astype(float)/1000
    t_all = cache["wave_t"]
    sel = (t_all >= 26.-1e-8) & (t_all <= 36.2+1e-8)
    t = t_all[sel]
    if tag == "r56_r88":
        y = anchor_low_frequencies(t, cache["r56_Z_wave"][sel].astype(float),
                                   cache["r88_Z_wave"][sel].astype(float))
        still = anchor_low_frequencies(cache["still_t"], cache["r56_Z_still"].astype(float),
                                       cache["r88_Z_still"].astype(float))
    else:
        y = cache[tag+"_Z_wave"][sel].astype(float)
        still = cache[tag+"_Z_still"].astype(float)
    offset, still_score = still_control(still, cache["still_t"])
    windows = {}
    for name, idx in (("full", slice(None)), ("first", slice(None, len(t)//2)),
                      ("second", slice(len(t)//2, None))):
        windows[name] = grid_diagnostics(xy, t[idx], y[idx])
    # Require all points inside the measured aperture. No clamping/extrapolation.
    q = df[["u_mm", "v_mm"]].to_numpy()/1000
    qt = df["t_s"].to_numpy()
    truth = df["eta_mm"].to_numpy()
    u, v = np.unique(xy[:, 0]), np.unique(xy[:, 1])
    ij = np.lexsort((xy[:, 0], xy[:, 1]))
    field = y[:, ij].reshape(len(t), len(v), len(u))
    raw = RegularGridInterpolator((t, v, u), field)(np.c_[qt, q[:, 1], q[:, 0]])
    predicted = dict(raw=raw, still_offset_only=raw-offset, zero=np.zeros_like(raw))
    direction = np.array([reference["dir_u"], reference["dir_v"]])
    # Keep the comparison speed independent of the test-window fitted gradient.
    c0 = GRAVITY/(2*np.pi*reference["f_hz"])
    modes = {}
    fields.update(grid_xy_m=xy, grid_t_s=t)
    for branch, speed in (("constant_speed", c0), ("airy", None)):
        for kind, directions in (("forward", direction[None]), ("both", np.stack([direction, -direction]))):
            model = fit_modes(xy, t, y, directions, depth_m=depth_m, fixed_c_m_s=speed)
            key = branch+"_"+kind
            predicted[key] = model.predict(q, qt)
            modes[key] = model.coefficients
            if key == "airy_both":
                # Save the conditional projection separately from the observed field.
                nodes = np.tile(xy, (len(t), 1))
                fields[tag+"_airy_both_grid_mm"] = model.predict(nodes, np.repeat(t, len(xy))).reshape(y.shape)
                fields.update(airy_vectors_rad_m=model.wavevectors, frequencies_hz=model.frequency_hz)
                k = np.linalg.norm(model.wavevectors, axis=2)
                w2 = (2*np.pi*model.frequency_hz[:, None])**2
                modal_error = float(np.max(np.abs(GRAVITY*k*np.tanh(k*depth_m)/w2 - 1)))
    fields[tag+"_grid_mm"] = y
    if tag == "r56_r88":
        # Symmetric filtering uses both sides, so there is no independent
        # temporal calibration split here. Only the full static control is valid.
        still_score = dict(full_raw=still_score["full_raw"])
        del predicted["still_offset_only"]
    return dict(still=still_score, windows=windows, f_bins_hz=model.frequency_hz.tolist(),
                imposed_airy_max_relative_error=modal_error,
                constant_speed_m_s=c0, marked_scene_only=True,
                scores={k: metrics(truth, pred, clusters) for k, pred in predicted.items()},
                inversion_allowed=False), predicted, modes


def stereo_sensitivity(df, groups):
    """Descriptive fits only. Half windows can observe different particles."""
    early = df.t_s.to_numpy() < 31.1
    common = np.intersect1d(groups[early], groups[~early])
    results = {}

    def fit(mask):
        free = fit_training_plane_wave(df[mask])
        return dict(n=int(mask.sum()), n_clusters=len(np.unique(groups[mask])),
                    apparent_m_s=free["c_m_s"], f_hz=free["f_hz"],
                    in_sample_rmse_mm=free["train_fit_rmse_mm"], inversion_allowed=False,
                    **linear_limit(free["f_hz"], free["c_m_s"]))

    for name, mask in (("full", np.ones(len(df), bool)), ("first", early), ("second", ~early)):
        result = fit(mask)
        if name != "full":
            # Keeping the same cluster IDs does not fix their positions.
            result["shared_clusters_only"] = fit(mask & np.isin(groups, common)) if len(common) >= 4 else None
            if result["n_clusters"] > 4:
                deletes = [fit(mask & (groups != g)) for g in np.unique(groups[mask])]
                speeds = [d["apparent_m_s"] for d in deletes]
                result["delete_one"] = dict(n=len(deletes), min_m_s=min(speeds), max_m_s=max(speeds),
                                             above_limit=sum(d["exceeds_limit"] for d in deletes))
        results[name] = result
    return results


def run(folder, output, depth_m):
    filename = folder/"visual_physics_grid_cache.npz"
    if not filename.is_file():
        raise FileNotFoundError("Build the signed R56/R88 cache before the read-only audit")
    ds = SUSTech1123Adapter()
    pack = load_sustech_raw2d_and_clusters(ds)
    cache = build_or_load_cache(ds, pack, folder)
    df = ds.df_primary
    groups = map_sustech_clusters(df, pack)
    if (len(np.intersect1d(groups, map_sustech_clusters(ds.df_tr14, pack)))
            or not np.array_equal(cache["test_cluster_id"], groups)
            or not np.array_equal(cache["test_frame"], df.frame)
            or not np.array_equal(cache["test_seg_id"], df.seg_id)
            or not np.allclose(cache["test_u_mm"], df.u_mm)
            or not np.allclose(cache["test_v_mm"], df.v_mm)):
        raise ValueError("Invalid test identity or shared training groups")
    ref = fit_training_plane_wave(ds.df_tr14)
    report = dict(grid_sha256=sha256_file(filename), grid_payload_sha256=str(cache["payload_sha256"]),
                  depth_assumption_m="deep_limit" if np.isinf(depth_m) else depth_m,
                  ridge=.01, frequency_band_hz=[.5, 2.5], training_reference=ref,
                  stereo_fits=stereo_sensitivity(df, groups), inversion_allowed=False)
    arrays = dict(frame=df.frame.to_numpy(), segment=df.seg_id.to_numpy(),
                  cluster=groups, eta_mm=df.eta_mm.to_numpy())
    for tag in ("r56", "r88", "r56_r88"):
        report[tag], predictions, modes = compare_grid(cache, tag, df, groups, ref, depth_m, arrays)
        arrays.update({tag+"_"+k: v for k, v in predictions.items()})
        arrays.update({tag+"_coeff_"+k: v for k, v in modes.items()})
    report["single_wave_control"] = aperture_control(
        arrays["grid_xy_m"], arrays["grid_t_s"], report["r56"]["windows"]["full"]["f_hz"],
        np.array([ref["dir_u"], ref["dir_v"]]))
    # A separate control must not inherit an FFT frequency from the observation.
    report["off_bin_control"] = aperture_control(
        arrays["grid_xy_m"], arrays["grid_t_s"], 1.5, np.array([ref["dir_u"], ref["dir_v"]]))
    report["exploratory_paired_rmse_reduction"] = {
        f"{control}_minus_{candidate}": paired_cluster_bootstrap(
            arrays["eta_mm"], arrays[candidate], arrays[control], groups)
        for control, candidate in (("r56_raw", "r56_r88_raw"),
                                   ("r56_constant_speed_both", "r56_airy_both"),
                                   ("r88_constant_speed_both", "r88_airy_both"))}
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"mode_predictions.npz", **arrays)
    report["predictions_sha256"] = sha256_file(output/"mode_predictions.npz")
    (output/"grid_diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--depth-m", required=True, type=float, help="Known depth in metres or inf for a deep-water control")
    args = parser.parse_args()
    result = run(args.grid_dir, args.output_dir, args.depth_m)
    print(json.dumps({tag: result[tag]["scores"] for tag in ("r56", "r88", "r56_r88")}, indent=2))
