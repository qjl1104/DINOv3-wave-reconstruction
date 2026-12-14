"""Regression tests for short regular-wave clips and the common long-record path."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_c_block_bootstrap as bt
from diag_hovmoller_xcorr import compute_cross_spectral
from eval_short_windows import synthetic


class HarmonicWindowsTest(unittest.TestCase):
    def test_carrier_only_uses_resolved_pair_endpoints(self):
        t = np.arange(110) / 50.
        clean = [np.c_[0*t+x, 0*t+y, 40*np.cos(2*np.pi*(.79*t-(.5*x+np.sqrt(3)/2*y)/2500)), t]
                 for x in np.arange(3)*400 for y in np.arange(3)*400]
        for amplitude, offset, count in ((1., 0., 10), (40., 3., 1), (1., 0., 30)):
            junk = [np.c_[t*0+200+j, t*0+100, amplitude*np.cos(2*np.pi*.84*t+j), t+offset]
                    for j in range(count)]
            with self.subTest(amplitude=amplitude, offset=offset, count=count):
                r = compute_cross_spectral(clean + junk)
                self.assertTrue(r["ok"], r.get("reason"))
                self.assertEqual(len(r["pairs"]["I"]), 36)
                self.assertEqual(len(r["pk_bp"]), 9)
                self.assertAlmostEqual(r["amp_med"], 40., places=4)
                self.assertAlmostEqual(r["c_E"], 1975., places=3)
                self.assertAlmostEqual(r["f_L"], .79, places=6)

    def test_bootstrap_median_matches_explicit_integer_resampling(self):
        rng = np.random.default_rng(3)
        for n in (2, 3, 4, 9, 88):
            for _ in range(20):
                values = rng.normal(size=n)
                counts = rng.integers(0, 5, n)
                if counts.sum():
                    self.assertAlmostEqual(bt._weighted_median(values, counts),
                                           np.median(np.repeat(values, counts)))
        self.assertIsNone(bt._weighted_median(np.arange(2), np.zeros(2)))
        with self.assertRaises(ValueError):
            bt._weighted_median(np.arange(2), np.array([1, -1]))

    def test_continuous_carrier_across_fft_bin_changes(self):
        for n in (90, 100, 101, 110, 125, 167, 300, 400, 1000):
            for f, wavelength in ((.67, 3200.), (.8, 2500.), (1.04, 2300.)):
                with self.subTest(n=n, f=f):
                    result = compute_cross_spectral(synthetic(n, f, wavelength))
                    self.assertTrue(result["ok"], result.get("reason"))
                    self.assertEqual(result["frequency_method"], "harmonic_doppler")
                    self.assertAlmostEqual(result["f_L"], f, places=6)
                    self.assertAlmostEqual(result["c_E"], f*wavelength, delta=.001)

    def test_short_moving_markers_with_gaps_and_irregular_start(self):
        # This includes large constant offsets, orbit motion with a linear
        # drift, missing observations and distinct per-track start times.
        nvec = np.array([.8, .6])
        f, wavelength, speed = .825, 2450., 24.
        t = (np.arange(126) + 311) / 50.
        series = []
        for x in (0., 500., 1000.):
            for y in (0., 500., 1000.):
                origin = np.array([x, y])
                phase = 2*np.pi*(f*t - origin@nvec/wavelength)
                xy = origin + (speed*t + 37*np.sin(phase))[:, None]*nvec
                height = 37*np.cos(phase) + (x-y)/4
                keep = np.arange(len(t)) % 8 != len(series) % 8
                series.append(np.c_[xy, height, t][keep][len(series):])
        groups = np.arange(len(series))
        r = compute_cross_spectral(series, cluster_ids=groups)
        self.assertTrue(r["ok"], r.get("reason"))
        self.assertAlmostEqual(r["euler"]["U_drift"], speed, delta=1e-4)
        self.assertAlmostEqual(r["c_E"], wavelength*f + speed, delta=.001)
        self.assertIsNone(r["euler"]["f_E_hilbert"])
        speeds, frequencies = bt.bootstrap_segment_joint(
            r["tau_u_L"], r["f_L"], r["frags"], r["n"], r["pairs"],
            len(series), 100, 12, groups)
        self.assertGreater(len(speeds), 50)
        np.testing.assert_allclose(speeds, wavelength*f+speed, atol=.001)
        np.testing.assert_allclose(frequencies, f+speed/wavelength, atol=1e-6)
        deleted = bt.leave_one_cluster_out(r, groups)
        self.assertEqual(deleted["loco_valid"], len(series))
        self.assertAlmostEqual(deleted["loco_min"], wavelength*f+speed, delta=.001)
        self.assertAlmostEqual(deleted["loco_max"], wavelength*f+speed, delta=.001)

    def test_missing_frequency_does_not_use_nominal_wave(self):
        for samples in (synthetic(75, .67, 3200.), synthetic(110, 1.33, 2500.),
                        [s[::3] for s in synthetic(110, .8, 2500.)]):
            result = compute_cross_spectral(samples)
            self.assertFalse(result["ok"])
            self.assertNotIn("c_E", result)
            self.assertEqual(len(result["pk_bp"]), 0)

    def test_incompatible_frequency_groups_and_dependent_tracks(self):
        mixed = synthetic(110, .67, 3200.) + synthetic(110, 1.04, 2300.)
        result = compute_cross_spectral(mixed)
        self.assertFalse(result["ok"])
        self.assertIn("inconsistent", result["reason"])
        result = compute_cross_spectral(synthetic(110, .8, 2500.), cluster_ids=[0, 0, 1, 2])
        self.assertFalse(result["ok"])
        self.assertIn("four contributing", result["reason"])

    def test_sparse_missing_segment_does_not_create_phase_pairs(self):
        samples = synthetic(110, .8, 2500.)
        # A fifth segment spans 110 frames, with 40 genuine samples. The
        # phase estimate and bootstrap must both exclude this segment.
        samples.append(samples[0][np.linspace(0, 109, 40).astype(int)])
        result = compute_cross_spectral(samples)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["pairs"]["I"]), 6)
        self.assertEqual(result["euler"]["n_drift"], 4)
        self.assertEqual(result["n_span_ge100"], 5)
        self.assertEqual(result["n_obs_ge100"], 4)

    def test_report_both_radii_and_reject_noise_above_95_only(self):
        # Exploratory synchronous-noise example used during development.
        # Held-out seeds live in eval_phase_resolution.py.
        t = np.arange(110) / 50.
        rng = np.random.default_rng(89)
        series = []
        for x in (0., 500., 1000.):
            for y in (0., 500., 1000.):
                eta = 40*np.cos(2*np.pi*.79*t) + rng.normal(size=len(t))
                series.append(np.c_[np.full_like(t, x), np.full_like(t, y), eta, t])
        result = compute_cross_spectral(series)
        check = result["slowness_check"]
        self.assertTrue(check["resolved_95"])
        self.assertFalse(check["resolved_99"])
        self.assertFalse(result["ok"])
        self.assertNotIn("c_E", result)
        self.assertIn("99%", result["reason"])
        self.assertEqual(check["radius_s_mm"], check["radius_99_s_mm"])

    def test_real_110_frame_clip_when_snapshot_available(self):
        path = Path(__file__).parent / "real_run/review_20261209/trajectories_3d.pkl"
        if not path.is_file():
            self.skipTest("SJTU read-only snapshot is local only")
        raw, groups = bt.load_tracks_with_clusters(path)
        tracks = [np.asarray(s) for s in raw]
        clips = [s[(s[:, 0] >= 300) & (s[:, 0] < 410)] for s in tracks]
        r = bt.build_pairs_from_tracks(clips, cluster_ids=groups)
        self.assertTrue(r["ok"], r.get("reason"))
        self.assertAlmostEqual(r["c_E"], 1996.79, delta=.25)
        self.assertAlmostEqual(r["euler"]["f_E"], .78908, delta=.0002)
        self.assertEqual(r["slowness_unit"], "cluster")

    def test_inspector_checks_production_settings_and_control_inputs(self):
        import inspect_app as app

        uncached = app._bound_residuals.__wrapped__
        with (patch.object(app.rr, "production_match_hashes", return_value={"production": "yes"}) as production,
              patch.object(app.rr, "dy_input_hashes", return_value={"control": "yes"}) as control,
              patch.object(app.rr, "load_point_residuals", return_value=([], [])) as load):
            uncached("tracks", "L", "R", "C", (), ("detL", "detR"))
            production.assert_called_once_with("L", "R", "C", "detL", "detR")
            load.assert_called_with("tracks", source_hashes={"production": "yes"})
            uncached("other", "L", "R", "C", (), ())
            control.assert_called_once_with("L", "R", "C")
            load.assert_called_with("other", source_hashes={"control": "yes"})

    def test_unresolved_carrier_is_propagated_and_intervals_remain_95_percent(self):
        import diag_c_bias_budget
        import eval_time_deletion as deletion
        import run_real_pinn

        no_cycle = synthetic(75, .67, 3200.)
        self.assertIsNone(run_real_pinn.measure_direction(no_cycle))
        raw = [np.c_[np.rint(s[:, 3]*50), s[:, 0], s[:, 1], 3000+s[:, 2]] for s in no_cycle]
        with patch.object(deletion, "load_tracks_with_clusters", return_value=(raw, np.arange(4))):
            row = deletion.measure(("unused", None))
        self.assertNotIn("c_E_mm_s", row)
        self.assertNotEqual(row["status"], "ok")
        stats = bt.interval_summary(np.arange(1, 402), 401)
        self.assertEqual((stats["ci_lo"], stats["ci_hi"]), (11., 391.))
        with self.assertRaisesRegex(SystemExit, "2026-08-04"):
            diag_c_bias_budget.main()


if __name__ == "__main__":
    unittest.main()
