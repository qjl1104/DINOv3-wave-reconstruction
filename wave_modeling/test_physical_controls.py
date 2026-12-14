import csv
import importlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .compare_filtered_pinn import paired_interval, subset_indices
from .dispersive import GRAVITY, fit_modes, grid_diagnostics, wavenumber
from .eval_dispersive_grid import anchor_low_frequencies, aperture_control, still_control
from .physics_checks import orbit
from .visual_wave.eval_blind_dense_wavefield import analyze_hovmoller_physics


class PhysicalControls(unittest.TestCase):
    def test_published_scores_reject_single_cell_corruption(self):
        verifier = importlib.import_module("wave_modeling.validation.20261214.verify")
        original = verifier.HERE
        with tempfile.TemporaryDirectory() as tmp, patch.object(verifier, "HERE", Path(tmp)):
            for suffix in ("*.json", "*.csv"):
                for source in original.glob(suffix):
                    shutil.copyfile(source, Path(tmp)/source.name)
            verifier.verify()
            for name, key in (("paired", "after"), ("paired_frozen", "before"),
                              ("grid_diagnostics", "r56")):
                path = Path(tmp)/(name+".json")
                report = verifier.load(name)
                row = report[key] if name.startswith("paired") else report[key]["scores"]["raw"]
                row["rmse_mm"] += .1
                path.write_text(json.dumps(report), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "rmse_mm|RMSE"):
                    verifier.verify()
                shutil.copyfile(original/path.name, path)
            for file in ("forliu_paired_summary.csv", "forliu_paired_by_seed.csv"):
                path = Path(tmp)/file
                rows = verifier.read_csv(path)
                next(r for r in rows if r["stratum"] == "paired")["new_mm"] = "0"
                with path.open("w", encoding="utf8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaisesRegex(ValueError, "For Liu"):
                    verifier.verify()
                shutil.copyfile(original/file, path)

    def setUp(self):
        self.t = np.arange(256)/25
        self.xy = np.array([(x, y) for x in np.arange(8)*.04 for y in np.arange(10)*.04])

    def test_non_bin_free_waves_and_out_of_band_controls(self):
        for f in (.5, 1., 1.37, 1.5, 1.9, 2.5, .48, 2.52):
            phase = 2*np.pi*f*(self.t[:, None]+26.) - wavenumber(f, np.inf)*self.xy[:, 0]
            h = 5.+3*np.cos(phase)
            r = grid_diagnostics(self.xy, self.t, h)
            with self.subTest(f=f):
                if .5 <= f <= 2.5:
                    self.assertAlmostEqual(r["f_hz"], f, places=6)
                    self.assertAlmostEqual(r["apparent_to_limit"], 1., places=6)
                    self.assertFalse(r["exceeds_limit"])
                    line = analyze_hovmoller_physics(h[:, ::10], self.xy[::10, 0], self.t)
                    self.assertFalse(line["exceeds_limit"])
                else:
                    self.assertEqual(r["status"], "unresolved_frequency")
                    self.assertIsNone(r["exceeds_limit"])
        no_wave = grid_diagnostics(self.xy, self.t, np.zeros_like(h))
        self.assertIsNone(no_wave["f_hz"])
        self.assertIsNone(no_wave["apparent_m_s"])
        self.assertFalse(no_wave["inversion_allowed"])

    def test_noise_and_distant_sidelobes_do_not_define_a_carrier(self):
        rng = np.random.default_rng(15)
        for y in (np.full((256, 80), -13.), rng.normal(size=(256, 80)),
                  np.cos(2*np.pi*4*self.t[:, None] - 7*self.xy[:, 0])):
            grid = grid_diagnostics(self.xy, self.t, y)
            transect = analyze_hovmoller_physics(y[:, ::10], self.xy[::10, 0], self.t)
            for result in (grid, transect):
                self.assertEqual(result["status"], "unresolved_frequency")
                self.assertIsNone(result["apparent_m_s"])
                self.assertIsNone(result["exceeds_limit"])
                self.assertFalse(result["inversion_allowed"])

    def test_airy_two_frequencies_both_directions_outside_grid(self):
        f = np.array([.9765625, 1.5625])
        axis = np.array([[.6, .8], [-.6, -.8]])
        for depth in [.25, np.inf]:
            k = wavenumber(f, depth)
            np.testing.assert_allclose(GRAVITY*k*np.tanh(k*depth), (2*np.pi*f)**2)
            def source(x, t):
                return np.cos(2*np.pi*t*f[0]-k[0]*(x @ axis[0])) + .7*np.sin(2*np.pi*t*f[1]-k[1]*(x @ axis[1]))
            z = source(self.xy, self.t[:, None])
            result = fit_modes(self.xy, self.t, z+50, axis, depth_m=depth, ridge=0)
            q = np.tile([[.2, .5]], (len(self.t), 1))
            np.testing.assert_allclose(result.predict(q, self.t), source(q, self.t), atol=1.e-9)
            wrong = fit_modes(self.xy, self.t, z, axis, depth_m=depth, ridge=0, fixed_c_m_s=1.5)
            self.assertGreater(np.std(wrong.predict(q, self.t)-source(q, self.t)), .1)
        with self.assertRaises(ValueError):
            wavenumber([1.], 0.)

    def test_apparent_phase_is_never_a_physical_inversion(self):
        f, t, xy = 1.5625, self.t, self.xy
        control = aperture_control(xy, t, f, np.array([.6, .8]))
        self.assertAlmostEqual(control["recovered"]["apparent_m_s"], control["input_deep_speed_m_s"], places=5)
        self.assertFalse(control["recovered"]["exceeds_limit"])
        for speed in (.75, 2.):
            h = np.cos(2*np.pi*f*(t[:, None]-xy[:, 0]/speed))
            result = grid_diagnostics(xy, t, h)
            self.assertAlmostEqual(result["apparent_m_s"], speed, places=3)
            self.assertEqual(result["exceeds_limit"], speed == 2.)
            self.assertFalse(result["inversion_allowed"])
        result = grid_diagnostics(xy, t, np.tile(np.sin(2*np.pi*f*t)[:, None], (1, len(xy))))
        self.assertIsNone(result["apparent_m_s"])
        line = analyze_hovmoller_physics(h[:, ::10], xy[::10, 0], t)
        self.assertTrue(line["exceeds_limit"])
        self.assertFalse(line["inversion_allowed"])
        with self.assertRaises(ValueError):
            grid_diagnostics(xy, np.delete(t, 10), np.delete(h, 10, axis=0))
        with self.assertRaises(ValueError):
            grid_diagnostics(xy[:-1], t, h[:, :-1])

    def test_ridge_cannot_resolve_unobserved_directions(self):
        xy = self.xy[self.xy[:, 1] == 0]
        z = np.ones((len(self.t), len(xy)))
        for unit in ([[1, 0], [1, 0]], [[.6, .8], [.6, -.8]]):
            with self.assertRaisesRegex(ValueError, "Unresolved directions"):
                fit_modes(xy, self.t, z, unit, depth_m=np.inf)

    def test_offset_control_and_fusion(self):
        t = np.arange(43)*.08+.4
        y = np.full((len(t), 4), -13.)
        y[t >= 2.16] += 2.
        off, s = still_control(y, t)
        self.assertAlmostEqual(off, -13.)
        self.assertAlmostEqual(s["corrected_later"]["bias_mm"], 2.)
        np.testing.assert_allclose(anchor_low_frequencies(t, y, y+13), y+13, atol=1e-10)
        with self.assertRaises(ValueError):
            anchor_low_frequencies(t, y, y[:-1])

    def test_circular_orbit_and_dependent_second_harmonic(self):
        t = np.arange(1000)/50
        f, k, a = .8, 2*np.pi/2500, 40.
        s = np.c_[a*np.sin(2*np.pi*f*t), t*0, a*np.cos(2*np.pi*f*t), t]
        r = orbit(s, np.array([1., 0.]), f, f, k)
        self.assertAlmostEqual(r["signed_phase_deg"], -90)
        self.assertAlmostEqual(r["amplitude_ratio"], 1)
        self.assertAlmostEqual(r["lagrangian_a2_mm"], 0.)
        self.assertAlmostEqual(r["euler_a2_mm"], r["first_order_control_a2_mm"])
        self.assertAlmostEqual(r["euler_a2_mm"], .5*k*a**2, delta=.05)
        s[:, 0] = 0
        with self.assertRaisesRegex(ValueError, "Undefined orbit"):
            orbit(s, np.array([1., 0.]), f, f, k)

    def test_paired_masks_and_cluster_interval(self):
        s = np.c_[np.arange(20), np.zeros((20, 3))]
        np.testing.assert_equal(subset_indices([s], [s[::2]], [(1, 2)], [(1, 2)]), [0])
        for changed, ids in [(s+1, [(1, 2)]), (s, [(2, 1)])]:
            with self.assertRaises(ValueError):
                subset_indices([s], [changed], [(1, 2)], ids)
        test = np.array([[0., 0, 0, 0], [0., 0, 0, 1.]])
        ci = paired_interval(test, [test[:1], test[1:]], [4, 5], np.ones(2), np.zeros(2))
        np.testing.assert_equal(ci["after_minus_before_mm"], [-1., -1.])
        with self.assertRaises(ValueError):
            paired_interval(test, [test[:1], test[:1]], [4, 5], np.ones(2), np.zeros(2))
