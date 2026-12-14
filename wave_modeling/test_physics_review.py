"""Regression tests for signed height, temporal deletions and low-density comparisons."""
import hashlib
import io
import json
import os
import pickle
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_recon_baselines import FixedHoldout, eval_delaunay
from eval_time_deletion import omit_interval
import run_real_pinn as rrp
from run_real_pinn import elevation_sign, pca_plane_coords, prepare_split_tracks


class PhysicsReviewTests(unittest.TestCase):
    def test_temporal_score_uses_observation_mean_and_population_variance(self):
        from wave_modeling.run_real_pinn_honest import prediction_score

        score = prediction_score([5., 5.], [0., 10.])
        self.assertEqual(score["r2"], 0.)
        self.assertEqual(score["rmse"], 5.)
        self.assertIsNone(score["corr"])
        self.assertIsNone(prediction_score([], [])["rmse"])
        self.assertIsNone(prediction_score([1.], [1.])["r2"])
        with self.assertRaises(ValueError):
            prediction_score([np.nan, 1.], [1., 2.])

    def test_temporal_primary_score_has_no_test_centered_cells(self):
        from wave_modeling.run_real_pinn_honest import prepare_temporal_split
        t = np.arange(100)
        def track(x, y):
            return np.c_[t, 0*t+x, 0*t+y, 3000.+10*np.sin(2*np.pi*t/20)]
        base = [track(x, y) for x in (-200., 200.) for y in (-300., 300.)]
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "tracks.pkl"
            def evaluate(rows):
                p.write_bytes(pickle.dumps(rows))
                return prepare_temporal_split(p, verbose=False)
            clean = evaluate(base)
            extra = track(900., 100.)[-20:]
            extra[:, 3] += 7.
            r = evaluate(base + [extra])
            for key in ("dedup_tr", "dedup_te"):
                np.testing.assert_array_equal(r[key], clean[key])
            self.assertEqual(r["n_fallback"], 1)
            self.assertEqual(len(r["dedup_te_relative"]), 20)
            self.assertEqual(len(r["dedup_te_all"]), 100)
            np.testing.assert_array_equal(r["dedup_te_all"][r["target_group"] == "training_median"], r["dedup_te"])
            np.testing.assert_array_equal(r["dedup_te_all"][r["target_group"] == "posthoc_relative"],
                                          r["dedup_te_relative"])
            # Shared dedup cells must not inherit a post-hoc target.
            mixed = evaluate(base + [base[0][-20:].copy()])
            self.assertEqual(len(mixed["dedup_te"]), 60)
            self.assertEqual(mixed["temporal_counts"]["mixed_cells"], 20)
            np.testing.assert_array_equal(mixed["dedup_te_all"][mixed["target_group"] == "mixed"],
                                          mixed["dedup_te_mixed"])
            # A training-only track completely removed by MAD has no test baseline.
            bad = base[0][:20].copy()
            bad[:, 3] += 1000
            self.assertEqual(evaluate(base + [bad])["n_fallback"], 0)

    def test_sustech_harmonic_rerun_isolated_and_source_bound(self):
        import fit_sustech_wave_field as field

        with TemporaryDirectory() as tmp:
            points = Path(tmp, "input.csv")
            points.write_bytes(b"original")
            output = Path(tmp, "field").resolve()
            output.mkdir()
            old = output / "sustech_pinn.pt"
            old.write_bytes(b"old")

            def mock_fit(raw, stage, epochs):
                self.assertEqual(epochs, 0)
                (stage / "heldout_predictions.csv").write_bytes(raw)
                return {"points_sha256": hashlib.sha256(raw).hexdigest()}

            with patch.object(field, "fit_field", mock_fit), patch.object(
                    sys, "argv", ["fit", "--points", str(points), "--epochs", "0"]):
                published = field.main()
            self.assertEqual(published.parent, output.resolve())
            self.assertEqual(old.read_bytes(), b"old")
            self.assertFalse((published / old.name).exists())
            info = json.loads((published / "field_results.json").read_text("utf8"))
            self.assertEqual(info["artifacts_sha256"], {"heldout_predictions.csv": info["points_sha256"]})

            def changed(raw, stage, epochs):
                points.write_bytes(b"different")
                return mock_fit(raw, stage, epochs)

            with patch.object(field, "fit_field", changed), self.assertRaisesRegex(ValueError, "Points changed"):
                field.run_field(points, output, 0)
            self.assertEqual(set(output.iterdir()), {old, published})


    def test_inspector_reloads_replaced_files_with_original_mtime(self):
        import inspect_app as app

        def replace_preserving_mtime(path, data):
            old = path.stat()
            self.assertEqual(len(data), old.st_size)
            replacement = path.with_suffix(".new")
            replacement.write_bytes(data)
            os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
            replacement.replace(path)
            self.assertEqual(path.stat().st_mtime_ns, old.st_mtime_ns)

        with TemporaryDirectory() as tmp:
            field, ck, traj = (Path(tmp, name) for name in ("field.npz", "model.pt", "traj.pkl"))
            ck.write_bytes(b"model-a")
            traj.write_bytes(pickle.dumps([1]))
            hashes = dict(checkpoint_sha256=rrp.file_sha256(ck), trajectory_sha256=rrp.file_sha256(traj))

            def field_bytes(value):
                buf = io.BytesIO()
                np.savez(buf, eta_positive="toward_camera", eta=value, **hashes)
                return buf.getvalue()

            field.write_bytes(field_bytes(1.0))
            with patch.multiple(app, FIELD_NPZ=field, PINN_PT=ck, TRAJ3D=traj):
                self.assertEqual(app.load_traj3d(), [1])
                self.assertEqual(app.load_field()["eta"], 1.0)
                with patch.object(app, "file_sha256") as digest:
                    self.assertEqual(app.load_field()["eta"], 1.0)
                    digest.assert_not_called()
                replace_preserving_mtime(field, field_bytes(2.0))
                self.assertEqual(app.load_field()["eta"], 2.0)
                replace_preserving_mtime(ck, b"model-b")
                with self.assertRaisesRegex(ValueError, "model.pt"):
                    app.load_field()
                # A signed field can also be inspected without its optional inputs.
                ck.unlink()
                self.assertEqual(app.load_field()["eta"], 2.0)
                replace_preserving_mtime(traj, pickle.dumps([2]))
                self.assertEqual(app.load_traj3d(), [2])
                with self.assertRaisesRegex(ValueError, "traj.pkl"):
                    app.load_field()
                traj.unlink()
                self.assertEqual(app.load_field()["eta"], 2.0)
                with self.assertRaises(FileNotFoundError):
                    app.load_traj3d()

    def test_legacy_archive_requires_whole_input_including_holdout(self):
        rng = np.random.default_rng(19)
        trajs = [np.column_stack([np.arange(30), rng.normal(size=(30, 3)) * [40, 15, 2] + [0, 0, 100]])
                 for _ in range(10)]
        tr_idx, te_idx = rrp.split_indices(len(trajs))
        fit = rrp.prepare_training_tracks([trajs[i] for i in tr_idx])
        ck = {"model": {"weight": torch.tensor([1.])}, "plane_centroid": fit["c0"],
              "pca_vt": fit["vt"], "bounds": rrp.compute_bounds(fit["dedup_tr"])}
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "tracks.pkl")
            path.write_bytes(pickle.dumps(trajs))
            # Capture the same weight key the archive reader would look up.
            with self.assertRaisesRegex(ValueError, "Unknown legacy"):
                rrp.checkpoint_basis(ck, path)
            key = hashlib.sha256(b"weight\0" + ck["model"]["weight"].numpy().tobytes()).hexdigest()
            manifest = Path(tmp, "legacy.json")
            manifest.write_text(json.dumps({"pre_holdout_trajectory_sha256": None,
                                            "trajectories_by_model_sha256": {key: rrp.file_sha256(path)}}))
            with patch.object(rrp, "_LEGACY_MANIFEST", manifest):
                rrp.checkpoint_basis(ck, path)
                for idx in te_idx:
                    trajs[idx][:, 0] += 20
                path.write_bytes(pickle.dumps(trajs))
                with self.assertRaisesRegex(ValueError, "holdout"):
                    rrp.checkpoint_basis(ck, path)

    def test_fixed_keys_labels_and_prediction_transfer(self):
        # The last point is an outlier in the reference frame. The first two
        # segments overlap at one frame/cell; both membership and median count.
        reference = {"c0": np.array([0., 0., 100.]), "vt": np.diag([1., 1., -1.]),
                     "n": np.array([0., 0., -1.]), "mad_center": 0., "mad_threshold": 15.}
        a = np.array([[0, 0, 0, 101], [1, 20, 0, 98], [2, 32, 1, 104], [3, 60, 0, 190.]], float)
        b = np.array([[0, 1, 1, 105], [1, 50, 0, 99], [2, 61, 0, 101]], float)
        test = [a, b]
        cohort = FixedHoldout(test, [8, 11], reference)
        old_series, *_ = pca_plane_coords(test, (reference["c0"], reference["vt"]))
        old_series, *_ = rrp._mad_filter(old_series, (0., 15.))
        old = rrp._dedup(rrp._debias(old_series))
        points, identity = cohort.queries(reference)
        np.testing.assert_allclose(points, old)
        self.assertEqual(len(points), 5)
        pred = np.array([4., 5., 0., -3., np.nan])
        np.testing.assert_allclose(identity(pred), pred)

        axes = np.array([[.8, 0, .6], [0, 1, 0], [.6, 0, -.8]])
        tilted = {"c0": np.array([10., 0., 104.]), "vt": axes, "n": axes[2]}
        local_points, transfer = cohort.queries(tilted)
        np.testing.assert_array_equal(local_points[:, 2], points[:, 2])
        changed = [s.copy() for s in test]
        changed[0][0, 3] += 4
        other = FixedHoldout(changed, [8, 11], reference)
        other_points, other_transfer = other.queries(tilted)
        np.testing.assert_array_equal(local_points[:, [0, 1, 3]], other_points[:, [0, 1, 3]])
        self.assertFalse(np.array_equal(local_points[:, 2], other_points[:, 2]))
        np.testing.assert_array_equal(transfer(pred), other_transfer(pred))
        # A tilted-plane correction retains variation in the model outputs.
        np.testing.assert_allclose(transfer(pred + 1), transfer(pred) + 1 / .8)
        # An exact native relative-height forecast on an oblique plane must
        # recover the measured relative height on the common reference vertical.
        single = FixedHoldout([a], [8], reference)
        q, convert = single.queries(tilted)
        native = (a[:3, 1:] - tilted["c0"]) @ tilted["n"]
        np.testing.assert_allclose(convert(native - np.median(native)), q[:, 2], atol=1e-12)

    def test_sparse_geometry_and_mad_depend_only_on_retained_train_tracks(self):
        rng = np.random.default_rng(3)
        xy = rng.normal(size=(200, 2)) * [50, 25]
        z = 1000 + rng.normal(size=len(xy))
        a = np.column_stack((np.arange(len(xy)), xy, z))
        b = a.copy()
        b[:, 3] += .08 * b[:, 1]
        sparse = prepare_split_tracks([a], [b])
        changed_test = prepare_split_tracks([a], [a])
        denser = prepare_split_tracks([a, b], [a])
        np.testing.assert_array_equal(sparse["vt"], changed_test["vt"])
        self.assertEqual(sparse["mad_threshold"], changed_test["mad_threshold"])
        self.assertLess(sparse["n"] @ denser["n"], .9999)

    def test_legacy_basis_keeps_model_coordinates(self):
        rng = np.random.default_rng(8)
        xyz = rng.normal(size=(50, 3)) * [20., 10., .4] + [0., 0., 500.]
        track = np.column_stack((np.arange(len(xyz)), xyz))
        up_series, center, _, up = pca_plane_coords([track])
        self.assertGreater(up[2] @ -center, 0)
        old = up.copy()
        old[2] *= -1
        old_series, _, _, recovered = pca_plane_coords([track], (center, old))
        np.testing.assert_array_equal(recovered, old)
        np.testing.assert_array_equal(old_series[0][:, :2], up_series[0][:, :2])
        np.testing.assert_allclose(old_series[0][:, 2] * elevation_sign(center, old[2]),
                                   up_series[0][:, 2])

    def test_deletion_splits_long_track_on_original_clock(self):
        frames = np.arange(100, 300)
        track = np.column_stack((frames, np.zeros((len(frames), 3))))
        segments = omit_interval([track], 160, 229)
        self.assertEqual(len(segments), 2)
        np.testing.assert_array_equal(segments[0][:, 0], np.arange(100, 160))
        np.testing.assert_array_equal(segments[1][:, 0], np.arange(230, 300))

    def test_same_frame_neighbour_with_one_two_collinear_and_zero_anchors(self):
        train = np.array([[0, 0, 10, 0], [0, 0, 20, .02], [2, 0, 30, .02],
                          [1, 0, 44, .04], [2, 0, 45, .04], [3, 0, 46, .04]])
        test = np.array([[0, 0, 10, 0], [1.9, 0, 30, .02],
                         [1, 0, 44, .04], [2, 0, 12, .06]])
        result, inside, anchored = eval_delaunay(train, test)
        self.assertFalse(inside.any())
        np.testing.assert_array_equal(anchored, [True, True, True, False])
        self.assertEqual(result["anchored"]["rmse"], 0)
        self.assertEqual(result["anchored"]["n"], 3)
        self.assertIsNone(result["all"])


class SpectralReviewTests(unittest.TestCase):
    def test_noisy_in_phase_grid_and_propagating_control(self):
        from diag_hovmoller_xcorr import compute_cross_spectral

        t = np.arange(1000) / 50
        for seed in range(3):
            rng = np.random.default_rng(seed)
            sync, travelling = [], []
            for x in (0., 500., 1000.):
                for y in (0., 500., 1000.):
                    noise = rng.normal(size=len(t))
                    for rows, lag in [(sync, 0.), (travelling, (.8*x+.6*y)/2500)]:
                        eta = 40*np.cos(2*np.pi*.79*(t-lag)) + noise
                        rows.append(np.c_[np.full_like(t, x), np.full_like(t, y), eta, t])
            null = compute_cross_spectral(sync)
            self.assertEqual(null["status"], "unidentifiable")
            self.assertNotIn("c_E", null)
            self.assertEqual(null["slowness_check"]["n_contributing_groups"], 9)
            self.assertFalse(null["slowness_check"]["resolved"])
            wave = compute_cross_spectral(travelling)
            self.assertTrue(wave["ok"])
            self.assertAlmostEqual(wave["c_E"], 2500, delta=10)
            np.testing.assert_allclose(wave["n"], [.8, .6], atol=.01)

    def test_slowness_jackknife_matches_direct_group_deletion(self):
        from diag_hovmoller_xcorr import fit_arrays, slowness_resolution

        rng = np.random.default_rng(7)
        groups = np.array([11, 12, 12, 13, 14, 15, 16, 17, 18])
        i, j = np.triu_indices(8, 1)  # last group does not contribute
        a = rng.normal(size=(8, 2))
        x, y = (a[j] - a[i]).T
        weights = rng.uniform(1., 3., len(i))
        tau = .2*x - .3*y + rng.normal(0, .01, len(i))
        c, _, residual = fit_arrays(tau, x, y, weights)
        p = dict(I=i, J=j, DU=x, DV=y, W=weights)
        check = slowness_resolution(p, residual, c, groups)
        deleted = []
        for group in np.unique(groups[:8]):
            keep = (groups[i] != group) & (groups[j] != group)
            speed, direction, _ = fit_arrays(tau[keep], x[keep], y[keep], weights[keep])
            deleted.append(direction/speed)
        self.assertEqual(check["n_contributing_groups"], len(deleted))
        centered = np.asarray(deleted) - np.mean(deleted, axis=0)
        covariance = centered.T @ centered * (len(deleted)-1)/len(deleted)
        self.assertAlmostEqual(check["jackknife_major_se_s_mm"],
                               np.sqrt(np.linalg.eigvalsh(covariance)[-1]), places=12)
        with self.assertRaisesRegex(ValueError, "four contributing"):
            slowness_resolution(p, residual, c, groups % 3)

    def test_one_marker_cannot_supply_the_only_transverse_constraint(self):
        result = self.wave([(0, 0), (500, 0), (1000, 0), (500, 500)])
        self.assertEqual(result["status"], "unidentifiable")
        self.assertIn("loses geometry", result["reason"])

    @staticmethod
    def wave(coords):
        from diag_hovmoller_xcorr import compute_cross_spectral

        t = np.arange(1000) / 50
        series = []
        for x, y in coords:
            tau = (.5 * x + np.sqrt(3) / 2 * y) / 2000
            eta = 40 * np.cos(2 * np.pi * .8 * (t - tau))
            series.append(np.column_stack([np.full_like(t, x), np.full_like(t, y), eta, t]))
        return compute_cross_spectral(series)

    def test_point_residuals_are_annotations_with_archive_and_frame_binding(self):
        from types import SimpleNamespace
        from particle_processing import rematch_rectified as rr

        left = [SimpleNamespace(points={4: (0, 20), 2: (0, 1), 1: (0, 5)})]
        right = [SimpleNamespace(points={1: (0, 8), 2: (0, 3), 4: (0, 3)})]
        curve = np.array([0, -3, -2, -1, -1])
        track = np.column_stack(([1, 2, 4], np.zeros((3, 3))))
        pairs = [(0, 0, ())]
        audit = rr.point_residuals([track], pairs, left, right, curve)
        np.testing.assert_array_equal(audit["dy_corrected_px"], [0., 0., 18.])
        self.assertEqual(len(track), 3)
        with self.assertRaisesRegex(ValueError, "Stereo frames"):
            rr.point_residuals([track[::-1]], pairs, left, right, curve)
        with self.assertRaisesRegex(ValueError, "Missing drift"):
            rr.point_residuals([track], pairs, left, right, curve[:3])
        with TemporaryDirectory() as tmp:
            p = Path(tmp, "test.pkl")
            p.write_bytes(pickle.dumps([track]))
            rr.save_point_residuals(p, audit, {})
            np.testing.assert_array_equal(rr.tracks_with_dy_limit(p, 1.5)[0], track[:2])
            p.write_bytes(pickle.dumps([track + 1]))
            with self.assertRaisesRegex(ValueError, "another trajectory"):
                rr.tracks_with_dy_limit(p, 1.5)
        empty = rr.point_residuals([], [], [], [], None)
        self.assertEqual(empty["dy_corrected_px"].size, 0)

    def test_projected_and_aliased_speeds_are_unidentifiable(self):
        for coords in (
            [(500 * i, 0) for i in range(4)],
            [(500 * i, i % 2) for i in range(4)],
            [(0, 0), (1800, 0), (0, 1800), (1800, 1800)],
        ):
            result = self.wave(coords)
            self.assertFalse(result["ok"])
            self.assertEqual(result["status"], "unidentifiable")
            self.assertNotIn("c_E", result)

    def test_resolved_geometry_and_loss_of_one_of_four_clusters(self):
        import eval_c_block_bootstrap as bt

        result = self.wave([(0, 0), (600, 0), (0, 600), (600, 600)])
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["c_E"], 2000, delta=5)
        deleted = bt.leave_one_cluster_out(result, np.arange(4))
        self.assertEqual(deleted["loco_valid"], 0)
        self.assertIsNone(deleted["loco_min"])
        pairs = result["pairs"]
        samples, _ = bt.bootstrap_segment_joint(result["tau_u_L"], result["f_L"],
            result["frags"], result["n"], pairs, 4, 400, 3, np.arange(4))
        stats = bt.interval_summary(samples, 400)
        self.assertLess(stats["boot_success_rate"], .2)
        self.assertIsNone(stats["ci_lo"])

    def test_cycle_tie_rejected(self):
        from diag_hovmoller_xcorr import unwrap_pairs

        u = np.array([400, 100, 300, 1200, 1800, 1500])
        v = np.array([100, 500, 400, 1200, 0, 200])
        pairs = dict(DU=u, DV=v, SEP=np.hypot(u, v), W=np.ones(len(u)))
        tau = u / 2000.
        tau[-1] += .5 / .8
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            unwrap_pairs(pairs, tau, .8)

    def test_intervals_require_success_counts_and_geometry(self):
        import eval_c_block_bootstrap as bt
        from plot_thin_density_sweep import verified_interval

        p = dict(DU=np.arange(6), DV=np.zeros(6), W=np.ones(6),
                 I=np.zeros(6, int), J=np.ones(6, int))
        self.assertIsNone(bt._fit_with_multiplicity(np.arange(6), p, np.ones(2)))
        for count in (0, 54, 57, 288):
            stats = bt.interval_summary(np.ones(count), 400)
            self.assertFalse(stats["ci_available"])
            self.assertIsNone(stats["ci_hi"])
        self.assertTrue(np.isnan(verified_interval(dict(ci_lo=1974, ci_hi=2068))).all())
        valid = bt.interval_summary(np.arange(1, 401), 400)
        self.assertTrue(np.isfinite(verified_interval(valid)).all())

    def test_sparse_observations_and_span(self):
        from diag_hovmoller_xcorr import compute_cross_spectral
        from particle_processing.sweep_cache import parse_eval

        t = np.linspace(0, 103, 59).round() / 50
        result = compute_cross_spectral([np.column_stack([t, t, t, t])])
        self.assertEqual(result["n_span_ge100"], 1)
        self.assertEqual(result["n_obs_ge100"], 0)
        row = parse_eval("[频] 跨度≥100帧片段 427 条 | 实测≥100帧片段 419 条")
        self.assertEqual(row, dict(n_ge100=427, n_obs_ge100=419))

    def test_harmonic_continuation_and_boundary_flags(self):
        from final_visualize import wave_component

        t = np.linspace(0, 19.98, 200)
        y = 40 * np.cos(2 * np.pi * (.7896 * t + np.arange(100)[:, None] / 100))
        wave, valid, carrier = wave_component(y, t)
        np.testing.assert_array_equal(valid, (t >= .5) & (t <= t[-1] - .5))
        self.assertAlmostEqual(carrier, .7896, places=4)
        self.assertLess(np.sqrt(np.mean((wave[:, ~valid] - y[:, ~valid]) ** 2)), .01)

    def test_unresolved_spatial_aperture_on_deletion_and_per_window(self):
        import pandas as pd
        import fit_sustech_wave_field as field
        # Translating a line between two windows cannot identify a second
        # phase gradient. One transverse station cannot survive its own deletion.
        x = np.tile(np.arange(6) * 80., 2)
        for offset in (0., 1.e-4, 160.):
            y = np.repeat([0., 100.], 6) + (x == 400)*offset
            events = pd.DataFrame(dict(center_frame=np.repeat([0, 1], 6), group=np.tile(np.arange(6), 2),
                                       u=x, v=y, phase_rad=-.004*x+.001*y))
            if offset < 1.:
                with self.assertRaisesRegex(field.UnresolvedPropagation, "geometry"):
                    field.spatial_fit(events)
            else:
                self.assertEqual(field.spatial_geometry(events)["rank"], 2)
                with self.assertRaisesRegex(field.UnresolvedPropagation, "geometry"):
                    field.check_deletions(events)
        events["group"] = 1
        with self.assertRaisesRegex(field.UnresolvedPropagation, "simultaneous"):
            field.spatial_fit(events)

    def test_no_sustech_window_is_a_status_not_an_index_error(self):
        import fit_sustech_wave_field as field
        raw = ("frame,segment_id,left_track_id,right_track_id,x_mm,y_mm,z_mm\n" +
               "".join(f"{f},{j},{j},{j},{j%3},{j//3},3000\n"
                       for j in range(8) for f in range(50))).encode()
        with TemporaryDirectory() as tmp, patch.object(field, "fit_pinn") as trainer:
            result = field.fit_field(raw, Path(tmp), 1200)
            self.assertFalse(result["propagation_supported"])
            self.assertIsNone(result["phase_speed_mm_s"])
            self.assertEqual(result["diagnostics"]["usable_windows"], 0)
            self.assertEqual(result["status"], "insufficient_windows")
            empty = field.fit_field(b"", Path(tmp), 1200)
            self.assertEqual(empty["status"], "insufficient_windows")
            with self.assertRaisesRegex(ValueError, "one finite"):
                field.fit_field(raw+raw.splitlines()[1], Path(tmp), 1200)
            with self.assertRaisesRegex(field.UnresolvedPropagation, "reference plane"):
                field.plane(np.column_stack([np.arange(4), np.zeros((4, 2))]))
            trainer.assert_not_called()

    def test_quiet_plane_cannot_resolve_a_single_line_of_wave_observations(self):
        import pandas as pd
        import fit_sustech_wave_field as field

        # The quiet points span a plane. At every later point y=0, so the
        # missing transverse gradient leaves no trace in the observations.
        rows = []
        for i in range(12):
            for active in (False, True):
                sid = i+12*int(active)
                frame = np.arange(300, 720) if active else np.arange(300)
                x, y = ((i-5.5)*65, 0.) if active else (90*(i%4)-135, 100*(i//4)-100)
                eta = 10*np.cos(2*np.pi*(1.5*frame/50-x/1440.7667)) if active else 0.
                rows.append(pd.DataFrame(dict(segment_id=sid, left_track_id=sid, right_track_id=sid,
                                              frame=frame, x_mm=x, y_mm=y, z_mm=5000-eta)))
        with TemporaryDirectory() as tmp, patch.object(field, "fit_pinn") as trainer:
            result = field.fit_field(pd.concat(rows).to_csv(index=False).encode(), Path(tmp), 1200)
            self.assertEqual(result["status"], "unresolved_geometry")
            self.assertEqual(result["diagnostics"]["rank"], 1)
            self.assertIsNone(result["phase_speed_mm_s"])
            self.assertFalse(result["propagation_supported"])
            trainer.assert_not_called()

    def test_cardinal_direction_search_moves_on_both_axes(self):
        import pandas as pd
        import fit_sustech_wave_field as field

        xy = np.tile(np.array([[0, 0], [400, 0], [0, 300], [100, 200]]), (2, 1))
        true_k = np.array([.00009, -.008])
        events = pd.DataFrame(dict(center_frame=np.repeat([0, 1], 4),
            u=xy[:, 0], v=xy[:, 1], phase_rad=-xy @ true_k))
        k, coherence = field.spatial_fit(events, initial=np.array([1e-18, -.008]))
        np.testing.assert_allclose(k, true_k, atol=1e-7)
        self.assertGreater(coherence, .99999)
        with patch.object(field, "minimize") as optimizer:
            optimizer.return_value.success = False
            with self.assertRaisesRegex(RuntimeError, "optimization failed"):
                field.spatial_fit(events, initial=true_k)


if __name__ == "__main__":
    unittest.main()
