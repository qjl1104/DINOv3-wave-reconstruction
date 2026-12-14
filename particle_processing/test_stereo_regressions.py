"""Run with python -m unittest discover -s particle_processing -p test_stereo_regressions.py."""
import csv
import importlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import rematch_rectified as rr
import stereo_continuity as continuity
import run_full_pipeline as pipeline
from archive_pairs import load_pair, pair_is_current, save_pair, sidecar_path
from detection_output import load_detections_pair, save_detections, save_detections_pair
import sweep_cache
import thin_density_sweep as detection_sweep
import thin_tracks_density_sweep as track_sweep
from thin_tracks_density_sweep import paths


class StereoRegressionTests(unittest.TestCase):
    def test_stereo_path_preserves_real_measurements_and_accounts_for_gaps(self):
        frame = np.array([0, 1, 2, 3, 4, 5, 9])
        track = np.c_[frame, 4 * frame, np.zeros((len(frame), 2))].astype(float)
        original = track.copy()
        track[1:3, 3] = 50
        dy = np.array([0, 0, 0, 0, -3.1, 0, 0.])
        keep = continuity.select_observations(track, dy, np.zeros(len(frame), dtype=bool))
        np.testing.assert_array_equal(keep, [True, False, False, True, False, True, True])
        np.testing.assert_array_equal(track[keep], original[keep])
        with self.assertRaisesRegex(ValueError, "sorted"):
            continuity.select_observations(track[::-1], dy, keep)
        with self.assertRaisesRegex(ValueError, "finite"):
            continuity.select_observations(track, dy * np.nan, keep)

    def test_stereo_path_uses_bidirectional_merge_evidence_and_rechecks_bridges(self):
        frame = np.arange(3)
        track = np.c_[frame, [0, 13, 26], np.zeros((3, 2))]
        merged = continuity.suspect_merges(frame, np.array([120, 61, 121]),
                                           np.array([False, True, False]))
        np.testing.assert_array_equal(merged, [True, False, True])
        # 0 -> 2 would still violate the two-frame bound, so only one sample fits.
        np.testing.assert_array_equal(continuity.select_observations(track, np.zeros(3), merged),
                                      [False, True, False])
        track[:, 1] = [0, 4, 8]
        # A footprint change is a soft clue, never a stand-alone hard rejection.
        self.assertTrue(continuity.select_observations(track, np.zeros(3), merged).all())

    def test_stereo_path_agrees_with_exhaustive_subsequence_search(self):
        rng = np.random.default_rng(6)
        for _ in range(12):
            frame = np.cumsum(rng.integers(1, 4, 7))
            track = np.c_[frame, np.cumsum(rng.normal(0, 8, (7, 3)), axis=0)]
            dy = rng.normal(0, 2, 7)
            merged = rng.random(7) < .3
            weights = 1 / (1 + (2 * dy / continuity.DY_LIMIT_PX)**2 + 2 * merged)
            best = 0.
            for bits in range(1, 2**len(track)):
                m = (bits & (1 << np.arange(len(track)))) != 0
                if np.any(abs(dy[m]) > continuity.DY_LIMIT_PX):
                    continue
                df = np.diff(track[m], axis=0)
                if np.all(np.linalg.norm(df[:, 1:], axis=1) <=
                          continuity.STEP_MM * df[:, 0] + continuity.LINK_PAD_MM):
                    best = max(best, weights[m].sum())
            actual = continuity.select_observations(track, dy, merged)
            self.assertAlmostEqual(weights[actual].sum(), best)

    def test_stereo_filter_binds_centroids_foam_and_residuals_to_exact_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "detections.pkl"
            det = [[(1., 1.), (4., 1.), (5., 5.)], [(1., 1.)], [(1., 1.)]]
            meta = [np.array([[5, 1, 1, 0], [6, 1, 1, 0], [40, 1, 1, 1]]),
                    np.array([[11, 1, 1, 0]]), np.array([[11, 1, 1, 0]])]
            save_detections_pair(path, det, meta)
            for xy in ((5., 5.), (1., 1.0001)):
                with self.assertRaisesRegex(ValueError, "centroid"):
                    continuity.detection_evidence(path, np.array([0]), np.array([xy]))
            track = np.array([[0., 0, 0, 1], [1, 0, 0, 37], [2, 0, 0, 9]])
            source = [SimpleNamespace(points=dict.fromkeys(range(3), (1., 1.)))]
            pairs = [(0, 0, None)]
            residuals = rr.point_residuals([track], pairs, source, source, np.zeros(3))
            result, audit = continuity.filter_stereo(
                [track], pairs, source, source, (path, path), residuals)
            np.testing.assert_array_equal(result[0], track[[0, 2]])
            np.testing.assert_array_equal(audit["source_suspect_merge"], [False, True, False])
            np.testing.assert_array_equal(audit["source_keep"], [True, False, True])
            np.testing.assert_array_equal(audit["offsets"], [0, 2])
            np.testing.assert_array_equal(audit["frame"], [0, 2])
            primary = Path(tmp) / "tracks.pkl"
            save_pair(primary, "_ids", result, [(100, 200)])
            identity = dict(match_config_json=json.dumps(dict(continuity="sjtu50_v1")))
            rr.save_point_residuals(primary, audit, identity)
            rr.load_point_residuals(primary, source_hashes=identity)
            audit["source_keep"][1] = True
            rr.save_point_residuals(primary, audit, identity)
            with self.assertRaisesRegex(ValueError, "provenance"):
                rr.load_point_residuals(primary, source_hashes=identity)

    def test_production_rejects_plane_tolerance_detector_or_matching_ablations(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, primary = Path(tmp) / "input", Path(tmp) / "out.pkl"
            source.write_bytes(b"a")
            sidecar_path(source, "_meta").write_bytes(b"b")
            paths = [source] * 3
            expected = rr.production_match_hashes(*paths, source, source)
            args = dict(auto_plane=True, hung_only=True, plane=None, tolerance=None,
                        detections=(source, source), descriptors=(source, source))
            self.assertEqual(expected, rr.match_hashes(*paths, **args))
            save_pair(primary, "_ids", [], [])
            audit = rr.point_residuals([], [], [], [], None)
            for variant in (dict(auto_plane=False), dict(plane=(0, 1, 300), auto_plane=False),
                            dict(tolerance=10), dict(hung_only=False, detections=None),
                            dict(detections=None)):
                alternate = rr.match_hashes(*paths, **{**args, **variant})
                rr.save_point_residuals(primary, audit, alternate)
                with self.assertRaisesRegex(ValueError, "different"):
                    rr.load_point_residuals(primary, source_hashes=expected)
            sidecar_path(source, "_meta").write_bytes(b"c")
            self.assertNotEqual(expected, rr.production_match_hashes(*paths, source, source))

    def test_sparse_match_exact_position_keeps_zero_cost_edge(self):
        tracker = importlib.import_module("03b_tracker_appearance")
        track = SimpleNamespace(x=np.array([10., 20.]))
        for candidates in ([(10., 20.)], [(10., 20.), (11., 20.)]):
            self.assertEqual(tracker.sparse_match([track], candidates, 5)[0], [(0, 0)])
        self.assertEqual(tracker.sparse_match([track], [(10., 20.)], 5, lambda i, j: 0)[0], [(0, 0)])
        self.assertEqual(tracker.sparse_match([track], [(10., 20.)], 5, lambda i, j: None)[0], [])

    def test_frame_identity_mixed_extensions_gaps_duplicates_and_different_starts(self):
        from frame_identity import stereo_frames
        with tempfile.TemporaryDirectory() as tmp:
            for side in ("left", "right"):
                folder = Path(tmp, "data", side + "_images")
                folder.mkdir(parents=True)
                for name in ("x10.bmp", "x9.PNG", "x11.jpg"):
                    (folder / name).touch()
            self.assertEqual([Path(p).name for p in stereo_frames(tmp)["left"]],
                             ["x9.PNG", "x10.bmp", "x11.jpg"])
            (folder / "10.jpg").touch()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                stereo_frames(tmp)
            (folder / "10.jpg").unlink()
            (folder / "x10.bmp").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                stereo_frames(tmp)
            (folder / "x9.PNG").unlink()
            with self.assertRaisesRegex(ValueError, "disagree"):
                stereo_frames(tmp)

    def test_frame_truncation_must_be_explicit(self):
        count = importlib.import_module("03b_tracker_appearance").frame_count
        self.assertEqual(count(10, 10, None), 10)
        self.assertEqual(count(5, 10, 5), 5)
        self.assertEqual(count(10, 10, 5), 5)
        for args in ((9, 10, None), (11, 10, None), (9, 10, 10), (10, 10, 0)):
            with self.assertRaises(ValueError):
                count(*args)

    def test_sustech_directory_ownership_and_both_reserved_outputs(self):
        import track_sustech_markers as tr
        for size, (source, output) in tr.RUNS.items():
            other = tr.RUNS[30 - size][0]
            self.assertEqual(tr.default_output(source), output)
            with self.assertRaisesRegex(ValueError, "Reserved"):
                tr.validate_directory(output, other, tr.CALIB)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = dict(dataset=str(root / "a"), calibration=str(root / "calibration"))
            (root / "stereo_summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                tr.validate_directory(root, root / "b", root / "calibration")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                tr.validate_directory(root, root / "a", root / "another")

    def test_sustech_signed_inputs_track_replacement_and_legacy(self):
        import reconstruct_sustech_tracks as rec
        import track_sustech_markers as tr
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            raw, calib = directory / "raw", directory / "calib"
            calib.write_bytes(b"model")
            raw.write_bytes(b"image")
            ix = ({-1: raw}, {"frameCount": 1})
            indexes = dict.fromkeys(("left", "right"), ix)
            for side in indexes:
                tracks = directory / f"{side}_tracks.npz"
                tracks.write_bytes(b"tracks")
                manifest = directory / f"{side}_tracking_summary.json"
                info = dict(data=str(raw), calibration=str(calib), side=side, observations=1, tracks=1,
                            frames=1, first=-1, last=-1, input_frame_count=1,
                            input_sha256=tr.input_digest(ix, [-1]), calibration_sha256=tr.file_digest(calib),
                            tracks_sha256=tr.file_digest(tracks))
                manifest.write_text(json.dumps(info))
            args = (directory, raw, calib, indexes, [-1], {})
            with patch.object(rec, "Tracks", return_value=SimpleNamespace(frame=[-1], unique_ids=[1])):
                rec.validated_tracks(*args)
                for path in (raw, calib, tracks):
                    original = path.read_bytes()
                    path.write_bytes(b"X" * len(original))
                    with self.assertRaises(ValueError):
                        rec.validated_tracks(*args, allow_legacy=True)
                    path.write_bytes(original)
                for key in ("side", "tracks_sha256", "calibration_sha256", "input_sha256"):
                    del info[key]
                manifest.write_text(json.dumps(info))
                with self.assertRaisesRegex(ValueError, "Unsigned"):
                    rec.validated_tracks(*args)
                self.assertFalse(rec.validated_tracks(*args, allow_legacy=True)[2]["right"]["source_verified"])

    def test_sustech_existing_frozen_layout_cannot_silently_be_replaced(self):
        import reconstruct_sustech_tracks as rec
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "calibration_run.json"
            source.write_bytes(b"prior geometry")
            layout = dict(frozen_source=str(source), frozen_source_sha256=rec.tracking.file_digest(source))
            (directory / "stereo_summary.json").write_text(json.dumps(dict(layout=layout)))
            rec.validate_layout_output(directory, source)
            with self.assertRaisesRegex(ValueError, "Layout source"):
                rec.validate_layout_output(directory, None)
            source.write_bytes(b"different geometry")
            with self.assertRaisesRegex(ValueError, "Layout source"):
                rec.validate_layout_output(directory, source)

    def test_pinn_cache_rejects_changed_training_settings_and_unscoped_experiment(self):
        import torch
        from wave_modeling import run_real_pinn as pinn
        with tempfile.TemporaryDirectory() as tmp:
            model, tracks = Path(tmp, "test.pt"), Path(tmp, "tracks.pkl")
            tracks.write_bytes(b"input")
            config = pinn.training_config()
            from wave_modeling.pinn_v2 import PINNWaveV2
            bounds = dict(x=(-2., 2.), y=(-3., 1.), t=(0., 5.))
            state = PINNWaveV2(bounds, c_init=1993., **config["arch"]).state_dict()
            ck = dict(training_config=config, learn_c=True, arch=config["arch"], c_rec=1993.,
                      split_mode="segment", debias_mode="median", bounds=bounds, model=state,
                      holdout_target="segment_median", split_info=dict(mode="segment", ids_sha256=None),
                      rmse_test=4.7, r2_test=.97,
                      plane_centroid=np.array([0., 0., -1.]), plane_normal=np.eye(3)[2], rot=np.eye(2),
                      eta_positive="toward_camera", pca_vt=np.eye(3), trajectory_sha256=pinn.file_sha256(tracks))
            torch.save(ck, model)
            self.assertTrue(pipeline.checkpoint_matches(model, tracks))
            for target, key, value in [(ck, "learn_c", False), (config, "c_init", 1800),
                                       (ck, "model", {"log_c": state["log_c"]}),
                                       (state, "eta_scale", torch.tensor(float("nan"))),
                                       (ck, "pca_vt", np.eye(2)), (ck, "rot", np.zeros((2, 2))),
                                       (ck, "rot", np.eye(2).tolist()), (bounds, "x", (-1., 2.)),
                                       (ck, "debias_mode", "harmonic"),
                                       (ck, "split_mode", "cluster"),
                                       (config["train"], "epochs", 1), (config["split"], "seed", 9),
                                       (config["arch"], "num_freqs", 8), (config, "model_seed", 5)]:
                with patch.dict(target, {key: value}):
                    torch.save(ck, model)
                    self.assertFalse(pipeline.checkpoint_matches(model, tracks))
            pinn.validate_target(pinn.PKL, tmp, "", 1500, 1500)
            pinn.validate_target(pinn.PKL, pinn.OUT, "fixed", 1500, 1500)
            for tag, c, init in (("", 1500, 1500), ("", None, 1800), ("../run", None, 1500)):
                with self.assertRaises(ValueError):
                    pinn.validate_target(pinn.PKL, pinn.OUT, tag, c, init)

    def test_checkpoint_replays_geometry_and_heldout_scores(self):
        import torch
        from wave_modeling import run_real_pinn as pinn
        from wave_modeling.pinn_v2 import PINNWaveV2

        with tempfile.TemporaryDirectory() as tmp:
            model, tracks = Path(tmp, "test.pt"), Path(tmp, "tracks.pkl")
            t = np.arange(32)
            traces = [np.column_stack((t, 200*i + t, 150*(i % 3) + .5*t,
                                       4500. + np.sin(.2*t+i)*10)) for i in range(10)]
            save_pair(tracks, "_ids", traces, [(i, i) for i in range(10)])
            data = pinn.prepare_data_split(tracks, **pinn.SPLIT, verbose=False)
            bounds = pinn.compute_bounds(data["dedup_tr"])
            config = pinn.training_config()
            net = PINNWaveV2(bounds, c_init=1993., **config["arch"])
            test = torch.tensor(data["dedup_te"], dtype=torch.float32)
            with torch.inference_mode():
                mse = (net.predict(test[:, [0, 1, 3]]) - test[:, 2:3]).square().mean()
            ck = dict(training_config=config, learn_c=True, arch=config["arch"], c_rec=1993.,
                      split_mode="segment", debias_mode="median", bounds=bounds, model=net.state_dict(),
                      holdout_target="segment_median", split_info=data["split_info"],
                      rmse_test=float(mse.sqrt()), r2_test=float(1 - mse / test[:, 2].var(unbiased=False)),
                      plane_centroid=data["c0"], plane_normal=data["n"], rot=np.eye(2),
                      eta_positive="toward_camera", pca_vt=data["vt"], trajectory_sha256=pinn.file_sha256(tracks))
            torch.save(ck, model)
            self.assertTrue(pipeline.checkpoint_matches(model, tracks))
            corrupt = [
                dict(plane_centroid=data["c0"] + 500.*data["vt"][0]),
                dict(rmse_test=float("nan")), dict(r2_test=float("inf")),
                dict(rmse_test=ck["rmse_test"] + 1), dict(r2_test=ck["r2_test"] - .07),
                dict(model=dict(ck["model"], eta_scale=torch.tensor(10.))),
                dict(rot=-np.eye(2)),
            ]
            for changed in corrupt:
                torch.save(dict(ck, **changed), model)
                self.assertFalse(pipeline.checkpoint_matches(model, tracks), list(changed))

    def test_pinn_length_strata_preserve_mixed_deduplicated_cells(self):
        from wave_modeling.run_real_pinn import length_metrics
        short = np.zeros((1, 4))
        long = np.zeros((3, 4))
        long[:, 3] = np.arange(3)
        result = length_metrics([short, long], [3, 4, 0], threshold=3)
        self.assertEqual(result["mixed"]["points"], 1)
        self.assertEqual(result["short"]["points"], 0)
        self.assertEqual(result["long"]["points"], 2)
        self.assertAlmostEqual(result["mixed"]["sse_fraction"], .36)

    def test_inspector_never_substitutes_neighbors_or_wraps_gauge(self):
        from inspect_app import matched_observations, shift_without_wrap, supported_field
        left = [SimpleNamespace(id=0, orig_id=42, points={1: (14., 10.)})]
        right = [SimpleNamespace(id=3, orig_id=43, points={1: (7., 21.34)})]
        obs, valid = matched_observations(1, [(42, 43), (42, 3)], left, right)
        self.assertEqual(valid.tolist(), [True, False])
        self.assertAlmostEqual(obs[0, 1, 1] - obs[0, 0, 1], 11.34)
        self.assertTrue(np.isnan(obs[1, 1]).all())
        self.assertFalse(matched_observations(1, [(42, 43)], left * 2, right)[1].any())
        np.testing.assert_equal(shift_without_wrap([1, 2, 3], 1), [np.nan, 1, 2])
        np.testing.assert_equal(shift_without_wrap([1, 2, 3], -1), [2, 3, np.nan])
        f = dict(coverage=np.array([[True, False]]), t=np.arange(3), eta_wave=np.ones((1, 2, 3)))
        np.testing.assert_equal(np.isfinite(supported_field(f, True)), [[[False, True, False], [False]*3]])

    def test_guard_rejects_nan_and_missing_suite(self):
        from scripts.guard import metric_errors, suite_errors, MIN_EXPECTED_TESTS
        self.assertEqual(len(metric_errors([("speed", v, 1995, 1) for v in (np.nan, np.inf, -np.inf)])), 3)
        self.assertFalse(suite_errors(MIN_EXPECTED_TESTS))
        self.assertTrue(suite_errors(dict(MIN_EXPECTED_TESTS, visual_wave=0, wave_modeling=200)))

    def test_guard_checks_index_even_when_worktree_was_repaired(self):
        from scripts import guard
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        with (tempfile.TemporaryDirectory() as tmp, patch.object(guard, "ROOT", Path(tmp)),
              patch.dict(os.environ, env, clear=True)):
            subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
            p = Path(tmp, "部分暂存.py")
            p.write_bytes(b"if (" + b" " * guard.MAX_STAGED_BYTES)
            subprocess.run(["git", "add", "--", p.name], cwd=tmp, check=True)
            p.write_text("pass")
            self.assertTrue(guard.check_git_hygiene(True))
            self.assertIn(p.name, "".join(guard.check_static_errors(True)[1]))

    def test_writer_lock_is_reentrant_and_other_process_can_time_out(self):
        from archive_pairs import writer_lock
        from particle_processing.archive_pairs import writer_lock as package_lock

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.pkl"
            with writer_lock(path), package_lock(path, timeout=0):
                script = ("from particle_processing.archive_pairs import writer_lock\n"
                          "import sys\n"
                          "try:\n"
                          "    with writer_lock(sys.argv[1], timeout=.05): pass\n"
                          "except TimeoutError: sys.exit(0)\n"
                          "sys.exit(1)")
                subprocess.run([sys.executable, "-c", script, str(path)], cwd=HERE.parent,
                               timeout=10, check=True)
            with writer_lock(path, timeout=0):
                pass

    def test_fragmented_distractors_cannot_outvote_five_independent_pairs(self):
        def track(x, y, start=0, end=350):
            return list(range(start, end)), np.tile([float(x), float(y)], (end - start, 1))

        left = [track(1300, 100)]
        right = [track(600, 100, k * 50, (k + 1) * 50) for k in range(7)]
        left.extend(track(1700, 200, k * 50, (k + 1) * 50) for k in range(7))
        right.append(track(1000, 200))
        left.append(track(1450, 300))
        right.append(track(750, 300))
        rng = np.random.default_rng(12)
        for k in range(5):
            x, y = int(rng.integers(1000, 1800)), 400 + 60 * k
            left.append(track(x, y))
            right.append(track(x - 400, y))
        matches, _ = rr.match_pairs(left, right)
        self.assertEqual([s[2] for _, _, s in matches], [400] * 5)
        np.testing.assert_allclose(rr.LAST_DISP_PLANE, (0, 0, 400), atol=1e-7)

    def test_partial_outputs_and_probabilities_have_distinct_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_detections(tmp, "left", "v3", None, [[(1, 2)]], [["full"]])
            save_detections(tmp, "left", "v3", 1, [[]], [[]])
            save_detections(tmp, "left", "v3h", None, [[]], [[]])
            det = Path(tmp) / "data" / "detections"
            for name, expected in (("v3", [[(1, 2)]]), ("v3_meta", [["full"]]),
                                   ("v3_first1", [[]]), ("v3_first1_meta", [[]]), ("v3h", [[]])):
                with (det / f"detections_left_{name}.pkl").open("rb") as fp:
                    self.assertEqual(pickle.load(fp), expected)
        existing = paths(.1, 1)
        self.assertIn("thintraj10_s1", existing[-1])
        for other in (paths(.101, 1), paths(.1, 1, "matched-particles")):
            self.assertNotEqual(existing[0]["left"], other[0]["left"])
            self.assertNotEqual(existing[-1], other[-1])

    def test_failed_publish_restores_previous_detection_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dets.pkl"
            original = ([[(1, 2)]], [[[0, 0, 0, 1]]])
            save_detections_pair(path, *original)
            replace = os.replace

            def lock_primary(source, target):
                if Path(target) == path:
                    raise PermissionError("simulated Windows file lock")
                replace(source, target)

            with patch("archive_pairs.os.replace", side_effect=lock_primary), self.assertRaises(PermissionError):
                save_detections_pair(path, [[(8, 4)]], [[[0, 0, 0, 0]]])
            self.assertEqual(load_detections_pair(path), original)

    def test_equal_length_id_sidecars_cannot_be_exchanged(self):
        from wave_modeling.eval_c_block_bootstrap import particle_clusters

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.pkl", Path(tmp) / "b.pkl"
            save_pair(a, "_ids", [1, 2], [(1, 1), (2, 2)])
            save_pair(b, "_ids", [3, 4], [(1, 1), (1, 2)])
            self.assertEqual(len(set(particle_clusters(a, [0, 1]))), 2)
            sidecar_path(a, "_ids").write_bytes(sidecar_path(b, "_ids").read_bytes())
            self.assertFalse(pair_is_current(a, "_ids"))
            with self.assertRaisesRegex(ValueError, "mismatched"):
                particle_clusters(a, [0, 1])
            with self.assertRaisesRegex(ValueError, "mismatched"):
                load_pair(a, "_ids")

    def test_changed_reference_invalidates_both_subset_and_metric_even_if_older(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "reference.pkl"
            s = root / "s.pkl"
            s.write_bytes(b"source")
            tracks = {"left": str(s), "right": str(s)}
            with patch.multiple(track_sweep, REFERENCE_3D=str(reference), CANON_TRAJ=tracks):
                save_pair(reference, "_ids", [1, 2], [(1, 1), (2, 2)])
                old = track_sweep.provenance("matched-particles")
                csv_path = root / "metrics.csv"
                csv_path.write_text("p,seed,status\n0.01,1,ok\n", encoding="utf-8")
                sweep_cache.append_row(csv_path, track_sweep.CSV_FIELDS,
                                       {"p": .01, "seed": 1, "status": "no_segments", "input_sha256": old[-1]})
                self.assertIn((.01, 1), sweep_cache.completed_rows(csv_path, old[-1]))
                with csv_path.open(newline="", encoding="utf-8") as f:
                    self.assertEqual(next(csv.DictReader(f))["input_sha256"], "")
                sweep_cache.record_stage([s], old[0])
                save_pair(reference, "_ids", [1, 2], [(1, 1), (1, 2)])
                for path in (reference, sidecar_path(reference, "_ids")):
                    os.utime(path, (100, 100))
                new = track_sweep.provenance("matched-particles")
                self.assertNotEqual(new[0], old[0])
                self.assertFalse(sweep_cache.stage_cached([s], new[0]))
                self.assertEqual(sweep_cache.completed_rows(csv_path, new[-1]), {})

    def test_trial_records_zero_and_insufficient_pairs_and_keeps_execution_errors(self):
        for text, expected, n in (("[量] 片段 0 条（≥30 帧）| 总点 0", "no_segments", 0),
                                  ("[量] 片段 2 条（≥30 帧）| 总点 66\n[相] 有效对不足", "insufficient_pairs", 2)):
            calls = []
            def stage(*args):
                calls.append(args)
                return True, text
            row = {"note": "retained reference clusters 0/937"}
            sweep_cache.evaluate_trial(row, "data", "test", "test", ".", sys.executable, stage)
            self.assertEqual(len(calls), 1)
            self.assertEqual(row["status"], expected)
            self.assertEqual(row["n_3d_seg"], n)
            self.assertNotIn("c_mm_s", row)
            self.assertEqual(row["note"], "retained reference clusters 0/937")
        with self.assertRaisesRegex(RuntimeError, "eval_tracks failed"):
            sweep_cache.evaluate_trial({}, "data", "test", "test", ".", sys.executable,
                                       lambda *args: (False, "test error"))

    def test_stage_receipt_binds_both_views_command_and_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / f"x{i}" for i in range(5)]
            for f in files:
                f.write_bytes(b"one")
            def stage(gate):
                return pipeline.Stage("2/6 test", [sys.executable, "test.py", "--step-abs", gate],
                                      files[:2], files[2:4], [files[4]])
            production = stage("5")
            self.assertFalse(production.current())
            production.publish(production.recipe())
            self.assertTrue(production.current())
            self.assertFalse(stage("4").current())
            for f in files:
                stamp = f.stat().st_mtime_ns
                f.write_bytes(b"two")
                os.utime(f, ns=(stamp, stamp))
                self.assertFalse(production.current(), str(f))
                f.write_bytes(b"one")
                os.utime(f, ns=(stamp, stamp))
                self.assertTrue(production.current())
            initial = production.recipe()
            files[0].write_bytes(b"new")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                production.publish(initial)
            files[0].unlink()
            self.assertFalse(production.current())

    def test_overview_does_not_greenlight_downstream_of_invalid_input(self):
        from inspect_app import production_status
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp)/name for name in ("raw", "left", "right", "result")]
            for p in files:
                p.write_bytes(b"ok")
            a = pipeline.Stage("0/6 source", ["python", "s.py"], files[:1], files[1:3], [])
            b = pipeline.Stage("1/6 derived", ["python", "d.py"], files[1:3], files[3:], [])
            for stage in (a, b):
                stage.publish(stage.recipe())
            self.assertTrue(all("待核对" in s for _, _, s in production_status([a, b], False)))
            self.assertTrue(all("一致" in s for _, _, s in production_status([a, b], True)))
            a.command.append("--different")
            self.assertTrue(b.current())
            self.assertIn("上游", list(production_status([a, b], True))[-1][2])
            a.receipt.unlink()
            with patch.object(a, "recipe", side_effect=AssertionError("unsigned stage rehashed its inputs")):
                self.assertFalse(a.current())

    def test_pipeline_freshness_checks_calibration_and_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for side in ("left", "right"):
                imgs = root / "data" / f"{side}_images"
                imgs.mkdir(parents=True)
                (imgs / "001.bmp").touch()
                os.utime(imgs / "001.bmp", (100, 100))
                os.utime(imgs, (100, 100))
            attrs = {name: {s: str(root / f"{name}_{s}") for s in ("left", "right")}
                     for name in ("DET_V3", "TRAJ2D", "TRAJ2D_JC")}
            attrs.update({name: str(root / name) for name in
                          ("TRAJ_3D", "TRAJ_IDS", "TRAJ_DY", "CALIB", "PINN_PT", "FINAL_PNG", "FINAL_NPZ")})
            attrs["TRAJ_IDS"] = str(sidecar_path(attrs["TRAJ_3D"], "_ids"))
            attrs["TRAJ_DY"] = str(Path(attrs["TRAJ_3D"] + "_dy.npz"))
            attrs["DET_META"] = [str(sidecar_path(path, "_meta")) for path in attrs["DET_V3"].values()]
            files = [p for value in attrs.values() for p in
                     (value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value])]
            files.append(str(root / "field_comparison.png"))
            for p in attrs["DET_V3"].values():
                save_detections_pair(p, [[(1, 2)]], [[[1, 2, 3, 0]]])
            save_pair(attrs["TRAJ_3D"], "_ids", [np.c_[np.arange(30), np.zeros((30, 3))]], [(0, 1)])
            for f in files:
                Path(f).touch()
                os.utime(f, (200, 200))
            hashes = rr.production_match_hashes(*attrs["TRAJ2D_JC"].values(), attrs["CALIB"],
                                                *attrs["DET_V3"].values())
            audit = dict(frame=np.arange(30), offsets=[0, 30], dy_raw_px=np.zeros(30),
                         dy0_px=np.zeros(30), dy_corrected_px=np.zeros(30),
                         source_offsets=[0, 30], source_keep=np.ones(30, bool),
                         source_suspect_merge=np.zeros(30, bool), source_frame=np.arange(30),
                         source_dy_corrected_px=np.zeros(30))
            rr.save_point_residuals(attrs["TRAJ_3D"], audit, hashes)
            os.utime(attrs["TRAJ_DY"], (200, 200))
            backup = root / "before-update"
            with (patch.multiple(pipeline, ROOT=tmp, REAL_RUN=tmp, BASELINE_BAK=backup, FORCE=False, **attrs),
                  patch.object(pipeline, "checkpoint_matches", return_value=True),
                  patch.object(pipeline, "field_matches", return_value=True)):
                pipeline.backup_baseline()
                steps = pipeline.production_stages()

                def stages():
                    return {s.label.split()[0] for s in steps if not s.current()}

                self.assertTrue({"0/6", "1/6", "2/6"} <= stages())
                for step in steps:
                    if step.outputs:
                        step.publish(step.recipe())
                self.assertEqual(stages(), {"4/6", "4b/6"})
                raw = root / "data/right_images/001.bmp"
                raw.write_bytes(b"new pixels")
                os.utime(raw, (100, 100))
                self.assertTrue({"0/6", "1/6"} <= stages())
                raw.write_bytes(b"")
                os.utime(raw, (100, 100))
                for path in map(Path, files):
                    if str(path) != attrs["CALIB"]:
                        self.assertEqual((backup / path.relative_to(root)).read_bytes(), path.read_bytes())
                source = Path(attrs["TRAJ2D_JC"]["left"])
                source.write_bytes(b"changed")
                os.utime(source, (200, 200))
                self.assertTrue({"2/6", "3/6"} <= stages())
                source.write_bytes(b"")
                os.utime(source, (200, 200))
                # A replacement sidecar of the same length can be newer than the coordinates.
                save_detections_pair(root / "other.pkl", [[(9, 9)]], [[[3, 2, 1, 1]]])
                meta = Path(attrs["DET_META"][0])
                previous = meta.read_bytes()
                meta.write_bytes(sidecar_path(root / "other.pkl", "_meta").read_bytes())
                self.assertIn("0/6", stages())
                self.assertEqual((backup / meta.relative_to(root)).read_bytes(), previous)
                meta.write_bytes(previous)
                os.utime(meta, (200, 200))
                Path(attrs["TRAJ_IDS"]).unlink()
                self.assertIn("3/6", stages())
                Path(attrs["DET_META"][0]).unlink()
                self.assertIn("0/6", stages())
                Path(attrs["DET_META"][0]).touch()
                os.utime(attrs["DET_META"][0], (200, 200))
                os.utime(attrs["CALIB"], (300, 300))
                self.assertTrue({"0/6", "1/6", "3/6"} <= stages())

    def test_exported_field_matches_both_checkpoint_and_trajectory(self):
        from archive_pairs import file_sha256
        with tempfile.TemporaryDirectory() as tmp:
            field, model, tracks = (Path(tmp, name) for name in ("field.npz", "model.pt", "tracks.pkl"))
            model.write_bytes(b"weights")
            tracks.write_bytes(b"original")
            np.savez(field, checkpoint_sha256=file_sha256(model), trajectory_sha256=file_sha256(tracks))
            self.assertFalse(pipeline.field_matches(field, model, tracks))
            from wave_modeling.final_visualize import WAVE_FILTER
            from wave_modeling.field_support import payload_digest

            def signed(values):
                return dict(values, content_sha256=payload_digest(values))

            metadata = dict(checkpoint_sha256=file_sha256(model), trajectory_sha256=file_sha256(tracks),
                            t=[0, 1, 2], eta_wave_valid_t=[False, True, False], eta_wave_filter=WAVE_FILTER,
                            eta_wave_carrier_hz=.79)
            np.savez(field, **signed(metadata))
            self.assertFalse(pipeline.field_matches(field, model, tracks))
            dist = np.broadcast_to([399., 400., np.inf], (2, 2, 3))
            arrays = dict(metadata, xi=[0, 1], zeta=[1, 2], eta=np.zeros_like(dist), eta_wave=np.zeros_like(dist),
                          coverage=np.ones((2, 2), bool), coverage_train_t=dist < 400, coverage_train_distance_mm=dist,
                          coverage_train_frame=[0, 50, 100], coverage_train_radius_mm=400.,
                          split_mode="segment", debias_mode="median",
                          plane_centroid=[0, 0, -1], pca_vt=np.eye(3), rot=np.eye(2), eta_positive="toward_camera",
                          model_to_up_sign=1, elevation_normal=[0, 0, 1], xi_axis=[1, 0, 0], zeta_axis=[0, 1, 0],
                          eta_wave_edge_s=.5, eta_wave_band_hz=[.6, 1.], eta_wave_transition_hz=.1)
            for key, value in [("eta", dist), ("eta_wave", np.ones(3)), ("coverage_train_t", dist <= 400),
                               ("coverage_train_distance_mm", np.full_like(dist, np.nan)), ("t", [0, 0, 1]),
                               ("coverage", np.zeros_like(dist, bool)), ("xi_axis", [0, 1, 0]),
                               ("coverage_train_frame", [1, 50, 100]), ("split_mode", "cluster")]:
                np.savez(field, **signed(dict(arrays, **{key: value})))
                self.assertFalse(pipeline.field_matches(field, model, tracks), key)
            np.savez(field, **arrays)
            self.assertFalse(pipeline.field_matches(field, model, tracks))
            signed_arrays = signed(arrays)
            for key in ("eta", "eta_wave", "coverage_train_distance_mm"):
                swapped = arrays[key].copy()
                swapped[0, 0, 0] += .25
                np.savez(field, **dict(signed_arrays, **{key: swapped}))
                self.assertFalse(pipeline.field_matches(field, model, tracks), key)
            np.savez(field, **signed_arrays)
            self.assertTrue(pipeline.field_matches(field, model, tracks))
            tracks.write_bytes(b"shifted!")
            self.assertFalse(pipeline.field_matches(field, model, tracks))
            tracks.write_bytes(b"original")
            model.write_bytes(b"changed")
            self.assertFalse(pipeline.field_matches(field, model, tracks))

    def test_plot_keeps_measured_zero_in_current_experiment(self):
        from wave_modeling.plot_thin_density_sweep import draw_metric, load_rows, plt
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "sweep.csv")
            path.write_text("p,seed,status,input_sha256,n_3d_seg,c_mm_s\n"
                            "0.1,2,ok,old,8,1990\n0,1,no_segments,new,0,\n", encoding="utf-8")
            rows = load_rows(path)
        self.assertEqual([r["input_sha256"] for r in rows], ["new"])
        fig, (segments, speed) = plt.subplots(1, 2)
        self.addCleanup(plt.close, fig)
        draw_metric(segments, rows, "n_3d_seg", "Segment", "blue", True)
        draw_metric(speed, rows, "c_mm_s", "Segment", "blue", True)
        np.testing.assert_array_equal(segments.collections[0].get_offsets(), [[0, 0]])
        self.assertFalse(speed.collections)
        self.assertIn("Segment unavailable", speed.get_legend_handles_labels()[1])

    def test_segment_sweep_only_needs_reference_at_p_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.pkl"
            src.write_bytes(pickle.dumps(["fragment"]))
            ref = root / "reference.pkl"
            output = root / "sweep"
            def match(_stage, command, _cwd):
                save_pair(command[-2], "_ids", [], [])
                return True, ""

            def execute(p, expect_failure=False):
                argv = ["sweep", "--p", str(p), "--seeds", "1", "2", "--reference-3d", str(ref),
                        "--output-dir", str(output)]
                with patch.object(sys, "argv", argv), patch.multiple(
                    track_sweep, CANON_TRAJ=dict(left=str(src), right=str(src)),
                    _cache={"left": ["fragment"], "right": ["fragment"]},
                    REFERENCE_3D=str(ref), CSV_PATH="sweep.csv", LOG_PATH="sweep.log", THIN_DIR=str(output),
                ):
                    if expect_failure:
                        with self.assertRaises(SystemExit):
                            track_sweep.main()
                    else:
                        track_sweep.main()

            with (patch.object(track_sweep, "load_canonical"), patch.object(track_sweep, "run_stage", side_effect=match),
                  patch.object(sweep_cache, "evaluate_trial") as evaluate):
                execute(.1)  # Reference file does not exist.
                self.assertEqual(evaluate.call_count, 2)
                ref.write_bytes(pickle.dumps([]))
                execute(1)
                self.assertEqual(evaluate.call_count, 4)
                execute(1)
                self.assertEqual(evaluate.call_count, 4)
                ref.write_bytes(pickle.dumps([np.zeros((1, 4))]))
                execute(.1)  # The reference changed; both subsampled seeds still hit the cache.
                execute(1, expect_failure=True)
                self.assertEqual(evaluate.call_count, 4)
            with (output / "sweep.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["status"] for r in rows], ["ok"] * 4 + ["failed@validation"] * 2)
            self.assertEqual(len({r["input_sha256"] for r in rows}), 1)
            self.assertEqual(rows[0]["reference_3d"], "")
            self.assertNotEqual(rows[2]["reference_sha256"], rows[4]["reference_sha256"])

    def test_track_sweep_neighbours_are_restricted_to_sampled_fragments(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, subset, destination = [Path(tmp, name + ".pkl") for name in ("source", "subset", "det")]
            dets = [[(1., 1.), (4., 1.)], [(5., 1.)]]
            meta = [np.array([[10, 1, 1, 0], [12, 1, 1, 0]]), np.array([[19, 1, 1, 0]])]
            save_detections_pair(source, dets, meta)
            subset.write_bytes(pickle.dumps([SimpleNamespace(points={0: (1., 1.)})]))
            track_sweep.write_subset_detections(source, subset, destination)
            selected, attributes = load_detections_pair(destination)
            self.assertEqual(selected, [[(1., 1.)], []])
            np.testing.assert_array_equal(attributes[0], meta[0][:1])
            _, close, _ = continuity.detection_evidence(destination, np.array([0]), np.array([[1., 1.]]))
            self.assertFalse(close.any())
            subset.write_bytes(pickle.dumps([SimpleNamespace(points={0: (9., 1.)})]))
            with self.assertRaisesRegex(ValueError, "Unbound"):
                track_sweep.write_subset_detections(source, subset, destination)
            for mode, p in (("matched-particles", 1), ("matched-particles", .1), ("segments", .1)):
                files, paths = track_sweep.match_outputs(str(subset), p, mode, True)
                self.assertEqual(len(files), 7)
                self.assertTrue(set(paths.values()).isdisjoint(track_sweep.DETECTIONS.values()))
            self.assertEqual(track_sweep.match_outputs(str(subset), 1, "segments", True)[1],
                             track_sweep.DETECTIONS)

    def test_frame_sweep_passes_trial_detections_and_caches_selection_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial = Path(tmp, "trial.pkl")
            det = {s: str(Path(tmp, s + ".pkl")) for s in ("left", "right")}
            stages = []

            def run_stage(stage, cmd, cwd):
                stages.append(cmd)
                return True, ""

            with (patch.object(detection_sweep, "paths", return_value=(det, det, det, None, str(trial))),
                  patch.object(detection_sweep, "run_stage", side_effect=run_stage),
                  patch.object(detection_sweep, "count_det_points", return_value=0),
                  patch.object(detection_sweep, "append_row"), patch.object(sweep_cache, "evaluate_trial"),
                  patch.object(sweep_cache, "record_stage") as record,
                  patch.object(sweep_cache, "output_digest", return_value="test")):
                detection_sweep.run_combo(.1, 1, ("a", "b", "c", "d", "e"), continuity=True)
            self.assertEqual(stages[-1][-3:], ["--stereo-continuity", "--left-detections=" + det["left"],
                                                "--right-detections=" + det["right"]])
            self.assertIn(str(Path(tmp, "trial_dy.npz")), record.call_args.args[0])

    def test_plot_anchor_requires_same_experiment_and_current_reference(self):
        from wave_modeling.plot_thin_density_sweep import anchor_row
        sample = {"p": ".1", "seed": "1", "input_sha256": "segment-v2", "status": "ok"}
        full = dict(sample, p="1", reference_sha256="good")
        self.assertEqual(anchor_row([sample], [full]), full)
        switched = dict(full, seed="2", reference_sha256="changed", status="failed@validation")
        self.assertIsNone(anchor_row([sample, full, switched]))
        with self.assertRaisesRegex(ValueError, "different reference archive"):
            anchor_row([sample, switched], [full])
        for source, reference in (([sample], [dict(full, input_sha256="visibility-v2")]),
                                  ([dict(sample, input_sha256="")], [dict(full, input_sha256="")])):
            with self.assertRaisesRegex(ValueError, "same signed sweep"):
                anchor_row(source, reference)

    def test_joint_plot_shows_sjtu_reference_values_and_separates_missing_series(self):
        from wave_modeling.plot_thin_density_sweep import plot, plt
        failed = {"p": "0.1", "seed": "1", "q": "0.01", "status": "insufficient_pairs", "n_3d_seg": "3"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close") as closed:
            plot([failed], [failed], None, Path(tmp, "sweep.png"), joint=True)
            fig = closed.call_args.args[0]
        self.addCleanup(plt.close, fig)
        counts, peaks, speed, heights = fig.axes
        def coordinates(ax, label, axis):
            line = next(line for line in ax.lines if line.get_label() == label)
            return (line.get_xdata() if axis == "x" else line.get_ydata())[0]
        self.assertEqual(coordinates(counts, "1% joint retention", "x"), .01)
        self.assertEqual(coordinates(peaks, "100% peak rate", "y"), 100)
        self.assertEqual(coordinates(speed, "Third-order Stokes (1997)", "y"), 1997)
        self.assertEqual(coordinates(speed, "Linear deep water (1977)", "y"), 1977)
        self.assertAlmostEqual(coordinates(heights, "Sinusoid (28.3 mm)", "y"), 40 / np.sqrt(2))
        self.assertNotEqual(coordinates(speed, "Segment unavailable", "y"),
                            coordinates(speed, "Framewise unavailable", "y"))


if __name__ == "__main__":
    unittest.main()
