"""Run with python -m unittest discover -s particle_processing -p test_stereo_regressions.py."""
import csv
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import rematch_rectified as rr
import run_full_pipeline as pipeline
from archive_pairs import load_pair, pair_is_current, save_pair, sidecar_path
from detection_output import load_detections_pair, save_detections, save_detections_pair
import sweep_cache
import thin_tracks_density_sweep as track_sweep
from thin_tracks_density_sweep import paths


class StereoRegressionTests(unittest.TestCase):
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
                          ("TRAJ_3D", "TRAJ_IDS", "CALIB", "PINN_PT", "FINAL_PNG", "FINAL_NPZ")})
            attrs["TRAJ_IDS"] = str(sidecar_path(attrs["TRAJ_3D"], "_ids"))
            attrs["DET_META"] = [str(sidecar_path(path, "_meta")) for path in attrs["DET_V3"].values()]
            files = [p for value in attrs.values() for p in
                     (value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value])]
            for p in attrs["DET_V3"].values():
                save_detections_pair(p, [[(1, 2)]], [[[1, 2, 3, 0]]])
            save_pair(attrs["TRAJ_3D"], "_ids", [np.zeros((30, 4))], [(0, 1)])
            for f in files:
                Path(f).touch()
                os.utime(f, (200, 200))
            backup = root / "before-update"
            with (patch.multiple(pipeline, ROOT=tmp, REAL_RUN=tmp, BASELINE_BAK=backup, FORCE=False, **attrs),
                  patch.object(pipeline, "checkpoint_matches", return_value=True),
                  patch.object(pipeline, "field_matches", return_value=True)):
                def stages():
                    with patch.object(pipeline, "run") as run:
                        pipeline.main()
                        return {call.args[0].split()[0] for call in run.call_args_list}

                self.assertEqual(stages(), {"4/6", "4b/6"})
                for path in map(Path, files):
                    if str(path) != attrs["CALIB"]:
                        self.assertEqual((backup / path.relative_to(root)).read_bytes(), path.read_bytes())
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
