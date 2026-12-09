"""Small regression cases for benchmark controls and sparse geometry."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from .datasets import (
    BENCHMARK_OUTPUTS, DEFAULT_SJTU_PKL, ForLiuAdapter, SJTURegularAdapter, benchmark_output_dir,
    fit_mean_plane, make_wrong_time_perm,
)
from .decoders import GaussianBlendFusion


class WrongTimeTest(unittest.TestCase):
    def test_exact_test_permutation(self):
        frames = np.array([2, 4, 8, 17, 30, 34, 38, 40])
        perm = make_wrong_time_perm(frames, 12, seed=42)
        self.assertEqual(set(perm.values()), set(frames))
        self.assertTrue(all(abs(fr - replacement) >= 12 for fr, replacement in perm.items()))
        self.assertEqual(perm, make_wrong_time_perm(frames, 12, seed=42))
        with self.assertRaises(ValueError):
            make_wrong_time_perm([1, 2, 3], 12, seed=42)


class SparseGeometryTest(unittest.TestCase):
    def test_alternate_sjtu_input_keeps_a_separate_output_directory(self):
        import hashlib

        self.assertEqual(benchmark_output_dir(DEFAULT_SJTU_PKL), BENCHMARK_OUTPUTS)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tracks.pkl"
            path.write_bytes(b"reviewed trajectories")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(benchmark_output_dir(path), BENCHMARK_OUTPUTS / f"sjtu_{digest[:12]}")
            self.assertEqual(benchmark_output_dir(path, Path(directory)), Path(directory))

    def test_heldout_tracks_cannot_change_fitted_plane_or_training_queries(self):
        rng = np.random.default_rng(7)
        ds = ForLiuAdapter.__new__(ForLiuAdapter)
        ds.h0 = ds.w0 = 1000
        ds.b1_frs = list(range(0, 60, 2))
        ds.project_left = lambda x: np.column_stack((500 + x[:, 0], 500 + x[:, 2]))
        ds.project_right = lambda x: ds.project_left(x) + np.column_stack((x[:, 1] / 5, x[:, 1] / 8))
        ds.b1_tracks_raw = []
        for _ in range(80):
            t = np.arange(60)
            x, z = rng.uniform(-80, 80, 2)
            y = .1 * x - .05 * z + np.sin(t / 5 + x / 9)
            ds.b1_tracks_raw.append(np.column_stack((t, x + t / 20, y, z + np.cos(t / 7))))
        low, high = ds.sparse_splits(42, fractions=(.05, 1.0))
        low_alone, = ds.sparse_splits(42, fractions=(.05,))
        np.testing.assert_array_equal(low.score_normal, high.normal)
        np.testing.assert_array_equal(low_alone.score_normal, high.normal)
        np.testing.assert_allclose(low.score_predictions(low.test.eta_dyn.to_numpy()), low.test.score_truth)
        self.assertEqual((low.selected_tracks, low.pool_size, low.train.track_id.nunique()), (3, 60, 3))
        with self.assertRaisesRegex(ValueError, "1/60 selected tracks"):
            ds.sparse_splits(42, fractions=(.02,))
        self.assertTrue(low.test[["track_id", "frame"]].equals(high.test[["track_id", "frame"]]))
        self.assertFalse(set(low.train.track_id) & set(low.test.track_id))
        np.testing.assert_allclose(low.test.score_truth, high.test.score_truth)
        np.testing.assert_allclose(high.score_predictions(high.test.eta_dyn.to_numpy()), low.test.score_truth)
        for tid in low.test.track_id.unique():
            ds.b1_tracks_raw[tid - 100000][:, 2] += 3
        ds.b1_tracks_raw[low.test.track_id.iloc[0] - 100000][:, 1] += 2000
        low_after, _ = ds.sparse_splits(42, fractions=(.05, 1.0))
        np.testing.assert_array_equal(low.score_normal, low_after.score_normal)
        np.testing.assert_array_equal(low.center, low_after.center)
        np.testing.assert_array_equal(low.normal, low_after.normal)
        self.assertTrue(low.train.equals(low_after.train))

    def test_perfect_plane_and_unidentifiable_plane(self):
        x, z = np.meshgrid(np.arange(4.), np.arange(3.))
        xyz = np.column_stack((x.ravel(), np.full(x.size, 3.), z.ravel()))
        center, normal = fit_mean_plane(xyz)
        np.testing.assert_allclose((xyz - center) @ normal, 0.0, atol=1e-12)
        self.assertLess(normal[1], 0)
        for points in (xyz[:2], xyz[:4], np.tile(xyz[0], (30, 1))):
            with self.assertRaisesRegex(ValueError, "mean plane needs"):
                fit_mean_plane(points)

    def test_sparse_only_does_not_open_cross_block_or_fit_full_b1(self):
        import pickle
        import cv2

        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "calibration").mkdir()
            (path / "stereo").mkdir()
            np.savez(path / "calibration" / "forliu_1280x800.npz", R=np.eye(3), T=np.zeros(3))
            cv2.imwrite(str(path / "22505-100001.bmp"), np.zeros((8, 8), np.uint8))
            with (path / "stereo" / "tracks_3d.pkl").open("wb") as fp:
                pickle.dump([], fp)
            with patch.object(ForLiuAdapter, "_load_block_df", side_effect=AssertionError):
                ds = ForLiuAdapter(path, path, path, sparse_only=True)
            self.assertEqual(ds.b1_tracks_raw, [])

    def test_sjtu_render_rejects_other_data_with_same_count(self):
        ds = SJTURegularAdapter.__new__(SJTURegularAdapter)
        ds.pkl_path = Path("selected.pkl")
        ds.provenance = {"trajectory_sha256": "selected", "cohort_sha256": "test",
                         "calibration_sha256": "calib", "N": 37}
        table = pd.DataFrame([ds.provenance, ds.provenance])
        ds.verify_result_rows(table)
        table.loc[1, "trajectory_sha256"] = "archived"
        with self.assertRaisesRegex(ValueError, "trajectory_sha256"):
            ds.verify_result_rows(table)

    def test_sjtu_prediction_cache_checks_weights_and_targets(self):
        import hashlib

        ds = SJTURegularAdapter.__new__(SJTURegularAdapter)
        ds.provenance = {"trajectory_sha256": "source", "calibration_sha256": "calib",
                         "cohort_sha256": "rows", "N": 1}
        ds.df_test = pd.DataFrame({"frame": [4], "u_mm": [0.], "v_mm": [1.], "eta_mm": [2.]})
        with TemporaryDirectory() as directory:
            ckpt_path = Path(directory) / "model.pt"
            cache_path = Path(directory) / "predictions.npz"
            ckpt_path.write_bytes(b"evaluated model")
            digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            np.savez(cache_path, **ds.provenance, frame=[4], u_mm=[0.], v_mm=[1.],
                     y_te=[2.], checkpoint_sha256=digest)
            with np.load(cache_path) as cache:
                self.assertEqual(ds.verify_prediction_cache(cache, cache_path, ckpt_path), digest)
                with self.assertRaises(AssertionError):
                    ds.verify_prediction_cache(cache, cache_path, ckpt_path, height_sign=-1)
                ckpt_path.write_bytes(b"other model")
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    ds.verify_prediction_cache(cache, cache_path, ckpt_path)

    def test_triangle_and_unavailable_spatial_prediction(self):
        fuse = GaussianBlendFusion().fuse_frame
        triangle = np.array([[0., 0.], [1., 0.], [0., 1.]])
        z = np.array([1., 2., 3.])
        q, visual = np.array([[.2, .2], [2., 2.]]), np.array([7., 8.])
        _, spatial, inside = fuse(triangle, z, q, visual)
        np.testing.assert_array_equal(inside, [True, False])
        self.assertAlmostEqual(spatial[0], 1.6)
        mixed, spatial, inside = fuse(triangle[:0], z[:0], q, visual)
        self.assertTrue(np.isnan(spatial).all())
        np.testing.assert_array_equal(mixed, visual)
        self.assertFalse(inside.any())
        collinear = np.array([[0., 0.], [1., 0.], [2., 0.]])
        _, spatial, inside = fuse(collinear, z, q, visual)
        np.testing.assert_array_equal(spatial, [1., 3.])
        self.assertFalse(inside.any())


if __name__ == "__main__":
    unittest.main()
