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


class BlindHoleLeakfreeTest(unittest.TestCase):
    def test_blind_hole_zero_interior_leakage_and_gpu_cpu_parity(self):
        import json
        import torch
        from .blind_hole_core import (
            CROP_SZ, HALF, PATCH, GPUPixelStatsExtractor,
            extract_pixel_crop_feats, make_hole_and_ring_masks,
        )

        r_blind = 56
        hole_px, px_regions, tok_in, tok_out = make_hole_and_ring_masks(r_blind)
        ty = (np.arange(CROP_SZ // PATCH) + 0.5) * PATCH
        tx = (np.arange(CROP_SZ // PATCH) + 0.5) * PATCH
        r_tok = np.hypot(tx[None, :] - HALF, ty[:, None] - HALF)
        self.assertTrue(np.all(r_tok[tok_in] >= r_blind + 8.0))
        self.assertTrue(np.all(r_tok[tok_out] >= r_blind + 56.0))

        rng = np.random.default_rng(123)
        base = rng.integers(20, 235, size=(CROP_SZ, CROP_SZ), dtype=np.uint8)
        crop_a = base.copy()
        crop_b = base.copy()
        crop_a[hole_px] = 0
        crop_b[hole_px] = 255
        # Stamp static centered blind hole
        crop_a[hole_px] = 128
        crop_b[hole_px] = 128

        f_cpu_a = extract_pixel_crop_feats(crop_a, px_regions)
        f_cpu_b = extract_pixel_crop_feats(crop_b, px_regions)
        np.testing.assert_array_equal(f_cpu_a, f_cpu_b)

        gpu_ext = GPUPixelStatsExtractor(px_regions, torch.device("cpu"))
        f_bat = gpu_ext.forward_crops(np.stack([crop_a, crop_b], axis=0))
        np.testing.assert_array_equal(f_bat[0], f_bat[1])
        np.testing.assert_allclose(f_bat[0], f_cpu_a, rtol=1e-4, atol=2e-2)
        _ = json  # keep stdlib import clean

    def test_zero_intercept_ridge_exact_zero_dc_and_group_isolation(self):
        from .blind_hole_core import ZeroInterceptRidgeDecoder, make_group_folds

        rng = np.random.default_rng(99)
        groups = np.repeat(np.arange(10), 12)
        folds = make_group_folds(groups, n_splits=5)
        for tr_m, va_m in folds:
            self.assertFalse(set(groups[tr_m]) & set(groups[va_m]))

        X = rng.normal(0.0, 1.5, size=(len(groups), 24)).astype(np.float32)
        # Deliberately add large +25 mm target mean bias to verify strict zero-DC immunity
        y = (3.0 * X[:, 0] - 2.0 * X[:, 1] + 25.0).astype(np.float32)
        dec = ZeroInterceptRidgeDecoder(n_splits=5, device="cpu").fit(X, y, groups)
        zero_pred = dec.predict(np.zeros((3, 24), dtype=np.float32))
        np.testing.assert_array_equal(zero_pred, np.zeros(3, dtype=np.float32))

    def test_swallow_stats_returns_nan_when_unpaired_and_uses_full_lookup(self):
        from .blind_hole_core import compute_swallow_stats

        df = pd.DataFrame({
            "track_id": [1, 1],
            "frame": [100, 125],  # stride 25 != dt_frames 4 -> unpaired inside df
            "u_mm": [0.0, 10.0],
            "v_mm": [0.0, 5.0],
            "eta_raw": [15.0, -15.0],
            "u_L": [400.0, 410.0],
            "v_L": [300.0, 305.0],
        })
        c0 = np.zeros(3)
        e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.array([0.0, 0.0, 1.0])
        n0 = np.array([0.0, -1.0, 0.0])
        proj = {"L": lambda xyz: np.column_stack([400.0 + xyz[:, 0] - 0.5 * xyz[:, 1], 300.0 + xyz[:, 2]])}

        sw_no_lookup = compute_swallow_stats(
            df, ("L",), proj, c0, e1, e2, n0, "eta_raw", 1.0,
            r_blind=64, id_col="track_id", dt_frames=4, full_lookup=None,
        )
        self.assertEqual(sw_no_lookup["dm_n"], 0)
        self.assertTrue(np.isnan(sw_no_lookup["frac_dm_in_hole"]))
        self.assertEqual(sw_no_lookup["frac_d0_in_hole"], 1.0)

        full_lookup = {
            (1, 100): {"L": (406.0, 300.0)},
            (1, 96): {"L": (412.0, 302.0)},
            (1, 125): {"L": (403.0, 305.0)},
            (1, 121): {"L": (490.0, 305.0)},  # 80 px away from u_L=410 -> outside R=64
        }
        sw_with_lookup = compute_swallow_stats(
            df, ("L",), proj, c0, e1, e2, n0, "eta_raw", 1.0,
            r_blind=64, id_col="track_id", dt_frames=4, full_lookup=full_lookup,
        )
        self.assertEqual(sw_with_lookup["dm_n"], 2)
        self.assertAlmostEqual(sw_with_lookup["frac_dm_in_hole"], 0.5)

    def test_grid_cache_signature_and_variance_preserved_gaussian_smoother(self):
        import json
        from .eval_visual_physics_coupling import (
            compute_grid_smoother_shrinkage,
            expected_grid_cache_signature,
            predict_spacetime_gaussian_smoother,
            verify_grid_cache_signature,
        )

        with TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "m56.npz"
            p2 = Path(tmp) / "mzdc.npz"
            p3 = Path(tmp) / "trzdc.npz"
            p1.write_bytes(b"r56_v1")
            p2.write_bytes(b"zdc_v1")
            p3.write_bytes(b"traces_v1")
            sig = expected_grid_cache_signature(p1, p2, p3)
            self.assertTrue(verify_grid_cache_signature({"cache_signature_json": np.array(json.dumps(sig))}, sig))
            self.assertFalse(verify_grid_cache_signature({}, sig))
            p1.write_bytes(b"r56_v2_retrained")
            sig_new = expected_grid_cache_signature(p1, p2, p3)
            self.assertFalse(verify_grid_cache_signature({"cache_signature_json": np.array(json.dumps(sig))}, sig_new))

        # Plane wave on regular grid: verify variance-preservation restores Gaussian passband loss
        u_ax = np.arange(-200.0, 201.0, 40.0)
        v_ax = np.arange(-200.0, 201.0, 40.0)
        uu, vv = np.meshgrid(u_ax, v_ax)
        xy_grid = np.column_stack([uu.ravel(), vv.ravel()])
        t_grid = np.arange(0.0, 4.0, 0.04)
        k_wave = 2.0 * np.pi / 800.0
        w_wave = 2.0 * np.pi * 1.45
        Z_clean = 30.0 * np.cos(k_wave * xy_grid[None, :, 1] - w_wave * t_grid[:, None])

        shrink = compute_grid_smoother_shrinkage(xy_grid, t_grid, Z_clean, sigma_xy=80.0, sigma_t=0.06)
        self.assertLess(shrink, 0.80)
        self.assertGreater(shrink, 0.60)

        q_pts = np.column_stack([
            np.zeros(40),
            np.linspace(-100.0, 100.0, 40),
            np.linspace(0.8, 3.2, 40),
        ])
        y_true = 30.0 * np.cos(k_wave * q_pts[:, 1] - w_wave * q_pts[:, 2])
        p_raw = predict_spacetime_gaussian_smoother(xy_grid, t_grid, Z_clean, q_pts, sigma_xy=80.0, sigma_t=0.06)
        p_vp = p_raw / shrink
        err_raw = float(np.sqrt(np.mean((p_raw - y_true) ** 2)))
        err_vp = float(np.sqrt(np.mean((p_vp - y_true) ** 2)))
        self.assertLess(err_vp, err_raw * 0.25)


if __name__ == "__main__":
    unittest.main()
