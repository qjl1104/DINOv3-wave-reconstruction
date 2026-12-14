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
                         "calibration_sha256": "calib", "N": 37, "temporal_target": "training_median_only"}
        table = pd.DataFrame([ds.provenance, ds.provenance])
        ds.verify_result_rows(table)
        with self.assertRaisesRegex(ValueError, "temporal_target"):
            ds.verify_result_rows(table.drop(columns="temporal_target"))
        with self.assertRaisesRegex(ValueError, "temporal_target"):
            ds.verify_result_rows(table.assign(temporal_target="legacy_pooled"))
        ds.provenance["temporal_target"] = "legacy_pooled"
        ds.verify_result_rows(table.drop(columns="temporal_target"))
        ds.provenance["temporal_target"] = "training_median_only"
        table.loc[1, "trajectory_sha256"] = "archived"
        with self.assertRaisesRegex(ValueError, "trajectory_sha256"):
            ds.verify_result_rows(table)

    def test_sjtu_prediction_cache_checks_weights_and_targets(self):
        import hashlib

        ds = SJTURegularAdapter.__new__(SJTURegularAdapter)
        ds.provenance = {"trajectory_sha256": "source", "calibration_sha256": "calib",
                         "cohort_sha256": "rows", "N": 1, "temporal_target": "training_median_only"}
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
                archived = dict(cache)
                del archived["temporal_target"]
                with self.assertRaisesRegex(ValueError, "temporal_target"):
                    ds.verify_prediction_cache(archived, cache_path, ckpt_path)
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

    def test_crop_offset_oracle_zero_outside_crop_and_inside_hole_leakage(self):
        import cv2
        from .blind_hole_core import CROP_SZ, HALF, extract_crop_offset_oracle_row, make_hole_and_ring_masks

        w0, h0 = 800, 600
        uc, vc = 400, 300
        r_blind = 56
        hole_px, _, _, _ = make_hole_and_ring_masks(r_blind)

        # Build two full-frame masks that are IDENTICAL inside the blind-holed 256x256 ring,
        # but differ drastically inside the blind hole and outside the 256x256 crop boundary
        # (including connected components straddling both boundaries).
        full_a = np.zeros((h0, w0), dtype=np.uint8)
        # Valid outside-hole blob inside crop
        cv2.circle(full_a, (uc + 80, vc - 20), 6, 255, -1)
        # Straddling blob crossing the 256x256 right border (x = uc + 128)
        cv2.rectangle(full_a, (uc + 120, vc + 10), (uc + 170, vc + 24), 255, -1)
        # Straddling blob crossing the R=56 blind-hole rim
        cv2.rectangle(full_a, (uc - 70, vc - 6), (uc - 20, vc + 6), 255, -1)

        full_b = full_a.copy()
        # Mutate outside-crop extension and inside-hole core drastically in full_b
        cv2.rectangle(full_b, (uc + 128, vc - 80), (uc + 260, vc + 90), 255, -1)
        full_b[vc - 30:vc + 30, uc - 30:uc + 30] = 255

        def _crop_mask(full_m: np.ndarray) -> np.ndarray:
            pad = cv2.copyMakeBorder(full_m, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)
            cm = pad[vc:vc + CROP_SZ, uc:uc + CROP_SZ].copy()
            cm[hole_px] = 0
            return cm

        row_a = extract_crop_offset_oracle_row(_crop_mask(full_a), float(uc), float(vc), w0, h0)
        row_b = extract_crop_offset_oracle_row(_crop_mask(full_b), float(uc), float(vc), w0, h0)
        np.testing.assert_array_equal(row_a, row_b)

    def test_sample_key_alignment_invariance_under_row_reversal(self):
        from .eval_visual_physics_coupling import align_predictions_by_sample_keys

        df_orig = pd.DataFrame({
            "frame": [400, 402, 404, 406],
            "seg_id": [10, 10, 21, 35],
            "u_mm": [-120.4, -118.1, 45.2, 80.7],
            "v_mm": [30.2, 33.9, -50.6, 140.0],
            "eta_mm": [12.0, 8.5, -19.0, 4.2],
        })
        pred_orig = np.array([11.5, 8.0, -18.2, 4.0], dtype=np.float64)

        # Reverse test sample order completely
        df_rev = df_orig.iloc[::-1].reset_index(drop=True)
        aligned_rev = align_predictions_by_sample_keys(
            df_orig["frame"].to_numpy(),
            df_orig["seg_id"].to_numpy(),
            df_orig["u_mm"].to_numpy(),
            df_orig["v_mm"].to_numpy(),
            pred_orig,
            df_rev,
        )
        rmse_orig = float(np.sqrt(np.mean((pred_orig - df_orig["eta_mm"].to_numpy()) ** 2)))
        rmse_rev = float(np.sqrt(np.mean((aligned_rev - df_rev["eta_mm"].to_numpy()) ** 2)))
        self.assertAlmostEqual(rmse_orig, rmse_rev, places=12)

        df_tampered = df_rev.copy()
        df_tampered.loc[0, "seg_id"] = 999
        with self.assertRaises(ValueError):
            align_predictions_by_sample_keys(
                df_orig["frame"].to_numpy(),
                df_orig["seg_id"].to_numpy(),
                df_orig["u_mm"].to_numpy(),
                df_orig["v_mm"].to_numpy(),
                pred_orig,
                df_tampered,
            )

    def test_raw2d_multiframe_and_observed_stencil_missing_and_overlap(self):
        from .blind_hole_core import audit_sustech_raw2d_multiframe
        from .eval_visual_physics_coupling import audit_grid_stencils

        df_te = pd.DataFrame({
            "seg_id": [1, 2, 3],
            "frame": [500, 500, 500],
            "t_s": [28.74, 28.74, 28.74],
            "u_mm": [0.0, 0.0, 0.0],
            "v_mm": [0.0, 0.0, 0.0],
            "u_L": [500.0, 500.0, 500.0],
            "v_L": [400.0, 400.0, 400.0],
            "u_R": [500.0, 500.0, 500.0],
            "v_R": [400.0, 400.0, 400.0],
        })
        # Sample 1: safe across all 3 frames (0, 4, 8)
        # Sample 2: safe at 0 and 8, but breaches halo at middle lag=4 (dist=80 >= 88-10.8=77.2)
        # Sample 3: safe at 0 and 8, but missing raw 2D record at middle lag=4 -> unverified_missing
        raw2d_pack = {
            "seg_to_lr": {1: (11, 21), 2: (12, 22), 3: (13, 23)},
            "track_uv": {
                "L": {
                    (11, 500): (505.0, 402.0), (11, 496): (512.0, 405.0), (11, 492): (520.0, 410.0),
                    (12, 500): (505.0, 400.0), (12, 496): (580.0, 400.0), (12, 492): (510.0, 400.0),
                    (13, 500): (504.0, 400.0), (13, 492): (510.0, 400.0),
                },
                "R": {
                    (21, 500): (503.0, 401.0), (21, 496): (508.0, 403.0), (21, 492): (515.0, 405.0),
                    (22, 500): (503.0, 400.0), (22, 496): (505.0, 400.0), (22, 492): (508.0, 400.0),
                    (23, 500): (502.0, 400.0), (23, 496): (505.0, 400.0), (23, 492): (507.0, 400.0),
                },
            },
        }
        aud = audit_sustech_raw2d_multiframe(
            df_te, w0=1200, h0=900, raw2d_pack=raw2d_pack, r_blind=88, offsets=(0, 4, 8), halo_px=10.8
        )
        self.assertEqual(aud["n_verified_safe"], 1)
        self.assertEqual(aud["n_halo_breach"], 1)
        self.assertEqual(aud["n_unverified_missing"], 1)
        self.assertTrue(aud["mask_verified_safe"][0])
        self.assertTrue(aud["mask_halo_breach"][1])
        self.assertTrue(aud["mask_unverified_missing"][2])

        # All lag inputs must be known. The missing left view at lag 4 in
        # sample 3 must remove every node even where its query geometry looks safe.
        raw2d_pack["footprints"] = {
            (side, tid, fr): np.array([pt]) for side, tracks in raw2d_pack["track_uv"].items()
            for (tid, fr), pt in tracks.items()
        }
        guv = np.array([[500., 400.], [590., 400.]])
        xy = np.array([[0., 0.], [80., 0.]])
        z = np.array([[15., 1.e7]])

        def evaluate():
            return audit_grid_stencils(df_te, 1200, 900, raw2d_pack, xy, guv, guv,
                                       np.array([500]), np.array([28.74]), z, 2*z, 56, (0, 4))
        data = evaluate()
        checked = data[data.template == "Observed"].reset_index(drop=True)
        self.assertAlmostEqual(checked.visual[0], 15.)
        self.assertAlmostEqual(checked.mask_only[0], 30.)
        self.assertEqual(checked.overlap_weight[0], 0.)
        self.assertFalse(checked.supported[2])
        self.assertTrue(np.isnan(checked.visual[2]))
        self.assertFalse(checked.fallback.any())
        query = data[data.template == "Query"]
        self.assertEqual(query.missing_track_weight.iloc[2], 1.)
        raw2d_pack["footprints"].clear()
        changed = evaluate()
        np.testing.assert_array_equal(query.visual, changed[changed.template == "Query"].visual)
        self.assertFalse(changed[changed.template == "Observed"].supported.any())

    def test_training_envelope_excludes_unseen_lag_and_either_camera_rim(self):
        from .eval_visual_physics_coupling import training_envelope, envelope_stencil
        frames = np.arange(100, 106)
        df = pd.DataFrame(dict(seg_id=1, frame=frames, u_L=50., v_L=50., u_R=50., v_R=50.))
        pack = {"seg_to_lr": {1: (7, 8)}, "track_uv": {
            s: {(tid, f): (50., 50.) for f in frames} for s, tid in (("L", 7), ("R", 8))}}
        limits = training_envelope(df, pack, (0, 4))
        pack["track_uv"]["L"][7, 99] = (900., 500.)
        pack["track_uv"]["R"][8, 106] = (-50., 500.)
        pack["track_uv"]["R"][88, 104] = (-500., 500.)
        again = training_envelope(df, pack, (0, 4))
        self.assertEqual(limits.keys(), again.keys())
        for k in limits:
            np.testing.assert_array_equal(limits[k], again[k])
        grid = {"L": np.array([[50., 50.], [50., 50.], [250., 50.]]),
                "R": np.array([[50., 50.], [100., 50.], [250., 50.]])}
        q = {s: np.array([50., 50.]) for s in grid}
        keep = envelope_stencil(q, grid, 56, limits, [0, -16])
        np.testing.assert_equal(keep, [[True, False, True], [False]*3])

    def test_dilated_component_intersection_regressions(self):
        import cv2
        from .blind_hole_core import component_footprint, footprint_hits_crop
        gray = np.zeros((160, 160), np.uint8)
        self.assertIsNone(component_footprint(gray, 80, 80))
        cv2.circle(gray, (80, 80), 6, 255, -1)
        pixels = component_footprint(gray, 80, 80)
        self.assertTrue(footprint_hits_crop(pixels, [[126, 80]], 56)[0])
        # Rounded target and grid centers, and measured dilated pixels from
        # frame 809/segment 116/right/node 94 and 459/108/left/nodes 44,56.
        for target, node, px, radius in (
            ((590.884, 812.348), (636, 812), (580, 808), 56),
            ((813.820, 845.852), (744, 815), (824, 852), 88),
            ((813.820, 845.852), (830, 771), (811, 857), 88),
        ):
            self.assertLess(np.linalg.norm(np.subtract(target, node)), radius-10.8)
            self.assertTrue(footprint_hits_crop(np.array([px]), [node], radius)[0])
        for x, hit in ((-129, False), (-128, True), (56, False), (57, True), (128, False)):
            self.assertEqual(footprint_hits_crop(np.array([[x, 0]]), [[0, 0]], 56)[0], hit)

    def test_signed_grid_rejects_changed_payload(self):
        import json
        from .eval_visual_physics_coupling import grid_payload_digest, verify_grid_cache_signature
        signature = {"grid_inputs_sha256": "input"}
        data = {"cache_signature_json": np.array(json.dumps(signature)), "r56_Z_wave": np.arange(5)}
        self.assertFalse(verify_grid_cache_signature(data, signature))
        data["payload_sha256"] = np.array(grid_payload_digest(data))
        self.assertTrue(verify_grid_cache_signature(data, signature))
        data["r56_Z_wave"] = data["r56_Z_wave"][::-1]
        self.assertFalse(verify_grid_cache_signature(data, signature))

    def test_demodulation_recounts_independent_windows(self):
        from .eval_blind_dense_wavefield import frequency_support
        t = np.r_[20. + np.arange(60)/25., 28., 29.]
        y = np.sin(2*np.pi*t)[:, None]
        sel = np.ones_like(y, dtype=bool)
        d = frequency_support(y, t, sel, ~sel)
        self.assertEqual(d["all"]["pooled_effective_by_window"]["test"]["cells"], 2)
        self.assertEqual(d["test"]["effective"]["cells"], 0)
        self.assertIsNone(d["test"]["peak_hz"])
        self.assertEqual(d["transition"]["effective"]["cells"], 60)
        self.assertAlmostEqual(d["transition"]["peak_hz"], 1., delta=.03)
        self.assertEqual(d["all"]["no_bright"]["cells"], 0)

    def test_duplicate_target_and_changed_frame_rejected(self):
        from .eval_visual_physics_coupling import align_predictions_by_sample_keys
        from .blind_hole_core import sustech_input_digest
        from types import SimpleNamespace

        df = pd.DataFrame(dict(frame=[809, 809], seg_id=[116, 116], u_mm=[0., 0.], v_mm=[1., 1.]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            align_predictions_by_sample_keys([809, 813], [116, 116], [0., 0.], [1., 1.], [2., 3.], df)
        with TemporaryDirectory() as td:
            path = Path(td)
            a, b = path / "809.bmp", path / "813.bmp"
            a.write_bytes(b"aaaa")
            b.write_bytes(b"bbbb")
            ds = SimpleNamespace(map_l={809: a}, map_r={809: a}, base_dir=path, test_wt_perm={},
                                 calib=dict.fromkeys(("K1","K2","R","T","D1","D2"), np.eye(3)),
                                 df_primary=df, df_tr14=df, df_tr16=df)
            with patch("wave_modeling.visual_wave.blind_hole_core.sha256_file",
                       side_effect=lambda p: p.read_bytes().hex() if p in (a,b) else "same"):
                before = sustech_input_digest(ds, [809])
                ds.map_l[809] = b
                self.assertNotEqual(before, sustech_input_digest(ds, [809]))

    def test_partial_probe_refresh_preserves_unselected_datasets_and_rejects_stride_change(self):
        from .probe_blind_hole import merge_probe_tables_preserving_unselected, validate_oracle_refresh_meta

        prev_df = pd.DataFrame({
            "dataset": ["SUSTech_14to20", "ForLiu_B1toB23", "SJTU_Temporal80_20"],
            "method": ["m1", "m1", "m1"],
            "R2": [0.56, 0.14, 0.28],
        })
        new_sjtu = pd.DataFrame({
            "dataset": ["SJTU_Temporal80_20"],
            "method": ["m1"],
            "R2": [0.29],
        })
        merged = merge_probe_tables_preserving_unselected(new_sjtu, prev_df, ["SJTU_Temporal80_20"])
        self.assertEqual(merged["dataset"].tolist(), ["SUSTech_14to20", "ForLiu_B1toB23", "SJTU_Temporal80_20"])
        self.assertAlmostEqual(float(merged.loc[merged["dataset"] == "SJTU_Temporal80_20", "R2"].iloc[0]), 0.29)

        with self.assertRaises(ValueError):
            validate_oracle_refresh_meta(
                ["sjtu"], {"sjtu_train_stride": 4, "sjtu_test_stride": 3}, sjtu_train_stride=2, sjtu_test_stride=3
            )


def run_sustech_integration(out):
    """Opt-in real-image smoke test (requires SUSTech data and local DINO weights).

    Run in a separate process with an empty directory. This deliberately reduced
    training set tests the pipeline, never the published accuracy numbers.
    """
    import sys
    import torch
    from . import eval_visual_physics_coupling as grid
    from . import eval_zerodc_multilag as zdc
    from . import run_blind_hole_study as base

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(0.95, 3400*2**20/torch.cuda.get_device_properties(0).total_memory))
    ds = grid.SUSTech1123Adapter()
    ds.df_tr14 = ds.df_tr14.sample(n=160, random_state=42).sort_index().reset_index(drop=True)
    ds.df_tr16 = ds.df_tr16.sample(n=128, random_state=42).sort_index().reset_index(drop=True)
    ds.df_primary = ds.df_primary[ds.df_primary.frame.isin([459, 809])].reset_index(drop=True)
    ds.test_wt_perm = {459: 809, 809: 459}
    ids = set(zip(ds.df_primary.frame, ds.df_primary.seg_id))
    assert {(459, 108), (809, 116)} <= ids
    # Bound auxiliary virtual-gauge work while retaining each of the five lags.
    keep = set(range(-248, 63)) | set(range(-933, -909, 4)) | set(range(415, 460, 4)) | set(range(793, 814, 4))
    for mapping in (ds.map_l, ds.map_r):
        for fr in set(mapping) - keep:
            del mapping[fr]
    print("Integration only. Train:", len(ds.df_tr14), "test:", len(ids), flush=True)
    with patch.object(ds, "df_primary", pd.concat([ds.df_primary, ds.df_tr14.iloc[:1]])):
        with unittest.TestCase().assertRaisesRegex(ValueError, "shares physical clusters"):
            grid.load_sustech_raw2d_and_clusters(ds)
    print("Shared train/test cluster rejected", flush=True)
    for mod, key, radii in ((base, "RADII", (56,)), (zdc, "RADII_SCHEMEA", (88,))):
        with patch.multiple(mod, SUSTech1123Adapter=lambda: ds, BATCH_SIZE=64, **{key: radii}), \
                patch.object(sys, "argv", ["integration", "--output-dir", str(out)]):
            mod.main()
    pack = grid.load_sustech_raw2d_and_clusters(ds)
    with patch.multiple(grid, BATCH_SIZE=64, WAVE_FR_START=459, WAVE_FR_END=809,
                        WAVE_FR_STEP=350, TRAIN_GRID_FR_END=-228, STILL_FR_END=-917):
        data = grid.build_or_load_cache(ds, pack, out)
        with patch.object(grid, "StreamingDinoExtractor", side_effect=AssertionError("cache not reused")):
            reloaded = grid.build_or_load_cache(ds, pack, out)
        for r, offsets in ((56, (0, 4)), (88, (0, 4, 8, 12, 16))):
            tag = f"r{r}_"
            z = data[tag+"Z_wave"]
            assert z.shape == (2, 140) and np.isfinite(z).all()
            np.testing.assert_array_equal(z, reloaded[tag+"Z_wave"])
            mask = data[tag+"Z_wave_mask"]
            assert np.isfinite(mask).all() and not np.array_equal(z, mask)
            gain = 1/grid.compute_grid_smoother_shrinkage(data["xy_grid_mm"], data["train_grid_t"], data[tag+"Z_train"])
            pred, _ = grid.report_stencils(
                ds, pack, data["xy_grid_mm"], data["grid_uv_L"], data["grid_uv_R"], data["wave_frs"],
                data["wave_t"], z, mask, r, offsets, data[tag+"test_pred_b0"], gain,
                data[tag+"oof_meta"][-1], out, "reduced_integration_only")
            assert pred.supported.all() and np.isfinite(pred.visual).all()
        import json
        sig = json.loads(str(data["cache_signature_json"]))
        assert grid.verify_grid_cache_signature(data, sig)
        reloaded["r56_Z_wave"] = reloaded["r56_Z_wave"][::-1]
        assert not grid.verify_grid_cache_signature(reloaded, sig)
        print("Reordered grid payload rejected", flush=True)
        ds.map_l[809] = ds.map_l[813]
        with unittest.TestCase().assertRaisesRegex(ValueError, "stale or unsigned"):
            grid.build_or_load_cache(ds, pack, out)
    peak = torch.cuda.max_memory_reserved()/2**20 if torch.cuda.is_available() else 0.
    print(f"PASS: grid cache hit, frame substitution rejected; peak reserved {peak:.0f} MiB", flush=True)


if __name__ == "__main__":
    unittest.main()
