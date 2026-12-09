"""Regression tests for signed height, temporal deletions and low-density comparisons."""
import hashlib
import io
import json
import os
import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from eval_recon_baselines import FixedHoldout, eval_delaunay
from eval_time_deletion import omit_interval
import run_real_pinn as rrp
from run_real_pinn import elevation_sign, pca_plane_coords, prepare_split_tracks


class PhysicsReviewTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
