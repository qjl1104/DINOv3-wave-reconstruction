import tempfile
import unittest
from pathlib import Path

import numpy as np

from particle_processing.archive_pairs import save_pair
from wave_modeling.eval_pinn_holdout import centered_prediction, truncation_experiment
from wave_modeling.field_support import (frame_trees, grid_distances, interpolation_support,
                                        point_distances, support_scores)
from wave_modeling.run_real_pinn import (
    OUT, PKL, adjust_short_tracks, checkpoint_basis, file_sha256, harmonic_offset,
    prepare_data_split, split_by_cluster, split_trajectories, validate_target,
)


class HoldoutTests(unittest.TestCase):
    def test_interpolation_requires_all_positive_weight_nodes(self):
        axes = [[0, 1, 3], [0, 2], [0, .1]]
        mask = np.ones((3, 2, 2), bool)
        mask[1, 1, 1] = False
        q = [[1, 2, 0], [1, 2, .01], [3, 2, .1], [2, 1, .1], [3.01, 0, .1],
             [1, 2, .1], [0, 0, 0], [1, 0, .1], [1, 0, -.001]]
        inside, valid = interpolation_support(axes, mask, q)
        np.testing.assert_equal(inside, [1, 1, 1, 1, 0, 1, 1, 1, 0])
        np.testing.assert_equal(valid, [1, 0, 1, 0, 0, 0, 1, 1, 0])
        with self.assertRaises(ValueError):
            interpolation_support(axes, mask, [[0, 0, np.nan]])
        with self.assertRaises(ValueError):
            interpolation_support([axes[0], [0, 0], axes[2]], mask, q)

    def test_transitive_link_through_excluded_short_segment(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tracks.pkl"
            tracks = [np.zeros((length, 4)) for length in (25, 1, 25, 25)]
            ids = [(10, 20), (10, 30), (40, 30), (50, 60)]
            save_pair(p, "_ids", tracks, ids)
            _, tr, te, g, info = split_trajectories(p, 20, .5, 0, "cluster")
            self.assertEqual(g[0], g[1])
            self.assertNotEqual(g[1], g[2])
            self.assertFalse(np.intersect1d(g[tr], g[te]).size)
            self.assertEqual(info["shared_clusters"], 0)
            ck = dict(plane_centroid=np.ones(3), pca_vt=np.eye(3),
                      trajectory_sha256=file_sha256(p), split_mode="cluster", split_info=info)
            checkpoint_basis(ck, p)
            save_pair(p, "_ids", tracks, list(reversed(ids)))
            with self.assertRaisesRegex(ValueError, "Particle IDs"):
                checkpoint_basis(ck, p)

    def test_experiments_do_not_default_to_production(self):
        for modes in (("cluster", "median"), ("segment", "harmonic")):
            with self.assertRaises(ValueError):
                validate_target(PKL, OUT, "", None, 1500, *modes)
        with self.assertRaises(ValueError):
            split_by_cluster([1, 1])
        with self.assertRaises(FileNotFoundError):
            prepare_data_split("missing_trajectory.pkl", split_mode="cluster")

    def test_harmonic_offset_real_sample_times_and_rank_fallback(self):
        t = np.delete(np.arange(35), [3, 7, 21]) / 50.
        s = np.column_stack((t, t, 13 + 40*np.sin(2*np.pi*.78*t), t))
        original = s.copy()
        offset, ok = harmonic_offset(s, .78)
        self.assertTrue(ok)
        self.assertAlmostEqual(offset, 13.)
        self.assertFalse(harmonic_offset(s[:3], .78)[1])
        long = np.vstack([s, s])
        adjusted, info = adjust_short_tracks([s, long], .78)
        self.assertEqual(info["adjusted"], 1)
        np.testing.assert_allclose(adjusted[0][:, 2], s[:, 2]-13, atol=1e-10)
        np.testing.assert_array_equal(s, original)
        np.testing.assert_array_equal(adjusted[1], long)
        results = truncation_experiment([np.tile(s, (10, 1))], .78)
        self.assertEqual(results[0]["windows"], 16)

    def test_predicted_centering_has_no_access_to_label_values(self):
        a = np.array([[0., 0, 5, 0], [0., 0, 1, 1]])
        b = np.array([[0., 0, 7, 1], [0., 0, 2, 2]])
        predicted = np.array([10., 12., 16.])
        actual = centered_prediction([a, b], predicted)
        a[:, 2] += 500
        np.testing.assert_allclose(actual, [-1, -.5, 2])
        np.testing.assert_allclose(centered_prediction([a, b], predicted), actual)

    def test_support_is_local_in_time_and_training_only(self):
        tr = np.array([[0., 0., 0., 0.], [600., 0., 0., .04]])
        trees = frame_trees(tr, 50)
        d = grid_distances(trees, [0, 400], [0], [.001, .02, .04], 50)
        np.testing.assert_array_equal(d[:, 0], [[0, np.inf, 600], [400, np.inf, 200]])
        held = np.array([[400., 0, 0, .04], [400., 0, 0, 0], [0, 0, 0, .02]])
        distances = point_distances(trees, held, 50)
        np.testing.assert_equal(distances, [200., 400., np.inf])
        scores = support_scores(distances, [0, 3, 4])
        self.assertEqual(scores["inside"]["n"], 1)
        self.assertEqual(scores["outside"]["n"], 2)
        self.assertAlmostEqual(scores["all"]["rmse_mm"], np.sqrt(25/3))
        from inspect_app import supported_field
        field = dict(coverage=np.ones((2, 1), bool), coverage_train_t=d < 400, eta=np.ones_like(d))
        np.testing.assert_equal(np.isfinite(supported_field(field, False)), d < 400)
