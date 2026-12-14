"""Regression tests for train-only geometry, fold feature routing and crop sharing."""
import importlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from .audit_forliu_predictions import classify, verify, verify_raw_partitions
from .compare_forliu_paired import METHODS, paired_metrics
from .datasets import ForLiuAdapter, SUSTech1123Adapter
from .eval_forliu_blind_sparse import extract_seed_crops_blind
from .fold_geometry import GeometryRidge, forliu_folds, sustech_fold


def _b1():
    ds = ForLiuAdapter.__new__(ForLiuAdapter)
    ds.h0 = ds.w0 = 500
    ds.b1_frs = list(range(10, 60, 5))
    ds.project_left = lambda xyz: 200 + xyz[:, [0, 2]]
    ds.project_right = lambda xyz: ds.project_left(xyz) + xyz[:, 1:2] / 3.
    ds.b1_meta = pd.DataFrame({"group_id": np.arange(40) // 2})
    ds.b1_tracks_raw = []
    t = np.arange(60)
    for x, z in np.random.default_rng(7).uniform(-100, 100, (40, 2)):
        y = .05*x - .1*z + 4*np.sin(t/7 + x) + np.sin(z)
        ds.b1_tracks_raw.append(np.column_stack((t, x + t/20, y, z + np.cos(t/7))))
    return ds


class TrainOnlyGeometryTest(unittest.TestCase):
    def test_paired_errors_match_by_identity_and_use_one_scoring_normal(self):
        keys = pd.DataFrame(dict(track_id=[1, 2, 3], group_id=[10, 20, 30],
                                 frame=[1, 1, 1], n_center=[1, 2, 5]))
        old = SimpleNamespace(test=keys, score_normal=np.array([0., 0., 1.]))
        new = SimpleNamespace(test=keys.iloc[[2, 1]].reset_index(drop=True), seed=42, fraction=.05,
                              normal=old.score_normal, score_normal=np.array([.6, 0., .8]))
        p = dict(score_truth=np.array([0., 1., 2.]), supported=np.ones(3, bool))
        q = dict(score_truth=np.array([2., 1.]), supported=np.ones(2, bool))
        for method, historical in METHODS.items():
            p[historical] = p["score_truth"] + [20., 4., 2.]
            q[method] = q["score_truth"] + [1.6, 3.2]
        fit = dict(common_rmse_mm=dict.fromkeys(METHODS, .8*np.sqrt(10.)))
        rows = list(paired_metrics(old, new, p, q, fit))
        self.assertEqual([r["n"] for r in rows[:3]], [2, 1, 1])
        self.assertEqual([r["old_mm"] for r in rows[1:3]], [4., 2.])
        np.testing.assert_allclose([r["delta_mm"] for r in rows], 0., atol=1e-12)

    def test_sparse_singletons_excluded_before_fitting_and_scoring(self):
        ds = _b1()
        original, = ds.sparse_splits(42, fractions=(1.,))
        ids = [original.train.track_id.iloc[0], original.test.track_id.iloc[0]]
        for tid in ids:
            tr = ds.b1_tracks_raw[tid - 100000]
            # Still a long track before the stereo visibility filter.
            tr[np.isin(tr[:, 0], ds.b1_frs[1:]), 1] += 2000
        old, = ds.sparse_splits(42, fractions=(1.,), legacy_singletons=True)
        new, = ds.sparse_splits(42, fractions=(1.,))
        self.assertEqual(old.pool_size, new.pool_size)
        for tid, before, after in zip(ids, (old.train, old.test), (new.train, new.test)):
            singleton = before.loc[before.track_id == tid]
            self.assertEqual(singleton.n_center.tolist(), [1])
            self.assertEqual(singleton.eta_dyn.tolist(), [0.])
            self.assertNotIn(tid, set(after.track_id))
            self.assertTrue((after.n_center >= 2).all())
        for fold in forliu_folds(ds, new):
            self.assertFalse(set(fold.rows.track_id).intersection(ids))
        ds.b1_tracks_raw[ids[0] - 100000][10, 2] += 100
        other, = ds.sparse_splits(42, fractions=(1.,))
        np.testing.assert_array_equal(new.center, other.center)
        np.testing.assert_array_equal(new.normal, other.normal)

    def test_partition_audit_rejects_swapped_outer_and_inner_ids(self):
        ds = _b1()
        s, = ds.sparse_splits(42, fractions=(1.,))
        folds = [f.audit() for f in forliu_folds(ds, s)]
        outer = dict(seed=42, fraction=1., center=s.center, normal=s.normal, score_normal=s.score_normal,
                     train_groups=list(s.train.group_id.unique()), test_groups=list(s.test.group_id.unique()))
        verify_raw_partitions(ds, s, outer, folds, "b1")
        folds[0]["valid_groups"][0] = int(s.test.group_id.iloc[0])
        with self.assertRaisesRegex(ValueError, "valid_groups"):
            verify_raw_partitions(ds, s, outer, folds, "b1")

    def test_published_verifier_rejects_consistent_but_leaky_inner_folds(self):
        audit = importlib.import_module("wave_modeling.validation.20261212.verify")
        source = audit.ROOT / "forliu_blind_sparse_meta.json"
        meta = json.loads(source.read_text(encoding="utf-8"))
        audit.verify_forliu_folds(meta)
        outer = meta["swallow_audit"][0]
        a, b = outer["train_groups"][0], outer["test_groups"][0]
        for fold in meta["fold_audit"][0]["folds"]:
            for key in ("train_groups", "valid_groups"):
                fold[key] = [b if x == a else x for x in fold[key]]
        with self.assertRaisesRegex(ValueError, "inner identities"):
            audit.verify_forliu_folds(meta)

    def test_held_group_cannot_change_inner_training_queries_or_heights(self):
        for sparse in (False, True):
            ds = _b1()
            def first_fold():
                setting = ds.sparse_splits(42, fractions=(.6,))[0] if sparse else None
                return forliu_folds(ds, setting)[0]
            before = first_fold()
            for track_id in before.rows.loc[before.valid, "track_id"].unique():
                ds.b1_tracks_raw[track_id - 100000][:, 2] += np.arange(60) * .5
            after = first_fold()
            np.testing.assert_array_equal(before.center, after.center)
            np.testing.assert_array_equal(before.normal, after.normal)
            pd.testing.assert_frame_equal(before.rows.loc[before.train], after.rows.loc[after.train])
            self.assertFalse(before.rows.loc[before.valid].equals(after.rows.loc[after.valid]))
            audit = before.audit()
            self.assertFalse(set(audit["train_groups"]) & set(audit["valid_groups"]))

    def test_oof_key_alignment_and_independent_fold_features(self):
        ds = _b1()
        setting, = ds.sparse_splits(42, fractions=(.6,))
        folds = forliu_folds(ds, setting)
        calls = []
        def features(f):
            calls.append(f.key)
            return f.rows[["u_L", "v_R"]].to_numpy()
        y = setting.train.eta_dyn.to_numpy()
        x = setting.train[["u_L", "v_R"]].to_numpy()
        decoder = GeometryRidge(device="cpu").fit(x, y, folds, features, oof_setting=setting)
        self.assertEqual(calls, [f.key for f in folds])
        self.assertEqual(decoder.info["validation_rows"], len(y))
        self.assertEqual(decoder.info["oof_fixed_alpha"], 1000.)
        self.assertTrue(np.isfinite(decoder.oof).all())
        self.assertEqual(decoder.oof.shape, y.shape)
        # Extreme changes to outer inputs must not select another alpha.
        setting.train = setting.train.iloc[::-1]
        other = GeometryRidge(device="cpu").fit(x*0., -y, folds, features, oof_setting=setting)
        self.assertEqual(decoder.info, other.info)
        np.testing.assert_allclose(decoder.oof[::-1], other.oof)
        for f in folds:
            reconstructed = f.held_tangents + np.outer(f.rows.eta_dyn[f.valid], f.normal)
            np.testing.assert_allclose(reconstructed @ setting.normal, y[f.valid], atol=1e-10)

    def test_sustech_purges_full_clusters_and_both_frame_contexts(self):
        ds = SUSTech1123Adapter.__new__(SUSTech1123Adapter)
        from pathlib import Path
        ds.base_dir = Path(".")
        ds.f2i = {fr: fr for fr in range(-4, 84)}
        ds.project_left = ds.project_right = lambda x: x[:, [0, 2]]
        frames = np.arange(80)
        ids = frames % 6
        ids[61:] = 5
        raw = pd.DataFrame(dict(frame=frames, segment_id=ids, x_mm=frames,
                                y_mm=np.sin(frames/7), z_mm=ids*.5))
        ds.df_tr16 = pd.DataFrame(dict(frame=frames, seg_id=ids))
        lookup = {"seg_to_cluster": {i: min(i, 4) for i in range(6)}}
        with patch("pandas.read_csv", return_value=raw):
            before = sustech_fold(ds, "tr16", lookup)
            raw.loc[raw.segment_id >= 4, "y_mm"] += 100
            after = sustech_fold(ds, "tr16", lookup)
        train = before.rows.loc[before.train]
        valid = before.rows.loc[before.valid]
        self.assertFalse(set(train.group_id) & set(valid.group_id))
        self.assertLess(train.frame.max()+ds.dt_frames, valid.frame.min()-ds.dt_frames)
        pd.testing.assert_frame_equal(train, after.rows.loc[after.train])
        self.assertFalse(valid.equals(after.rows.loc[after.valid]))


class CropSharingTest(unittest.TestCase):
    def test_shared_integer_crop_keeps_subpixel_inputs_and_mode_separation(self):
        ds = SimpleNamespace(sides=("L",), w0=300, h0=300)
        raw = {("L", t): np.full((300, 300), t, dtype=np.uint8) for t in (2, 6, 10)}
        masks = {key: np.zeros_like(frame, dtype=bool) for key, frame in raw.items()}
        bg = {"L": (np.zeros((300, 300)), 20.)}
        ext = SimpleNamespace(embed_dim=1, device=torch.device("cpu"))
        runner = SimpleNamespace(ext=ext, layers=("L6",))
        runner.forward_crops = lambda arr, *a, **kw: {"L6": arr[:, 30, 30:32].astype(float)}
        queries = {key: (pd.DataFrame(dict(u_L=[u], v_L=[150.], frame=[10])), None)
                   for key, u in (("a", 150.1), ("b", 150.4))}
        pack = extract_seed_crops_blind(ds, raw, masks, bg, queries, runner)
        fast = extract_seed_crops_blind(ds, raw, masks, bg, queries, runner, paired_only=True)
        self.assertEqual(fast["crops"], dict(requested=4, evaluated=2))
        self.assertEqual(pack["crops"], dict(requested=10, evaluated=5))
        for off in (0, 4):
            np.testing.assert_array_equal(pack["dino"]["masked_delta", "L", "a", off]["L6"],
                                          fast["dino"]["masked_delta", "L", "a", off]["L6"])
            np.testing.assert_array_equal(pack["pixel"]["L", "a", off], fast["pixel"]["L", "a", off])
            self.assertNotEqual(pack["offset_oracle"]["L", "a", off][0, -2],
                                pack["offset_oracle"]["L", "b", off][0, -2])
            np.testing.assert_array_equal(pack["pixel"]["L", "a", off], pack["pixel"]["L", "b", off])
            self.assertFalse(np.any(pack["dino"]["mask_only", "L", "b", off]["L6"]))
        delta = pack["dino"]
        for off in (0, 4, 8):
            a = delta["masked_delta", "L", "a", off]["L6"]
            b = delta["masked_delta", "L", "b", off]["L6"]
            np.testing.assert_array_equal(a, b)
            self.assertTrue(np.all(a > 0))


class VisibilityAuditTest(unittest.TestCase):
    def test_missing_context_cannot_hide_a_known_breach(self):
        measured = np.array([[[2., 3.]], [[np.nan, 1.]], [[64., np.nan]]])
        np.testing.assert_array_equal(classify(measured, 64), ["inside", "unknown", "breach"])

    def test_prediction_identity_precedes_scoring(self):
        test = pd.DataFrame(dict(track_id=[42, 43], group_id=[1, 2], frame=[10, 10], score_truth=[2., 3.]))
        pred = {key: test[key].to_numpy() for key in test.columns}
        pred["track_id"] = pred["track_id"][::-1]
        with self.assertRaisesRegex(AssertionError, "track_id"):
            verify(pred, SimpleNamespace(test=test), {10}, pd.DataFrame())
