"""Identity, audit denominator and cache binding regressions without external data."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .blind_hole_core import build_sjtu_full_lookup_and_ids, make_group_folds
from .datasets import ForLiuAdapter, _forliu_group_table, verify_forliu_stereo
from .eval_forliu_blind_sparse import audit_forliu_swallow
from .probe_blind_hole import file_digest, probe_signature, validate_probe_cache


class IdentitySplitTests(unittest.TestCase):
    def test_stereo_group_partition_and_trajectory_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tracks = [np.array([[i], [i + 2]]) for i in range(3)]
            meta = pd.DataFrame(dict(segment=[0, 1, 2], left_id=[8, 8, 9], right_id=[3, 4, 4],
                                     start_frame=[0, 1, 2], end_frame=[2, 3, 4], observations=[2]*3))
            meta.to_csv(root / "matched_segments.csv", index=False)
            ids = pd.DataFrame(dict(track_id=[0, 1, 2], group_id=[5]*3))
            ids.to_csv(root / "track_groups.csv", index=False)
            self.assertEqual(_forliu_group_table(root, tracks).group_id.nunique(), 1)
            with self.assertRaisesRegex(ValueError, "metadata"):
                _forliu_group_table(root, tracks[::-1])
            ids.loc[2, "group_id"] = 6
            ids.to_csv(root / "track_groups.csv", index=False)
            with self.assertRaisesRegex(ValueError, "group_id"):
                _forliu_group_table(root, tracks)

    def test_equal_span_trajectory_swap_rejected(self):
        tracks = [np.array([[0, x, 0, 10], [1, x, 0, 10]]) for x in (1., 2.)]
        meta = pd.DataFrame(dict(left_id=[0, 1], right_id=[0, 1]))
        raw = {side: {i: {f: ((i + off)/10, 0.) for f in (0, 1)} for i in (0, 1)}
               for side, off in (("left", 1), ("right", 0))}
        calib = dict(K1=np.eye(3), K2=np.eye(3), R1=np.eye(3), R2=np.eye(3),
                     D1=np.zeros(5), D2=np.zeros(5), P2=np.c_[np.eye(3), [-1, 0, 0]])
        verify_forliu_stereo(tracks, meta, raw, calib)
        with self.assertRaisesRegex(ValueError, "raw stereo"):
            verify_forliu_stereo(tracks[::-1], meta, raw, calib)

    def test_nested_disjoint_groups_and_common_keys(self):
        ds = ForLiuAdapter.__new__(ForLiuAdapter)
        ds.h0 = ds.w0 = 1000
        ds.b1_frs = list(range(60))
        ds.project_left = ds.project_right = lambda xyz: xyz[:, [0, 2]] + 500
        ds.b1_meta = pd.DataFrame({"group_id": np.repeat(np.arange(80), 2)})
        rng = np.random.default_rng(11)
        ds.b1_tracks_raw = []
        for x, z in rng.uniform(-80, 80, (80, 2)):
            for t in (np.arange(30), np.arange(30, 60)):
                ds.b1_tracks_raw.append(np.c_[t, x+t/40, np.sin(t), z+np.cos(t)])
        for seed in (42, 43, 44):
            previous = set()
            splits = ds.sparse_splits(seed, (.1, .25, 1.))
            for split in splits:
                current = set(split.train.group_id)
                self.assertTrue(previous < current)
                self.assertFalse(current & set(split.test.group_id))
                self.assertEqual(split.train.track_id.nunique(), 2*len(current))
                self.assertTrue(split.test[["track_id", "frame"]].equals(splits[0].test[["track_id", "frame"]]))
                groups = split.train.group_id.to_numpy()
                for train, valid in make_group_folds(groups):
                    self.assertFalse(set(groups[train]) & set(groups[valid]))
                previous = current

    def test_multiframe_counts_missing_breach_and_rounding(self):
        ds = SimpleNamespace(w0=30, h0=30, sides=("L", "R"))
        df = pd.DataFrame(dict(track_id=[1, 2, 3], frame=10, u_L=10.7, v_L=10., u_R=10.7, v_R=10.))
        lookup = {(i, f): {"L": (14.9, 10.), "R": (14.9, 10.)}
                  for i in (1, 2, 3) for f in (10, 6, 2)}
        del lookup[2, 2]["L"]
        del lookup[3, 2]["L"]
        lookup[3, 6]["R"] = (16., 10.)
        mask = np.zeros((30, 30), bool)
        mask[10, 15:20] = True
        masks = {(s, f): mask for s in ds.sides for f in (10, 6, 2)}
        result = audit_forliu_swallow(ds, df, 5, lookup, masks)
        self.assertEqual(result["three_frames"]["center"], dict(total=3, inside=1, breach=1, unknown=1))
        self.assertEqual(result["two_frames"]["center"]["inside"], 2)
        self.assertEqual(result["three_frames"]["connected_mask"]["breach"], 3)

    def test_unbound_sjtu_sidecar_rejected(self):
        import pickle
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pkl"
            path.write_bytes(pickle.dumps([np.zeros((30, 4))]))
            with self.assertRaises(FileNotFoundError):
                build_sjtu_full_lookup_and_ids(SimpleNamespace(pkl_path=path))
            path.with_name("source_ids.pkl").write_bytes(pickle.dumps([(1, 2)]))
            with self.assertRaisesRegex(ValueError, "Unbound"):
                build_sjtu_full_lookup_and_ids(SimpleNamespace(pkl_path=path))

    def test_probe_signature_rejects_same_size_substitutions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("model.safetensors", "config.json", "preprocessor_config.json"):
                (root / name).write_bytes(b"abc")
            df = pd.DataFrame(dict(frame=[0, 1], eta=[3., 4.]))
            def key(test=df, groups=(0, 1), perm=None, pixel=1):
                return probe_signature(df, test, groups, perm or {0: 1, 1: 0},
                                       {("L", 0): np.array([pixel])}, None, (0, 64), root)
            original = key()
            for candidate in (key(df.iloc[::-1]), key(df.assign(eta=[3., 5.])), key(groups=(1, 0)),
                              key(perm={0: 0, 1: 1}), key(pixel=2)):
                self.assertNotEqual(original, candidate)
            (root / "model.safetensors").write_bytes(b"def")
            self.assertNotEqual(original, key())
            meta = {"csv_sha256": {}}
            for name in ("blind_hole_summary.csv", "blind_hole_stratified.csv"):
                (root / name).write_bytes(b"abc")
                meta["csv_sha256"][name] = file_digest(root / name)
            validate_probe_cache(root, meta)
            (root / "blind_hole_summary.csv").write_bytes(b"def")
            with self.assertRaisesRegex(ValueError, "modified"):
                validate_probe_cache(root, meta)
