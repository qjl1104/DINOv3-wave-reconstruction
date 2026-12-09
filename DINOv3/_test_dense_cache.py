"""Regression tests for normalized feature caches. Run as a standalone test."""

import tempfile
import unittest
from pathlib import Path

import torch

from config import Config
from dataset import stereo_collate_fn
from dense_cache import DenseFeatureCache, load_dense_frame, source_images


class DenseCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cfg = Config()
        for field, name in (("DINO_LOCAL_PATH", "model"), ("LEFT_IMAGE_DIR", "left"),
                            ("RIGHT_IMAGE_DIR", "right"), ("FEATURE_CACHE_DIR", "features")):
            directory = root / name
            directory.mkdir()
            setattr(self.cfg, field, str(directory))
        self.cfg.CALIBRATION_FILE = str(root / "calibration.npz")
        Path(self.cfg.CALIBRATION_FILE).write_bytes(b"calibration")
        model = Path(self.cfg.DINO_LOCAL_PATH)
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(b"weights")
        self.left = Path(self.cfg.LEFT_IMAGE_DIR) / "left0001.bmp"
        self.right = Path(self.cfg.RIGHT_IMAGE_DIR) / "right0001.bmp"
        self.left.write_bytes(b"left")
        self.right.write_bytes(b"right")
        self.cache = DenseFeatureCache(self.cfg)

    def test_legacy_and_changed_inputs(self):
        torch.save({"feat_left": torch.ones(1)}, Path(self.cfg.FEATURE_CACHE_DIR) / "left0001.pt")
        self.assertEqual(self.cache.files(), [])
        self.cache.prepare()
        path = self.cache.pair_path(self.left)
        self.cache.save(path, {"feat_left": torch.ones(1)})
        self.assertEqual(self.cache.files(require_complete=True), [path])
        self.assertEqual(load_dense_frame(path)["feat_left"].item(), 1)
        self.right.write_bytes(b"changed right")
        self.assertEqual(self.cache.files(), [])
        with self.assertRaises(FileNotFoundError):
            self.cache.files(require_complete=True)
        Path(self.cfg.CALIBRATION_FILE).write_bytes(b"updated calibration")
        self.assertNotEqual(DenseFeatureCache(self.cfg).directory, self.cache.directory)

    def test_raw_fallback_batch_has_scalar_mode(self):
        sample = {"cached": False, "left_rgb": torch.zeros(3, 4, 4)}
        batch = stereo_collate_fn([sample, None, sample])
        self.assertIs(batch["cached"], False)
        self.assertEqual(batch["left_rgb"].shape[0], 2)

    def test_source_order_ignores_sidecars(self):
        directory = self.left.parent
        for name in ("left10.PNG", "metadata.json", "left2.bmp"):
            (directory / name).touch()
        self.assertEqual([p.name for p in source_images(directory)],
                         ["left0001.bmp", "left2.bmp", "left10.PNG"])

    def test_reject_mislabeled_payload(self):
        self.cache.prepare()
        path = self.cache.pair_path(self.left)
        torch.save({"feat_left": torch.ones(1)}, path)
        with self.assertRaisesRegex(ValueError, "Incompatible DINO"):
            load_dense_frame(path)


if __name__ == "__main__":
    unittest.main()
