"""Regression checks for the DINO track ablation cache (no model download or inference)."""
import hashlib
import os
import pickle
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track_descriptor_cache as cache
from particle_processing import frame_identity


class TrackDescriptorCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        index = patch.object(frame_identity, "_index_path", return_value=Path(tmp.name) / "index.sqlite")
        index.start()
        self.addCleanup(index.stop)

    def test_readonly_index_returns_new_hashes_without_rereading_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing, new = root / "first.bmp", root / "second.bmp"
            existing.write_bytes(b"first frame")
            new.write_bytes(b"second frame")
            index = root / "hashes.sqlite"
            frame_identity.frame_hashes([existing], index_path=index)
            readonly = sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)
            with (patch.object(frame_identity.sqlite3, "connect", return_value=readonly),
                  patch.object(frame_identity, "_sha256", wraps=frame_identity._sha256) as hash_frame,
                  self.assertWarnsRegex(UserWarning, "Could not update")):
                hashes = frame_identity.frame_hashes([existing, new], index_path=index)
            self.assertEqual(hashes, [hashlib.sha256(b"first frame").hexdigest(),
                                      hashlib.sha256(b"second frame").hexdigest()])
            self.assertEqual([call.args[0].name for call in hash_frame.call_args_list], [str(new)])

    def test_frame_changes_after_reopening_hash_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.bmp"
            path.write_bytes(b"abcd")
            original = path.stat()
            expected = hashlib.sha256(b"abcd").hexdigest()
            self.assertEqual(frame_identity.frame_hashes([path]), [expected])
            with patch.object(frame_identity, "_sha256", side_effect=AssertionError("read image bytes")):
                self.assertEqual(frame_identity.frame_hashes([path]), [expected])
                revision = frame_identity.file_revision(path)
            for replace, content in ((False, b"efgh"), (True, b"ijkl")):
                edited = path.with_name("replacement") if replace else path
                edited.write_bytes(content)
                os.utime(edited, ns=(original.st_atime_ns, original.st_mtime_ns))
                if replace:
                    os.replace(edited, path)
                self.assertNotEqual(frame_identity.file_revision(path), revision)
                self.assertEqual(frame_identity.frame_hashes([path]), [hashlib.sha256(content).hexdigest()])
                revision = frame_identity.file_revision(path)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                frame_identity.frame_hashes([path])

    def test_legacy_and_stale_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "dinov3-base-model"
            model.mkdir()
            for name in ("config.json", "model.safetensors"):
                (model / name).write_bytes(b"model")
            for name in ("compute_desc_tracks.py", "utils.py", "match_descriptor_nn.py"):
                (root / name).write_bytes(b"extractor")
            folder = root / "data" / "left_images"
            folder.mkdir(parents=True)
            (folder / "002.bmp").write_bytes(b"frame")
            (folder / "001.png").write_bytes(b"other format")
            archive, calibration, traj = (root / name for name in ("desc.pkl", "camera.npz", "tracks.pkl"))
            calibration.write_bytes(b"calib")
            tracks = [SimpleNamespace(points={0: (1, 2)}), SimpleNamespace(points={0: (8, 9)})]
            traj.write_bytes(pickle.dumps(tracks))
            desc = [{0: "first"}, {0: "second"}]
            with patch.object(cache, "HERE", root):
                def load():
                    return cache.load(archive, "left", traj, tracks, calibration, root)

                images = cache.frame_files(folder)
                self.assertEqual([p.name for p in images], ["002.bmp"])
                archive.write_bytes(pickle.dumps(desc))
                with self.assertRaisesRegex(ValueError, "Rebuild with"):
                    load()
                identity = cache.profile("left", traj, calibration, model, images, tracks)
                cache.save(archive, identity, desc)
                self.assertEqual(load(), desc)
                for input_path, changed in ((traj, pickle.dumps(tracks[::-1])), (calibration, b"new"),
                                            (images[0], b"new frame"), (model / "model.safetensors", b"new model"),
                                            (root / "utils.py", b"new normalization")):
                    original = input_path.read_bytes()
                    input_path.write_bytes(changed)
                    with self.assertRaisesRegex(ValueError, "Stale track descriptors"):
                        load()
                    input_path.write_bytes(original)
                cache.save(archive, identity, [{}, {0: "second"}])
                with self.assertRaisesRegex(ValueError, "frame keys"):
                    load()


if __name__ == "__main__":
    unittest.main()
