"""Shared identity for frozen DINO features and their rectified stereo inputs."""

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import torch

from utils import IMAGENET_MEAN, IMAGENET_STD, infer_right_path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:  # Also used from direct DINOv3 script entry points.
    sys.path.append(PROJECT_ROOT)
from particle_processing.frame_identity import frame_hashes


def file_digest(path):
    return frame_hashes([path])[0]


def source_images(directory):
    extensions = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".pgm", ".ppm"}
    images = [p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in extensions]
    def frame_order(path):
        return tuple(int(part) if i % 2 else part.casefold()
                     for i, part in enumerate(re.split(r"(\d+)", path.name)))
    return sorted(images, key=frame_order)


class DenseFeatureCache:
    def __init__(self, cfg):
        self.cfg = cfg
        model = Path(cfg.DINO_LOCAL_PATH)
        weights = sorted(p for p in model.iterdir() if p.suffix in {".safetensors", ".bin"})
        if not weights:
            raise FileNotFoundError(f"No DINO weights in {model}")
        self.profile = {
            "schema": 5,
            "rgb_mean": IMAGENET_MEAN,
            "rgb_std": IMAGENET_STD,
            "model": {p.name: file_digest(p) for p in [model / "config.json", *weights]},
            "calibration": file_digest(Path(cfg.CALIBRATION_FILE)),
            "blob": [cfg.BLOB_MIN_THRESHOLD, cfg.BLOB_MIN_AREA, cfg.BLOB_MAX_AREA,
                     cfg.MAX_KEYPOINTS, cfg.MASK_THRESHOLD],
            "image_dirs": [str(Path(p).resolve()) for p in (cfg.LEFT_IMAGE_DIR, cfg.RIGHT_IMAGE_DIR)],
        }
        self.description = json.dumps(self.profile, indent=2, sort_keys=True)
        key = hashlib.sha256(self.description.encode()).hexdigest()[:24]
        self.directory = Path(cfg.FEATURE_CACHE_DIR) / f"v5-{key}"

    def pair_path(self, left):
        left = Path(left)
        right = Path(infer_right_path(str(left), self.cfg.RIGHT_IMAGE_DIR))
        ls, rs = left.stat(), right.stat()
        pair = [left.name, ls.st_size, ls.st_mtime_ns, right.name, rs.st_size, rs.st_mtime_ns]
        key = hashlib.sha256(json.dumps(pair).encode()).hexdigest()[:20]
        return self.directory / f"{left.stem}-{key}.pt"

    def files(self, *, require_complete=False):
        """Use source order, keeping frame indices intact for temporal analyses."""
        files = []
        for left in source_images(self.cfg.LEFT_IMAGE_DIR):
            try:
                path = self.pair_path(left)
            except FileNotFoundError:
                path = None
            if path is not None and path.is_file():
                files.append(path)
            elif require_complete:
                raise FileNotFoundError(f"Missing current stereo cache for {left.name}. Run precompute_cache.py.")
        return files

    def prepare(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        profile = self.directory / "profile.json"
        if profile.is_file() and profile.read_text(encoding="utf-8") == self.description:
            return
        with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False,
                                         mode="w", encoding="utf-8") as tmp:
            temp_path = Path(tmp.name)
            tmp.write(self.description)
        try:
            os.replace(temp_path, profile)
        finally:
            temp_path.unlink(missing_ok=True)

    def save(self, path, tensors):
        # A reader can only discover complete frames, including during a forced refresh.
        with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            torch.save(dict(tensors, cache_profile=self.directory.name), temp_path)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def load_dense_frame(path):
    path = Path(path)
    frame = torch.load(path, map_location="cpu", weights_only=True)
    if frame.get("cache_profile") != path.parent.name:
        raise ValueError(f"Incompatible DINO feature cache {path}. Regenerate using precompute_cache.py --force.")
    return frame
