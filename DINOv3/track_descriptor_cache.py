"""Validate sampled DINO descriptors against the ordered trajectories and source frames."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import shlex
import sys
import tempfile

from dense_cache import file_digest, frame_hashes
from utils import IMAGENET_MEAN, IMAGENET_STD


HERE = Path(__file__).resolve().parent
MAGIC = b"DINOv3-wave-track-descriptors-v1\n"


def frame_files(directory):
    # Production detection/tracking chooses one format and sorts it lexically.
    files = [f for f in Path(directory).iterdir() if f.is_file()]
    for ext in (".bmp", ".png", ".jpg"):
        selected = sorted((f for f in files if f.suffix.lower() == ext), key=lambda f: f.name)
        if selected:
            return selected
    raise FileNotFoundError(f"No track source frames in {directory}")


def profile(side, traj_file, calibration, model_dir, images, tracks):
    model = Path(model_dir)
    weights = sorted(p for p in model.iterdir() if p.suffix in {".safetensors", ".bin"})
    if not weights:
        raise FileNotFoundError(f"No DINO weights in {model}")
    required = sorted({int(f) for track in tracks for f in track.points})
    if required and (required[0] < 0 or required[-1] >= len(images)):
        raise ValueError("A trajectory frame lies outside the ordered source images")
    frames = hashlib.sha256()
    paths = [images[index] for index in required]
    for index, path, sha256 in zip(required, paths, frame_hashes(paths)):
        frames.update(json.dumps([index, path.name, sha256]).encode() + b"\n")
    return {
        "side": side,
        "ordered_trajectory_sha256": file_digest(Path(traj_file)),
        "calibration_sha256": file_digest(Path(calibration)),
        "source_frames_sha256": frames.hexdigest(),
        "rgb_mean": IMAGENET_MEAN,
        "rgb_std": IMAGENET_STD,
        "model": {p.name: file_digest(p) for p in [model / "config.json", *weights]},
        "recipe": {name: file_digest(HERE / name) for name in
                   ("compute_desc_tracks.py", "match_descriptor_nn.py", "utils.py")},
    }


def save(path, identity, descriptors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("wb") as fp:
            fp.write(MAGIC)
            pickle.dump(identity, fp)
            pickle.dump(descriptors, fp, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(staged, path)


def load(path, side, traj_file, tracks, calibration, root):
    # Check the small header before deserializing a multi-GB legacy payload.
    path = Path(path)
    args = list(map(str, (sys.executable, HERE / "compute_desc_tracks.py", side,
                          Path(traj_file).resolve(), path.resolve())))
    if os.name == "nt":
        command = "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in args)
    else:
        command = shlex.join(args)
    if not path.is_file():
        raise FileNotFoundError(f"Missing track descriptors. Rebuild with:\n{command}")
    with path.open("rb") as fp:
        if fp.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"Unversioned track descriptors {path}. Rebuild with:\n{command}")
        saved = pickle.load(fp)
        current = profile(side, traj_file, calibration, HERE / "dinov3-base-model",
                          frame_files(Path(root) / "data" / f"{side}_images"), tracks)
        if not isinstance(saved, dict) or saved != current:
            changed = [key for key in current if not isinstance(saved, dict) or saved.get(key) != current[key]]
            raise ValueError(f"Stale track descriptors ({', '.join(changed)}). Rebuild with:\n{command}")
        descriptors = pickle.load(fp)
    if len(tracks) != len(descriptors) or any(
        track.points.keys() != desc.keys() for track, desc in zip(tracks, descriptors)
    ):
        raise ValueError(f"Track descriptor frame keys do not align. Rebuild with:\n{command}")
    return descriptors
