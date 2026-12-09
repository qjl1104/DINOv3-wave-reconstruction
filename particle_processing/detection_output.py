"""Write aligned detection and metadata archives for one camera and recipe."""
from pathlib import Path

if __package__:
    from .archive_pairs import load_pair, save_pair
else:
    from archive_pairs import load_pair, save_pair


def _aligned(detections, metadata):
    if len(detections) != len(metadata) or any(len(d) != len(m) for d, m in zip(detections, metadata)):
        raise ValueError("Detection coordinates and metadata are not aligned frame by frame")


def load_detections_pair(path):
    detections, metadata = load_pair(path, "_meta")
    _aligned(detections, metadata)
    return detections, metadata


def save_detections_pair(path, detections, metadata):
    _aligned(detections, metadata)
    save_pair(path, "_meta", detections, metadata)


def save_detections(root, side, tag, max_frames, detections, metadata):
    if side not in ("left", "right") or not tag or Path(tag).name != tag:
        raise ValueError(f"Invalid detection side/tag: {side!r}, {tag!r}")
    if max_frames is not None:
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        tag = f"{tag}_first{max_frames}"
    directory = Path(root) / "data" / "detections"
    path = directory / f"detections_{side}_{tag}.pkl"
    save_detections_pair(path, detections, metadata)
    print(f"saved {path}")
