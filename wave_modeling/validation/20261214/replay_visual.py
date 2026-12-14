"""Rerun frozen R56/R88 image decoding with the archived encoder and current diagnostics.

The SUSTech signature covers all of datasets.py, including unrelated For Liu
adapter edits. Export the recorded source without changing the active checkout.
Every frozen model and grid must pass its original input and payload checks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REF = "8349c7fc4825652306b909c5bc8f19edcf21d11b"
SOURCE = ROOT/"wave_modeling/real_run/round2_20261212/visual"
PACKAGE = Path("wave_modeling/visual_wave")
MODELS = ("locked_model_r56.npz", "locked_model_zerodc.npz", "zerodc_multilag_traces.npz")


def compare_replay(grid, output):
    name = "visual_physics_grid_cache.npz"
    hashes = {f: hashlib.sha256((SOURCE/f).read_bytes()).hexdigest() for f in MODELS}
    if any(hashlib.sha256((grid/f).read_bytes()).hexdigest() != digest for f, digest in hashes.items()):
        raise ValueError("Frozen decoder mismatch")
    report = dict(encoder_commit=REF, models_sha256=hashes, absolute_max_change_mm={})
    with np.load(SOURCE/name) as old, np.load(grid/name) as new:
        for k in ("xy_grid_mm", "train_grid_frs", "wave_frs", "still_frs", "test_cluster_id",
                  "train_grid_t", "wave_t", "still_t", "test_frame", "test_seg_id"):
            np.testing.assert_array_equal(old[k], new[k])
        report["reference_payload_sha256"] = str(old["payload_sha256"])
        report["replay_payload_sha256"] = str(new["payload_sha256"])
        for tag in ("r56", "r88"):
            for field in ("Z_train", "Z_wave", "Z_wave_mask", "Z_still"):
                key = tag+"_"+field
                if old[key].shape != new[key].shape:
                    raise ValueError(f"Changed grid shape for {key}")
                report["absolute_max_change_mm"][key] = float(np.max(np.abs(old[key]-new[key])))
    (output/"replay_check.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")


def export_encoder(dst):
    hashes = json.loads((ROOT/"wave_modeling/validation/20261212/run_inputs_sha256.json")
                        .read_text(encoding="utf8"))["sha256"]
    files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", REF, "--",
                                     PACKAGE.as_posix(), "wave_modeling/pinn_v2.py"], cwd=ROOT)
    for name in files.decode().splitlines():
        path = Path(name)
        if path.suffix != ".py" or path.name.startswith("test") or path.parent not in (PACKAGE, PACKAGE.parent):
            continue
        data = subprocess.check_output(["git", "cat-file", "blob", REF+":"+name], cwd=ROOT)
        if path.name not in hashes or hashlib.sha256(data).hexdigest() != hashes[path.name]:
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if path.name in hashes and hashlib.sha256(data).hexdigest() != hashes[path.name]:
            raise ValueError(f"Unrecognized archived source {name}")
        (dst/path).parent.mkdir(parents=True, exist_ok=True)
        (dst/path).write_bytes(data)
    weights = Path("DINOv3/dinov3-base-model")
    (dst/weights).mkdir(parents=True)
    for f in (ROOT/weights).iterdir():
        if f.suffix in {".json", ".safetensors", ".bin"}:
            shutil.copyfile(f, dst/weights/f.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-existing", type=Path, help="Re-evaluate an existing signed grid without extracting images")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.verify_existing:
        grid = args.verify_existing.resolve()
        if not (grid/"visual_physics_grid_cache.npz").is_file():
            raise FileNotFoundError(grid)
    else:
        grid = output/"visual"
        grid.mkdir()
        for f in MODELS:
            shutil.copyfile(SOURCE/f, grid/f)
    if not (SOURCE/"visual_physics_grid_cache.npz").is_file():
        raise FileNotFoundError(SOURCE)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        export_encoder(Path(tmp))
        # Run the archived encoder only in this isolated Python process.
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
        code = """from pathlib import Path
import sys
from wave_modeling.visual_wave.eval_visual_physics_coupling import (
    SUSTech1123Adapter, load_sustech_raw2d_and_clusters, build_or_load_cache)
ds = SUSTech1123Adapter()
pack = load_sustech_raw2d_and_clusters(ds)
for folder in sys.argv[1:]:
    build_or_load_cache(ds, pack, Path(folder))
"""
        folders = [SOURCE] if args.verify_existing else [SOURCE, grid]
        subprocess.run([sys.executable, "-B", "-c", code, *map(str, folders)],
                       cwd=tmp, env=env, check=True)
        subprocess.run([sys.executable, "-B", "-m", "wave_modeling.eval_dispersive_grid",
                        "--grid-dir", str(grid), "--depth-m", "inf", "--output-dir", str(output)],
                       cwd=tmp, env=env, check=True)
    compare_replay(grid, output)


if __name__ == "__main__":
    main()
