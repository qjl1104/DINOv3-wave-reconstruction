"""Content-verified stage products and CSV rows for the two density sweeps."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

if __package__:
    from .archive_pairs import file_sha256
else:
    from archive_pairs import file_sha256


HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "wave_modeling"
METRIC_FILES = [MODEL / name for name in (
    "eval_tracks.py", "eval_c_block_bootstrap.py", "diag_hovmoller_xcorr.py", "run_real_pinn.py",
)]
COMPLETE = {"ok", "insufficient_pairs", "no_segments", "unidentifiable"}
BOOT_FIELDS = ["boot_valid", "boot_requested", "boot_success_rate", "ci_available",
               "loco_valid", "loco_requested", "loco_min", "loco_max"]


def match_products(trajectory, continuity):
    stem = os.path.splitext(trajectory)[0]
    return [trajectory, stem + "_ids.pkl"] + ([stem + "_dy.npz"] if continuity else [])


def continuity_flags(detections):
    return ["--stereo-continuity", f"--left-detections={detections['left']}",
            f"--right-detections={detections['right']}"]


def digest(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def input_digest(paths):
    return digest(*[(str(Path(path).resolve()), file_sha256(path)) for path in paths])


def output_digest(paths):
    return digest(*[file_sha256(path) for path in paths])


def stage_cached(outputs, key, expected_output=None):
    stamp = Path(str(outputs[0]) + ".inputs.json")
    try:
        record = json.loads(stamp.read_text(encoding="utf-8"))
        return (record["inputs"] == key and (expected_output is None or record["outputs"] == expected_output)
                and record["outputs"] == output_digest(outputs))
    except (KeyError, OSError, ValueError):
        return False


def record_stage(outputs, key):
    stamp = Path(str(outputs[0]) + ".inputs.json")
    stamp.write_text(json.dumps({"inputs": key, "outputs": output_digest(outputs)}), encoding="utf-8")


def completed_rows(path, key):
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = {(float(r["p"]), int(r["seed"])): r for r in csv.DictReader(stream)
                if r.get("input_sha256") == key}
    return {pair: row for pair, row in rows.items() if row["status"] in COMPLETE}


def append_row(path, columns, row):
    # Older CSVs have no provenance columns; preserve their rows as unverified.
    path = Path(path)
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as stream:
            previous = csv.DictReader(stream)
            if previous.fieldnames == columns:
                previous_rows = None
            else:
                previous_rows = list(previous)
        if previous_rows is None:
            with path.open("a", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=columns).writerow(row)
            return
    else:
        previous_rows = []
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        new = Path(tmp) / path.name
        with new.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(previous_rows)
            writer.writerow(row)
        os.replace(new, path)


def parse_eval(stdout):
    fields = {}
    for field, pattern, cast in (
        ("n_3d_seg", r"\[量\] 片段 (\d+) 条", int),
        ("n_3d_pts", r"总点 (\d+)", int),
        ("eta_std_mm", r"η std = ([\d.]+) mm", float),
        ("n_ge100", r"(?:跨度|\[频\] )≥100帧片段 (\d+) 条", int),
        ("n_obs_ge100", r"实测≥100帧片段 (\d+) 条", int),
        ("peak_rate_pct", r"主峰 0\.79±0\.1Hz 比例 (\d+)%", int),
        ("c_mm_s", r"\[相\] c = (\d+) mm/s", int),
    ):
        match = re.search(pattern, stdout)
        if match:
            fields[field] = cast(match.group(1))
    return fields


def evaluate_trial(row, tracks, tag, label, output_dir, python, run_stage):
    """Use the same scientific and error states for trajectory and visibility thinning."""
    ok, stdout = run_stage(f"{tag}/eval", [python, str(MODEL / "eval_tracks.py"), tracks, label],
                           str(MODEL.parent))
    if not ok:
        raise RuntimeError(f"eval_tracks failed: {stdout[-250:]}")
    row.update(parse_eval(stdout))
    row.setdefault("n_ge100", 0)  # Historical name for span.
    row.setdefault("n_obs_ge100", 0)
    if row.get("n_3d_seg") == 0:
        row["status"] = "no_segments"
        return
    if "无法唯一辨识相速" in stdout:
        row["status"] = "unidentifiable"
        row["note"] = stdout.split("无法唯一辨识相速", 1)[1].splitlines()[0]
        return
    if "有效对不足" in stdout:
        row["status"] = "insufficient_pairs"
        return
    if "c_mm_s" not in row or "n_3d_seg" not in row:
        raise ValueError(f"Missing evaluation metrics: {stdout[-250:]}")
    png = Path(output_dir) / f"eval_c_block_bootstrap_{tag}.png"
    ok, stdout = run_stage(f"{tag}/c-ci", [python, str(MODEL / "eval_c_block_bootstrap.py"),
                          tracks, "--output", str(png)], str(MODEL.parent))
    if not ok:
        raise RuntimeError(f"bootstrap failed: {stdout[-250:]}")
    # Keep the point estimate even when most bootstrap draws failed.
    summary = next((line for line in stdout.splitlines() if line.startswith("[particle_joint] ")), None)
    if summary is None:
        raise ValueError("Missing particle-level joint bootstrap status")
    stats = json.loads(summary.split(" ", 1)[1])
    row.update({key: stats[key] for key in BOOT_FIELDS})
    for key in ("ci_lo", "ci_hi"):
        row[key] = stats[key] if stats["ci_available"] else None
