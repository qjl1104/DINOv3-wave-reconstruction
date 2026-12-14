# particle_processing/thin_tracks_density_sweep.py
"""Re-run stereo matching after subsampling tracks.

The default segments mode samples jump-cut fragments independently per camera.
q=p² is the nominal joint retention of one left/right fragment pair. In
matched-particles mode one shared draw retains all fragments on both sides
of a reference ID cluster, with q=p. Only source IDs linked by accepted
reference stereo matches are eligible. Neither experiment measures image area.
Cached stages and completed rows bind the selected archives, code and outputs by SHA-256.
The default retains the archived geometry-only estimator. --stereo-continuity
uses the SJTU 50 Hz filter with neighbours restricted to selected tracks. Only
the unthinned segments reference (p=1) uses the entire detection archive.
"""

import argparse
import os
import pickle
import subprocess
import sys
import time

import numpy as np

if __package__:
    from . import sweep_cache as cache
    from .archive_pairs import file_sha256, sidecar_path, writer_lock
    from .detection_output import load_detections_pair, save_detections_pair
else:
    import sweep_cache as cache
    from archive_pairs import file_sha256, sidecar_path, writer_lock
    from detection_output import load_detections_pair, save_detections_pair

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")

CANON_TRAJ = {s: os.path.join(ROOT, "data", "trajectories",
                              f"trajectories_2d_{s}_v3nf_jumpcut.pkl")
              for s in ("left", "right")}
DETECTIONS = {s: os.path.join(ROOT, "data", "detections", f"detections_{s}_v3.pkl")
              for s in ("left", "right")}
REFERENCE_3D = os.path.join(ROOT, "data", "trajectories", "trajectories_3d_v3nf_hung_dino.pkl")
THIN_DIR = os.path.join(ROOT, "data", "trajectories", "thin_traj")
DINO_DIR = os.path.join(ROOT, "DINOv3")
CSV_PATH = os.path.join(ROOT, "wave_modeling", "real_run",
                        "thin_traj_density_sweep_results.csv")
LOG_PATH = os.path.join(ROOT, "wave_modeling", "real_run",
                        "thin_traj_density_sweep_stages.log")

# p 从大到小；p=1.0 为一致性校验档（直接用 canonical 输入，不写子集）
# 种子数与报告口径一致：q=0.25/0.0625 各 3 seed，q=0.01 共 5 seed
ALL_COMBOS = [(1.0, [1]), (0.5, [1, 2, 3]), (0.25, [1, 2, 3]), (0.1, [1, 2, 3, 4, 5]),
              (0.05, [1, 2, 3]), (0.01, [1, 2, 3])]

CSV_FIELDS = ["p", "q", "seed", "stereo_continuity", "n_traj_left", "n_traj_right",
              "n_3d_seg", "n_3d_pts", "eta_std_mm", "peak_rate_pct", "n_ge100",
              "n_obs_ge100", *cache.BOOT_FIELDS, "c_mm_s", "ci_lo", "ci_hi", "status", "elapsed_s", "note", "mode", "reference_3d",
              "reference_sha256", "input_sha256", "output_sha256"]

_cache = {}  # side -> canonical jump-cut fragments


def pct(p):
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p must be finite and in [0, 1]")
    percent = round(p * 100)
    return str(percent) if p == percent / 100 else "p" + repr(float(p))


def tag_of(p, seed, mode="segments"):
    prefix = "thintraj" if mode == "segments" else "thinparticle"
    return f"{prefix}{pct(p)}_s{seed}"


def paths(p, seed, mode="segments"):
    tag = tag_of(p, seed, mode)
    traj = {s: os.path.join(THIN_DIR, f"trajectories_2d_{s}_v3nf_{tag}.pkl")
            for s in ("left", "right")}
    desc = {s: os.path.join(DINO_DIR, f"desc_{tag}_{s}.pkl")
            for s in ("left", "right")}
    t3d = os.path.join(THIN_DIR, f"trajectories_3d_{tag}.pkl")
    return traj, desc, t3d


def load_canonical():
    """加载 canonical 2D 轨迹（--hung-only 生产口径不依赖 DINO 描述子）。"""
    sys.path.insert(0, HERE)
    import rematch_rectified as rr  # noqa: E402
    import __main__  # noqa: E402
    for _n in ["Track", "UltraTrack", "WaveParticleTrack", "StrictTrack",
               "SimpleKalmanFilter", "ImprovedKalmanFilter",
               "ExtendedKalmanFilter", "OptimizedExtendedKalmanFilter",
               "UltraOptimizedKalmanFilter", "WaveParticleKalmanFilter",
               "StrictWaveKalmanFilter"]:
        setattr(__main__, _n, getattr(rr, _n))
    __main__.RobustKalmanFilter = type(
        "RobustKalmanFilter", (rr.SimpleKalmanFilter,), {})
    for s in ("left", "right"):
        if s in _cache:
            continue
        with open(CANON_TRAJ[s], "rb") as f:
            trajs = pickle.load(f)
        _cache[s] = trajs
        print(f"[加载] {s}: {len(trajs)} 条轨迹", flush=True)


def read_cluster_membership():
    """Assign both cameras' pre-cut track IDs to the reference stereo clusters."""
    sys.path.insert(0, os.path.join(ROOT, "wave_modeling"))
    from eval_c_block_bootstrap import clusters_from_ids
    from archive_pairs import load_pair

    _, pairs = load_pair(REFERENCE_3D, "_ids")
    clusters = clusters_from_ids(pairs, np.arange(len(pairs)))
    if clusters is None or len(clusters) == 0:
        raise ValueError("An aligned, nonempty reference stereo ID sidecar is required")
    membership = {}
    for side_index, side in enumerate(("left", "right")):
        labels = {pair[side_index]: group for pair, group in zip(pairs, clusters)}
        source_ids = [getattr(t, "orig_id", t.id) for t in _cache[side]]
        if not labels.keys() <= set(source_ids):
            raise ValueError(f"{side}: reference IDs do not match input trajectories")
        membership[side] = np.array([labels.get(key, -1) for key in source_ids], dtype=int)
        print(f"[matched-particles] {side}: reference-linked fragments "
              f"{sum(membership[side] >= 0)}/{len(source_ids)}")
    print(f"[matched-particles] {len(set(clusters))} reference stereo ID clusters")
    return membership, len(set(clusters))


def match_dependencies():
    return [os.path.join(HERE, n + ".py")
            for n in ("rematch_rectified", "rematch_dino_common", "rematch_dino_v2")] + [
                os.path.join(ROOT, "camera_calibration", "params", "stereo_calib_params_from_matlab_full.npz")]


def provenance(mode, continuity=False):
    sources = list(CANON_TRAJ.values()) + [__file__, os.path.join(HERE, "sweep_cache.py"),
                                            os.path.join(HERE, "archive_pairs.py")]
    if mode == "matched-particles":
        sources += [REFERENCE_3D, os.path.splitext(REFERENCE_3D)[0] + "_ids.pkl",
                    os.path.join(ROOT, "wave_modeling", "eval_c_block_bootstrap.py")]
    cohort = cache.digest(mode, cache.input_digest(sources))
    deps = match_dependencies()
    if continuity:
        deps.extend([*DETECTIONS.values(), *(sidecar_path(d, "_meta") for d in DETECTIONS.values()),
                     os.path.join(HERE, "stereo_continuity.py"), os.path.join(HERE, "detection_output.py")])
    match = cache.digest(cohort, continuity, cache.input_digest(deps))
    scoring = cache.digest(match, cache.input_digest(cache.METRIC_FILES))
    return cohort, match, scoring


def log_full(text):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")


def run_stage(stage, cmd, cwd):
    print(f"\n[{stage}] {' '.join(os.path.basename(c) if c.endswith('.py') else c for c in cmd)}",
          flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, env=ENV,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    out = r.stdout or ""
    dt = time.time() - t0
    log_full(f"\n{'=' * 70}\n[{stage}] {' '.join(cmd)} (cwd={cwd}) "
             f"rc={r.returncode} {dt:.0f}s\n{'=' * 70}\n{out}")
    tail = "\n".join(out.rstrip().splitlines()[-6:])
    print(f"[{stage}] rc={r.returncode}（{dt:.0f}s）\n{tail}", flush=True)
    return r.returncode == 0, out


def append_row(row):
    cache.append_row(CSV_PATH, CSV_FIELDS, row)
    print(f"[CSV] p={row['p']} s={row['seed']} status={row['status']}", flush=True)


def write_subset_detections(source, subset, destination):
    """Carry through only the selected tracks' own centroid metadata.

    This experiment subsamples after tracking. The centroid area still comes
    from the original image, as does the track, but removed tracks cannot
    re-enter the stereo selector as neighbouring detections.
    """
    points, metadata = load_detections_pair(source)
    selected = [set() for _ in points]
    with open(subset, "rb") as stream:
        for track in pickle.load(stream):
            for frame, xy in track.points.items():
                if not 0 <= frame < len(points) or tuple(xy) in selected[frame]:
                    raise ValueError("Non-unique observation or frame outside detection sequence")
                selected[frame].add(tuple(xy))
    for i, (xy, meta, keep) in enumerate(zip(points, metadata, selected)):
        rows = [j for j, pt in enumerate(xy) if tuple(pt) in keep and meta[j][3] < 1]
        points[i] = [xy[j] for j in rows]
        metadata[i] = np.asarray(meta)[rows]
        if len(rows) != len(keep) or {tuple(pt) for pt in points[i]} != keep:
            raise ValueError(f"Unbound centroid in selected tracks, frame {i}")
    save_detections_pair(destination, points, metadata)


def match_outputs(t3d, p, mode, continuity):
    outputs = cache.match_products(t3d, continuity)
    detections = None
    if continuity:
        if p == 1 and mode == "segments":
            detections = DETECTIONS
        else:
            detections = {s: os.path.splitext(t3d)[0] + f"_{s}_detections.pkl" for s in DETECTIONS}
            outputs.extend([*detections.values(), *(sidecar_path(d, "_meta") for d in detections.values())])
    return outputs, detections


def run_combo(p, seed, mode, membership, fingerprints, reference_hash="", continuity=False):
    tag = tag_of(p, seed, mode)
    label = f"轨迹抽稀 p={p} seed={seed}"
    traj, _, t3d = paths(p, seed, mode)
    row = {"p": p, "q": float(format(p * p, ".15g")) if mode == "segments" else p, "seed": seed,
           "status": "ok", "note": "", "stereo_continuity": continuity}
    cohort, match, scoring = fingerprints
    row.update(mode=mode, reference_3d=REFERENCE_3D if reference_hash else "",
               reference_sha256=reference_hash, input_sha256=scoring)
    t_combo = time.time()

    def fail(stage, note=""):
        row["status"] = f"failed@{stage}"
        row["note"] = (row["note"] + " " + note.replace("\n", " ")).strip()[:350]
        row["elapsed_s"] = round(time.time() - t_combo)
        append_row(row)
        return False

    # [1] 轨迹级抽稀子集（p=1.0 直接用 canonical 输入，不落盘）
    if p == 1 and mode == "segments":
        in_traj = dict(CANON_TRAJ)
        row["n_traj_left"] = len(_cache["left"])
        row["n_traj_right"] = len(_cache["right"])
    else:
        in_traj = traj
        if mode == "matched-particles":
            groups, count = membership
            selected = np.random.default_rng(seed).random(count) < p
            total = int(selected.sum())
            row["note"] = f"retained reference clusters {total}/{count}"
        for si, s in enumerate(("left", "right")):
            subset_key = cache.digest(cohort, p, seed, s)
            if not cache.stage_cached([traj[s]], subset_key):
                trajs = _cache[s]
                # 同 seed、两侧独立随机流：逐轨迹 Bernoulli(p)
                if mode == "segments":
                    mask = np.random.default_rng([seed, si]).random(len(trajs)) < p
                else:
                    covered = groups[s] >= 0
                    mask = np.zeros(len(trajs), dtype=bool)
                    mask[covered] = selected[groups[s][covered]]
                idx = np.flatnonzero(mask)
                os.makedirs(THIN_DIR, exist_ok=True)
                with open(traj[s], "wb") as f:
                    pickle.dump([trajs[i] for i in idx], f)
                cache.record_stage([traj[s]], subset_key)
                print(f"[{tag}/subset] {s}: {len(trajs)} → {len(idx)} 条", flush=True)
            else:
                print(f"[{tag}/subset-{s}] 已缓存且未过期，跳过", flush=True)
            with open(traj[s], "rb") as f:
                row[f"n_traj_{s}"] = len(pickle.load(f))

    # [2] 匈牙利一对一匹配（3 参 --hung-only，不依赖 DINO 描述子）
    outputs, detections = match_outputs(t3d, p, mode, continuity)
    match_key = cache.digest(match, p, seed)
    if not cache.stage_cached(outputs, match_key):
        extra = []
        if continuity:
            if not (p == 1 and mode == "segments"):
                for side, path in detections.items():
                    write_subset_detections(DETECTIONS[side], in_traj[side], path)
            extra = cache.continuity_flags(detections)
        ok, _ = run_stage(f"{tag}/match",
                          [PY, "rematch_dino_v2.py",
                           in_traj["left"], in_traj["right"],
                           t3d, "--hung-only", *extra], HERE)
        if not ok:
            return fail("match")
        cache.record_stage(outputs, match_key)
    else:
        print(f"[{tag}/match] 已缓存且未过期，跳过", flush=True)

    row["output_sha256"] = cache.output_digest(outputs)
    if p == 1 and mode == "segments":
        # Compare arrays (including frames and order), independently of estimator
        # revisions or changes to the canonical track count.
        with open(REFERENCE_3D, "rb") as inp, open(t3d, "rb") as out:
            expected, actual = pickle.load(inp), pickle.load(out)
        if len(actual) != len(expected) or not all(
            np.array_equal(a, b) for a, b in zip(expected, actual)
        ):
            return fail("validation", f"p=1 results differ from reference {REFERENCE_3D}")
        print(f"[校验通过] p=1 逐段复现参考轨迹：{len(expected)}", flush=True)
    try:
        cache.evaluate_trial(row, t3d, tag, label, os.path.dirname(CSV_PATH), PY, run_stage)
    except (RuntimeError, ValueError) as exc:
        return fail("metrics", str(exc))
    row["elapsed_s"] = round(time.time() - t_combo)
    append_row(row)
    return True


def main():
    global THIN_DIR, CSV_PATH, LOG_PATH, REFERENCE_3D
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p", type=float, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--mode", choices=("segments", "matched-particles"), default="segments")
    ap.add_argument("--reference-3d", default=REFERENCE_3D,
                    help="Reference for the p=1 segment check or (with its _ids sidecar) the shared particle cohort")
    ap.add_argument("--output-dir", help="Put scan archives, CSV, log and figures in this directory")
    ap.add_argument("--stereo-continuity", action="store_true",
                    help="Use the 50 Hz SJTU selector with retained neighbours only. "
                         "For segments p=1 use a filtered --reference-3d.")
    args = ap.parse_args()
    if args.p is not None and not 0 <= args.p <= 1:
        ap.error("--p must be finite and in [0, 1]")
    if args.seeds is not None and any(seed < 0 for seed in args.seeds):
        ap.error("seeds must be nonnegative")
    reference = os.path.abspath(args.reference_3d)
    uses_reference = args.mode == "matched-particles" or args.p in (None, 1)
    if args.mode == "matched-particles":
        CSV_PATH = CSV_PATH.replace("thin_traj_", "thin_particle_")
        LOG_PATH = LOG_PATH.replace("thin_traj_", "thin_particle_")
    if args.output_dir:
        THIN_DIR = os.path.abspath(args.output_dir)
        CSV_PATH = os.path.join(THIN_DIR, os.path.basename(CSV_PATH))
        LOG_PATH = os.path.join(THIN_DIR, os.path.basename(LOG_PATH))
    elif uses_reference and os.path.normcase(REFERENCE_3D) != os.path.normcase(reference):
        ap.error("use --output-dir for a noncanonical reference")
    REFERENCE_3D = reference
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)

    os.makedirs(THIN_DIR, exist_ok=True)
    load_canonical()
    fingerprints = provenance(args.mode, args.stereo_continuity)
    membership = read_cluster_membership() if args.mode == "matched-particles" else None
    if args.p is not None:
        seeds = args.seeds or dict(ALL_COMBOS).get(args.p, [1])
        combos = [(args.p, seed) for seed in seeds]
    else:
        combos = [(p, seed) for p, seeds in ALL_COMBOS for seed in (args.seeds or seeds)]
    reference_hash = file_sha256(REFERENCE_3D) if uses_reference else ""
    print(f"计划档位：{[(p, s) for p, s in combos]}", flush=True)
    t_all = time.time()
    failed = False
    for p, seed in combos:
        # Subsampled independent fragments never read a reference 3D reconstruction.
        check_hash = reference_hash if p == 1 or args.mode == "matched-particles" else ""
        subset, _, t3d = paths(p, seed, args.mode)
        outputs, _ = match_outputs(t3d, p, args.mode, args.stereo_continuity)
        with writer_lock(CSV_PATH):
            row = cache.completed_rows(CSV_PATH, fingerprints[2]).get((p, seed))
            subsets_current = p == 1 and args.mode == "segments" or all(
                cache.stage_cached([path], cache.digest(fingerprints[0], p, seed, side))
                for side, path in subset.items())
            if (row and row.get("reference_sha256", "") == check_hash and subsets_current
                    and cache.stage_cached(outputs, cache.digest(fingerprints[1], p, seed),
                                           expected_output=row["output_sha256"])):
                print(f"[p={p} s={seed}] 当前配置和产物已缓存", flush=True)
                continue
            try:
                if not run_combo(p, seed, args.mode, membership, fingerprints, check_hash, args.stereo_continuity):
                    failed = True
            except Exception as exc:
                failed = True
                append_row({"p": p, "q": p*p if args.mode == "segments" else p, "seed": seed,
                            "mode": args.mode, "stereo_continuity": args.stereo_continuity,
                            "reference_3d": REFERENCE_3D if check_hash else "",
                            "reference_sha256": check_hash, "input_sha256": fingerprints[2],
                            "status": "failed@exception", "note": repr(exc)[:350], "elapsed_s": 0})
    if failed:
        raise SystemExit(1)
    print(f"\n全部计划档位结束，总用时 {(time.time() - t_all) / 60:.1f} 分钟",
          flush=True)


if __name__ == "__main__":
    main()
