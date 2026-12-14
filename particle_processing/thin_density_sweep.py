# particle_processing/thin_density_sweep.py
"""
粒子密度抽稀扫描驱动（开题"极端稀疏工况性能边界"实验）。

对每一档 (p, seed) 串起完整下游链路：
  thin（已抽稀检测，thin_detections.py）
  → 03b_tracker_appearance.py --no-foam（2D 轨迹）
  → clean_tracks_jumpcut.py（跳切清洗）
  → rematch_dino_v2.py --hung-only（3D 匹配）
  → wave_modeling/eval_tracks.py（η std / 主峰率 / c）
  → wave_modeling/eval_c_block_bootstrap.py（c 的诚实 CI，约 1-2 min/档；
    在没有足够互谱对的档位记录已有数据量，CI 留空）

按输入、代码和产物内容校验缓存。CSV 区分成功、零段、有效对不足及执行错误。
默认复现旧几何口径。--stereo-continuity 启用 SJTU 50 Hz 点级筛选，邻域只取本轮抽稀检测。

产物路径（全部为新路径，绝不触碰 canonical）：
  data/detections/thin/detections_{side}_v3_thin{pct}_s{seed}.pkl(+_meta)
  data/trajectories/thin/trajectories_2d_{side}_v3nf_thin{pct}_s{seed}.pkl(+_jumpcut)
  data/trajectories/thin/trajectories_3d_thin{pct}_s{seed}.pkl
  wave_modeling/real_run/thin_density_sweep_results.csv（逐档追加）
  wave_modeling/real_run/thin_density_sweep_stages.log（各阶段完整 stdout）

用法：
  ../.venv_fs/Scripts/python.exe thin_density_sweep.py                 # 全部档位
  ../.venv_fs/Scripts/python.exe thin_density_sweep.py --p 0.5 --seeds 1
"""

import argparse
import os
import pickle
import re
import subprocess
import sys
import time

if __package__:
    from . import sweep_cache as cache
    from .archive_pairs import writer_lock
    from .frame_identity import file_revision, stereo_frames
    from .thin_detections import pct_str as pct
else:
    import sweep_cache as cache
    from archive_pairs import writer_lock
    from frame_identity import file_revision, stereo_frames
    from thin_detections import pct_str as pct

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")

DET_DIR = os.path.join(ROOT, "data", "detections")
THIN_DET_DIR = os.path.join(DET_DIR, "thin")
THIN_TRAJ_DIR = os.path.join(ROOT, "data", "trajectories", "thin")
DINO_DIR = os.path.join(ROOT, "DINOv3")
CSV_PATH = os.path.join(ROOT, "wave_modeling", "real_run", "thin_density_sweep_results.csv")
LOG_PATH = os.path.join(ROOT, "wave_modeling", "real_run", "thin_density_sweep_stages.log")

# (p, seeds)；p=1.0 用 canonical 既有结果，不在此驱动内
ALL_COMBOS = [(0.5, [1]), (0.25, [1]), (0.1, [1]),
              (0.05, [1, 2, 3]), (0.01, [1, 2, 3])]

CSV_FIELDS = ["p", "seed", "stereo_continuity", "n_det_left", "n_det_right",
              "n_traj2d_left", "n_traj2d_right",
              "n_3d_seg", "n_3d_pts", "eta_std_mm", "peak_rate_pct", "n_ge100",
              "n_obs_ge100", *cache.BOOT_FIELDS, "c_mm_s", "ci_lo", "ci_hi", "status", "elapsed_s", "note", "input_sha256", "output_sha256"]


def paths(p, seed):
    tag = f"thin{pct(p)}_s{seed}"
    det = {s: os.path.join(THIN_DET_DIR, f"detections_{s}_v3_{tag}.pkl")
           for s in ("left", "right")}
    t2d = {s: os.path.join(THIN_TRAJ_DIR, f"trajectories_2d_{s}_v3nf_{tag}.pkl")
           for s in ("left", "right")}
    t2djc = {s: os.path.join(THIN_TRAJ_DIR,
                             f"trajectories_2d_{s}_v3nf_{tag}_jumpcut.pkl")
             for s in ("left", "right")}
    desc = {s: os.path.join(DINO_DIR, f"desc_{tag}_{s}.pkl")
            for s in ("left", "right")}
    t3d = os.path.join(THIN_TRAJ_DIR, f"trajectories_3d_{tag}.pkl")
    return det, t2d, t2djc, desc, t3d


def provenance(continuity=False):
    dets = [os.path.join(DET_DIR, f"detections_{s}_v3{suffix}.pkl")
            for s in ("left", "right") for suffix in ("", "_meta")]
    common = [__file__, os.path.join(HERE, "sweep_cache.py"), os.path.join(HERE, "archive_pairs.py")]
    thin = cache.input_digest(dets + common + [os.path.join(HERE, name) for name in
                                               ("thin_detections.py", "detection_output.py")])
    images = [path for side in stereo_frames(ROOT).values() for path in side]
    calib = os.path.join(ROOT, "camera_calibration", "params", "stereo_calib_params_from_matlab_full.npz")
    revisions = [(str(path), file_revision(path)) for path in images]
    track_inputs = [calib, os.path.join(HERE, "03b_tracker_appearance.py"), os.path.join(HERE, "frame_identity.py")]
    track = cache.digest(thin, revisions, cache.input_digest(track_inputs))
    jumpcut = cache.digest(track, cache.input_digest([os.path.join(HERE, "clean_tracks_jumpcut.py")]))
    modules = ["rematch_rectified", "rematch_dino_common", "rematch_dino_v2"]
    if continuity:
        modules.append("stereo_continuity")
    match = cache.digest(jumpcut, continuity, cache.input_digest(
        [os.path.join(HERE, name + ".py") for name in modules]))
    return thin, track, jumpcut, match, cache.digest(match, cache.input_digest(cache.METRIC_FILES))


def log_full(text):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")


def run_stage(stage, cmd, cwd):
    """跑一个阶段，返回 (ok, stdout)。完整输出进 stages.log。"""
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


def count_det_points(pkl_path):
    with open(pkl_path, "rb") as f:
        dets = pickle.load(f)
    return sum(len(d) for d in dets)


def count_tracks(pkl_path):
    """2D 轨迹 pkl 是 __main__.Track 系列，打桩后 unpickle 计数（缓存命中时用）。"""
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
    with open(pkl_path, "rb") as f:
        return len(pickle.load(f))


def parse_traj2d(stdout):
    n = {}
    for m in re.finditer(r"^(left|right): 轨迹 (\d+) 条", stdout, re.M):
        n[m.group(1)] = int(m.group(2))
    return n


def append_row(row):
    cache.append_row(CSV_PATH, CSV_FIELDS, row)
    print(f"[CSV] p={row['p']} s={row['seed']} status={row['status']}", flush=True)


def run_combo(p, seed, fingerprints, continuity=False):
    tag = f"thin{pct(p)}_s{seed}"
    label = f"抽稀 p={p} seed={seed}"
    det, t2d, t2djc, desc, t3d = paths(p, seed)
    thin_key, track_key, jumpcut_key, match_key = [cache.digest(key, p, seed) for key in fingerprints[:4]]
    row = {"p": p, "seed": seed, "status": "ok", "note": "", "input_sha256": fingerprints[-1],
           "stereo_continuity": continuity}
    t_combo = time.time()

    def fail(stage, note=""):
        row["status"] = f"failed@{stage}"
        row["note"] = note.replace("\n", " ")[:200]
        row["elapsed_s"] = round(time.time() - t_combo)
        append_row(row)
        return False

    # [1] 抽稀（正常已被预生成；缺失则补）
    det_files = list(det.values()) + [os.path.splitext(f)[0] + "_meta.pkl" for f in det.values()]
    if not cache.stage_cached(det_files, thin_key):
        ok, _ = run_stage(f"{tag}/thin",
                          [PY, os.path.join(HERE, "thin_detections.py"),
                           str(p), str(seed), "--output-dir", THIN_DET_DIR], ROOT)
        if not ok:
            return fail("thin")
        cache.record_stage(det_files, thin_key)
    else:
        print(f"[{tag}/thin] 已缓存且未过期，跳过", flush=True)
    for s in ("left", "right"):
        row[f"n_det_{s}"] = count_det_points(det[s])

    # [2] 跟踪（--no-foam，水沫在跟踪侧剔除，与生产链一致）
    if not cache.stage_cached(list(t2d.values()), track_key):
        ok, out = run_stage(f"{tag}/track",
                            [PY, os.path.join(HERE, "03b_tracker_appearance.py"),
                             det["left"], det["right"],
                             t2d["left"], t2d["right"], "--no-foam"], ROOT)
        if not ok:
            return fail("track")
        cache.record_stage(list(t2d.values()), track_key)
        for s, n in parse_traj2d(out).items():
            row[f"n_traj2d_{s}"] = n
    else:
        print(f"[{tag}/track] 已缓存且未过期，跳过", flush=True)
        for s in ("left", "right"):
            row[f"n_traj2d_{s}"] = count_tracks(t2d[s])

    # [3] 跳切清洗
    if not cache.stage_cached(list(t2djc.values()), jumpcut_key):
        ok, _ = run_stage(f"{tag}/jumpcut",
                          [PY, os.path.join(HERE, "clean_tracks_jumpcut.py"),
                           "--src", t2d["left"], t2d["right"],
                           "--dst", t2djc["left"], t2djc["right"]], ROOT)
        if not ok:
            return fail("jumpcut")
        cache.record_stage(list(t2djc.values()), jumpcut_key)
    else:
        print(f"[{tag}/jumpcut] 已缓存且未过期，跳过", flush=True)

    # [4] 匈牙利一对一匹配（--hung-only 生产口径不依赖 DINO 描述子）
    products = cache.match_products(t3d, continuity)
    if not cache.stage_cached(products, match_key):
        extra = cache.continuity_flags(det) if continuity else []
        ok, _ = run_stage(f"{tag}/match",
                          [PY, "rematch_dino_v2.py",
                           t2djc["left"], t2djc["right"], t3d, "--hung-only", *extra], HERE)
        if not ok:
            return fail("match")
        cache.record_stage(products, match_key)
    else:
        print(f"[{tag}/match] 已缓存且未过期，跳过", flush=True)

    row["output_sha256"] = cache.output_digest(products)
    try:
        cache.evaluate_trial(row, t3d, tag, label, os.path.dirname(CSV_PATH), PY, run_stage)
    except (RuntimeError, ValueError) as exc:
        return fail("metrics", str(exc))

    row["elapsed_s"] = round(time.time() - t_combo)
    append_row(row)
    print(f"[{tag}] 档位完成，用时 {row['elapsed_s']}s", flush=True)
    return True


def main():
    global THIN_DET_DIR, THIN_TRAJ_DIR, CSV_PATH, LOG_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=None, help="只跑该保留概率档")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="只跑这些 seed")
    ap.add_argument("--output-dir", help="保存本次检测、轨迹、指标及日志的目录")
    ap.add_argument("--stereo-continuity", action="store_true",
                    help="仅使用本次抽稀检测进行 SJTU 50 Hz 逐点连续性筛选，默认使用旧几何口径")
    args = ap.parse_args()
    if args.p is not None and not 0 <= args.p <= 1:
        ap.error("--p must be finite and in [0, 1]")
    if args.seeds is not None and any(seed < 0 for seed in args.seeds):
        ap.error("seeds must be nonnegative")
    if args.output_dir:
        THIN_DET_DIR = THIN_TRAJ_DIR = os.path.abspath(args.output_dir)
        CSV_PATH = os.path.join(THIN_TRAJ_DIR, os.path.basename(CSV_PATH))
        LOG_PATH = os.path.join(THIN_TRAJ_DIR, os.path.basename(LOG_PATH))
    os.makedirs(THIN_TRAJ_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    fingerprints = provenance(args.stereo_continuity)
    plan = ALL_COMBOS if args.p is None else [(args.p, dict(ALL_COMBOS).get(args.p, [1]))]
    combos = [(p, seed) for p, seeds in plan for seed in (args.seeds or seeds)]
    print(f"计划档位：{[(p, s) for p, s in combos]}", flush=True)
    t_all = time.time()
    failed = False
    for p, seed in combos:
        dets, tracks, cuts, _, t3d = paths(p, seed)
        products = cache.match_products(t3d, args.stereo_continuity)
        detection_files = list(dets.values()) + [os.path.splitext(pkl)[0] + "_meta.pkl" for pkl in dets.values()]
        intermediates = [detection_files, list(tracks.values()), list(cuts.values())]
        with writer_lock(CSV_PATH):
            row = cache.completed_rows(CSV_PATH, fingerprints[-1]).get((p, seed))
            if (row and all(cache.stage_cached(files, cache.digest(key, p, seed))
                            for files, key in zip(intermediates, fingerprints))
                    and cache.stage_cached(products, cache.digest(fingerprints[3], p, seed), row["output_sha256"])):
                print(f"[p={p} s={seed}] 当前配置和产物已缓存", flush=True)
                continue
            try:
                if not run_combo(p, seed, fingerprints, args.stereo_continuity):
                    failed = True
            except Exception as exc:
                failed = True
                append_row({"p": p, "seed": seed, "status": "failed@exception",
                            "stereo_continuity": args.stereo_continuity,
                            "input_sha256": fingerprints[-1], "note": repr(exc)[:350], "elapsed_s": 0})
    if failed:
        raise SystemExit(1)
    print(f"\n全部计划档位结束，总用时 {(time.time() - t_all) / 60:.1f} 分钟",
          flush=True)


if __name__ == "__main__":
    main()
