# run_full_pipeline.py
"""
波浪重建全链路端到端驱动（生产链，2026-12-08 v3 物理修复版）：

  [0] v3 检测（02c_detection_v3_localmax.py：白顶帽 + 圆形峰距 r=6 +
      skimage 强度图 -sm 掩膜分水岭，零形状先验）
      → data/detections/detections_{side}_v3.pkl
  [1] 物理外观跟踪（03b_tracker_appearance.py --no-foam：5px 紧门 + 轨道曲率
      自适应重捕 + 距离/NCC≥0.55 联合代价；剔除天然水沫）
      → data/trajectories/trajectories_2d_{side}_v3nf.pkl
  [2] 物理跳切清洗（clean_tracks_jumpcut.py：5px 单帧 / 2.5px·gap+2）
      → data/trajectories/trajectories_2d_{side}_v3nf_jumpcut.pkl
  [3] 跨相机几何匹配（rematch_dino_v2.py --hung-only：零先验自动平均液面视差平面
      + 自适应波幅容差 + 时变极线漂移 dy0(t) + 匈牙利一对一，不依赖 DINO 描述子）
      → data/trajectories/trajectories_3d_v3nf_hung_dino.pkl
  [4] 相干性与基线评估（eval_tracks.py 欧拉/拉格朗日互谱 + eval_planewave_baseline.py）
  [5] 方向先验 PINN（run_real_pinn.py：默认 learn_c=True 自主反演相速）
      → wave_modeling/real_run/pinn_real.pt
  [6] 最终可视化（final_visualize.py）
      → wave_modeling/real_run/final_result.png + final_field.npz

各阶段按 mtime 判断：输入比产物新才重跑，否则跳过。
首次运行新版驱动时，已有的生产检测、2D/3D 轨迹、权重和波场一并备份到
real_run/_before_pipeline_update/，保留它们相对于项目根目录的路径。

用法：.venv_fs/Scripts/python.exe run_full_pipeline.py [--force]
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from particle_processing.archive_pairs import pair_is_current, writer_lock
from particle_processing.frame_identity import stereo_frames
from wave_modeling.production_paths import OUT as REAL_RUN, PKL as TRAJ_3D

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")

DET_V3 = {s: os.path.join(ROOT, f"data/detections/detections_{s}_v3.pkl") for s in ("left", "right")}
TRAJ2D = {s: os.path.join(ROOT, f"data/trajectories/trajectories_2d_{s}_v3nf.pkl") for s in ("left", "right")}
TRAJ2D_JC = {s: os.path.join(ROOT, f"data/trajectories/trajectories_2d_{s}_v3nf_jumpcut.pkl") for s in ("left", "right")}
TRAJ_IDS = os.path.splitext(TRAJ_3D)[0] + "_ids.pkl"
TRAJ_DY = os.path.splitext(TRAJ_3D)[0] + "_dy.npz"
DET_META = [os.path.splitext(path)[0] + "_meta.pkl" for path in DET_V3.values()]
CALIB = os.path.join(ROOT, "camera_calibration/params/stereo_calib_params_from_matlab_full.npz")
PINN_PT = os.path.join(REAL_RUN, "pinn_real.pt")
FINAL_PNG = os.path.join(REAL_RUN, "final_result.png")
FINAL_NPZ = os.path.join(REAL_RUN, "final_field.npz")
BASELINE_BAK = os.path.join(REAL_RUN, "_before_pipeline_update")

FORCE = False


def newest_mtime(paths):
    return max(os.path.getmtime(p) for p in paths if os.path.exists(p)) if any(
        os.path.exists(p) for p in paths) else 0


def stale(outputs, inputs):
    """产物缺失或比输入旧 → 需要重跑。"""
    if FORCE:
        return True
    if not all(os.path.exists(o) for o in outputs):
        return True
    return min(os.path.getmtime(o) for o in outputs) < newest_mtime(inputs)


def residuals_match():
    from zipfile import BadZipFile
    from particle_processing.rematch_rectified import dy_input_hashes, load_point_residuals

    try:
        hashes = dy_input_hashes(TRAJ2D_JC["left"], TRAJ2D_JC["right"], CALIB)
        load_point_residuals(TRAJ_3D, source_hashes=hashes)
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError, BadZipFile) as exc:
        print(f"[阶段 3/6] 逐点纵差需重新生成，{exc}")
        return False
    return True


def checkpoint_matches(checkpoint, trajectories):
    import pickle
    import torch
    from wave_modeling.run_real_pinn import checkpoint_basis, validate_production_config

    try:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        checkpoint_basis(ck, trajectories)
        validate_production_config(ck)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        print(f"[阶段 5/6] 重新训练 PINN：{exc}")
        return False
    return True


def field_matches(field_path, checkpoint, trajectories):
    from zipfile import BadZipFile

    import numpy as np
    from wave_modeling.final_visualize import WAVE_FILTER, EDGE_S
    from wave_modeling.run_real_pinn import file_sha256

    try:
        with np.load(field_path, allow_pickle=False) as saved:
            t = saved["t"]
            valid = (t >= t[0] + EDGE_S) & (t <= t[-1] - EDGE_S)
            return (str(saved["eta_wave_filter"]) == WAVE_FILTER
                    and np.array_equal(saved["eta_wave_valid_t"], valid)
                    and 0.6 <= float(saved["eta_wave_carrier_hz"]) <= 1.0
                    and str(saved["checkpoint_sha256"]) == file_sha256(checkpoint)
                    and str(saved["trajectory_sha256"]) == file_sha256(trajectories))
    except (OSError, KeyError, TypeError, IndexError, ValueError, EOFError, BadZipFile):
        return False


def run(stage, cmd, cwd=None):
    print(f"\n{'=' * 70}\n[阶段 {stage}] {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd or ROOT, env=ENV)
    if r.returncode != 0:
        sys.exit(f"[失败] 阶段 {stage} 退出码 {r.returncode}")
    print(f"[阶段 {stage}] 完成（{time.time() - t0:.0f}s）", flush=True)


def backup_baseline():
    """Publish one complete snapshot before updating the original production paths."""
    destination = Path(BASELINE_BAK)
    sources = [*DET_V3.values(), *DET_META, *TRAJ2D.values(), *TRAJ2D_JC.values(),
               TRAJ_3D, TRAJ_IDS, TRAJ_DY, PINN_PT, FINAL_PNG, FINAL_NPZ, os.path.join(REAL_RUN, "field_comparison.png")]
    existing = [Path(p) for p in sources if os.path.isfile(p)]
    if destination.is_dir() or not existing:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with writer_lock(destination):
        if destination.is_dir():
            return
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / "snapshot"
            for source in existing:
                target = staged / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            staged.rename(destination)
    print(f"[备份] 已保存 {len(existing)} 个生产文件至 {destination}")


def main():
    t_start = time.time()

    if not os.path.exists(CALIB):
        sys.exit(f"[错误] 缺少标定文件: {CALIB}（请先运行 camera_calibration/calibrate_matlab_full.py）")
    def pp(name):
        return os.path.join(ROOT, "particle_processing", name + ".py")

    def wm(name):
        return os.path.join(ROOT, "wave_modeling", name + ".py")

    imgs = stereo_frames(ROOT)
    for side in imgs:
        imgs[side].append(os.path.join(ROOT, f"data/{side}_images"))

    backup_baseline()
    # [0] v3 检测
    detection_files = list(DET_V3.values()) + DET_META
    detection_inputs = sum(imgs.values(), []) + [CALIB, pp("02c_detection_v3_localmax"), pp("detection_output"), pp("archive_pairs"), pp("frame_identity")]
    if stale(detection_files, detection_inputs) or any(
        not pair_is_current(det, "_meta") for det in DET_V3.values()
    ):
        run("0/6 v3 检测（双侧）",
            [PY, "particle_processing/02c_detection_v3_localmax.py", "both"])
    else:
        print("[阶段 0/6] v3 检测已缓存且未过期，跳过")

    # [1] 物理外观跟踪（--no-foam：剔除天然水沫检测点）
    if stale(TRAJ2D.values(), detection_files + [CALIB, pp("03b_tracker_appearance")]):
        run("1/6 物理外观跟踪（泡沫过滤）",
            [PY, "particle_processing/03b_tracker_appearance.py",
             DET_V3["left"], DET_V3["right"], TRAJ2D["left"], TRAJ2D["right"],
             "--no-foam"])
    else:
        print("[阶段 1/6] 2D 轨迹已缓存且未过期，跳过")

    # [2] 物理跳切清洗
    if stale(TRAJ2D_JC.values(), list(TRAJ2D.values()) + [pp("clean_tracks_jumpcut")]):
        run("2/6 跳切清洗",
            [PY, "particle_processing/clean_tracks_jumpcut.py",
             "--src", TRAJ2D["left"], TRAJ2D["right"],
             "--dst", TRAJ2D_JC["left"], TRAJ2D_JC["right"]])
    else:
        print("[阶段 2/6] 跳切清洗已缓存且未过期，跳过")

    # [3] 跨相机几何匹配（匈牙利一对一，不依赖 DINO 描述子；DINO 消融对比见 rematch_dino_v2.py 不加 --hung-only）
    match_inputs = list(TRAJ2D_JC.values()) + [CALIB, pp("rematch_dino_v2"), pp("rematch_rectified"), pp("rematch_dino_common"), pp("archive_pairs")]
    if (stale([TRAJ_3D, TRAJ_IDS, TRAJ_DY], match_inputs)
            or not pair_is_current(TRAJ_3D, "_ids") or not residuals_match()):
        run("3/6 跨相机匹配（零先验自动视差平面 + 极线漂移校正 + 匈牙利 1-to-1）",
            [PY, "rematch_dino_v2.py", TRAJ2D_JC["left"], TRAJ2D_JC["right"],
             TRAJ_3D, "--hung-only"],
            cwd=os.path.join(ROOT, "particle_processing"))
    else:
        print("[阶段 3/6] 3D 轨迹已缓存且未过期，跳过")

    # [4] 相干性与基线评估（每次必跑，是裁判）
    run("4/6 相干性评估（欧拉/拉格朗日参考系）",
        [PY, "wave_modeling/eval_tracks.py", TRAJ_3D, "生产链 v3+物理修复"])
    run("4b/6 欧拉平面波留出基线",
        [PY, "wave_modeling/eval_planewave_baseline.py", TRAJ_3D])

    # [5] PINN（默认 learn_c=True 自主反演相速）
    pinn_inputs = [TRAJ_3D, TRAJ_IDS, wm("pinn_v2"), wm("run_real_pinn"), wm("diag_hovmoller_xcorr")]
    if stale([PINN_PT], pinn_inputs) or not checkpoint_matches(PINN_PT, TRAJ_3D):
        run("5/6 方向先验 PINN（learn_c=True）",
            [PY, "wave_modeling/run_real_pinn.py", TRAJ_3D])
    else:
        print("[阶段 5/6] PINN 已缓存且未过期，跳过")

    # [6] 最终可视化
    field_inputs = [PINN_PT, TRAJ_3D, wm("final_visualize"), wm("diag_hovmoller_xcorr")]
    if stale([FINAL_PNG, FINAL_NPZ], field_inputs) or not field_matches(FINAL_NPZ, PINN_PT, TRAJ_3D):
        run("6/6 最终可视化",
            [PY, "wave_modeling/final_visualize.py", TRAJ_3D])
    else:
        print("[阶段 6/6] 最终可视化已缓存且未过期，跳过")

    print(f"\n全链路完成，总用时 {(time.time() - t_start) / 60:.1f} 分钟。"
          f"成果：{FINAL_PNG}, {FINAL_NPZ}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="重跑全部阶段")
    FORCE = parser.parse_args().force
    main()
