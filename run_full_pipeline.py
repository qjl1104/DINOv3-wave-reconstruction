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
首次切换时自动把旧生产产物（pinn_real.pt 等）备份到 real_run/_baseline_v1/。

用法：.venv_fs/Scripts/python.exe run_full_pipeline.py [--force]
"""

import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")

DET_V3 = {s: os.path.join(ROOT, f"data/detections/detections_{s}_v3.pkl") for s in ("left", "right")}
TRAJ2D = {s: os.path.join(ROOT, f"data/trajectories/trajectories_2d_{s}_v3nf.pkl") for s in ("left", "right")}
TRAJ2D_JC = {s: os.path.join(ROOT, f"data/trajectories/trajectories_2d_{s}_v3nf_jumpcut.pkl") for s in ("left", "right")}
TRAJ_3D = os.path.join(ROOT, "data/trajectories/trajectories_3d_v3nf_hung_dino.pkl")
CALIB = os.path.join(ROOT, "camera_calibration/params/stereo_calib_params_from_matlab_full.npz")
REAL_RUN = os.path.join(ROOT, "wave_modeling/real_run")
PINN_PT = os.path.join(REAL_RUN, "pinn_real.pt")
FINAL_PNG = os.path.join(REAL_RUN, "final_result.png")
FINAL_NPZ = os.path.join(REAL_RUN, "final_field.npz")
BASELINE_BAK = os.path.join(REAL_RUN, "_baseline_v1")

FORCE = "--force" in sys.argv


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


def run(stage, cmd, cwd=None):
    print(f"\n{'=' * 70}\n[阶段 {stage}] {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd or ROOT, env=ENV)
    if r.returncode != 0:
        sys.exit(f"[失败] 阶段 {stage} 退出码 {r.returncode}")
    print(f"[阶段 {stage}] 完成（{time.time() - t0:.0f}s）", flush=True)


def backup_baseline():
    """首次切换：备份旧生产产物（v1 基线，只备一次）。"""
    olds = ["pinn_real.pt", "final_result.png", "final_field.npz", "field_comparison.png"]
    if os.path.exists(PINN_PT) and not os.path.exists(BASELINE_BAK):
        os.makedirs(BASELINE_BAK)
        for f in olds:
            src = os.path.join(REAL_RUN, f)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(BASELINE_BAK, f))
        print(f"[备份] 旧生产产物已备份到 {BASELINE_BAK}")


def main():
    t_start = time.time()
    backup_baseline()

    if not os.path.exists(CALIB):
        sys.exit(f"[错误] 缺少标定文件: {CALIB}（请先运行 camera_calibration/calibrate_matlab_full.py）")
    imgs = {}
    for s in ("left", "right"):
        img_dir = os.path.join(ROOT, f"data/{s}_images")
        if not os.path.isdir(img_dir):
            sys.exit(f"[错误] 缺少图像目录: {img_dir}")
        imgs[s] = [os.path.join(img_dir, f) for f in os.listdir(img_dir)]

    # [0] v3 检测
    if stale(DET_V3.values(), sum(imgs.values(), [])):
        run("0/6 v3 检测（双侧）",
            [PY, "particle_processing/02c_detection_v3_localmax.py", "both"])
    else:
        print("[阶段 0/6] v3 检测已缓存且未过期，跳过")

    # [1] 物理外观跟踪（--no-foam：剔除天然水沫检测点）
    if stale(TRAJ2D.values(), DET_V3.values()):
        run("1/6 物理外观跟踪（泡沫过滤）",
            [PY, "particle_processing/03b_tracker_appearance.py",
             DET_V3["left"], DET_V3["right"], TRAJ2D["left"], TRAJ2D["right"],
             "--no-foam"])
    else:
        print("[阶段 1/6] 2D 轨迹已缓存且未过期，跳过")

    # [2] 物理跳切清洗
    if stale(TRAJ2D_JC.values(), TRAJ2D.values()):
        run("2/6 跳切清洗",
            [PY, "particle_processing/clean_tracks_jumpcut.py",
             "--src", TRAJ2D["left"], TRAJ2D["right"],
             "--dst", TRAJ2D_JC["left"], TRAJ2D_JC["right"]])
    else:
        print("[阶段 2/6] 跳切清洗已缓存且未过期，跳过")

    # [3] 跨相机几何匹配（匈牙利一对一，不依赖 DINO 描述子；DINO 消融对比见 rematch_dino_v2.py 不加 --hung-only）
    if stale([TRAJ_3D], list(TRAJ2D_JC.values())):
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
    if stale([PINN_PT], [TRAJ_3D]):
        run("5/6 方向先验 PINN（learn_c=True）",
            [PY, "wave_modeling/run_real_pinn.py", TRAJ_3D])
    else:
        print("[阶段 5/6] PINN 已缓存且未过期，跳过")

    # [6] 最终可视化
    if stale([FINAL_PNG, FINAL_NPZ], [PINN_PT, TRAJ_3D]):
        run("6/6 最终可视化",
            [PY, "wave_modeling/final_visualize.py", TRAJ_3D])
    else:
        print("[阶段 6/6] 最终可视化已缓存且未过期，跳过")

    print(f"\n全链路完成，总用时 {(time.time() - t_start) / 60:.1f} 分钟。"
          f"成果：{FINAL_PNG}, {FINAL_NPZ}")


if __name__ == "__main__":
    main()
