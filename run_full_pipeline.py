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

缓存用双侧输入、代码、参数和输出签名校验，缺签重算。
首次运行新版驱动时，已有的生产检测、2D/3D 轨迹、权重和波场一并备份到
real_run/_before_pipeline_update/，保留它们相对于项目根目录的路径。

用法：.venv_fs/Scripts/python.exe run_full_pipeline.py [--force] [--output-dir DIR]
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from typing import Callable
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from particle_processing.archive_pairs import file_sha256, pair_is_current, sidecar_path, writer_lock
from particle_processing.frame_identity import frame_hashes, stereo_frames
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


def _files(paths):
    return {str(Path(p).resolve()): file_sha256(p) for p in paths}


def _receipt_path(outputs):
    return Path(str(outputs[0]) + ".pipeline.json")


def stale(outputs, inputs, recipe=None):
    """Only a signed stage with the exact expected inputs and outputs is reusable."""
    outputs, inputs = list(outputs), list(inputs)
    if FORCE or not outputs or not all(Path(p).is_file() for p in outputs + inputs):
        return True
    try:
        if inputs and min(os.path.getmtime(p) for p in outputs) < max(os.path.getmtime(p) for p in inputs):
            return True
        receipt = json.loads(_receipt_path(outputs).read_text(encoding="utf-8"))
        # Caller must specify the production recipe. A file timestamp alone cannot attest it.
        return (recipe is None or not isinstance(receipt, dict) or receipt.get("recipe") != recipe
                or receipt.get("outputs") != _files(outputs))
    except (OSError, ValueError):
        return True


@dataclass
class Stage:
    label: str
    command: list
    inputs: list
    outputs: list
    code: list
    images: bool = False
    validate: Callable[[], bool] | None = None
    cwd: str | None = None

    def recipe(self):
        result = dict(version=1, argv=list(map(str, self.command[1:])),
                      code=_files(self.code), inputs=_files(self.inputs))
        if self.images:
            result["frames"] = {}
            for side, names in stereo_frames(ROOT).items():
                hashes = frame_hashes(names)
                # Use the ordered filenames as well as pixels. A retimed or
                # renumbered acquisition must not reuse an earlier stage.
                items = [(Path(p).name, h) for p, h in zip(names, hashes, strict=True)]
                result["frames"][side] = dict(
                    count=len(items), first=items[0][0], last=items[-1][0],
                    sha256=hashlib.sha256(json.dumps(items).encode()).hexdigest())
        return result

    def current(self):
        if not self.outputs or FORCE or not self.receipt.is_file():
            return False
        try:
            return not stale(self.outputs, self.inputs, self.recipe()) and (
                self.validate is None or self.validate())
        except (OSError, ValueError):
            return False

    @property
    def receipt(self):
        return _receipt_path(self.outputs)

    def publish(self, before):
        """Commit a receipt only after both sides succeed and all sources are rechecked."""
        if self.validate is not None and not self.validate():
            raise RuntimeError(f"{self.label}: invalid stage output")
        outputs = _files(self.outputs)
        if self.recipe() != before:
            raise RuntimeError(f"{self.label}: inputs changed during execution")
        path = self.receipt
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            tmp = Path(td) / "receipt.json"
            tmp.write_text(json.dumps(dict(recipe=before, outputs=outputs), indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
            os.replace(tmp, path)

    def execute(self):
        if not self.outputs:
            run(self.label, self.command, cwd=self.cwd)
            return
        if self.current():
            print(f"[阶段 {self.label}] 输入、代码、参数及产物签名一致，跳过", flush=True)
            return
        before = self.recipe()
        self.receipt.unlink(missing_ok=True)
        run(self.label, self.command, cwd=self.cwd)
        self.publish(before)


def residuals_match(primary=None, clean=None, det=None):
    primary, clean, det = primary or TRAJ_3D, clean or TRAJ2D_JC, det or DET_V3
    from zipfile import BadZipFile
    from particle_processing.rematch_rectified import production_match_hashes, load_point_residuals

    try:
        hashes = production_match_hashes(clean["left"], clean["right"], CALIB, det["left"], det["right"])
        load_point_residuals(primary, source_hashes=hashes)
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError, BadZipFile) as exc:
        print(f"[阶段 3/6] 逐点纵差需重新生成，{exc}")
        return False
    return True


def _finite_array(value, shape):
    import numpy as np
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
        raise ValueError(f"Expected a finite numeric array of shape {shape}")
    return arr.astype(float, copy=False)


def _geometry(saved):
    import numpy as np
    from wave_modeling.run_real_pinn import elevation_sign

    center = _finite_array(saved["plane_centroid"], (3,))
    vt = _finite_array(saved["pca_vt"], (3, 3))
    rot = _finite_array(saved["rot"], (2, 2))
    if (str(saved["eta_positive"]) != "toward_camera"
            or not np.allclose(vt @ vt.T, np.eye(3), atol=1e-6)
            or not np.allclose(rot @ rot.T, np.eye(2), atol=1e-6)
            or np.linalg.det(rot) < 0):
        raise ValueError("Invalid coordinate basis")
    return vt, rot, elevation_sign(center, vt[2])


def _replay_holdout(ck, net, trajectories):
    """Reconstruct geometry independently of the checkpoint and rescore on CPU."""
    import numpy as np
    import torch
    from wave_modeling.run_real_pinn import SPLIT, compute_bounds, prepare_data_split

    data = prepare_data_split(trajectories, **SPLIT, verbose=False, split_mode="segment")
    if data["split_info"] != ck["split_info"]:
        raise ValueError("Inconsistent holdout identity")
    if (not np.allclose(ck["plane_centroid"], data["c0"], atol=1e-5, rtol=0)
            or not np.allclose(ck["pca_vt"], data["vt"], atol=1e-6, rtol=0)):
        raise ValueError("Checkpoint plane differs from the training PCA")
    train, test = data["dedup_tr"], data["dedup_te"]
    for pts in (train, test):
        pts[:, :2] = pts[:, :2] @ ck["rot"].T
    bounds = compute_bounds(train)
    if any(not np.allclose(ck["bounds"][k], bounds[k], atol=1e-4, rtol=0) for k in bounds):
        raise ValueError("Checkpoint bounds differ from the projected training coordinates")
    net.eval()
    with torch.inference_mode():
        xyt = torch.tensor(test[:, [0, 1, 3]], dtype=torch.float32)
        eta = torch.tensor(test[:, 2:3], dtype=torch.float32)
        pred = torch.cat([net.predict(batch) for batch in xyt.split(4096)])
        mse = (pred - eta).square().mean()
        scores = [float(mse.sqrt()), float(1 - mse / eta.var(unbiased=False))]
    # Training may use CUDA. Allow small differences in float32 kernels.
    if not np.allclose(scores, [ck["rmse_test"], ck["r2_test"]], rtol=1e-5, atol=1e-5):
        raise ValueError(f"Holdout scores disagree with replay: RMSE={scores[0]}, R²={scores[1]}")


def checkpoint_matches(checkpoint, trajectories):
    import pickle
    from zipfile import BadZipFile
    import numpy as np
    import torch
    from wave_modeling.pinn_v2 import PINNWaveV2
    from particle_processing.archive_pairs import sidecar_path
    from wave_modeling.run_real_pinn import checkpoint_basis, validate_production_config

    try:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        validate_production_config(ck)
        if (ck["split_mode"] != "segment" or ck["debias_mode"] != "median"
                or ck["holdout_target"] != "segment_median" or ck["split_info"]["mode"] != "segment"):
            raise ValueError("Incompatible split or debiasing")
        vt, _, sign = _geometry(ck)
        if not isinstance(ck["rot"], np.ndarray):
            raise ValueError("Expected a NumPy rotation matrix")
        if sign != 1 or not np.allclose(vt[2], _finite_array(ck["plane_normal"], (3,))):
            raise ValueError("Inconsistent plane normal")
        checkpoint_basis(ck, trajectories)
        _finite_array([ck["rmse_test"], ck["r2_test"]], (2,))
        bounds = ck["bounds"]
        _finite_array([bounds[k] for k in "xyt"], (3, 2))
        with torch.random.fork_rng(devices=[]):
            net = PINNWaveV2(bounds, **ck["arch"])
        state = ck["model"]
        for key, ref in net.state_dict().items():
            tensor = state[key]
            if (tensor.shape != ref.shape or tensor.dtype != ref.dtype or not tensor.isfinite().all()
                    or (key in ("lo", "hi") and not torch.equal(tensor, ref))):
                raise ValueError(f"Invalid model tensor {key}")
        net.load_state_dict(state, strict=True)
        if not (net.hi > net.lo).all() or net.eta_scale <= 0:
            raise ValueError("Invalid normalization")
        if sidecar_path(trajectories, "_ids").exists():
            _replay_holdout(ck, net, trajectories)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError,
            RuntimeError, EOFError, ImportError, BadZipFile, pickle.UnpicklingError) as exc:
        print(f"[阶段 5/6] 重新训练 PINN：{str(exc)[:250]}")
        return False
    return True


def field_matches(field_path, checkpoint, trajectories):
    import zlib
    from zipfile import BadZipFile

    import numpy as np
    from wave_modeling.final_visualize import WAVE_FILTER, EDGE_S
    from wave_modeling.run_real_pinn import FPS, file_sha256
    from wave_modeling.field_support import SUPPORT_MM, payload_digest

    try:
        with np.load(field_path, allow_pickle=False) as archive:
            if "content_sha256" not in archive or len(set(archive.files)) != len(archive.files):
                return False
            saved = dict(archive)
            if (str(saved["content_sha256"]) != payload_digest(saved)
                    or str(saved["checkpoint_sha256"]) != file_sha256(checkpoint)
                    or str(saved["trajectory_sha256"]) != file_sha256(trajectories)):
                return False
            vt, rot, sign = _geometry(saved)
            for key, expected in (("elevation_normal", sign * vt[2]), ("xi_axis", rot[0] @ vt[:2]),
                                  ("zeta_axis", rot[1] @ vt[:2])):
                if not np.allclose(_finite_array(saved[key], (3,)), expected):
                    return False
            axes = []
            for key in ("xi", "zeta", "t"):
                a = saved[key]
                axis = _finite_array(a, (a.size,))
                spacing = np.diff(axis)
                if axis.size < 2 or not (spacing > 0).all() or not np.allclose(spacing, spacing[0]):
                    return False
                axes.append(axis)
            shape = tuple(map(len, axes))
            for key in ("eta", "eta_wave"):
                _finite_array(saved[key], shape)
            t = axes[-1]
            valid = np.minimum(t - t[0], t[-1] - t) >= EDGE_S
            mask = saved["eta_wave_valid_t"]
            coverage = saved["coverage"]
            support = saved["coverage_train_t"]
            dist = saved["coverage_train_distance_mm"]
            missing = np.isinf(dist)
            return (str(saved["split_mode"]) == "segment" and str(saved["debias_mode"]) == "median"
                    and float(saved["coverage_train_radius_mm"]) == SUPPORT_MM
                    and np.array_equal(saved["coverage_train_frame"], np.rint(t * FPS).astype(int))
                    and coverage.dtype == bool and coverage.shape == shape[:2]
                    and support.dtype == bool and support.shape == shape and support.any()
                    and dist.shape == shape and dist.dtype.kind == "f" and (dist >= 0).all()
                    and np.array_equal(missing.any(axis=(0, 1)), missing.all(axis=(0, 1)))
                    and np.array_equal(support, dist < SUPPORT_MM)
                    and float(saved["model_to_up_sign"]) == sign
                    and str(saved["eta_wave_filter"]) == WAVE_FILTER
                    and float(saved["eta_wave_edge_s"]) == EDGE_S
                    and np.array_equal(saved["eta_wave_band_hz"], [0.6, 1.0])
                    and float(saved["eta_wave_transition_hz"]) == 0.1
                    and mask.dtype == bool and np.array_equal(mask, valid)
                    and 0.6 <= float(saved["eta_wave_carrier_hz"]) <= 1.0)
    except (OSError, KeyError, TypeError, IndexError, ValueError, EOFError, BadZipFile, zlib.error):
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


def production_stages(output_dir=None):
    """Build the same processing plan for default or isolated output paths."""
    isolated = output_dir is not None
    if isolated:
        output_dir = Path(output_dir).resolve()
        def paths(folder, records):
            return {s: str(output_dir / "data" / folder / Path(p).name) for s, p in records.items()}
        det = paths("detections", DET_V3)
        tracks = paths("trajectories", TRAJ2D)
        clean = paths("trajectories", TRAJ2D_JC)
        primary = str(output_dir / "data/trajectories" / Path(TRAJ_3D).name)
        ids = str(sidecar_path(primary, "_ids"))
        annotation = str(Path(primary).with_suffix("")) + "_dy.npz"
        model = str(output_dir / "pinn_real.pt")
        png, field = (str(output_dir / name) for name in ("final_result.png", "final_field.npz"))
        folder = str(output_dir)
    else:
        det, tracks, clean = DET_V3, TRAJ2D, TRAJ2D_JC
        primary, ids, annotation = TRAJ_3D, TRAJ_IDS, TRAJ_DY
        model, png, field, folder = PINN_PT, FINAL_PNG, FINAL_NPZ, REAL_RUN

    code_root = Path(__file__).resolve().parent
    def pp(*names):
        return [code_root / "particle_processing" / (name + ".py") for name in names]

    def wm(*names):
        return [code_root / "wave_modeling" / (name + ".py") for name in names]

    cameras = ("left", "right")
    det_files = [det[s] for s in cameras] + [str(sidecar_path(det[s], "_meta")) for s in cameras]
    both = [tracks[s] for s in cameras]
    cuts = [clean[s] for s in cameras]
    common = pp("archive_pairs", "frame_identity", "detection_output")
    training = wm("pinn_v2", "run_real_pinn", "diag_hovmoller_xcorr", "eval_c_block_bootstrap",
                  "production_paths") + pp("archive_pairs")
    detect = [PY, "particle_processing/02c_detection_v3_localmax.py", "both", "--tag=v3"]
    if isolated:
        detect += ["--output-root", folder]
    return [
        Stage("0/6 v3 检测", detect, [CALIB], det_files,
              common + pp("02c_detection_v3_localmax"), images=True,
              validate=lambda: all(pair_is_current(det[s], "_meta") for s in cameras)),
        Stage("1/6 物理外观跟踪",
              [PY, "particle_processing/03b_tracker_appearance.py", det["left"], det["right"], *both,
               "--no-foam", "--max-age", "8", "--gate-near", "5", "--gate-far", "50", "--ncc-thr", "0.55"],
              det_files + [CALIB], both, common + pp("03b_tracker_appearance", "rematch_rectified"), images=True),
        Stage("2/6 跳切清洗",
              [PY, "particle_processing/clean_tracks_jumpcut.py", "--src", *both, "--dst", *cuts,
               "--step-abs", "5", "--step-per-frame", "2.5"],
              both, cuts, pp("clean_tracks_jumpcut", "rematch_rectified")),
        Stage("3/6 双目匹配及连续性筛选",
              [PY, "rematch_dino_v2.py", *cuts, primary, "--hung-only", "--stereo-continuity",
               f'--left-detections={det["left"]}', f'--right-detections={det["right"]}'],
              [*cuts, *det_files, CALIB], [primary, ids, annotation],
              common + pp("rematch_dino_v2", "rematch_rectified", "rematch_dino_common", "stereo_continuity"),
              validate=lambda: pair_is_current(primary, "_ids") and residuals_match(primary, clean, det),
              cwd=os.path.join(ROOT, "particle_processing")),
        Stage("4/6 相位测速", [PY, "wave_modeling/eval_tracks.py", primary, "生产链 v3+物理修复"], [], [], []),
        Stage("4b/6 欧拉平面波留出基线", [PY, "wave_modeling/eval_planewave_baseline.py", primary], [], [], []),
        Stage("5/6 方向先验 PINN", [PY, "wave_modeling/run_real_pinn.py", primary, "--output-dir", folder],
              [primary, ids], [model, os.path.join(folder, "field_comparison.png")], training,
              validate=lambda: checkpoint_matches(model, primary)),
        Stage("6/6 最终可视化", [PY, "wave_modeling/final_visualize.py", primary,
              "--checkpoint", model, "--output-dir", folder], [model, primary, ids], [png, field],
              training + wm("final_visualize", "field_support"),
              validate=lambda: field_matches(field, model, primary)),
    ]


def main(output_dir=None):
    t_start = time.time()
    if not os.path.isfile(CALIB):
        sys.exit(f"[错误] 缺少标定文件: {CALIB}")
    stereo_frames(ROOT)
    folder = Path(REAL_RUN if output_dir is None else output_dir).resolve()
    with writer_lock(folder):
        if output_dir is None:
            backup_baseline()
        else:
            # Do not adopt an existing experiment or a frozen snapshot.
            folder.mkdir(exist_ok=True, parents=True)
            marker = folder / ".sjtu-pipeline"
            if not marker.exists():
                if any(folder.iterdir()):
                    raise ValueError("Choose a new output directory or a previous isolated pipeline run")
                marker.write_text("sjtu-v1", encoding="utf-8")
            elif marker.read_text(encoding="utf-8") != "sjtu-v1":
                raise ValueError("Unknown pipeline output directory")
        steps = production_stages(output_dir)
        for step in steps:
            step.execute()
    print(f"全链路完成，总用时 {(time.time() - t_start) / 60:.1f} 分钟。成果 {steps[-1].outputs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="重跑全部阶段")
    parser.add_argument("--output-dir", type=Path, help="独立运行目录，原图和标定仍来自本项目")
    args = parser.parse_args()
    FORCE = args.force
    main(args.output_dir)
