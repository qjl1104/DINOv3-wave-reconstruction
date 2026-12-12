# inspect_app.py
# -*- coding: utf-8 -*-
"""
波浪重建全链路工序调试台（streamlit 网页）。

每个页签对应一道工序，可交互翻看任意帧/任意轨迹，打开黑箱逐环评估：
  总览 | 预处理/矫正 | 检测 | 2D 跟踪 | 跨相机匹配 | 3D 点云 | 互谱裁判 | PINN 重建 | 基准对比

启动（项目根目录）：
    .venv_fs/Scripts/python.exe -m streamlit run inspect_app.py
"""
import os
import pickle
import subprocess
import sys
import time

import cv2
import numpy as np
import streamlit as st
ROOT = os.path.dirname(os.path.abspath(__file__))
PP_DIR = os.path.join(ROOT, "particle_processing")
sys.path.insert(0, PP_DIR)

# 2D 轨迹 pkl 反序列化需要 Track 等类定义（与 stage_gallery.py 相同的补丁）
import __main__  # noqa: E402
from detection_output import load_detections_pair
from frame_identity import file_revision, stereo_frames
from archive_pairs import load_pair, pair_is_current, sidecar_path
import rematch_rectified as rr  # noqa: E402
from wave_modeling.diag_hovmoller_xcorr import peak_freq_interp
from wave_modeling.production_paths import OUT as REAL_RUN, PKL as TRAJ3D
from wave_modeling.run_real_pinn import checkpoint_basis, elevation_sign, file_sha256

for _n in ["Track", "UltraTrack", "WaveParticleTrack", "StrictTrack",
           "SimpleKalmanFilter", "ImprovedKalmanFilter",
           "ExtendedKalmanFilter", "OptimizedExtendedKalmanFilter",
           "UltraOptimizedKalmanFilter", "WaveParticleKalmanFilter",
           "StrictWaveKalmanFilter"]:
    setattr(__main__, _n, getattr(rr, _n))
__main__.RobustKalmanFilter = type("RobustKalmanFilter", (rr.SimpleKalmanFilter,), {})

DISP_PLANE = rr.DISP_PLANE  # None 时在匹配页签由当前 3D 轨迹自洽拟合平均液面视差平面
DISP_PLANE_TOL = rr.DISP_PLANE_TOL

CALIB = os.path.join(ROOT, "camera_calibration/params/stereo_calib_params_from_matlab_full.npz")
TRAJ2D = {s: os.path.join(ROOT, f"data/trajectories/trajectories_2d_{s}_v3nf_jumpcut.pkl") for s in ("left", "right")}
PINN_PT = os.path.join(REAL_RUN, "pinn_real.pt")
FIELD_NPZ = os.path.join(REAL_RUN, "final_field.npz")
YAN_DIR = os.path.join(ROOT, "data/reference/yan2021_gauge")
FPS = 50.0
F_WAVE = 0.79        # 名义欧拉规则波频率 Hz
F_WAVE_L = 0.7833    # 实测拉格朗日遭遇主频参考值 Hz

st.set_page_config(page_title="波浪重建工序调试台", layout="wide")


# ---------------------------------------------------------------- 数据加载（缓存）
def load_calib():
    return _load_calib(file_revision(CALIB))


@st.cache_resource
def _load_calib(revision):
    with np.load(CALIB) as data:
        return dict(data)


@st.cache_data
def _load_v3_detection_pair(path, primary_revision, side_revision):
    return load_detections_pair(path)


@st.cache_data
def _load_detection_points(path, revision):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_tracks2d(side, variant="v3nf"):
    path = trajectory2d_path(side, variant)
    return _load_detection_points(path, file_revision(path))


def trajectory2d_path(side, variant):
    return os.path.join(ROOT, f"data/trajectories/trajectories_2d_{side}_{variant}_jumpcut.pkl")


def trajectory_path(variant):
    return TRAJ3D if variant == "v3nf_hung" else os.path.join(ROOT, f"data/trajectories/trajectories_3d_{variant}_dino.pkl")


def load_traj3d(variant="v3nf_hung"):
    path = trajectory_path(variant)
    return _read_traj3d(path, file_revision(path))


@st.cache_data
def _read_traj3d(path, revision):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def _matched_tracks(path, revision, ids_revision):
    return load_pair(path, "_ids")


@st.cache_data
def _bound_residuals(path, left, right, calibration, revisions):
    hashes = rr.dy_input_hashes(left, right, calibration)
    return rr.load_point_residuals(path, source_hashes=hashes)[1]


def matched_observations(frame, ids, left, right):
    """Only a unique original ID at this exact frame is an observation."""
    result = np.full((len(ids), 2, 2), np.nan)
    for side, tracks in enumerate((left, right)):
        points = {}
        for track in tracks:
            if frame in track.points:
                key = getattr(track, "orig_id", track.id)
                points[key] = track.points[frame] if key not in points else None
        for row, pair in enumerate(ids):
            xy = points.get(pair[side])
            if xy is not None:
                result[row, side] = xy
    return result, np.isfinite(result).all(axis=(1, 2))


def supported_field(field, wave):
    valid = (np.asarray(field["coverage_train_t"], dtype=bool) if "coverage_train_t" in field
             else np.asarray(field["coverage"], dtype=bool)[:, :, None])
    if wave:
        t = field["t"]
        edges = (t >= t[0] + 0.5) & (t <= t[-1] - 0.5)
        valid = valid & field.get("eta_wave_valid_t", edges)[None, None, :]
    return np.where(valid, field["eta_wave" if wave else "eta"], np.nan)


def shift_without_wrap(values, lag):
    shifted = np.full(len(values), np.nan)
    if abs(lag) < len(values):
        start, stop = max(0, lag), min(len(values), len(values) + lag)
        shifted[start:stop] = values[start - lag:stop - lag]
    return shifted


TRAJ2D_VARIANTS = {"v3nf (泡沫过滤, 生产)": "v3nf", "v3app (含泡沫, 对照)": "v3app"}
TRAJ3D_VARIANTS = {"v3nf_hung (泡沫过滤, 生产)": "v3nf_hung", "v3app_hung (含泡沫, 对照)": "v3app_hung"}


def load_field():
    def optional_revision(path):
        try:
            return file_revision(path)
        except FileNotFoundError:
            return None

    return _read_field(file_revision(FIELD_NPZ), optional_revision(PINN_PT), optional_revision(TRAJ3D))


@st.cache_data
def _read_field(field_revision, checkpoint_revision, trajectory_revision):
    with np.load(FIELD_NPZ) as data:
        field = {k: data[k] for k in data.files}
    if "coverage_train_t" in field or "content_sha256" in field:
        from wave_modeling.field_support import payload_digest
        if str(field.get("content_sha256", "")) != payload_digest(field):
            raise ValueError("场文件内容指纹不符，请重新导出")
    if "eta_positive" in field:
        if str(field["eta_positive"]) != "toward_camera":
            raise ValueError("场文件的高程方向未知，请用 final_visualize.py 重新导出")
        for key, path, stamp in (("checkpoint_sha256", PINN_PT, checkpoint_revision),
                                 ("trajectory_sha256", TRAJ3D, trajectory_revision)):
            if key not in field:
                raise ValueError(f"场文件缺少 {key}，请从配对的权重和轨迹重新导出")
            if stamp is not None and str(field[key]) != file_sha256(path):
                raise ValueError(f"场文件的输入指纹与 {os.path.basename(path)} 不匹配，请检查产物配对")
        return field
    # Legacy NPZ has no checkpoint hash. Verify raw grid predictions before
    # applying a sign from the checkpoint currently beside the export.
    import torch
    from wave_modeling.pinn_v2 import PINNWaveV2
    ck = torch.load(PINN_PT, map_location="cpu", weights_only=False)
    checkpoint_basis(ck, TRAJ3D)
    model = PINNWaveV2(ck["bounds"], learn_c=False)
    model.load_state_dict(ck["model"])
    model.eval()
    eta = field["eta"]
    idx = np.unravel_index(np.linspace(0, eta.size-1, 29, dtype=int), eta.shape)
    coords = np.column_stack([field[k][i] for k, i in zip(("xi", "zeta", "t"), idx)])
    with torch.no_grad():
        predicted = model.predict(torch.tensor(coords, dtype=torch.float32)).numpy().ravel()
    if not np.allclose(eta[idx], predicted, rtol=1e-4, atol=0.02):
        raise ValueError("场文件与当前 PINN 权重不匹配，请从对应 checkpoint 重新导出")
    sign = elevation_sign(ck["plane_centroid"], ck["plane_normal"])
    field["eta"] *= sign
    field["eta_wave"] *= sign
    return field


@st.cache_data
def load_yan():
    out = {}
    p1 = os.path.join(YAN_DIR, "fig4-10_gauge_4s.csv")
    p2 = os.path.join(YAN_DIR, "fig4-11_gauge_vs_binocular_4s.csv")
    if os.path.exists(p1):
        out["gauge410"] = np.loadtxt(p1, delimiter=",", skiprows=1)
    if os.path.exists(p2):
        out["cmp411"] = np.loadtxt(p2, delimiter=",", skiprows=1)
    return out


def image_files():
    stamps = tuple(os.stat(os.path.join(ROOT, f"data/{side}_images")).st_mtime_ns
                   for side in ("left", "right"))
    return _image_files(ROOT, stamps)


@st.cache_data
def _image_files(root, stamps):
    return stereo_frames(root)


def rect_frame(side, frame0, gray=True):
    """frame0 为 0 基帧号；返回矫正图（gray 或 bgr）。全分辨率。"""
    files = image_files()[side]
    if not 0 <= frame0 < len(files):
        return None
    path = files[frame0]
    return _rect_frame(side, path, file_revision(path), file_revision(CALIB), gray)


@st.cache_data(max_entries=32)
def _rect_frame(side, path, revision, calib_revision, gray):
    calib = load_calib()
    img = cv2.imread(path, 0)
    if img is None:
        return None
    rect = cv2.remap(img, calib[f"map1_{side}"], calib[f"map2_{side}"], cv2.INTER_LINEAR)
    return rect if gray else cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR)


def bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- 小组件
def regrid_fft(fr, eta):
    """缺帧重采样（≤4 帧空洞线性插值，长洞置 0）+ Hann 窗 + 8192 零填充 FFT，返回 (freqs, amp)。"""
    fr = np.asarray(fr)
    grid = np.arange(fr[0], fr[-1] + 1)
    out = np.interp(grid, fr, eta)
    long = np.flatnonzero(np.diff(fr) - 1 > 4)
    for i in long:
        out[fr[i] - grid[0] + 1: fr[i + 1] - grid[0]] = 0.0
    out = out - out.mean()
    n_fft = max(8192, len(out))
    spec = np.abs(np.fft.rfft(out * np.hanning(len(out)), n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1 / FPS)
    return freqs, spec


def eta_of_traj3d(trajs, plane):
    """3D 轨迹 → (片段列表[(帧, η)], 平面法向, 质心)。"""
    c, nvec = plane
    out = []
    for t in trajs:
        if len(t) < 2:
            continue
        eta = (t[:, 1:4] - c) @ nvec
        out.append((t[:, 0].astype(int), eta))
    return out


def plane_vt(pts):
    """返回与 np.linalg.svd(pts-c) 相同的 vt 行基（方差降序），
    用 3x3 协方差 eigh 实现，避免 (N,3) 全量 SVD 的 (N,N) 内存爆炸。"""
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    _, ev = np.linalg.eigh(cov)  # 列向量，特征值升序
    return c, ev[:, ::-1].T      # 行基降序：[最大方差, 次大, 法向]


def fit_plane(pts):
    c, vt = plane_vt(pts)
    nvec = vt[2] * elevation_sign(c, vt[2])
    return c, nvec


def stat_card(label, value, help_txt=None):
    st.metric(label, value, help=help_txt)


def frame_player(key, label, values):
    """一体化帧播放器：返回 (frame, playing, fps)。
    播放中滑块隐藏（显示当前帧文本），纯计数键推进——完全不触碰
    控件 session_state，规避新版 streamlit 的控件键修改限制；
    暂停时滑块出现，拖动选择起始帧，再播放从该帧继续。"""
    play_key, ctr_key = f"{key}_playing", f"{key}_ctr"
    if play_key not in st.session_state:
        st.session_state[play_key] = False
    if ctr_key not in st.session_state:
        st.session_state[ctr_key] = 0
    c1, c2 = st.columns([1, 3])
    if c1.button("⏸ 暂停" if st.session_state[play_key] else "▶ 播放", key=f"{key}_btn"):
        was = st.session_state[play_key]
        st.session_state[play_key] = not was
        if was:  # 播放→暂停：标记，下一渲染把控件预置到停下的帧
            st.session_state[f"{key}_justplayed"] = True
        st.rerun()
    fps = c2.selectbox("目标帧/秒（实际受渲染限制）", [1, 2, 5, 10, 20, 50], index=2, key=f"{key}_fps")
    if st.session_state[play_key]:
        frame = values[st.session_state[ctr_key] % len(values)]
        st.caption(f"播放中：frame {frame}（暂停后可拖动跳转）")
    else:
        if st.session_state.get(f"{key}_justplayed"):
            # 实例化前预置（合法时机），并清除标记
            st.session_state[f"{key}_w"] = values[st.session_state[ctr_key] % len(values)]
            st.session_state[f"{key}_justplayed"] = False
        frame = st.select_slider(label, options=values, key=f"{key}_w")
        st.session_state[ctr_key] = values.index(frame)
    return frame, st.session_state[play_key], fps


def frame_player_tick(key, values, fps):
    """页签渲染末尾调用：播放中则等待后推进计数键并 rerun。"""
    if not st.session_state.get(f"{key}_playing"):
        return
    time.sleep(1.0 / fps)
    st.session_state[f"{key}_ctr"] = (st.session_state[f"{key}_ctr"] + 1) % len(values)
    st.rerun()


# ---------------------------------------------------------------- 页签实现
def tab_overview():
    st.header("全链路总览")
    st.markdown("""每道工序的交互检视见上方页签。本页做**产物新鲜度体检**：
若产物的修改时间早于其输入（红色），说明该环节在输入更新后未重跑，看到的图是旧数据。""")

    def pp_py(*names):
        return [os.path.join(ROOT, "particle_processing", n + ".py") for n in names]

    def wm_py(*names):
        return [os.path.join(ROOT, "wave_modeling", n + ".py") for n in names]

    from run_full_pipeline import checkpoint_matches, field_matches

    chain = []
    for side, label in (("left", "左"), ("right", "右")):
        img_dir = os.path.join(ROOT, f"data/{side}_images")
        det = os.path.join(ROOT, f"data/detections/detections_{side}_v3.pkl")
        meta = os.path.splitext(det)[0] + "_meta.pkl"
        tracks = os.path.join(ROOT, f"data/trajectories/trajectories_2d_{side}_v3nf.pkl")
        chain.extend([
            (f"v3 检测 ({label})", det, [img_dir, *image_files()[side], CALIB, *pp_py("02c_detection_v3_localmax", "detection_output", "archive_pairs", "frame_identity")]),
            (f"v3 检测元数据 ({label})", meta, [det]),
            (f"2D 轨迹 ({label})", tracks, [det, meta, CALIB, *pp_py("03b_tracker_appearance")]),
            (f"2D 轨迹 jumpcut ({label})", TRAJ2D[side], [tracks, *pp_py("clean_tracks_jumpcut")]),
        ])
    traj_ids = os.path.splitext(TRAJ3D)[0] + "_ids.pkl"
    chain += [
        ("3D 轨迹 (v3nf_hung, 生产)", TRAJ3D, [*TRAJ2D.values(), CALIB, *pp_py("rematch_dino_v2", "rematch_rectified", "rematch_dino_common", "archive_pairs")]),
        ("3D 粒子 ID 边车", traj_ids, [TRAJ3D]),
        ("逐点纵向残差", os.path.splitext(TRAJ3D)[0] + "_dy.npz", [TRAJ3D, *TRAJ2D.values(), CALIB]),
        ("PINN 模型 (learn_c=True)", PINN_PT, [TRAJ3D, traj_ids, *wm_py("pinn_v2", "run_real_pinn", "diag_hovmoller_xcorr")]),
        ("最终场 npz", FIELD_NPZ, [PINN_PT, TRAJ3D, *wm_py("final_visualize", "diag_hovmoller_xcorr")]),
        ("最终成果图", os.path.join(REAL_RUN, "final_result.png"), [PINN_PT, TRAJ3D, *wm_py("final_visualize", "diag_hovmoller_xcorr")]),
        ("工序画廊 stage4", os.path.join(ROOT, "data/visualization/stage4_matches.png"), [TRAJ3D, *pp_py("stage_gallery")]),
        ("工序画廊 stage5", os.path.join(ROOT, "data/visualization/stage5_pointcloud.png"), [TRAJ3D, PINN_PT, *pp_py("stage_gallery")]),
    ]
    rows = []
    for name, path, deps in chain:
        if not os.path.exists(path):
            rows.append((name, "缺失", "-", "-"))
            continue
        mt = os.path.getmtime(path)
        issues = [os.path.basename(d) for d in deps if not os.path.exists(d) or os.path.getmtime(d) > mt]
        detail = ", ".join(issues[:5]) + (f" 等 {len(issues)} 项" if len(issues) > 5 else "")
        status = "🔴 输入缺失或已更新 (" + detail + ")" if issues else "🟢 与所列输入一致"
        for suffix in ("_meta", "_ids"):
            if path.endswith(suffix + ".pkl") and not pair_is_current(deps[0], suffix):
                status = "🔴 主文件与边车内容不匹配"
        if path == PINN_PT and status.startswith("🟢") and os.path.isfile(TRAJ3D):
            if not checkpoint_matches(PINN_PT, TRAJ3D):
                status = "🔴 权重缺少生产训练配置或与当前轨迹不匹配"
        if path == FIELD_NPZ and status.startswith("🟢") and os.path.isfile(PINN_PT) and os.path.isfile(TRAJ3D):
            if not field_matches(FIELD_NPZ, PINN_PT, TRAJ3D):
                status = "🔴 场文件的滤波版本、有效时窗或输入指纹不匹配"
        rows.append((name, time.strftime("%m-%d %H:%M", time.localtime(mt)),
                     f"{os.path.getsize(path) / 1e6:.1f} MB", status))
    st.table({"产物": [r[0] for r in rows], "修改时间": [r[1] for r in rows],
              "大小": [r[2] for r in rows], "状态": [r[3] for r in rows]})

    st.subheader("关键数量")
    try:
        trajs = load_traj3d()
        n_pts = sum(len(t) for t in trajs)
        fr_all = np.concatenate([t[:, 0] for t in trajs if len(t)])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("3D 轨迹段数", len(trajs))
        c2.metric("总 3D 点数", n_pts)
        c3.metric("帧覆盖范围", f"{int(fr_all.min())}–{int(fr_all.max())}")
        c4.metric("平均每帧点数", f"{n_pts / max(1, len(np.unique(fr_all))):.0f}")
    except Exception as e:
        st.warning(f"3D 轨迹读取失败: {e}")

    st.subheader("刷新命令速查")
    st.code("""# 全链路重跑（轨迹→匹配→裁判→PINN→最终图）
.venv_fs/Scripts/python.exe run_full_pipeline.py
# 5 张静态工序图
.venv_fs/Scripts/python.exe particle_processing/stage_gallery.py
# 2D 轨迹质检三件套 / 动态视频
.venv_fs/Scripts/python.exe particle_processing/qc_tracks_2d.py left
.venv_fs/Scripts/python.exe particle_processing/qc_tracks_video.py left
# 互谱裁判（Hovmöller + 独立测 c）
.venv_fs/Scripts/python.exe wave_modeling/diag_hovmoller_xcorr.py
# 一眼核验
.venv_fs/Scripts/python.exe wave_modeling/verify_results.py""", language="bash")


def tab_preprocess():
    st.header("① 预处理与矫正")
    side = st.radio("相机", ["left", "right"], horizontal=True)
    files = image_files()[side]
    frame0, playing, fps = frame_player("pp", "帧号(0基)", list(range(len(files))))
    raw = cv2.imread(files[frame0], 0)
    rect = rect_frame(side, frame0)
    pp_path = os.path.join(ROOT, f"data/preprocessed/{side}/preprocessed_frame_{frame0:05d}.png")
    pp = cv2.imread(pp_path, 0) if os.path.exists(pp_path) else None
    imgs, titles = [], []
    if raw is not None:
        imgs.append(raw); titles.append("原始图")
    if rect is not None:
        imgs.append(rect); titles.append("矫正图")
    if pp is not None:
        imgs.append(pp); titles.append("预处理后(背景减除)")
    if imgs:
        st.image(np.hstack(imgs), caption=" | ".join(titles), width='stretch')
    bg_path = os.path.join(ROOT, f"data/preprocessed/background_{side}.png")
    if os.path.exists(bg_path):
        with st.expander("背景模型图"):
            st.image(cv2.imread(bg_path, 0), width='stretch')
    st.caption("看点：预处理后泡沫是否清晰保留、背景是否压干净；矫正后左右图同一行是否对应同一水平线。")
    frame_player_tick("pp", list(range(len(files))), fps)


def tab_detection():
    st.header("② 粒子检测")
    col_s, col_v = st.columns(2)
    side = col_s.radio("相机", ["left", "right"], horizontal=True, key="det_side")
    version = col_v.radio("检测版本", ["v1", "v2", "v3"], index=2, horizontal=True, key="det_ver",
                          help="v1=严格形状过滤 | v2=放宽形状过滤 | v3=生产局部极大值检测")
    suffix = "" if version == "v1" else f"_{version}"
    path = os.path.join(ROOT, f"data/detections/detections_{side}{suffix}.pkl")
    metas = None
    read_errors = (OSError, ValueError, pickle.UnpicklingError, EOFError)
    try:
        stamp = file_revision(path)
        if version == "v3":
            meta = os.path.splitext(path)[0] + "_meta.pkl"
            try:
                dets, metas = _load_v3_detection_pair(path, stamp, file_revision(meta))
            except read_errors as exc:
                st.warning(f"水沫标记缺失或未通过配对校验，仅显示检测坐标。{exc}")
                dets = _load_detection_points(path, stamp)
        else:
            dets = _load_detection_points(path, stamp)
    except read_errors as exc:
        st.warning(f"无法读取 {side} 的 {version} 检测点。{exc}")
        return
    if not len(dets):
        st.info("检测文件中没有帧。")
        return
    frame0, playing, fps = frame_player("det", "帧号(0基)", list(range(len(dets))))
    hide_foam = False
    if version == "v3" and metas is not None:
        hide_foam = st.checkbox("隐藏水沫（big_comp≥1，等同生产 --no-foam 视图）", value=True)
    rect = rect_frame(side, frame0, gray=False)
    if rect is None:
        st.warning(f"无法读取 {side} 帧 {frame0} 图像")
        return
    pts = dets[frame0]
    mm = metas[frame0] if metas is not None else None
    n_clean, n_foam = 0, 0
    for k, (x, y) in enumerate(pts):
        big = int(mm[k][3]) if (mm is not None and len(mm) > k and len(mm[k]) >= 4) else 0
        if big >= 1:
            n_foam += 1
            if hide_foam:
                continue
            col = (0, 0, 255) if big == 1 else (0, 128, 255)  # 红=巨型水沫域 橙=带内水沫
        else:
            n_clean += 1
            col = (0, 255, 0)
        cv2.circle(rect, (int(x), int(y)), 8, col, 2, cv2.LINE_AA)
    count_label = f"{n_clean} markers + {n_foam} foam" if mm is not None else f"{len(pts)} detections"
    cv2.putText(rect, f"{count_label} @f{frame0} [{version}]", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    legend = "绿=标识物 红=巨型水沫域 橙=带内水沫" if mm is not None else "绿=未分类检测点"
    st.image(bgr2rgb(rect), caption=f"检测点叠加 frame {frame0} ({version})，{legend}", width='stretch')
    counts = np.array([len(d) for d in dets])
    st.line_chart({"每帧检测数": counts})
    st.caption(f"{version} 全序列: 均值 {counts.mean():.0f}, 最小 {counts.min()}, 最大 {counts.max()}。"
               "看点：检测数是否稳定；突然掉零说明预处理/阈值在该帧失效。"
               "（v3 检测 pkl 保留水沫点仅打标记，生产链跟踪时 --no-foam 剔除）")
    frame_player_tick("det", list(range(len(dets))), fps)

    with st.expander("真 50fps 播放：预渲染视频片段"):
        st.caption("逐帧 rerun 的播放方式受渲染/传输限制（实际 ~2-5fps）。"
                   "预渲染 mp4 才是满帧率播放。对当前相机+版本+水沫开关渲染。")
        n_seg = st.number_input("片段长度（帧）", 50, 1000, 200, 50, key="det_seglen")
        if st.button("渲染并播放", key="det_vid_btn"):
            vpath = os.path.join(ROOT, f"data/visualization/det_preview_{side}_{version}.mp4")
            os.makedirs(os.path.dirname(vpath), exist_ok=True)
            with st.spinner(f"渲染 {n_seg} 帧..."):
                vw = None
                for f0 in range(min(int(n_seg), len(dets))):
                    frm = rect_frame(side, f0, gray=False)
                    if frm is None:
                        continue
                    pm = metas[f0] if metas is not None else None
                    for k, (x, y) in enumerate(dets[f0]):
                        big = int(pm[k][3]) if (pm is not None and len(pm) > k and len(pm[k]) >= 4) else 0
                        if big >= 1:
                            if hide_foam:
                                continue
                            col = (0, 0, 255) if big == 1 else (0, 128, 255)
                        else:
                            col = (0, 255, 0)
                        cv2.circle(frm, (int(x), int(y)), 8, col, 2, cv2.LINE_AA)
                    if vw is None:
                        vw = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), 50,
                                             (frm.shape[1], frm.shape[0]))
                    vw.write(frm)
                vw.release()
            st.video(vpath)


def tab_tracks2d():
    st.header("③ 2D 轨迹跟踪")
    col_s, col_v = st.columns(2)
    side = col_s.radio("相机", ["left", "right"], horizontal=True, key="t2_side")
    variant = col_v.radio("数据集", list(TRAJ2D_VARIANTS.keys()), horizontal=True, key="t2_var")
    try:
        tracks = load_tracks2d(side, TRAJ2D_VARIANTS[variant])
    except FileNotFoundError:
        st.warning(f"数据集 {variant} 的轨迹文件尚未生成（泡沫过滤链可能还在跑）")
        return
    st.write(f"轨迹总数: **{len(tracks)}**（跳切清洗版，{variant}）")

    lens = np.array([len(t.points) for t in tracks])
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("轨迹长度分布")
        st.bar_chart(np.histogram(lens, bins=30)[0])
    with col2:
        st.markdown("叠加图（随机染色，最多 400 条）")
        max_show = st.slider("显示条数", 50, len(tracks), min(400, len(tracks)))
        rect = rect_frame(side, 0, gray=False)
        if rect is None:
            st.warning(f"无法读取 {side} 第 0 帧图像")
        else:
            rng = np.random.default_rng(0)
            for t in tracks[:max_show]:
                fr = sorted(t.points)
                pts = np.array([t.points[k] for k in fr], np.int32)
                col = tuple(int(c) for c in rng.integers(60, 255, 3))
                cv2.polylines(rect, [pts], False, col, 1, cv2.LINE_AA)
            st.image(bgr2rgb(rect), caption="点团/短弧=好；游走长线=身份污染", width='stretch')

    st.subheader("单轨迹检查器")
    order = np.argsort(-lens)
    pick = st.selectbox("选一条轨迹（按长度降序）",
                        [f"#{i} 长{lens[i]} 帧{min(tracks[i].points)}–{max(tracks[i].points)}" for i in order[:50]])
    idx = int(pick.split(" ")[0][1:])  # 标签以 "#原始索引" 开头
    t = tracks[idx]
    frs = np.array(sorted(t.points))
    ys = np.array([t.points[k][1] for k in frs])
    xs = np.array([t.points[k][0] for k in frs])
    freqs, spec = regrid_fft(frs, ys - ys.mean())
    band = (freqs > 0.4) & (freqs < 1.5)
    band_idx = np.flatnonzero(band)
    if len(band_idx):
        k_pk = int(band_idx[np.argmax(spec[band_idx])])
        f_pk = peak_freq_interp(spec, freqs, k_pk)
    else:
        f_pk = 0.0

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(cols=2, rows=1, subplot_titles=("y(t) 像素坐标", "y(t) FFT 谱（零填充）"))
    fig.add_trace(go.Scatter(x=frs / FPS, y=ys, mode="lines", name="y"), row=1, col=1)
    fig.add_trace(go.Scatter(x=freqs[band], y=spec[band], mode="lines", name="FFT"), row=1, col=2)
    fig.add_vline(x=F_WAVE_L, line_dash="dash", line_color="red", row=1, col=2)
    fig.update_xaxes(title_text="t (s)", row=1, col=1)
    fig.update_xaxes(title_text="f (Hz)", row=1, col=2)
    fig.update_layout(height=350, showlegend=False)
    st.plotly_chart(fig, width='stretch')
    st.caption(f"FFT 主峰 {f_pk:.4f} Hz（拉格朗日遭遇频率参考 {F_WAVE_L} Hz，欧拉名义 {F_WAVE} Hz）。"
               "主峰对准=轨迹跟住了同一枚标识物的波动。")

    st.markdown("Patch 抽查（沿轨迹寿命等距 8 帧，肉眼确认是否同一泡沫）")
    cols = st.columns(8)
    show_fr = np.linspace(frs[0], frs[-1], 8).astype(int)
    for c, f0 in zip(cols, show_fr):
        if f0 not in t.points:
            c.caption(f"f{f0}\n(缺帧)")
            continue
        img = rect_frame(side, int(f0))
        x, y = t.points[f0]
        x, y = int(x), int(y)
        patch = img[max(0, y - 40):y + 40, max(0, x - 40):x + 40]
        c.image(patch, caption=f"f{f0}", width='stretch')


def tab_matching():
    st.header("④ 跨相机匹配")
    variant = st.radio("数据集", list(TRAJ3D_VARIANTS.keys()), horizontal=True, key="m_var")
    kind = TRAJ3D_VARIANTS[variant]
    path = trajectory_path(kind)
    ids = None
    try:
        sidecar = sidecar_path(path, "_ids")
        if sidecar.exists():
            trajs, ids = _matched_tracks(path, file_revision(path), file_revision(sidecar))
        else:
            trajs = load_traj3d(kind)
    except FileNotFoundError:
        st.warning(f"数据集 {variant} 的 3D 轨迹尚未生成")
        return
    except ValueError as exc:
        st.warning(f"无法确认源粒子身份，停止展示匹配统计。{exc}")
        return
    calib = load_calib()
    from collections import Counter
    cnt = Counter()
    for t in trajs:
        for fr in set(t[:, 0].astype(int)):
            cnt[fr] += 1
    frames_sorted = [int(f) for f, _ in cnt.most_common()]
    if not frames_sorted:
        st.warning(f"数据集 {variant} 的 3D 轨迹为空，无匹配点可展示")
        return
    frame, playing, fps = frame_player("m", "帧（按匹配点数排序，靠前=点多）", frames_sorted[:200])
    n_pts_frame = cnt[frame]
    st.write(f"frame {frame}: **{n_pts_frame}** 个匹配点")

    K_rect = calib["P1"][:, :3]
    t_rect = np.linalg.inv(calib["P2"][:, :3]) @ calib["P2"][:, 3]
    R1 = calib["R1"]
    rows = [(i, row[1:4]) for i, t in enumerate(trajs) for row in t[t[:, 0] == frame]]
    pts = np.vstack([point for _, point in rows])
    xr = pts @ R1.T
    hl = xr @ K_rect.T
    pl_proj = hl[:, :2] / hl[:, 2:3]
    hr = (xr + t_rect) @ K_rect.T
    pr_proj = hr[:, :2] / hr[:, 2:3]

    # 回查该帧真实左右 2D 观测轨迹点（避免重投影点因 t_rect[1]==0 导致 v_L≡v_R 恒为 0 的假指标）
    pl, pr = pl_proj, pr_proj
    hit = np.zeros(len(rows), dtype=bool)
    corrected = None
    if ids is not None:
        var_2d = kind.removesuffix("_hung")
        try:
            annotation = os.path.splitext(path)[0] + "_dy.npz"
            if os.path.exists(annotation):
                left, right = [trajectory2d_path(s, var_2d) for s in ("left", "right")]
                revisions = tuple(file_revision(p) for p in (path, annotation, left, right, CALIB))
                residuals = _bound_residuals(path, left, right, CALIB, revisions)
                corrected = np.concatenate([dy[t[:, 0] == frame] for dy, t in zip(residuals, trajs)])
            else:
                st.caption("旧档没有逐点纵差文件，可按 ID 回查，无法核验当时的 2D 文件指纹。")
            obs, hit = matched_observations(frame, [ids[i] for i, _ in rows],
                                            load_tracks2d("left", var_2d), load_tracks2d("right", var_2d))
            if hit.any():
                pl, pr = obs[hit, 0], obs[hit, 1]
        except FileNotFoundError:
            st.warning("源 2D 轨迹缺失")
        except (ValueError, KeyError, OSError, EOFError) as exc:
            st.warning(f"无法确认匹配来源，仅展示重投影。{exc}")
    st.caption(f"按原始粒子 ID 与帧号回查双侧观测，覆盖 {hit.sum()}/{len(hit)}（{hit.mean():.1%}）。缺测或不唯一的点不参与统计。")

    L = rect_frame("left", frame, gray=False)
    Rr = rect_frame("right", frame, gray=False)
    if L is None or Rr is None:
        st.warning(f"无法读取帧 {frame} 左右图像")
        return
    both = np.hstack([L, Rr])
    W = L.shape[1]
    n_show = st.slider("显示连线数", 1, min(200, len(pl)), min(60, len(pl))) if len(pl) > 1 else 1
    rng = np.random.default_rng(2)
    sel = rng.choice(len(pl), min(n_show, len(pl)), replace=False)
    for k in sel:
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        cv2.line(both, tuple(np.int32(pl[k])), tuple(np.int32(pr[k] + [W, 0])), col, 1, cv2.LINE_AA)
        cv2.circle(both, tuple(np.int32(pl[k])), 4, col, -1, cv2.LINE_AA)
        cv2.circle(both, tuple(np.int32(pr[k] + [W, 0])), 4, col, -1, cv2.LINE_AA)
    cap_src = "按 ID 回查的双侧观测" if hit.any() else "仅 3D 重投影，无法核实双侧观测"
    st.image(bgr2rgb(both), caption=f"连线应近似水平（{cap_src}）", width='stretch')
    if not hit.any():
        st.info("缺少可核实的双侧观测，本帧的纵差和视差统计留空。")
        frame_player_tick("m", frames_sorted[:200], fps)
        return

    dy = pl[:, 1] - pr[:, 1]
    dy0_frame = float(np.median(dy))
    disp = pl[:, 0] - pr[:, 0]
    plane = DISP_PLANE
    if plane is None:
        # 由当前 3D 轨迹抽样重投影点自洽拟合平均液面视差平面（无硬编码先验）
        pts_fit = np.vstack([t[::max(1, len(t) // 10), 1:4] for t in trajs if len(t)])
        xr_fit = pts_fit @ R1.T
        hl_f = xr_fit @ K_rect.T
        pl_f = hl_f[:, :2] / hl_f[:, 2:3]
        hr_f = (xr_fit + t_rect) @ K_rect.T
        pr_f = hr_f[:, :2] / hr_f[:, 2:3]
        A_f = np.c_[pl_f[:, 0], pl_f[:, 1], np.ones(len(pl_f))]
        plane, *_ = np.linalg.lstsq(A_f, pl_f[:, 0] - pr_f[:, 0], rcond=None)
    d_pred = plane[0] * pl[:, 0] + plane[1] * pl[:, 1] + plane[2]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("观测 dy 中位 (v_L−v_R)", f"{dy0_frame:+.2f} px")
    if corrected is None:
        col2.metric("帧内绝对偏差中位", f"{np.median(np.abs(dy - dy0_frame)):.2f} px",
                    help="此处扣除当帧观测的中位纵差。生产匹配的 1.5 px 门限作用于去漂移后的片段中位数。")
    else:
        col2.metric("去漂移纵差绝对值中位", f"{np.median(np.abs(corrected[hit])):.2f} px",
                    help="按生产匹配的时变漂移曲线校正。1.5 px 门限作用于片段中位数。")
    with st.expander("逐点纵差与原始 ID"):
        table = {"片段": [i for i, _ in rows],
                 "左 ID": [ids[i][0] for i, _ in rows], "右 ID": [ids[i][1] for i, _ in rows],
                 "双侧有效": hit, "观测 dy (px)": obs[:, 0, 1] - obs[:, 1, 1]}
        if corrected is not None:
            table["去漂移 dy (px)"] = np.where(hit, corrected, np.nan)
        st.dataframe(table)
    col3.metric("视差范围 (std)", f"{disp.min():.0f}–{disp.max():.0f} px ({disp.std():.1f})",
                help="相机斜视水面由近及远存在深度梯度，视差跨度反映视场景深分布")
    tol_str = f"±{DISP_PLANE_TOL:.1f} px" if DISP_PLANE_TOL is not None else "自适应(P90波幅+3·MAD)"
    col4.metric("视差-平面预测 偏差中位",
                f"{np.median(disp - d_pred):.2f} px",
                help=f"平均液面视差平面容差 {tol_str} "
                     f"(d={plane[0]:.3e}x{plane[1]:+.3e}y{plane[2]:+.1f})")
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=disp - d_pred, nbinsx=40, name="disp − plane_pred"))
    fig.update_layout(title="视差相对平均液面平面的偏差分布（应集中在 0 附近）",
                      height=300)
    st.plotly_chart(fig, width='stretch')
    frame_player_tick("m", frames_sorted[:200], fps)


def tab_pointcloud():
    st.header("⑤ 3D 点云与波剖面")
    import plotly.graph_objects as go
    variant = st.radio("数据集", list(TRAJ3D_VARIANTS.keys()), horizontal=True, key="pc_var")
    try:
        trajs = load_traj3d(TRAJ3D_VARIANTS[variant])
    except FileNotFoundError:
        st.warning(f"数据集 {variant} 的 3D 轨迹尚未生成")
        return
    mode = st.radio("模式", ["单帧 3D 散点", "全序列点云(抽稀)", "单帧波剖面"], horizontal=True)
    fr_has = sorted({int(f) for t in trajs for f in t[:, 0]})
    if mode != "全序列点云(抽稀)":
        frame0, playing, fps = frame_player("pc", "帧号(0基)", fr_has)
        pts = np.vstack([t[t[:, 0] == frame0, 1:4] for t in trajs if np.any(t[:, 0] == frame0)])
        st.write(f"frame {frame0}: {len(pts)} 点")
    else:
        pts_all = np.vstack([t[:, 1:4] for t in trajs if len(t)])
        idx = np.random.default_rng(0).choice(len(pts_all), min(20000, len(pts_all)), replace=False)
        pts = pts_all[idx]
        st.write(f"全部 {len(pts_all)} 点，抽稀显示 {len(pts)}")

    if mode != "单帧波剖面":
        fig = go.Figure(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                                     marker=dict(size=2, color=pts[:, 2], colorscale="Viridis",
                                                 colorbar=dict(title="Z mm"))))
        fig.update_layout(height=600, scene=dict(xaxis_title="X mm", yaxis_title="Y mm",
                                                 zaxis_title="Z mm", aspectmode="data"))
        st.plotly_chart(fig, width='stretch')
        st.caption("看点：点云应呈一张平滑起伏的面；离面飞点=误匹配或三角化失败。")
    else:
        # 单帧波剖面：复用训练 PCA 基底 + 按整条轨迹求中位数去偏 + 沿实测传播向 ξ
        ck = None
        if TRAJ3D_VARIANTS[variant] == "v3nf_hung" and os.path.exists(PINN_PT):
            import torch
            ck = torch.load(PINN_PT, map_location="cpu", weights_only=False)
        pts_all = np.vstack([t[:, 1:4] for t in trajs if len(t)])
        if ck is not None:
            try:
                c, vt = checkpoint_basis(ck, TRAJ3D)
            except ValueError as exc:
                st.warning(str(exc))
                return
        else:
            c, vt = plane_vt(pts_all)
        nvec = vt[2] * elevation_sign(c, vt[2])
        if ck is not None and "rot" in ck:
            n2 = np.asarray(ck["rot"], dtype=np.float64)[0]
            axis_title = "传播方向 ξ (mm)"
        else:
            n2 = np.array([1.0, 0.0], dtype=np.float64)
            axis_title = "第一平面主轴 (mm)"
        xs, ys = [], []
        for t in trajs:
            sel = (t[:, 0] == frame0)
            if not np.any(sel):
                continue
            d_all = t[:, 1:4] - c
            eta_all = d_all @ nvec
            eta_med = float(np.median(eta_all))
            uv_sel = np.c_[d_all[sel] @ vt[0], d_all[sel] @ vt[1]]
            xs += list(uv_sel @ n2)
            ys += list(eta_all[sel] - eta_med)
        xs, ys = np.array(xs), np.array(ys)
        fig = go.Figure(go.Scatter(x=xs, y=ys, mode="markers", name="数据"))
        if len(xs) > 10:
            best = None
            for Lw in np.linspace(1500, 4000, 60):
                A = np.column_stack([np.sin(2 * np.pi * xs / Lw),
                                     np.cos(2 * np.pi * xs / Lw), np.ones_like(xs)])
                coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
                res = ys - A @ coef
                r2 = 1 - (res ** 2).sum() / max(1e-9, ((ys - ys.mean()) ** 2).sum())
                if best is None or r2 > best[0]:
                    best = (r2, Lw, coef)
            r2, Lw, coef = best
            A_fit = float(np.hypot(coef[0], coef[1]))
            xx = np.linspace(xs.min(), xs.max(), 300)
            yy = coef[0] * np.sin(2 * np.pi * xx / Lw) + coef[1] * np.cos(2 * np.pi * xx / Lw) + coef[2]
            fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines",
                                     name=f"拟合 λ={Lw:.0f} A={A_fit:.0f} R²={r2:.2f}"))
            st.caption(f"沿所选轴的拟合周期 {Lw:.0f} mm，振幅 {A_fit:.1f} mm，R²={r2:.2f}")
        fig.update_layout(height=450, xaxis_title=axis_title, yaxis_title="η mm")
        st.plotly_chart(fig, width='stretch')
    if mode != "全序列点云(抽稀)":
        frame_player_tick("pc", fr_has, fps)


def tab_judge():
    st.header("⑥ 互谱相位裁判")
    st.markdown("由轨迹对在重叠窗口内的平均位置和互谱相位估计波数与方向。结合漂移，Hilbert 和 Doppler 分别给出欧拉频率 "
                "`0.7898 Hz` 和 `0.7896 Hz`，两者满足同一关系 `c_E = c_L + U`。用训练段互谱初始化，在同批轨迹上拟合平面波得 "
                "`0.7895 Hz`。外部浪高仪主频为 `0.78994 Hz`。三阶深水 Stokes 理论相速为 **1997 mm/s**，"
                "线性深水理论 **1977 mm/s**（当前生产基线 `c_E = 1996 mm/s`，与三阶 Stokes 在标定尺度系统误差 ~0.4% 内吻合）。")

    st.subheader("泡沫影响与版本演进对比（eval_tracks 同一杆秤）")
    # 生产行计数与 PINN R² 直接由当前磁盘产物现算，避免与磁盘脱节
    _prod = load_traj3d("v3nf_hung")
    _n30 = sum(1 for x in _prod if len(x) >= 30)
    _npts = sum(len(x) for x in _prod if len(x) >= 30)
    _n100 = sum(1 for x in _prod if len(x) >= 100)
    _span100 = sum(1 for x in _prod if len(x) >= 30 and np.ptp(x[:, 0]) + 1 >= 100)
    _r2_str = "—"
    if os.path.exists(PINN_PT):
        import torch
        _ck = torch.load(PINN_PT, map_location="cpu", weights_only=False)
        try:
            checkpoint_basis(_ck, TRAJ3D)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            if "r2_test" in _ck:
                _r2_str = f"{float(_ck['r2_test']):.4f}"
    st.table({
        "指标": ["3D 段数(≥30次观测)", "总 3D 点数(≥30次观测)", "长段（历史各自口径）", "主峰率", "相位残差 RMS",
               "欧拉 c_E (mm/s)", "95% CI（按行口径）", "PINN 留出 R²"],
        "v1 旧生产(历史口径)": ["190", "10747", "21", "71%", "24 ms", "2033*", "[2000,2070]*", "0.456"],
        "v3 含泡沫(历史对照组)": ["1474", "335819", "421", "93%", "—", "2007*", "[2006,2008]*", "0.854"],
        "v3nf 归档 (7b30b86)": ["937", "375174", "427", "100%", "14.9 ms",
                              "1996", "[1993,1998]（粒子级）", "0.9744"],
        "v3nf 当前磁盘": [f"{_n30}", f"{_npts}", f"≥100 次观测 {_n100}，跨度≥100 帧 {_span100}", "—", "—", "—", "—", _r2_str],
        "DINO门控(历史多对一对照)": ["2578", "472396", "841", "88%", "61 ms", "1997*", "[1996,1997]*", "—"],
    })
    st.caption("注：带 * 列为 2026-07/08 历史口径（未改窗口平均位置/未分离欧拉系/对级 CI），仅作演进趋势参考；"
               "生产行计数与 R² 实时读取当前磁盘产物，下方按钮可随时用当前新版 eval_tracks 实跑重算。")

    ds = st.radio("选择裁判对象", ["生产基线 v3nf_hung(泡沫过滤)", "对照组 v3app_hung(含泡沫)"],
                  horizontal=True, key="judge_ds")
    pkl = TRAJ3D if "生产" in ds else os.path.join(ROOT, "data/trajectories/trajectories_3d_v3app_hung_dino.pkl")
    dependencies = [pkl, sidecar_path(pkl, "_ids")] + [
        os.path.join(ROOT, "wave_modeling", name + ".py")
        for name in ("eval_tracks", "diag_hovmoller_xcorr", "run_real_pinn", "eval_c_block_bootstrap")]
    eval_key = (pkl, tuple(file_revision(p) if os.path.exists(p) else None for p in dependencies))
    if st.button("运行 eval_tracks"):
        if not os.path.exists(pkl):
            st.warning("该数据集 3D 轨迹尚未生成（过滤链可能还在跑）")
        else:
            with st.spinner("评估中..."):
                r = subprocess.run([sys.executable, os.path.join(ROOT, "wave_modeling/eval_tracks.py"),
                                    pkl, ds], capture_output=True, text=True, cwd=ROOT, encoding="utf-8", errors="replace",
                                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))
                st.session_state["eval_out"] = (eval_key, (r.stdout or "") + ("\n[stderr]\n" + (r.stderr or "") if r.returncode else ""))
    previous = st.session_state.get("eval_out")
    if previous and previous[0] == eval_key:
        st.code(previous[1])

    for img_name, cap in [("diag_hovmoller.png", "Hovmöller 分箱占用 + PINN 场对比（应见对角传播条纹）"),
                          ("diag_xcorr.png", "互谱相位法测 c（两遍及 bootstrap CI）")]:
        p = os.path.join(REAL_RUN, img_name)
        if os.path.exists(p):
            st.image(p, caption=cap, width='stretch')
        else:
            st.info(f"{img_name} 不存在，运行: .venv_fs/Scripts/python.exe wave_modeling/diag_hovmoller_xcorr.py")


def tab_pinn():
    st.header("⑦ PINN 场重建")
    for img_name, cap in [("final_result.png", "数据 vs 重建（快照 + 稠密 Hovmöller + RMS 振幅 + 代表点时程）"),
                          ("verify_results.png", "一眼核验（η(t) + FFT 主峰 + 重合度）"),
                          ("field_comparison.png", "场对比（当前生产 pinn_real.pt）"),
                          ("field_comparison_c1992.png", "场对比（--c 1992 重训验证版，仅存档）")]:
        p = os.path.join(REAL_RUN, img_name)
        if os.path.exists(p):
            mt = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
            st.image(p, caption=f"{cap}  [生成 {mt}]", width='stretch')

    if os.path.exists(FIELD_NPZ):
        st.subheader("波面场交互浏览")
        import plotly.graph_objects as go
        try:
            f = load_field()
        except (FileNotFoundError, ValueError) as exc:
            st.warning(str(exc))
            return
        xi, zeta, tt = f["xi"], f["zeta"], f["t"]
        timed = "coverage_train_t" in f
        if timed:
            st.caption("按最近采集帧显示。网格到该帧训练点的距离小于 400 mm 才计入支持域。")
        else:
            st.warning("旧版波场仅记录跨全时段、含留出点的覆盖并集。请重新导出以显示同帧训练支持域。")
        comp = st.radio("分量", ["波动成分 eta_wave", "全量 eta", "覆盖率 coverage"], horizontal=True)
        ti = st.slider("时间步", 0, len(tt) - 1, len(tt) // 2) if timed or comp != "覆盖率 coverage" else None
        if comp == "覆盖率 coverage":
            support = f["coverage_train_t"][:, :, ti] if timed else f["coverage"]
            if timed:
                st.caption(f"t = {tt[ti]:.2f} s，当前帧训练支持率 {support.mean():.1%}")
            fig = go.Figure(go.Heatmap(x=zeta, y=xi, z=support.astype(int), zmin=0, zmax=1, colorscale="Viridis"))
            fig.update_layout(height=450, xaxis_title="ζ mm", yaxis_title="ξ mm")
            st.plotly_chart(fig, width='stretch')
        else:
            wave = comp.startswith("波动")
            arr = supported_field(f, wave)
            st.caption("支持域外留空。" + ("带通分量首尾边界也留空。" if wave else ""))
            if wave and "eta_wave_valid_t" not in f:
                st.caption("旧版导出没有有效时窗记录，显示时保守排除首尾各 0.5 秒。")
            fig = go.Figure(go.Heatmap(x=zeta, y=xi, z=arr[:, :, ti], colorscale="RdBu_r",
                                       zmid=0, colorbar=dict(title="η mm")))
            t_lab = float(tt[ti]) if ti < len(tt) else ti
            fig.update_layout(height=450, title=f"η(ξ,ζ) @ t[{ti}]={t_lab:.2f}",
                              xaxis_title="ζ mm", yaxis_title="ξ mm")
            st.plotly_chart(fig, width='stretch')
            st.subheader("Hovmöller η(ξ,t)")
            zi = st.slider("ζ 切片", 0, arr.shape[1] - 1, arr.shape[1] // 2)
            fig2 = go.Figure(go.Heatmap(x=tt, y=xi, z=arr[:, zi, :], colorscale="RdBu_r",
                                        zmid=0, colorbar=dict(title="η mm")))
            fig2.update_layout(height=400, xaxis_title="t", yaxis_title="ξ mm")
            st.plotly_chart(fig2, width='stretch')
            st.caption("应看到清晰的对角条纹（波沿 ξ 传播）；条纹斜率 = 相速度。")

    logs = sorted([p for p in os.listdir(REAL_RUN) if p.endswith(".log")],
                  key=lambda p: os.path.getmtime(os.path.join(REAL_RUN, p)), reverse=True)
    if logs:
        with st.expander(f"训练日志 {logs[0]}"):
            st.text(open(os.path.join(REAL_RUN, logs[0]), encoding="utf-8", errors="replace").read())


def tab_reference():
    st.header("⑧ 基准对比（严志勇 2021 / 浪高仪）")
    st.markdown("""浪高仪数据来自论文数字化（`data/reference/yan2021_gauge/`）。
**注意**：浪高仪当时在拍摄区域外且与相机不同步——只能比统计量，相位对齐靠互相关反演，不代表物理同步。""")
    yan = load_yan()
    if not yan:
        st.warning("未找到 yan2021 数据文件")
        return
    if "gauge410" in yan:
        import plotly.graph_objects as go
        d = yan["gauge410"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d[:, 0], y=d[:, 1], mode="lines", name="浪高仪(严 图4-10)"))
        # 己方：最长 3D 轨迹段的 η(t)，去均值后互相关对齐
        try:
            trajs = load_traj3d()
            pts_all = np.vstack([t[:, 1:4] for t in trajs if len(t)])
            c, nvec = fit_plane(pts_all)
            segs = sorted(((len(t), t) for t in trajs if len(t) > 100), key=lambda s: -s[0])
            if segs:
                t0 = segs[0][1]
                fr = t0[:, 0].astype(int)
                eta = (t0[:, 1:4] - c) @ nvec
                eta = eta - np.median(eta)
                t_sec = fr / FPS
                t_sec = t_sec - t_sec[0]
                # 互相关对齐到浪高仪曲线前 4s
                g = d[:, 1] - d[:, 1].mean()
                e = np.interp(d[:, 0], t_sec, eta, left=np.nan, right=np.nan)
                e = e - np.nanmean(e)
                cc = np.correlate(g, np.nan_to_num(e), "full")
                lag = np.argmax(cc) - (len(e) - 1)
                fig.add_trace(go.Scatter(x=d[:, 0], y=shift_without_wrap(e, lag) + d[:, 1].mean(),
                                         mode="lines", name="本项目最长轨迹 η(t)（互相关对齐）"))
                dt_ms = float(np.median(np.diff(d[:, 0]))) * 1000  # 从数据求采样间隔，勿硬编码
                st.caption(f"示意平移 {lag * dt_ms:.0f} ms，非重叠区留空。浪高仪异地、异步，平移量不能解释为传播时延。")
        except Exception as ex:
            st.info(f"己方轨迹叠加失败: {ex}")
        fig.update_layout(height=400, xaxis_title="t (s)", yaxis_title="η (mm)")
        st.plotly_chart(fig, width='stretch')

    st.subheader("统计量基准表")
    st.table({
        "量": ["波幅 A (mm)", "频率 f (Hz)", "波数 k (rad/m)", "波长 λ (m)"],
        "造波理论值": ["40.0", "0.79", "2.51157", "2.5017"],
        "浪高仪 50s(严)": ["40.09988", "0.78994", "2.51119", "-"],
        "严志勇双目 2959 帧": ["40.45338 ± 0.53", "0.782175", "2.46206 ± 0.03", "-"],
        "本项目目标": ["≈40（12 月 9 日定稿中心 39.2）", "0.79（实测欧拉 0.7898）", "-", "≈2.53（三阶 Stokes）"],
    })
    st.caption("来源：yan2021_reference_values.json。误差基准（严 vs 浪高仪）：波幅 0.88% / 波数 1.96% / 频率 0.98%。")


# ---------------------------------------------------------------- 主入口
def main():
    st.title("🌊 波浪重建全链路工序调试台")
    tabs = st.tabs(["总览", "①预处理/矫正", "②检测", "③2D跟踪", "④跨相机匹配",
                    "⑤3D点云", "⑥互谱裁判", "⑦PINN重建", "⑧基准对比"])
    with tabs[0]:
        tab_overview()
    with tabs[1]:
        tab_preprocess()
    with tabs[2]:
        tab_detection()
    with tabs[3]:
        tab_tracks2d()
    with tabs[4]:
        tab_matching()
    with tabs[5]:
        tab_pointcloud()
    with tabs[6]:
        tab_judge()
    with tabs[7]:
        tab_pinn()
    with tabs[8]:
        tab_reference()

    st.sidebar.markdown("### 缓存")
    if st.sidebar.button("清空数据缓存（改数据后点）"):
        st.cache_data.clear()
        st.sidebar.success("已清空")
    st.sidebar.markdown("""### 说明
- 帧号一律从左右共同首帧起按 0 基计数
- 大数据（轨迹/场）首次加载需几秒，之后走缓存
- 改完任何一环，先跑 `run_full_pipeline.py` 刷新产物，再回这里逐页检查""")


if __name__ == "__main__":
    main()
