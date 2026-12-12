# wave_modeling/final_visualize.py
"""
最终成果可视化：加载 run_real_pinn.py 训练的模型（pinn_real.pt，含传播
坐标系旋转 rot）与轨迹数据，产出：
- final_result.png：数据 vs 重建波面（中值时刻）、稠密 Hovmöller(ξ,t)
  叠加数据点、时间均方根振幅图、代表点时间序列对比
- final_field.npz：稠密时空波面场 η(ξ,ζ,t)（论文用图/后续分析）
- 打印重建场提取的波浪参数（主频、振幅；波长由 λ=c/f 换算，
  空间 FFT 因孔径 < 1λ 仅作定性参考）与理论值对比

用法：.venv_fs/Scripts/python.exe wave_modeling/final_visualize.py [traj_pkl]
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_hovmoller_xcorr import peak_freq_interp, stokes_deep_water  # noqa: E402
from pinn_v2 import PINNWaveV2  # noqa: E402
from run_real_pinn import (C_THEORY, FPS, OUT, PKL, SPLIT, checkpoint_basis, checkpoint_split_mode, elevation_sign,
                           file_sha256, prepare_data, prepare_data_split)  # noqa: E402
from field_support import SUPPORT_MM, frame_trees, grid_distances, payload_digest  # noqa: E402

F_WAVE_PAPER = 0.79   # 论文规则波频率 Hz

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T_SPAN_SNAPSHOTS = 4   # 快照个数（跨一个周期）


def load_model(path=None):
    ck = torch.load(path or os.path.join(OUT, "pinn_real.pt"), map_location="cpu",
                    weights_only=False)
    model = PINNWaveV2(ck["bounds"], c_init=C_THEORY, learn_c=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return model.to(DEVICE), ck


def predict_grid(model, xi, zeta, ts):
    """ξ(Nx,) ζ(Ny,) ts(Nt,) → η (Nx, Ny, Nt) mm，分批推理。"""
    g = np.meshgrid(xi, zeta, ts, indexing="ij")
    q = torch.tensor(np.c_[g[0].ravel(), g[1].ravel(), g[2].ravel()],
                     dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(q), 8192):
            out.append(model.predict(q[i:i + 8192].to(DEVICE)).cpu())
    return torch.cat(out).numpy().reshape(len(xi), len(zeta), len(ts))


WAVE_FILTER = "harmonic_plus_tapered_residual_v1"
EDGE_S = 0.5


def wave_component(field, times):
    """Regular-wave visualization. Continue a fitted carrier beyond both ends.

    A shared peak is estimated from Hann-windowed grid spectra. Only the
    detrended residual needs tapering and zero padding. The raised-cosine
    transition is 0.5–0.6 and 1.0–1.1 Hz. Keep edge samples flagged.
    """
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or len(t) < 8 or len(t) != field.shape[-1]:
        raise ValueError("Expected a uniform time axis matching the field")
    dt = t[1] - t[0]
    if not 0 < dt < 0.5 / 1.1 or not np.allclose(np.diff(t), dt):
        raise ValueError("Invalid time sampling for the wave band")
    y = np.asarray(field, dtype=float).reshape(-1, len(t))
    nfft = max(4096, len(t))
    freq = np.fft.rfftfreq(nfft, dt)
    idx = np.flatnonzero((freq >= 0.6) & (freq <= 1.0))
    power = np.zeros_like(freq)
    win = np.hanning(len(t))
    for start in range(0, len(y), 128):
        chunk = y[start:start + 128]
        spectrum = np.fft.rfft((chunk - chunk.mean(axis=1, keepdims=True)) * win, nfft)
        power += np.sum(np.abs(spectrum) ** 2, axis=0)
    carrier = np.clip(peak_freq_interp(power, freq, idx[np.argmax(power[idx])]), .6, 1.)
    phase = 2 * np.pi * carrier * t
    design = np.c_[np.cos(phase), np.sin(phase), np.ones_like(t), t - t.mean()]
    coef = y @ np.linalg.pinv(design).T
    harmonic = coef[:, :2] @ design[:, :2].T
    distance = np.minimum(t - t[0], t[-1] - t)
    taper = np.sin(np.pi / 2 * np.minimum(1, distance / EDGE_S)) ** 2
    # Padding separates the two ends by two record lengths.
    freq = np.fft.rfftfreq(3 * len(t), dt)
    gain = np.cos(np.pi / 2 * np.clip((np.abs(freq - .8) - .2) / .1, 0, 1)) ** 2
    for start in range(0, len(y), 512):
        sl = slice(start, start + 512)
        residual = y[sl] - coef[sl] @ design.T
        spec = np.fft.rfft(residual * taper, 3 * len(t))
        harmonic[sl] += np.fft.irfft(spec * gain, 3 * len(t))[:, :len(t)]
    return harmonic.reshape(field.shape), distance >= EDGE_S, float(carrier)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pkl", nargs="?", default=PKL)
    parser.add_argument("--checkpoint", default=os.path.join(OUT, "pinn_real.pt"))
    parser.add_argument("--output-dir", default=OUT)
    args = parser.parse_args()
    def canonical(path):
        return os.path.normcase(os.path.realpath(path))

    if canonical(args.output_dir) == canonical(OUT) and (
        canonical(args.checkpoint) != canonical(os.path.join(OUT, "pinn_real.pt"))
        or canonical(args.pkl) != canonical(PKL)
    ):
        parser.error("Use an independent --output-dir when exporting an experimental checkpoint or trajectory.")
    os.makedirs(args.output_dir, exist_ok=True)
    traj_pkl = args.pkl
    checkpoint_hash = file_sha256(args.checkpoint)
    trajectory_hash = file_sha256(traj_pkl)
    model, ck = load_model(args.checkpoint)
    rot = ck.get("rot", np.eye(2))
    basis = checkpoint_basis(ck, traj_pkl)
    c0, vt = basis
    sign = elevation_sign(c0, vt[2])
    series, allpts, _ = prepare_data(traj_pkl, basis=basis)
    allpts = allpts.copy()
    allpts[:, 2] *= sign
    allpts[:, :2] = allpts[:, :2] @ rot.T   # 与训练一致的传播坐标系
    b = ck["bounds"]
    xi = np.linspace(b["x"][0], b["x"][1], 120)
    zeta = np.linspace(b["y"][0], b["y"][1], 80)
    ts = np.linspace(b["t"][0], b["t"][1], 200)
    print(f"[重建] 网格 {len(xi)}×{len(zeta)}×{len(ts)}")
    eta_g = predict_grid(model, xi, zeta, ts) * sign

    dt = ts[1] - ts[0]
    eta_w, valid_t, carrier = wave_component(eta_g, ts)
    print(f"[带通] 规则波可视化，载频 {carrier:.5f} Hz，首尾各 {EDGE_S}s 为边界估计")

    # Keep the old all-observations footprint for archive comparison only.
    from scipy.spatial import cKDTree
    tree = cKDTree(allpts[:, :2])
    gx, gz = np.meshgrid(xi, zeta, indexing="ij")
    dist, _ = tree.query(np.c_[gx.ravel(), gz.ravel()])
    cov = dist.reshape(gx.shape) < SUPPORT_MM
    config = ck.get("training_config", {})
    split_mode = checkpoint_split_mode(ck)
    if split_mode == "all":
        train = allpts  # Already rotated. No holdout existed for this archive.
    else:
        split = prepare_data_split(traj_pkl, **config.get("split", SPLIT), verbose=False, basis=basis,
                                   split_mode=split_mode)
        if ck.get("split_info") and ck["split_info"] != split["split_info"]:
            raise ValueError("Checkpoint holdout identity changed")
        train = split["dedup_tr"].copy()
        train[:, :2] = train[:, :2] @ rot.T
    distance = grid_distances(frame_trees(train, FPS), xi, zeta, ts, FPS)
    support = distance < SUPPORT_MM
    if not support.any():
        raise ValueError("Grid has no same-frame training support")
    print(f"[支持] 最近采集帧内距训练点小于 {SUPPORT_MM:g} mm 的网格时刻占 {support.mean():.2%}")

    # ---- 从波成分场提取欧拉波浪参数（零填充 8192 + 抛物线插值精测主频，
    # 再用最小二乘正弦拟合提取一阶振幅，消除 Hann 窗 scalloping 偏低）----
    cx, cy = len(xi) // 2, len(zeta) // 2
    best = support.sum(axis=2)
    # Spectra require an uninterrupted time series. Report if even the best
    # location contains model-only instants, and keep those gaps in the plots.
    if best[cx, cy] < best.max():
        ci, cj = np.where(best == best.max())
        k_near = int(np.argmin((ci - cx) ** 2 + (cj - cy) ** 2))
        cx, cy = int(ci[k_near]), int(cj[k_near])
    sig = eta_w[cx, cy]
    w_ts = np.hanning(len(sig))
    sp = np.abs(np.fft.rfft(sig * w_ts))
    fq = np.fft.rfftfreq(len(sig), dt)
    sp_z = np.abs(np.fft.rfft((sig - sig.mean()) * w_ts, 8192))
    fq_z = np.fft.rfftfreq(8192, dt)
    band = np.flatnonzero((fq_z >= 0.6) & (fq_z <= 1.0))
    k_z = int(band[np.argmax(sp_z[band])])
    f_dom = peak_freq_interp(sp_z, fq_z, k_z)
    # 最小二乘正弦拟合（在带通场中心点测一阶振幅）
    ph = 2.0 * np.pi * f_dom * ts
    A_ls = np.c_[np.cos(ph), np.sin(ph), np.ones_like(ts)]
    c_w = np.linalg.lstsq(A_ls, sig, rcond=None)[0]
    amp_ts = float(np.hypot(c_w[0], c_w[1]))
    mid = len(ts) // 2
    c_mod = model.c.item()
    lam_cf = c_mod / f_dom
    ref = stokes_deep_water(f_dom, amp_ts)
    # Do not span unsupported holes or fall back to the whole grid.
    cov_x = np.flatnonzero(support[:, cy, mid])
    cov_x = max(np.split(cov_x, np.flatnonzero(np.diff(cov_x) != 1) + 1), key=len)
    if len(cov_x) >= 16:
        ix0, ix1 = int(cov_x[0]), int(cov_x[-1]) + 1
        sigx = eta_w[ix0:ix1, cy, mid] - eta_w[ix0:ix1, cy, mid].mean()
        xi_span = float(xi[ix1 - 1] - xi[ix0])
        spx = np.abs(np.fft.rfft(sigx * np.hanning(len(sigx))))
        kx = np.fft.rfftfreq(len(sigx), xi[1] - xi[0])
        lam_fft = 1.0 / kx[np.argmax(spx[1:]) + 1]
        print(f"[参数] 空间 FFT 主峰对应 {lam_fft:.0f} mm，连续孔径 {xi_span:.0f} mm，仅定性参考")
    valid_support = support & valid_t[None, None, :]
    if not valid_support.any():
        raise ValueError("No supported instants outside the filter edges")
    wave_std = eta_w[valid_support].std()
    print(f"[参数] 欧拉波成分场：主频 f_E = {f_dom:.4f} Hz（浪高仪 0.7899 / 名义 {F_WAVE_PAPER}）| "
          f"参考点振幅(最小二乘) {amp_ts:.1f} mm（理论 40，训练支持 {best[cx,cy]}/{len(ts)} 时刻）| "
          f"波长 λ=c/f_E = {lam_cf:.0f} mm（PINN c={c_mod:.0f} mm/s；"
          f"三阶Stokes {ref['lam_stokes']:.0f}mm, 线性深水 {ref['lam_lin']:.0f}mm）| "
          f"原始场 rms {eta_g.std():.1f} mm（含边缘慢变）| "
          f"波成分标准差 {wave_std:.1f} mm（同帧训练支持区内，排除滤波边界）")

    # ---- 图 ----
    fig, ax = plt.subplots(2, 3, figsize=(19, 9))
    vlim = 3 * allpts[:, 2].std()
    wlim = 2.5 * wave_std
    t_mid = ts[mid]

    # (0,0) 全帧数据散点（展示真实空间覆盖）
    sc = ax[0, 0].scatter(allpts[:, 0] / 1000, allpts[:, 1] / 1000,
                          c=allpts[:, 2], cmap="RdBu_r", s=3,
                          vmin=-vlim, vmax=vlim)
    ax[0, 0].set_title(f"data, all {len(allpts)} pts (mm)")
    fig.colorbar(sc, ax=ax[0, 0], label="elevation (mm, positive toward camera)")

    # (0,1) 原始 PINN 场（覆盖掩模外留白）
    raw_show = np.where(support[:, :, mid], eta_g[:, :, mid], np.nan)
    cmap = plt.cm.RdBu_r.copy(); cmap.set_bad("white")
    im = ax[0, 1].pcolormesh(xi / 1000, zeta / 1000, raw_show.T,
                             cmap=cmap, shading="auto", vmin=-vlim, vmax=vlim)
    ax[0, 1].set_title(f"PINN raw field at t={t_mid:.1f}s, masked (mm)")
    fig.colorbar(im, ax=ax[0, 1])

    # (0,2) 波成分场（带通 0.6-1.0Hz，覆盖掩模）
    wave_show = np.where(support[:, :, mid], eta_w[:, :, mid], np.nan)
    im = ax[0, 2].pcolormesh(xi / 1000, zeta / 1000, wave_show.T,
                             cmap=cmap, shading="auto", vmin=-wlim, vmax=wlim)
    ax[0, 2].set_title(f"wave component (0.6-1.0Hz) at t={t_mid:.1f}s (mm)")
    fig.colorbar(im, ax=ax[0, 2])
    for a in ax[0, :]:
        a.set_xlabel("xi (m)"); a.set_ylabel("zeta (m)")

    # (1,0) 波成分 Hovmöller（ζ 中值带）+ 数据点叠加
    z_med = np.median(allpts[:, 1])
    iz = np.argmin(np.abs(zeta - z_med))
    band_slice = slice(max(iz - 1, 0), iz + 2)
    hm = np.ma.array(eta_w[:, band_slice], mask=~support[:, band_slice]).mean(axis=1)
    im = ax[1, 0].pcolormesh(ts, xi / 1000, hm, cmap=cmap, shading="auto",
                             vmin=-wlim, vmax=wlim)
    m2 = np.abs(allpts[:, 1] - z_med) < 300
    ax[1, 0].scatter(allpts[m2, 3], allpts[m2, 0] / 1000, c=allpts[m2, 2],
                     cmap="RdBu_r", s=4, vmin=-wlim, vmax=wlim,
                     edgecolors="k", linewidths=0.2)
    ax[1, 0].set_title(f"wave Hovmoller (xi,t), zeta={z_med:.0f}mm "
                       f"(stripes slope = c)")
    ax[1, 0].set_xlabel("t (s)"); ax[1, 0].set_ylabel("xi (m)")
    fig.colorbar(im, ax=ax[1, 0])

    # (1,1) 代表点时间序列：原始 PINN + 波成分 + 邻近数据
    ic = np.argmin(np.linalg.norm(allpts[:, :2] - np.array([xi[cx], zeta[cy]]),
                                  axis=1))
    cu, cv = allpts[ic, 0], allpts[ic, 1]
    near = np.linalg.norm(allpts[:, :2] - np.array([cu, cv]), axis=1) < 250
    order = np.argsort(allpts[near, 3])
    ax[1, 1].scatter(allpts[near, 3][order], allpts[near, 2][order], s=6,
                     alpha=0.6, label="data (within 250mm)")
    ix = np.argmin(np.abs(xi - cu))
    iz2 = np.argmin(np.abs(zeta - cv))
    ax[1, 1].plot(ts, np.where(support[ix, iz2], eta_g[ix, iz2], np.nan), color="gray", lw=1, alpha=0.7,
                  label="PINN raw")
    ax[1, 1].plot(ts, np.where(support[ix, iz2], eta_w[ix, iz2], np.nan), "r-", lw=1.5, label="PINN wave comp.")
    for axis in ax[1, :2]:
        axis.axvspan(ts[0], ts[0] + EDGE_S, color="gray", alpha=.3, label="filter edge")
        axis.axvspan(ts[-1] - EDGE_S, ts[-1], color="gray", alpha=.3)
    ax[1, 1].set_title(f"time series at ({cu:.0f},{cv:.0f})mm")
    ax[1, 1].set_xlabel("t (s)"); ax[1, 1].set_ylabel("eta (mm)")
    ax[1, 1].legend()

    # (1,2) 频谱：原始场 vs 波成分
    sig_raw = eta_g[cx, cy] - eta_g[cx, cy].mean()
    sp_raw = np.abs(np.fft.rfft(sig_raw * np.hanning(len(sig_raw))))
    ax[1, 2].plot(fq, sp_raw / sp_raw.max(), color="gray", label="raw field")
    ax[1, 2].plot(fq, sp / sp.max(), color="r", label="wave comp.")
    ax[1, 2].axvline(F_WAVE_PAPER, color="g", ls="--",
                     label=f"paper {F_WAVE_PAPER}Hz")
    ax[1, 2].set_xlim(0, 3)
    ax[1, 2].set_xlabel("f (Hz)")
    ax[1, 2].set_title(f"model spectrum, support {best[cx, cy]}/{len(ts)} instants")
    ax[1, 2].legend()
    fig.tight_layout()
    png = os.path.join(args.output_dir, "final_result.png")
    fig.savefig(png, dpi=140)
    print(f"[输出] {png}")

    field_path = os.path.join(args.output_dir, "final_field.npz")
    if file_sha256(args.checkpoint) != checkpoint_hash or file_sha256(traj_pkl) != trajectory_hash:
        raise ValueError("Checkpoint or trajectories changed during export")
    payload = dict(xi=xi, zeta=zeta, t=ts, eta=eta_g, eta_wave=eta_w,
                        eta_wave_valid_t=valid_t, eta_wave_carrier_hz=carrier,
                        eta_wave_filter=WAVE_FILTER, eta_wave_edge_s=EDGE_S,
                        eta_wave_band_hz=[0.6, 1.0], eta_wave_transition_hz=0.1,
                        eta_wave_definition="regular-wave visualization; tapered edges flagged, not raw model output",
                        coverage=cov, coverage_definition="within 400 mm of any observed horizontal position across all frames",
                        coverage_train_t=support, coverage_train_distance_mm=distance,
                        coverage_train_definition="nearest acquisition frame, distance to training cell < 400 mm",
                        coverage_train_frame=np.rint(ts * FPS).astype(int), coverage_train_radius_mm=SUPPORT_MM,
                        split_mode=split_mode, debias_mode=ck.get("debias_mode", "median"),
                        rot=rot, eta_positive="toward_camera",
                        model_to_up_sign=sign, plane_centroid=c0, pca_vt=vt,
                        elevation_normal=sign * vt[2], xi_axis=rot[0] @ vt[:2],
                        zeta_axis=rot[1] @ vt[:2], checkpoint_name=os.path.basename(args.checkpoint),
                        checkpoint_sha256=checkpoint_hash,
                        trajectory_sha256=trajectory_hash, trajectory_name=os.path.basename(traj_pkl))
    np.savez_compressed(field_path, **payload, content_sha256=payload_digest(payload))
    print(f"[输出] {field_path}")


if __name__ == "__main__":
    main()
