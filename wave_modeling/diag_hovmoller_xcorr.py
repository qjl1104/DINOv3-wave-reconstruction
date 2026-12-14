# wave_modeling/diag_hovmoller_xcorr.py
"""
Hovmöller 复核 + 轨迹互相关独立测量相速度（不依赖 PINN）。

背景：run_real_pinn.py 的 Hovmöller 面板（u 100mm × t 0.1s 分箱）对稀疏
轨迹数据而言大部分格应为空，但图上看似"画得太满"，且只见沿 u 的静态梯度、
无对角传播条纹。本脚本做三件事：

A. 打印分箱占用率统计，用粗分箱（250mm × 0.5s）重画数据 Hovmöller，
   并在同一 (u,t)、(v,t) 网格上叠加 PINN 预测场对比（预测场是否有条纹）。

B. 单频规则波相速：在各片段的实测时刻连续测频，取主频中位数，
   拟合速度和轨道运动。用共同频率下的复振幅差相位及两片段重叠中点的
   轨道中心距离计算慢度。近距基线初始化后展开相位，用多普勒关系
   把拉格朗日频率换算到欧拉参考系。固定旧快照复现才显式使用旧带通法。

用法：.venv_fs/Scripts/python.exe wave_modeling/diag_hovmoller_xcorr.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_real_pinn import FPS, C_THEORY, OUT, PKL, checkpoint_basis, elevation_sign, prepare_training_tracks  # noqa: E402

F_WAVE = 0.79          # 规则波频率 Hz（论文）
T_WAVE = 1.0 / F_WAVE  # 周期 s
MIN_OVERLAP_S = 1.5    # 相位估计最少重叠时长（>1 个周期）
MIN_SEP = 300.0        # 轨迹对最小空间间距 mm
NEAR_SEP = 1000.0      # 第一遍无模糊拟合的最大间距 mm
FREQ_BAND = (0.5, 1.2)  # SJTU 规则波搜索范围，Hz


def peak_freq_interp(sp, fq, k):
    """抛物线插值精化 FFT 峰频（消除零填充栅格 argmax 的量化偏差：
    8192 栅格 bin=0.78125Hz 会把 0.7833Hz 真峰压低 ~0.3%，
    论证见 real_run/diag_c_bias_budget_results.txt §3）。"""
    if k <= 0 or k >= len(sp) - 1:
        return float(fq[k])
    y0, y1, y2 = sp[k - 1], sp[k], sp[k + 1]
    den = y0 - 2.0 * y1 + y2
    if den == 0.0:
        return float(fq[k])
    d = float(np.clip(0.5 * (y0 - y2) / den, -1.0, 1.0))
    return float(fq[k] + d * (fq[1] - fq[0]))


# ---------------------------------------------------------------- A. Hovmöller
def _bin2d(pts, u_edges, t_edges):
    """pts: [N,3] = (coord, eta, t)。返回 (H, Cnt)。"""
    iu = np.clip(np.digitize(pts[:, 0], u_edges) - 1, 0, len(u_edges) - 2)
    it = np.clip(np.digitize(pts[:, 2], t_edges) - 1, 0, len(t_edges) - 2)
    H = np.full((len(u_edges) - 1, len(t_edges) - 1), np.nan)
    Cnt = np.zeros_like(H, dtype=int)
    Sum = np.zeros_like(H)
    np.add.at(Sum, (iu, it), pts[:, 1])
    np.add.at(Cnt, (iu, it), 1)
    H[Cnt > 0] = Sum[Cnt > 0] / Cnt[Cnt > 0]
    return H, Cnt


def diag_hovmoller(series, allpts, ck=None, model_to_up=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bounds = {"x": (allpts[:, 0].min(), allpts[:, 0].max()),
              "y": (allpts[:, 1].min(), allpts[:, 1].max()),
              "t": (allpts[:, 3].min(), allpts[:, 3].max())}
    eta_std = allpts[:, 2].std()
    v_med, u_med = np.median(allpts[:, 1]), np.median(allpts[:, 0])

    # ---- 细分箱占用率统计（解答"画得太满"的疑问）----
    band_u = np.abs(allpts[:, 1] - v_med) < 300
    pu = np.c_[allpts[band_u, 0], allpts[band_u, 2], allpts[band_u, 3]]
    ub_f = np.arange(bounds["x"][0], bounds["x"][1] + 100, 100)
    tb_f = np.arange(bounds["t"][0], bounds["t"][1] + 0.1, 0.1)
    Hf, Cf = _bin2d(pu, ub_f, tb_f)
    occ = np.mean(Cf.ravel() > 0)
    print(f"[Hovmöller] u 带内点数 {len(pu)}/{len(allpts)} | "
          f"细分箱 {Cf.size} 格，占用率 {occ:.1%}，"
          f"非空格点数中位数 {np.median(Cf[Cf > 0]):.0f}")

    # ---- 粗分箱 (u,t) 与 (v,t) ----
    ub_c = np.arange(bounds["x"][0], bounds["x"][1] + 250, 250)
    vb_c = np.arange(bounds["y"][0], bounds["y"][1] + 250, 250)
    tb_c = np.arange(bounds["t"][0], bounds["t"][1] + 0.5, 0.5)
    Hu, Cu = _bin2d(pu, ub_c, tb_c)
    band_v = np.abs(allpts[:, 0] - u_med) < 300
    pv = np.c_[allpts[band_v, 1], allpts[band_v, 2], allpts[band_v, 3]]
    Hv, Cv = _bin2d(pv, vb_c, tb_c)
    print(f"[Hovmöller] 粗分箱 (u,t) 占用率 {np.mean(Cu.ravel() > 0):.1%} | "
          f"(v,t) 占用率 {np.mean(Cv.ravel() > 0):.1%}")

    # ---- PINN 预测场（同一网格，v=v_med / u=u_med 截面）----
    Pu = Pv = None
    if ck is not None:
        import torch
        from pinn_v2 import PINNWaveV2
        # 模型在传播坐标系 (ξ,ζ) 上训练：物理 (u,v) 查询点须先右乘 rot.T
        # （与 final_visualize.py / verify_results.py 同一约定）；
        # 旧 checkpoint 无 rot 键（方向先验引入前训练）时退化为单位阵。
        rot = ck.get("rot", np.eye(2))
        model = PINNWaveV2(ck["bounds"], c_init=C_THEORY)
        model.load_state_dict(ck["model"])
        model.eval()
        uc = 0.5 * (ub_c[:-1] + ub_c[1:])
        vc = 0.5 * (vb_c[:-1] + vb_c[1:])
        tc = 0.5 * (tb_c[:-1] + tb_c[1:])
        with torch.no_grad():
            qu = np.c_[np.repeat(uc, len(tc)),
                       np.full(uc.size * len(tc), v_med),
                       np.tile(tc, len(uc))]
            qu[:, :2] = qu[:, :2] @ rot.T   # (u,v) → (ξ,ζ)
            Pu = model.predict(torch.tensor(qu, dtype=torch.float32)
                               ).numpy().reshape(len(uc), len(tc)) * model_to_up
            qv = np.c_[np.full(vc.size * len(tc), u_med),
                       np.repeat(vc, len(tc)),
                       np.tile(tc, len(vc))]
            qv[:, :2] = qv[:, :2] @ rot.T   # (u,v) → (ξ,ζ)
            Pv = model.predict(torch.tensor(qv, dtype=torch.float32)
                               ).numpy().reshape(len(vc), len(tc)) * model_to_up
        # 数据面板与预测面板在有效格上的相关（检验 PINN 是否复现数据结构）
        m = ~np.isnan(Hu)
        if m.sum() > 10:
            r = np.corrcoef(Hu[m], Pu[m])[0, 1]
            print(f"[Hovmöller] 数据 vs PINN 面板相关（u,t 粗分箱有效格）: r = {r:.3f}")

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(2, 3, figsize=(19, 8))
    vlim = 2 * eta_std

    im = ax[0, 0].pcolormesh(tb_f, ub_f / 1000, Hf, cmap=cmap, shading="auto",
                             vmin=-vlim, vmax=vlim)
    ax[0, 0].set_title(f"data (u,t) fine bins 100mm/0.1s, occ {occ:.1%}")
    im = ax[0, 1].pcolormesh(tb_c, ub_c / 1000, Hu, cmap=cmap, shading="auto",
                             vmin=-vlim, vmax=vlim)
    ax[0, 1].set_title("data (u,t) coarse 250mm/0.5s")
    im = ax[0, 2].pcolormesh(tb_c, ub_c / 1000, Cu, cmap="Greens", shading="auto")
    ax[0, 2].set_title("occupancy (points per bin)")
    fig.colorbar(im, ax=ax[0, 2])
    if Pu is not None:
        im = ax[1, 0].pcolormesh(tb_c, ub_c / 1000, Pu, cmap=cmap, shading="auto",
                                 vmin=-vlim, vmax=vlim)
        ax[1, 0].set_title(f"PINN (u,t) at v={v_med:.0f}mm")
        im = ax[1, 1].pcolormesh(tb_c, vb_c / 1000, Hv, cmap=cmap, shading="auto",
                                 vmin=-vlim, vmax=vlim)
        ax[1, 1].set_title("data (v,t) coarse")
        im = ax[1, 2].pcolormesh(tb_c, vb_c / 1000, Pv, cmap=cmap, shading="auto",
                                 vmin=-vlim, vmax=vlim)
        ax[1, 2].set_title(f"PINN (v,t) at u={u_med:.0f}mm")
    for a in ax.ravel():
        a.set_xlabel("t (s)")
    for a in ax[:, 0]:
        a.set_ylabel("coord (m)")
    fig.tight_layout()
    png = os.path.join(OUT, "diag_hovmoller.png")
    fig.savefig(png, dpi=140)
    print(f"[输出] {png}")


# ---------------------------------------------------------------- B. 互相关测 c
def _regrid_uniform(fr, et, max_interp_gap=4):
    """把片段按真实帧号重采样到均匀帧时间基（缺帧不能被 FFT 当作均匀采样，
    否则频率最多偏 ~6%）：≤max_interp_gap 帧的短空洞（≤0.08s ≈ 1/10 周期）
    线性插值；更长的空洞零填充——序列已 debias/带通居中，0 ≈ 均值电平，
    且窄带单频信号在零填充下相位近似无偏，而线性插值会在 >1/4 周期的
    空洞上注入错误相位（实测最长空洞 24 帧 = 0.48s ≈ 0.37 周期）。
    无空洞时恒等。要求 fr 已排序去重。"""
    grid = np.arange(fr[0], fr[-1] + 1)
    if len(grid) == len(fr):
        return fr, et
    out = np.interp(grid, fr, et)
    long = np.flatnonzero(np.diff(fr) - 1 > max_interp_gap)
    for i in long:                       # 长空洞段改回 0（均值电平）
        out[fr[i] + 1 - fr[0]: fr[i + 1] - fr[0]] = 0.0
    return grid, out


def _frag_series_xy(series):
    """Preserve original samples for continuous-time fits, including gaps."""
    out = []
    for s in series:
        if len(s) < 30:
            continue
        fr_r = np.round(s[:, 3] * FPS).astype(int)
        order = np.argsort(fr_r)
        fr_r = fr_r[order]
        u_r, v_r, et_r = s[order, 0], s[order, 1], s[order, 2]
        _, uniq = np.unique(fr_r, return_index=True)
        fr_r, u_r, v_r, et_r = fr_r[uniq], u_r[uniq], v_r[uniq], et_r[uniq]
        fr, et = _regrid_uniform(fr_r, et_r)   # 缺帧 → 均匀帧时间基
        out.append({
            "fr": fr, "et": et,
            "fr_raw": fr_r, "u_raw": u_r, "v_raw": v_r, "et_raw": et_r,
            "pos_med": (float(np.median(u_r)), float(np.median(v_r))),
        })
    return out


def _reference_bandpass(frags):
    """Keep the reference long-record filter, phase pairs and Hilbert correction together."""
    for d in frags:
        et = d["et"]
        if len(et) >= 64:
            spectrum = np.fft.rfft(et - et.mean())
            fq = np.fft.rfftfreq(len(et), 1 / FPS)
            spectrum[(fq < FREQ_BAND[0]) | (fq > FREQ_BAND[1])] = 0.0
            d["et"] = np.fft.irfft(spectrum, len(et))


def _frag_series(series):
    """兼容旧接口：返回 [(fr, et, pos_med)]。"""
    frags = _frag_series_xy(series)
    return [(d["fr"], d["et"], d["pos_med"]) for d in frags]


def _harmonic_design(t, frequency):
    phase = 2 * np.pi * frequency * t
    return np.column_stack((np.ones_like(t), np.cos(phase), np.sin(phase)))


def _continuous_peak(d):
    """Profile one DC offset and two harmonic coefficients on actual sample times.

    A short FFT may have only one bin in band. Bracket the global minimum at
    1/8-bin spacing, then minimize in continuous frequency without filtering.
    Search past the passband to detect a peak pinned to either edge.
    """
    from scipy.optimize import minimize_scalar

    t = d["fr_raw"] / FPS
    h = d["et_raw"]
    duration = t[-1] - t[0]
    if (len(d["fr"]) < MIN_OVERLAP_S * FPS or len(t)*2 < len(d["fr"])
            or not np.isfinite(h).all()):
        return None
    t = t - t.mean()
    power = np.sum((h - h.mean())**2)
    if power <= 0:
        return None

    def cost(f):
        design = _harmonic_design(t, f)
        residual = h - design @ np.linalg.lstsq(design, h, rcond=None)[0]
        return (residual @ residual) / power

    lo, hi = FREQ_BAND
    step = 1 / (8 * duration)
    grid = np.arange(lo - step, hi + 2 * step, step)
    idx = int(np.argmin([cost(f) for f in grid]))
    if idx == 0 or idx == len(grid) - 1:
        return None
    fit = minimize_scalar(cost, bounds=(grid[idx-1], grid[idx+1]), method="bounded",
                          options={"xatol": 1e-9})
    # At least a full observed cycle and a majority of variance at a single frequency.
    if (not fit.success or fit.fun > .5 or not lo-1e-7 <= fit.x <= hi+1e-7
            or duration * fit.x < 1.0 - 1e-7):
        return None
    return float(np.clip(fit.x, lo, hi))


def _orbit_model(d, f):
    """Fit an observed trajectory at f. Return whether it can carry phase."""
    d.pop("phasor", None)
    d.pop("orbit_origin", None)
    d["harmonic_velocity"] = np.full(2, np.nan)
    t = d["fr_raw"] / FPS
    design = _harmonic_design(t, f)
    h = d["et_raw"]
    coef = np.linalg.lstsq(design, h, rcond=None)[0]
    amp = float(np.hypot(coef[1], coef[2]))
    if amp < 4. or np.var(h - design @ coef) > .5 * np.var(h):
        return False
    orbit = np.column_stack((design, t-t.mean()))
    xy = np.column_stack((d["u_raw"], d["v_raw"]))
    model, _, rank, sv = np.linalg.lstsq(orbit, xy, rcond=None)
    if rank != 4 or sv[0] > 30*sv[-1] or not np.isfinite(model).all():
        return False
    d["harmonic_velocity"] = model[-1]
    d["orbit_origin"] = model[0] - t.mean()*model[-1]
    d["phasor"] = complex(coef[1], -coef[2])
    return True


def _pair_geometry(a, b, min_sep):
    """Overlap and simultaneous orbit-centre separation independent of phase."""
    fa, fb = a["fr_raw"], b["fr_raw"]
    lo, hi = max(fa[0], fb[0]), min(fa[-1], fb[-1])
    span = hi - lo + 1
    if span < MIN_OVERLAP_S * FPS:
        return None
    mid = (lo + hi) / (2*FPS)
    du, dv = ((b["orbit_origin"] - a["orbit_origin"])
              + mid * (b["harmonic_velocity"] - a["harmonic_velocity"]))
    sep = np.hypot(du, dv)
    if sep < min_sep:
        return None
    count = min(f.searchsorted(hi+1) - f.searchsorted(lo) for f in (fa, fb))
    if count*2 < span:
        return None
    return du, dv, sep, count


def _endpoints(frags, indices, min_sep):
    # Short circuit on the first usable neighbour. Only build the full edge
    # table once the contributing set and shared frequency are consistent.
    return tuple(i for i in indices if any(i != j and _pair_geometry(frags[i], frags[j], min_sep)
                                          is not None for j in indices))


def _fit_harmonics(frags, min_sep):
    """Only actual phase-pair endpoints can set the common carrier and amplitude.

    First qualify each record at its own peak. Re-evaluate the common model
    and geometry if a record loses its last edge. A membership cycle would
    leave frequency and phase conditional on different cohorts, so abstain.
    """
    peaks = {}
    for i, d in enumerate(frags):
        d["harmonic_velocity"] = np.full(2, np.nan)
        f = _continuous_peak(d)
        if f is not None and _orbit_model(d, f):
            peaks[i] = f
    if not peaks:
        return [], [], "no resolved narrowband frequency"
    pool = _endpoints(frags, peaks, min_sep)
    active = pool
    seen = set()
    # Normally a single pass. Bound adversarial iterations on large scenes.
    while active:
        if active in seen or len(seen) >= 12:
            return [], [], "unstable carrier membership"
        seen.add(active)
        frequencies = np.array([peaks[i] for i in active])
        f_L = float(np.median(frequencies))
        coherent = [i for i in pool if abs(peaks[i]-f_L)*np.ptp(frags[i]["fr_raw"])/FPS <= .125]
        if len(coherent) < .75 * len(pool):
            return [], [], "inconsistent carrier frequencies"
        eligible = [i for i in coherent if _orbit_model(frags[i], f_L)]
        accepted = _endpoints(frags, eligible, min_sep)
        if accepted == active:
            break
        active = accepted
    used = set(active)
    for i, d in enumerate(frags):
        if i not in used:
            d.pop("phasor", None)
            d.pop("orbit_origin", None)
            d["harmonic_velocity"][:] = np.nan
    return ([peaks[i] for i in active], [abs(frags[i]["phasor"]) for i in active], None)


def _harmonic_pairs(frags, f_L, min_sep):
    """Use actual overlap, common-time orbit centres and fitted complex phases."""
    edges = []
    active = [(i, d) for i, d in enumerate(frags) if "phasor" in d]
    for index, (i, a) in enumerate(active):
        for j, b in active[index+1:]:
            link = _pair_geometry(a, b, min_sep)
            if link is None:
                continue
            du, dv, sep, count = link
            tau = np.angle(a["phasor"] * b["phasor"].conjugate()) / (2*np.pi*f_L)
            amp = min(abs(a["phasor"]), abs(b["phasor"]))
            edges.append((i, j, tau, du, dv, amp*np.sqrt(count), sep, amp))
    return list(zip(*edges)) if edges else [[] for _ in range(8)]


def window_pair_sep(fi_raw, ui_raw, vi_raw, fj_raw, uj_raw, vj_raw, w0, w1):
    """重叠窗口 [w0, w1]（含端点）内两片段实测观测点的平均位置差 (du, dv)。
    两粒子共同漂移 U·t 在同窗平均位置差中抵消，避免全片段中位时刻差引入 U·Δt̄。"""
    i0 = int(np.searchsorted(fi_raw, w0, side="left"))
    i1 = int(np.searchsorted(fi_raw, w1, side="right"))
    j0 = int(np.searchsorted(fj_raw, w0, side="left"))
    j1 = int(np.searchsorted(fj_raw, w1, side="right"))
    if i1 <= i0 or j1 <= j0:
        return None
    du = float(uj_raw[j0:j1].mean() - ui_raw[i0:i1].mean())
    dv = float(vj_raw[j0:j1].mean() - vi_raw[i0:i1].mean())
    return du, dv


def estimate_euler_freq(frags_xy, k_val, nvec, f_L):
    """连续谐波路径只使用实际参与相位对的轨道漂移和多普勒修正。
    旧快照路径基于已知波数 k[rad/mm] 与传播方向 nvec，由长片段估计：
    - U_drift [mm/s]：沿传播方向平均漂移速度中位（Stokes 漂移量级）
    - f_E_doppler [Hz]：f_L + k·U/(2π)（拉格朗日多普勒反推欧拉频率）
    - f_E_hilbert [Hz]：对带通 η(t) 求 Hilbert 解析相位 φ_a(t)，
      加回粒子瞬时位移项 k·ξ_p(t) 后拟合斜率 d(φ_a + k·ξ)/dt / (2π)
    优先返回 f_E_hilbert（直接消去瞬时轨道+漂移）；长片段不足时退回 f_E_doppler。"""
    if frags_xy and "harmonic_velocity" in frags_xy[0]:
        drift = np.array([d["harmonic_velocity"] @ nvec for d in frags_xy])
        drift = drift[np.isfinite(drift)]
        u = float(np.median(drift))
        iqr = np.percentile(drift, [25, 75])
        f_e = float(f_L + k_val*u/(2*np.pi))
        return dict(U_drift=u, U_iqr=tuple(iqr), n_drift=len(drift),
                    f_E=f_e, f_E_hilbert=None, f_E_doppler=f_e, n_hilbert=0,
                    f_E_iqr=tuple(f_L + k_val*iqr/(2*np.pi)))
    from scipy.signal import hilbert

    n_u, n_v = float(nvec[0]), float(nvec[1])
    drifts, f_hilb = [], []
    # 优先 ≥200 帧（>3 个波周期，轨道振荡在漂移线性拟合中充分平均），不足时逐档放宽
    for min_n in (200, 120, 64):
        drifts.clear()
        f_hilb.clear()
        for d in frags_xy:
            fr_r = d["fr_raw"]
            if len(fr_r) < min_n:
                continue
            xi_r = d["u_raw"] * n_u + d["v_raw"] * n_v
            t_r = fr_r / FPS
            drifts.append(float(np.polyfit(t_r, xi_r, 1)[0]))

            fr, et = d["fr"], d["et"]
            if len(fr) >= max(min_n, 100):
                # 把实测 ξ 插值到均匀帧网（仅用于相位修正，短段边缘各裁 10% 防 Hilbert 振铃）
                xi_g = np.interp(fr, fr_r, xi_r)
                phi = np.unwrap(np.angle(hilbert(et - et.mean())))
                phi_e = phi + k_val * xi_g
                m = max(10, int(0.1 * len(fr)))
                if len(fr) - 2 * m >= 30:
                    slope = float(np.polyfit(fr[m:-m] / FPS, phi_e[m:-m], 1)[0])
                    f_e = slope / (2.0 * np.pi)
                    if 0.5 <= f_e <= 1.2:
                        f_hilb.append(f_e)
        if len(drifts) >= 5:
            break

    u_med = float(np.median(drifts)) if drifts else 0.0
    u_iqr = (float(np.percentile(drifts, 25)), float(np.percentile(drifts, 75))) if drifts else (0.0, 0.0)
    f_e_dop = float(f_L + k_val * u_med / (2.0 * np.pi))
    f_e_h = float(np.median(f_hilb)) if f_hilb else None
    f_e_iqr = (float(np.percentile(f_hilb, 25)), float(np.percentile(f_hilb, 75))) if f_hilb else (f_e_dop, f_e_dop)
    f_e = f_e_h if f_e_h is not None else f_e_dop
    return {
        "U_drift": u_med, "U_iqr": u_iqr, "n_drift": len(drifts),
        "f_E": f_e, "f_E_hilbert": f_e_h, "f_E_iqr": f_e_iqr,
        "f_E_doppler": f_e_dop, "n_hilbert": len(f_hilb),
    }


def stokes_deep_water(f_E, amp_mm, g_mm=9810.0):
    """欧拉频率 f_E 与振幅 amp_mm 下的线性及三阶深水 Stokes 理论参考。
    ω_E² = g·k·(1 + (ka)²) ⇒ c_lin = g/ω_E, c_stokes = c_lin·(1 + (ka)²)。"""
    w = 2.0 * np.pi * f_E
    c_lin = g_mm / w
    lam_lin = c_lin / f_E
    ka = (w * w / g_mm) * amp_mm
    fac = 1.0 + ka * ka
    return {
        "c_lin": float(c_lin), "lam_lin": float(lam_lin),
        "ka": float(ka),
        "c_stokes": float(c_lin * fac), "lam_stokes": float(lam_lin * fac),
    }


def _reference_spectrum(frags, min_sep):
    _reference_bandpass(frags)
    pk_bp, pk_a = [], []
    for d in frags:
        fr, et = d["fr"], d["et"]
        if len(fr) < 100:
            continue
        e = et - et.mean()
        w = np.hanning(len(e))
        sp = np.abs(np.fft.rfft(e * w, 8192))
        fq = np.fft.rfftfreq(8192, 1 / FPS)
        band = np.flatnonzero((fq >= 0.5) & (fq <= 1.2))
        k = band[np.argmax(sp[band])]
        pk_bp.append(peak_freq_interp(sp, fq, k))
        pk_a.append(float(2.0 * sp[k] / w.sum()))
    if not pk_bp:
        raise ValueError("The archived FFT estimator requires long reference tracks")
    f_L = float(np.median(pk_bp))

    min_ov = int(MIN_OVERLAP_S * FPS)
    I, J, TAU_L, DU, DV, W, SEP, AMP = [], [], [], [], [], [], [], []
    n_f = len(frags)
    for i in range(n_f):
        di = frags[i]
        fr_i, et_i = di["fr"], di["et"]
        fi0, fi1 = int(fr_i[0]), int(fr_i[-1])
        for j in range(i + 1, n_f):
            dj = frags[j]
            fr_j, et_j = dj["fr"], dj["et"]
            w0 = fi0 if fi0 >= int(fr_j[0]) else int(fr_j[0])
            w1 = fi1 if fi1 <= int(fr_j[-1]) else int(fr_j[-1])
            if w1 - w0 + 1 < min_ov:
                continue
            dxy = window_pair_sep(di["fr_raw"], di["u_raw"], di["v_raw"],
                                  dj["fr_raw"], dj["u_raw"], dj["v_raw"], w0, w1)
            if dxy is None:
                continue
            du, dv = dxy
            sep = float(np.hypot(du, dv))
            if sep < min_sep:
                continue
            out = _phase_pair(fr_i, et_i, fr_j, et_j, f0=f_L)
            if out is None:
                continue
            tau_l, amp_min, n_win = out
            I.append(i); J.append(j)
            TAU_L.append(tau_l); DU.append(du); DV.append(dv)
            W.append(amp_min * np.sqrt(n_win)); SEP.append(sep); AMP.append(amp_min)

    return pk_bp, pk_a, (I, J, TAU_L, DU, DV, W, SEP, AMP)


def compute_cross_spectral(series, min_sep=MIN_SEP, near_sep=NEAR_SEP, *,
                           cluster_ids=None, reference_20261209=False):
    """SJTU regular-wave phase speed. No theoretical speed or frequency fallback.

    Use unfiltered harmonic regression and Doppler correction from drift
    fitted jointly with orbital displacement. The old FFT + Hilbert method
    is solely for reproducing the 2026-12-09 snapshot. Both paths require
    overlap, two-pass phase unwrapping and a leave-cluster-out resolution test.
    """
    # The input labels refer to series before the >=30 observation cut.
    units = None
    if cluster_ids is not None:
        units = np.asarray(cluster_ids)
        if units.shape != (len(series),) or not np.issubdtype(units.dtype, np.integer) or np.any(units < 0):
            raise ValueError("Expected one nonnegative cluster ID per input segment")
        units = units[np.asarray([len(s) >= 30 for s in series], dtype=bool)]
    frags = _frag_series_xy(series)
    reason = None
    if reference_20261209:
        method = "reference_20261209"
        pk_bp, pk_a, edges = _reference_spectrum(frags, min_sep)
    else:
        method = "harmonic_doppler"
        pk_bp, pk_a, reason = _fit_harmonics(frags, min_sep)
        edges = _harmonic_pairs(frags, float(np.median(pk_bp)), min_sep) if pk_a else [[] for _ in range(8)]
    f_L = float(np.median(pk_bp)) if len(pk_bp) else np.nan
    amp_med = float(np.median(pk_a)) if len(pk_a) else np.nan
    I, J, TAU_L, DU, DV, W, SEP, AMP = edges
    pairs = {
        "I": np.array(I, dtype=int), "J": np.array(J, dtype=int),
        "TAU_L": np.array(TAU_L, dtype=float),
        "DU": np.array(DU, dtype=float), "DV": np.array(DV, dtype=float),
        "W": np.array(W, dtype=float), "SEP": np.array(SEP, dtype=float),
        "AMP": np.array(AMP, dtype=float),
    }
    res_dict = {
        "frags": frags, "pairs": pairs,
        "f_L": f_L, "pk_bp": np.array(pk_bp), "amp_med": amp_med,
        "ok": False, "status": "insufficient_pairs",
        "slowness_unit": "cluster" if units is not None else "segment",
        "n_near": int((pairs["SEP"] < near_sep).sum()),
        "n_obs_ge100": sum(len(d["fr_raw"]) >= 100 for d in frags),
        "n_span_ge100": sum(len(d["fr"]) >= 100 for d in frags),
        "frequency_method": method,
    }
    if reason:
        res_dict.update(status="unidentifiable", reason=reason)
        return res_dict
    if len(I) < 6:
        return res_dict
    try:
        c1_L, n1, c_L, n2, res_L, tau_u_L = unwrap_pairs(
            pairs, pairs["TAU_L"], f_L, near_sep)
        check = slowness_resolution(pairs, res_L, c_L, units,
                                    level=.95 if reference_20261209 else .99)
        res_dict["slowness_check"] = check
        if not check["resolved"]:
            raise ValueError(f"unresolved phase gradient: {check['reference_level']:.0%} "
                             "jackknife reference disk includes zero")
    except ValueError as exc:
        res_dict.update(status="unidentifiable", reason=str(exc))
        return res_dict
    lam = c_L / f_L
    k_val = 2.0 * np.pi / lam

    eul = estimate_euler_freq(frags, k_val, n2, f_L)
    f_E = eul["f_E"]
    if not np.isfinite(f_E) or f_E <= 0:
        res_dict.update(status="unidentifiable", reason="invalid Euler frequency")
        return res_dict
    res_dict.update(ok=True, status="ok")
    ratio = f_L / f_E
    # 欧拉等效时滞 tau_E = Δφ/(2π f_E) = tau_L * (f_L / f_E) ⇒ fit_cn 得 c_E = λ·f_E
    tau_u_E = tau_u_L * ratio
    c_E = c_L / ratio
    res_E = res_L * ratio
    ref = stokes_deep_water(f_E, amp_med)

    pairs["TAU"] = pairs["TAU_L"] * ratio
    res_dict.update({
        "c1_L": float(c1_L), "n1": n1,
        "c_L": float(c_L), "c_E": float(c_E),
        "lam": float(lam), "k": float(k_val), "n": n2,
        "tau_u_L": tau_u_L, "tau_u_E": tau_u_E,
        "res_rms_L_ms": float(np.sqrt(np.mean(res_L ** 2)) * 1000.0),
        "res_rms_E_ms": float(np.sqrt(np.mean(res_E ** 2)) * 1000.0),
        "res_phi_rad": float(np.sqrt(np.mean((res_L * 2.0 * np.pi * f_L) ** 2))),
        "euler": eul, "ref": ref,
    })
    return res_dict


def _phase_pair(fr_i, et_i, fr_j, et_j, f0=F_WAVE):
    """重叠窗口内 f0 处互谱相位差 → 时滞 τ = Δφ/(2π·f0)（主值，mod 1/f0）。
    f0 默认论文值 0.79 Hz；调用方应传实测主峰中位（零填充精细测频，
    本数据 ≈0.781 Hz）——写死 0.79 会引入 ~1% 的 c 系统偏差。
    两序列取同一重叠窗口、同一 nfft（零填充 4096，df≈0.012 Hz），
    相位差即互谱 arg(A·conj(B))，等效于用全部重叠样本的最优相位估计，
    不受余弦平台期 argmax 跳变影响。
    返回 (tau[s], amp_min[mm], n_window) 或 None。"""
    w0 = max(fr_i[0], fr_j[0])
    w1 = min(fr_i[-1], fr_j[-1])
    n = int(w1 - w0 + 1)
    if n < int(MIN_OVERLAP_S * FPS):
        return None
    a = np.zeros(n)
    b = np.zeros(n)
    ai = fr_i - w0
    bj = fr_j - w0
    va = (ai >= 0) & (ai < n)
    vb = (bj >= 0) & (bj < n)
    a[ai[va]] = et_i[va]
    b[bj[vb]] = et_j[vb]
    a -= a.mean()
    b -= b.mean()
    nfft = 4096
    A = np.fft.rfft(a, nfft)
    B = np.fft.rfft(b, nfft)
    k = int(round(f0 * nfft / FPS))
    amp_a = 2 * abs(A[k]) / n
    amp_b = 2 * abs(B[k]) / n
    if amp_a < 4.0 or amp_b < 4.0:   # 两条片段在 f0 都真得有波才行
        return None
    tau = np.angle(A[k] * np.conj(B[k])) / (2 * np.pi * f0)
    return tau, min(amp_a, amp_b), n


# Dimensionless guard on amplification of weak transverse information.
MAX_GEOMETRY_CONDITION = 30.0


def slowness_resolution(pairs, residual, speed, cluster_ids=None, *, level=.99):
    """Delete one contributing trajectory group and all its incident edges.

    Conditional on the chosen wraps and frequency, the WLS slowness change
    after deleting g is -(X'WX)_{-g}^{-1} (X'Wr)_g. Accumulate the five
    sufficient statistics once per edge, including within-group edges once.
    This avoids treating pair lags sharing an endpoint as independent.

    Compare |n/c| to the longest jackknife uncertainty axis times a small-
    sample reference factor sqrt(2 F_{2,G-3}(level)). G-3 allows for an
    unknown common phase and two slopes. This is a conservative resolution
    screen, not a calibrated confidence region for correlated wave data.
    """
    if level not in (.95, .99):
        raise ValueError("Use the 95% or 99% slowness reference radius")
    i, j = pairs["I"], pairs["J"]
    if cluster_ids is not None:
        i, j = cluster_ids[i], cluster_ids[j]
    # Only units with a usable edge contribute degrees of freedom.
    cross = i != j
    labels, index = np.unique(np.r_[i, j[cross]], return_inverse=True)
    g = len(labels)
    if g < 4:
        raise ValueError("fewer than four contributing trajectory groups")
    x, y, w = (pairs[k] for k in ("DU", "DV", "W"))
    def remaining(values):
        incident = np.bincount(index, weights=np.r_[values, values[cross]])
        return values.sum() - incident

    xx, xy, yy = remaining(w*x*x), remaining(w*x*y), remaining(w*y*y)
    trace = xx + yy
    spread = np.hypot(xx-yy, 2*xy)
    if np.any(trace-spread <= (trace+spread) / MAX_GEOMETRY_CONDITION**2):
        raise ValueError("unresolved phase gradient: deleting one group loses geometry")
    xr, yr = remaining(w*x*residual), remaining(w*y*residual)
    det = xx*yy - xy*xy
    deltas = np.column_stack(((yy*xr-xy*yr)/det, (xx*yr-xy*xr)/det))
    centered = deltas - deltas.mean(axis=0)
    covariance = (centered.T @ centered) * ((g-1)/g)
    major_se = np.sqrt(max(0., np.linalg.eigvalsh(covariance)[-1]))
    df = g - 3
    # Closed form of 2*F(2,df).ppf(level). Preserve both diagnostic decisions.
    r95 = major_se * np.sqrt(df * np.expm1(-2*np.log(.05)/df))
    r99 = major_se * np.sqrt(df * np.expm1(-2*np.log(.01)/df))
    radius = r99 if level == .99 else r95
    slow = 1.0 / speed
    return dict(n_contributing_groups=g, slowness_s_mm=float(slow), reference_level=level,
                radius_95_s_mm=float(r95), radius_99_s_mm=float(r99),
                resolved_95=bool(np.isfinite(r95) and slow > r95),
                resolved_99=bool(np.isfinite(r99) and slow > r99),
                jackknife_major_se_s_mm=float(major_se), radius_s_mm=float(radius),
                resolved=bool(np.isfinite(radius) and slow > radius))


def fit_arrays(tau, du, dv, weights):
    """Weighted slowness fit. A line array measures only projected slowness."""
    X = np.column_stack((du, dv))
    if not (np.isfinite(X).all() and np.isfinite(tau).all()
            and np.isfinite(weights).all() and np.all(weights > 0)):
        raise ValueError("invalid pair data")
    sw = np.sqrt(weights)
    beta, _, rank, singular = np.linalg.lstsq(X * sw[:, None], tau * sw, rcond=None)
    if rank != 2:
        raise ValueError("rank-deficient pair geometry")
    if singular[0] > MAX_GEOMETRY_CONDITION * singular[-1]:
        raise ValueError("ill-conditioned pair geometry")
    norm = np.linalg.norm(beta)
    if not np.isfinite(norm) or norm <= np.finfo(float).eps:
        raise ValueError("unresolved slowness")
    return 1.0 / norm, beta / norm, tau - X @ beta


def fit_cn(pairs):
    """Return speed, unit vector and lag residuals from (tau, du, dv, weight)."""
    return fit_arrays(*np.asarray(pairs, dtype=float).T)


def unwrap_pairs(pairs, tau, frequency, near_sep=NEAR_SEP):
    """Two passes conditional on the near baselines lying within half a wavelength."""
    du, dv, w = (pairs[k] for k in ("DU", "DV", "W"))
    near = pairs["SEP"] < near_sep
    if len(tau) < 6 or near.sum() < 3:
        raise ValueError("insufficient near pairs for phase unwrapping")
    c1, n1, _ = fit_arrays(tau[near], du[near], dv[near], w[near])
    if c1 <= 2 * near_sep * frequency:
        raise ValueError("near baselines may alias")
    cycles = ((du * n1[0] + dv * n1[1]) / c1 - tau) * frequency
    wraps = np.rint(cycles)
    if wraps[near].any():
        raise ValueError("near-pair phase requires a cycle shift")
    unwrapped = tau + wraps / frequency
    c, n, residual = fit_arrays(unwrapped, du, dv, w)
    # Compare the chosen cycle to each adjacent cycle at both fits. Reject
    # ties, changes of branch and margins within two RMS errors of a tie.
    margin = 0.5 - max(np.max(abs(cycles - wraps)), np.max(abs(residual)) * frequency)
    rms = np.sqrt(np.average(residual ** 2, weights=w)) * frequency
    if c <= 2 * near_sep * frequency or margin <= max(2 * rms, 1e-8):
        raise ValueError("ambiguous phase cycle")
    return c1, n1, c, n, residual, unwrapped


def diag_xcorr(series, *, cluster_ids=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cs_out = compute_cross_spectral(series, cluster_ids=cluster_ids)
    frags = cs_out["frags"]
    pairs = cs_out["pairs"]
    f_L = cs_out["f_L"]
    pk_f = cs_out["pk_bp"]
    print(f"[xcorr] 片段 {len(frags)} 条（≥30 帧）")
    if len(pk_f):
        print(f"[xcorr] 跨度≥100帧 {cs_out['n_span_ge100']} 条，实测≥100帧 {cs_out['n_obs_ge100']} 条 | "
              f"{cs_out['frequency_method']} 样本 {len(pk_f)} 条，拉格朗日主频 f_L 中位 "
              f"{f_L:.4f} Hz（IQR {np.percentile(pk_f, 25):.4f}–"
              f"{np.percentile(pk_f, 75):.4f}）| 振幅中位 {cs_out['amp_med']:.1f} mm")
    else:
        print("[xcorr] 无可靠实测频率，不报告波速")

    n_pairs = len(pairs["I"])
    print(f"[phase] 有效轨迹对 {n_pairs} 个（窗口内位置，f_L={f_L:.4f}Hz 幅值≥4mm, "
          f"间距≥{MIN_SEP:.0f}mm）")
    if not cs_out["ok"]:
        print("[xcorr] 无法辨识相速", cs_out.get("reason", cs_out["status"]))
        return

    c_E, c_L, lam, n2 = cs_out["c_E"], cs_out["c_L"], cs_out["lam"], cs_out["n"]
    eul, ref = cs_out["euler"], cs_out["ref"]
    theta = np.degrees(np.arctan2(n2[1], n2[0]))
    print(f"[phase] 波长 λ = {lam:.1f} mm | 方向角 {theta:.1f}° ({n2[0]:.3f}, {n2[1]:.3f}) | "
          f"残差 RMS {cs_out['res_rms_E_ms']:.1f} ms ({cs_out['res_phi_rad']:.3f} rad)")
    print(f"[参考系] 沿波漂移 U = {eul['U_drift']:.1f} mm/s "
          f"(IQR [{eul['U_iqr'][0]:.1f},{eul['U_iqr'][1]:.1f}], n={eul['n_drift']}) | "
          f"f_L = {f_L:.4f} Hz → 欧拉 f_E = {eul['f_E']:.4f} Hz "
          f"(Hilbert={eul['f_E_hilbert']:.4f} / Doppler={eul['f_E_doppler']:.4f})"
          if eul["f_E_hilbert"] is not None else
          f"[参考系] 沿波漂移 U = {eul['U_drift']:.1f} mm/s | "
          f"f_L = {f_L:.4f} Hz → 欧拉 f_E = {eul['f_E']:.4f} Hz (Doppler)")
    print(f"[phase] 欧拉相速 c_E = {c_E:.0f} mm/s（线性深水 {ref['c_lin']:.0f} 偏 "
          f"{(c_E - ref['c_lin']) / ref['c_lin']:+.2%}；"
          f"三阶 Stokes(ka={ref['ka']:.3f}) {ref['c_stokes']:.0f} 偏 "
          f"{(c_E - ref['c_stokes']) / ref['c_stokes']:+.2%}）| 拉格朗日 c_L = {c_L:.0f} mm/s")

    tau_u_E = cs_out["tau_u_E"]
    print("[phase] 粒子簇重采样见 eval_c_block_bootstrap.py")

    # 图：片段分布 / τ-投影距离散点 / 近距对时滞与主峰频率分布
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    pos = np.array([d["pos_med"] for d in frags])
    ax[0].scatter(pos[:, 0] / 1000, pos[:, 1] / 1000, s=30)
    ax[0].quiver(pos[:, 0].mean() / 1000, pos[:, 1].mean() / 1000,
                 n2[0], n2[1], angles="xy", scale_units="xy", scale=0.5,
                 color="r", width=0.008)
    ax[0].set_title(f"fragments & wave dir {theta:.0f} deg")
    ax[0].set_xlabel("u (m)"); ax[0].set_ylabel("v (m)"); ax[0].set_aspect("equal")
    proj = (pairs["DU"] * n2[0] + pairs["DV"] * n2[1]) / 1000.0
    ax[1].scatter(proj, tau_u_E, s=12, alpha=0.4)
    xs = np.linspace(proj.min(), proj.max(), 10)
    ax[1].plot(xs, xs * 1000 / c_E, "r-", label=f"fit c_E={c_E:.0f} mm/s")
    ax[1].plot(xs, xs * 1000 / ref["c_stokes"], "g--",
               label=f"3rd Stokes {ref['c_stokes']:.0f} mm/s")
    ax[1].plot(xs, xs * 1000 / ref["c_lin"], "k:",
               label=f"linear {ref['c_lin']:.0f} mm/s")
    ax[1].set_xlabel("projected separation (m)"); ax[1].set_ylabel("Euler lag tau (s)")
    ax[1].legend(); ax[1].set_title("lag vs window-mean separation along wave dir")
    near_m = pairs["SEP"] < NEAR_SEP
    if near_m.any():
        ax[2].hist(pairs["TAU"][near_m], bins=20, alpha=0.7, label="near-pair tau_E")
        ax[2].axvline(np.median(pairs["TAU"][near_m]), color="r", ls="-")
        ax[2].set_xlabel("near-pair lag tau_E (s)")
        ax[2].set_ylabel("pair count")
    ax2 = ax[2].twinx()
    if len(pk_f):
        ax2.hist(pk_f, bins=20, alpha=0.4, color="g", label="frag f_L")
        ax2.axvline(eul["f_E"], color="g", ls="--")
        ax2.set_ylabel("frag count")
    ax[2].set_title("near-pair lags & f_L dist (dashed=f_E)")
    fig.tight_layout()
    png = os.path.join(OUT, "diag_xcorr.png")
    fig.savefig(png, dpi=140)
    print(f"[输出] {png}")


def main():
    os.makedirs(OUT, exist_ok=True)
    basis, ck, sign = None, None, 1.0
    ckpt_path = os.path.join(OUT, "pinn_real.pt")
    if os.path.exists(ckpt_path):
        import torch
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        basis = checkpoint_basis(ck, PKL)
        sign = elevation_sign(basis[0], basis[1][2])
    from eval_c_block_bootstrap import load_tracks_with_clusters
    raw, clusters = load_tracks_with_clusters(PKL)
    selected = [i for i, track in enumerate(raw) if len(track) >= 20]
    fitted = prepare_training_tracks([np.asarray(raw[i], dtype=float) for i in selected], basis)
    series, allpts = fitted["series_tr"], fitted["dedup_tr"]
    if clusters is not None:
        clusters = clusters[selected][fitted["kept_train"]]
    allpts[:, 2] *= sign
    for s in series:
        s[:, 2] *= sign
    diag_hovmoller(series, allpts, ck, sign)
    diag_xcorr(series, cluster_ids=clusters)


if __name__ == "__main__":
    main()
