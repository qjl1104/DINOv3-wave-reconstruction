# wave_modeling/eval_tracks.py
"""
3D 轨迹集统一评估器：任意 [frame,X,Y,Z] 片段 pkl → 相干性指标。
用于对比：粒子链 v2 / DINOv3 描述子跟踪 / 调参 KLT，同一杆秤。

指标：
- 数据量：片段数、总点数、片段长度分布
- 去偏质量：MAD 离群剔除 + 逐片段中位数 debias 后 η std（≈波幅为好）
- 频率锚点：≥100 帧片段 FFT 主峰落在 0.79±0.1Hz 的比例、频率中位
- 相位测速：互谱相位法 c（对角化两遍，区间见 eval_c_block_bootstrap.py）
用法：.venv_fs/Scripts/python.exe wave_modeling/eval_tracks.py <pkl> [标签]
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_hovmoller_xcorr import (  # noqa: E402
    F_WAVE, compute_cross_spectral, peak_freq_interp,
)
from run_real_pinn import FPS, load_trajectories, pca_plane_coords  # noqa: E402

MIN_SEP = 300.0
NEAR_SEP = 1000.0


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


def load_series(pkl_path, min_len=30):
    trajs = load_trajectories(pkl_path, min_len)
    if not trajs:
        raise ValueError(f"No 3D segment in {pkl_path} has at least {min_len} observations")
    return pca_plane_coords(trajs)[0]


def evaluate(pkl_path, label):
    from eval_c_block_bootstrap import load_tracks_with_clusters
    raw, clusters = load_tracks_with_clusters(pkl_path)
    retained = [i for i, t in enumerate(raw) if len(t) >= 30]
    tracks = [np.asarray(raw[i], dtype=float) for i in retained]
    if not tracks:
        print(f"\n=== {label} ===\n[量] 片段 0 条（≥30 帧）| 总点 0")
        return
    series = pca_plane_coords(tracks)[0]
    lens = np.array([len(s) for s in series])
    allpts = np.vstack(series)
    # MAD 离群剔除
    eta = allpts[:, 2]
    med = np.median(eta)
    mad = 1.4826 * np.median(np.abs(eta - med))
    thr = 5 * max(mad, 1e-6)
    series = [s[np.abs(s[:, 2] - med) < thr] for s in series]
    if clusters is not None:
        clusters = clusters[retained][[len(s) > 0 for s in series]]
    series = [s for s in series if len(s) > 0]   # MAD 可能整段剔空
    if not series:
        print(f"\n=== {label} ===\n[量] 片段 0 条（MAD 后）| 总点 0\n[质] MAD 剔除后无剩余片段，跳过评估")
        return
    # 逐片段 debias（每片段减自身中位数：一个常数，不跨片段共享信息）
    offsets = np.array([np.median(s[:, 2]) for s in series])
    for s in series:
        s[:, 2] -= np.median(s[:, 2])
    allpts = np.vstack(series)
    # 3D 连续帧非物理跳变诊断（深水轨道上限 ωA ≈ 3.9 mm/帧，>15 mm/帧为异常跳变）
    n_step1, n_jump15, n_seg_jump = 0, 0, 0
    for s in series:
        fr = np.round(s[:, 3] * FPS).astype(int)
        o = np.argsort(fr)
        s_o = s[o]
        df = np.diff(fr[o])
        m1 = df == 1
        if m1.any():
            d3 = np.linalg.norm(np.diff(s_o[:, :3], axis=0)[m1], axis=1)
            n_step1 += len(d3)
            nj = int((d3 > 15.0).sum())
            n_jump15 += nj
            if nj > 0:
                n_seg_jump += 1
    print(f"\n=== {label} ===")
    print(f"[量] 片段 {len(series)} 条（≥30 帧）| 总点 {len(allpts)} | "
          f"片段长 中位 {np.median(lens):.0f} p90 {np.percentile(lens, 90):.0f} "
          f"max {lens.max()}")
    print(f"[质] 去偏后 η std = {allpts[:, 2].std():.2f} mm（正弦理论 A/√2≈28.3）| "
          f"轨迹间偏移 std = {offsets.std():.1f} mm | "
          f"单帧>15mm 跳变 {n_jump15}/{n_step1} ({n_jump15 / max(n_step1, 1):.2%}, "
          f"含跳变段 {n_seg_jump}/{len(series)})")

    # FFT 主峰（均匀重网格 + 零填充 8192 + 抛物线插值，消除短段粗 bin 量化盲区）
    pk_f = []
    n_obs = 0
    for s in series:
        fr = np.round(s[:, 3] * FPS).astype(int)
        order = np.argsort(fr)
        fr, et = fr[order], s[order, 2]
        _, uniq = np.unique(fr, return_index=True)
        n_obs += int(len(uniq) >= 100)
        fr, et = _regrid_uniform(fr[uniq], et[uniq])
        if len(fr) < 100:
            continue
        e = et - et.mean()
        sp = np.abs(np.fft.rfft(e * np.hanning(len(e)), 8192))
        fq = np.fft.rfftfreq(8192, 1 / FPS)
        k = int(np.argmax(sp[1:]) + 1)
        pk_f.append(peak_freq_interp(sp, fq, k))
    pk_f = np.array(pk_f)
    if len(pk_f):
        frac = np.mean(np.abs(pk_f - F_WAVE) < 0.1)
        print(f"[频] 跨度≥100帧片段 {len(pk_f)} 条 | 实测≥100帧片段 {n_obs} 条 | 主峰 0.79±0.1Hz 比例 {frac:.0%} | "
              f"原始 Hann 频谱峰中位 {np.median(pk_f):.4f} Hz（仅诊断）")

    # 相位测速（重叠窗口内平均位置 + 欧拉/拉格朗日参考系分离）
    cs_out = compute_cross_spectral(series, min_sep=MIN_SEP, near_sep=NEAR_SEP,
                                    cluster_ids=clusters)
    pairs = cs_out["pairs"]
    print(f"[频] 测速方法 {cs_out['frequency_method']}，测频片段 {len(cs_out['pk_bp'])} 条")
    f_L = cs_out["f_L"]
    check = cs_out.get("slowness_check")
    if check:
        print(f"[慢度] {cs_out['slowness_unit']} 有效单元 {check['n_contributing_groups']}，"
              f"模长 {check['slowness_s_mm']:.6g}，逐单元删除 {check['reference_level']:.0%} "
              f"筛查半径 {check['radius_s_mm']:.6g} s/mm（95% 对照通过={check['resolved_95']}）")
    print(f"[相] 有效片段对 {len(pairs['I'])} 个（窗口内位置，f_L={f_L:.4f}Hz 幅值≥4mm）")
    if cs_out["ok"]:
        c_E, c_L, lam, n2 = cs_out["c_E"], cs_out["c_L"], cs_out["lam"], cs_out["n"]
        eul, ref = cs_out["euler"], cs_out["ref"]
        print(f"[相] c = {c_E:.0f} mm/s（欧拉 c_E=λ·f_E；三阶Stokes {ref['c_stokes']:.0f} "
              f"偏 {(c_E - ref['c_stokes']) / ref['c_stokes']:+.1%}，"
              f"线性深水 {ref['c_lin']:.0f} 偏 {(c_E - ref['c_lin']) / ref['c_lin']:+.1%}）"
              f"| λ = {lam:.0f} mm（Stokes {ref['lam_stokes']:.0f}）"
              f"| 残差 RMS {cs_out['res_rms_E_ms']:.1f} ms")
        fh_s = f"{eul['f_E_hilbert']:.4f}" if eul["f_E_hilbert"] is not None else "N/A"
        print(f"[系] 欧拉 f_E = {eul['f_E']:.4f} Hz（Hilbert={fh_s}, Doppler={eul['f_E_doppler']:.4f}；"
              f"浪高仪 0.7899）| 漂移 U = {eul['U_drift']:.1f} mm/s | "
              f"拉格朗日 f_L = {f_L:.4f} Hz, c_L = {c_L:.0f} mm/s | "
              f"方向 ({n2[0]:.3f}, {n2[1]:.3f})")
    elif cs_out["status"] == "unidentifiable":
        print(f"[相] 无法唯一辨识相速（近对 {cs_out['n_near']}）：{cs_out['reason']}")
    else:
        print("[相] 有效对不足，无法测 c")


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
