# wave_modeling/eval_c_block_bootstrap.py
"""
互谱波速 c 的诚实置信区间：片段级 cluster bootstrap。

现状问题：eval_tracks.py（[相] 指标）与 diag_hovmoller_xcorr.py 的 bootstrap
以『片段对』为重采样单元（200 次），但每条片段参与数十个对，对间强相关，
导致 CI 过窄（基线 CI[2007,2008] mm/s，显然不可信）。

本脚本以片段（轨迹）为重采样单元做 cluster bootstrap：有放回抽取片段
（多重集），对 (i,j) 以其两端片段的重数之积 m_i*m_j 为权重倍数进入 WLS
拟合（同一对在新样本中出现 m_i*m_j 次 ⇔ 权重乘 m_i*m_j，数学上严格等价）。
重复 400 次得片段级 95% CI；并给出按时间分块（block）的变体（块内片段
按中位帧分组共享权重，用于检查权重敏感性；长轨跨块、欧拉频率固定），
与原版对级 CI 并排对比。

物理部分零重写：_phase_pair / fit_cn / F_WAVE 从
diag_hovmoller_xcorr import；load_series / _regrid_uniform 从 eval_tracks
import。MAD 剔除 + 逐片段 debias + 带通片段构建 + 实测主峰换算频率 +
两遍去周期模糊，是 eval_tracks.evaluate 的逐行同源复制（其未封装成
可 import 的函数）；对级 bootstrap 亦按 eval_tracks 原样（同种子同次数）
复现。（2026-08-04 口径修正后——解缠绕周期 1/f_meas + 测频抛物线插值——
对级 CI 现为 [1991,1993]，文中 CI[2007,2008] 为修正前历史口径。）

用法：.venv_fs/Scripts/python.exe wave_modeling/eval_c_block_bootstrap.py [pkl]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from particle_processing.archive_pairs import load_pair, sidecar_path
from diag_hovmoller_xcorr import compute_cross_spectral, fit_cn  # noqa: E402
from run_real_pinn import FPS, PKL, OUT, pca_plane_coords  # noqa: E402

MIN_SEP = 300.0    # 同 eval_tracks
NEAR_SEP = 1000.0  # 同 eval_tracks

N_BOOT_PAIR = 200    # 与 eval_tracks 一致（对级，复现基线）
N_BOOT_SEG = 400     # 片段级 cluster bootstrap 次数（任务要求 300-500）
N_BOOT_BLK = 400     # 时间块变体次数
SEED_PAIR = 1        # 与 eval_tracks 一致
SEED_SEG = 20260730
SEED_BLK = 20260731


def build_pairs_full(pkl_path):
    """统一复用 compute_cross_spectral（窗口内平均位置 + 欧拉参考系）。
    额外返回 cs_out["src_idx"]：每条互谱片段对应的原 3D pkl 索引（与
    load_series→MAD→_frag_series_xy 的过滤链逐步同源）。"""
    import pickle
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)
    return build_pairs_from_tracks(raw)


def build_pairs_from_tracks(raw):
    """Re-estimate PCA, MAD, segment offsets, spectra, direction, wavelength and frequencies."""
    src = [i for i, t in enumerate(raw) if len(t) >= 30]
    if not src:
        raise ValueError("No retained segment with at least 30 observations")
    series, _, _, _ = pca_plane_coords([np.asarray(raw[i], dtype=float) for i in src])
    allpts = np.vstack(series)
    eta = allpts[:, 2]
    med = np.median(eta)
    mad = 1.4826 * np.median(np.abs(eta - med))
    thr = 5 * max(mad, 1e-6)
    series = [s[np.abs(s[:, 2] - med) < thr] for s in series]
    keep = [k for k, s in enumerate(series) if len(s) > 0]
    series = [series[k] for k in keep]
    src = [src[k] for k in keep]
    if not series:
        raise RuntimeError("MAD 剔除后无剩余片段")
    for s in series:
        s[:, 2] -= np.median(s[:, 2])
    out = compute_cross_spectral(series, min_sep=MIN_SEP, near_sep=NEAR_SEP)
    out["src_idx"] = np.array([i for i, s in zip(src, series) if len(s) >= 30], dtype=int)
    assert len(out["src_idx"]) == len(out["frags"])
    return out


def particle_clusters(pkl_path, src_idx):
    """读匹配边车文件 *_ids.pkl（每条 3D 片段的左/右跳切前原始跟踪 ID），
    以并查集把共享任一侧原始轨迹的片段归为同一物理粒子。
    仅在没有 ID 文件时返回 None；文件存在但不相配时阻止错误的粒子级 CI。"""
    if not sidecar_path(pkl_path, "_ids").exists():
        return None
    _, ids = load_pair(pkl_path, "_ids")
    return clusters_from_ids(ids, src_idx)


def clusters_from_ids(ids, src_idx):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in ids:
        ra, rb = find(("L", a)), find(("R", b))
        if ra != rb:
            parent[ra] = rb
    roots = [find(("L", ids[i][0])) for i in src_idx]
    _, clus = np.unique([f"{r[0]}{r[1]}" for r in roots], return_inverse=True)
    return clus.astype(int)


def build_pairs(pkl_path):
    """兼容旧接口：返回 (frags_compat, pairs, f_E)。"""
    cs_out = build_pairs_full(pkl_path)
    frags_c = [(d["fr"], d["et"], d["pos_med"]) for d in cs_out["frags"]]
    f_ref = cs_out["euler"]["f_E"] if cs_out["ok"] else cs_out["f_L"]
    return frags_c, cs_out["pairs"], f_ref


def two_pass_unwrap(pairs, f_meas):
    """同源复制 eval_tracks.evaluate 的两遍去周期模糊：
    近距对（<NEAR_SEP）拟合初值 → 全体对 τ±kT 选最近候选展开
    （候选周期用实测频率 1/f_meas，口径修正见
    real_run/diag_c_bias_budget_results.txt §4）。
    返回 (c2, n2, res_rms_ms, TAU_U)，TAU_U 为展开后的时滞数组。"""
    near = pairs["SEP"] < NEAR_SEP
    if near.sum() >= 3:
        c1, n1, _ = fit_cn(list(zip(pairs["TAU"][near], pairs["DU"][near],
                                    pairs["DV"][near], pairs["W"][near])))
    else:
        c1, n1, _ = fit_cn(list(zip(pairs["TAU"], pairs["DU"],
                                    pairs["DV"], pairs["W"])))
    tau_u = np.empty_like(pairs["TAU"])
    for k, (tau, du, dv) in enumerate(zip(pairs["TAU"], pairs["DU"],
                                          pairs["DV"])):
        pred = (du * n1[0] + dv * n1[1]) / c1
        cands = [tau + kk * (1.0 / f_meas) for kk in range(-3, 4)]
        tau_u[k] = min(cands, key=lambda x: abs(x - pred))
    c2, n2, res = fit_cn(list(zip(tau_u, pairs["DU"], pairs["DV"],
                                  pairs["W"])))
    return c2, n2, float(np.sqrt(np.mean(res ** 2)) * 1000.0), tau_u


def bootstrap_pair(tau_u, pairs, n_rep, seed):
    """对级 bootstrap：与 eval_tracks.evaluate 逐行一致（同种子同次数）。"""
    unwrapped = list(zip(tau_u, pairs["DU"], pairs["DV"], pairs["W"]))
    rng = np.random.default_rng(seed)
    return np.array([fit_cn([unwrapped[k] for k in
                             rng.integers(len(unwrapped),
                                          size=len(unwrapped))])[0]
                     for _ in range(n_rep)])


def _fit_with_multiplicity(tau_u, pairs, seg_cnt):
    """给定每条片段的重数 seg_cnt，对 (i,j) 以 m_i*m_j 倍权重进入 fit_cn。
    数学等价：同一行在 WLS 中重复 m 次 ⇔ 权重乘 m（fit_cn 内 sw=√w）。"""
    mult = seg_cnt[pairs["I"]] * seg_cnt[pairs["J"]]
    m = mult > 0
    if m.sum() < 6:        # 与 eval_tracks 的最少对数门槛一致
        return None
    c, _, _ = fit_cn(list(zip(tau_u[m], pairs["DU"][m], pairs["DV"][m],
                              pairs["W"][m] * mult[m])))
    return c


def bootstrap_segment(tau_u, pairs, n_seg, n_rep, seed, clus_of_seg=None):
    """片段级 cluster bootstrap：有放回抽 n_seg 条片段。
    给定 clus_of_seg（物理粒子簇编号）时改为有放回抽粒子，簇内片段共享重数。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        cnt = _draw_counts(rng, n_seg, clus_of_seg)
        c = _fit_with_multiplicity(tau_u, pairs, cnt)
        if c is not None:
            out.append(c)
    return np.array(out)


def _draw_counts(rng, n_seg, clus_of_seg=None):
    if clus_of_seg is None:
        return np.bincount(rng.integers(0, n_seg, size=n_seg), minlength=n_seg)
    n_cl = int(clus_of_seg.max()) + 1
    ccnt = np.bincount(rng.integers(0, n_cl, size=n_cl), minlength=n_cl)
    return ccnt[clus_of_seg]


def _weighted_median(vals, weights):
    """非负整数/实数权重下的加权中位数。"""
    m = weights > 0
    if not np.any(m):
        return None
    v, w = vals[m], weights[m]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(cdf, 0.5)])


def _precompute_hilbert_slopes(frags, nvec):
    """为每条片段预计算 Hilbert 解析相位斜率 s_phi 与沿波向位移斜率 s_xi（与
    diag_hovmoller_xcorr.estimate_euler_freq 严格同口径），便于联合 bootstrap
    同步重采样 f_E(k) = (s_phi + k·s_xi)/(2π) 与波数 k。"""
    from scipy.signal import hilbert

    n_u, n_v = float(nvec[0]), float(nvec[1])
    n_seg = len(frags)
    for min_n in (200, 120, 64):
        s_phi = np.full(n_seg, np.nan)
        s_xi = np.full(n_seg, np.nan)
        drifts = np.full(n_seg, np.nan)
        for idx, d in enumerate(frags):
            fr_r = d["fr_raw"]
            if len(fr_r) < min_n:
                continue
            xi_r = d["u_raw"] * n_u + d["v_raw"] * n_v
            t_r = fr_r / FPS
            drifts[idx] = float(np.polyfit(t_r, xi_r, 1)[0])
            fr, et = d["fr"], d["et"]
            if len(fr) >= max(min_n, 100):
                xi_g = np.interp(fr, fr_r, xi_r)
                phi = np.unwrap(np.angle(hilbert(et - et.mean())))
                m = max(10, int(0.1 * len(fr)))
                if len(fr) - 2 * m >= 30:
                    t_m = fr[m:-m] / FPS
                    s_phi[idx] = float(np.polyfit(t_m, phi[m:-m], 1)[0])
                    s_xi[idx] = float(np.polyfit(t_m, xi_g[m:-m], 1)[0])
        if np.isfinite(drifts).sum() >= 5:
            break
    return s_phi, s_xi, drifts


def bootstrap_segment_joint(tau_u_L, f_L, frags, nvec, pairs, n_seg, n_rep, seed,
                            clus_of_seg=None):
    """片段级（或给定 clus_of_seg 时为物理粒子级）联合 cluster bootstrap：
    同一次重采样传播波数大小与欧拉频率的统计方差。
    条件为本记录的 f_L、相位展开与 Hilbert 位移修正的投影方向。"""
    s_phi, s_xi, drifts = _precompute_hilbert_slopes(frags, nvec)
    valid_h = np.isfinite(s_phi) & np.isfinite(s_xi)
    valid_d = np.isfinite(drifts)
    rng = np.random.default_rng(seed)
    cs_out, fe_out = [], []
    for _ in range(n_rep):
        cnt = _draw_counts(rng, n_seg, clus_of_seg)
        c_L_b = _fit_with_multiplicity(tau_u_L, pairs, cnt)
        if c_L_b is None or c_L_b <= 0:
            continue
        lam_b = c_L_b / f_L
        k_b = 2.0 * np.pi / lam_b
        # Hilbert 欧拉频率同步重采样（严格线性恒等）
        f_e_b = None
        if valid_h.any():
            fe_all = (s_phi[valid_h] + k_b * s_xi[valid_h]) / (2.0 * np.pi)
            ok_band = (fe_all >= 0.5) & (fe_all <= 1.2)
            if ok_band.any():
                f_e_b = _weighted_median(fe_all[ok_band], cnt[valid_h][ok_band])
        if f_e_b is None and valid_d.any():
            u_b = _weighted_median(drifts[valid_d], cnt[valid_d])
            if u_b is not None:
                f_e_b = f_L + k_b * u_b / (2.0 * np.pi)
        if f_e_b is None:
            continue
        cs_out.append(lam_b * f_e_b)
        fe_out.append(f_e_b)
    return np.array(cs_out), np.array(fe_out)


def bootstrap_block(tau_u, pairs, blk_of_seg, n_rep, seed):
    """时间块 bootstrap：有放回抽 K 个时间块，块内全部片段共享块重数。"""
    n_blk = int(blk_of_seg.max()) + 1
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        bcnt = np.bincount(rng.integers(0, n_blk, size=n_blk),
                           minlength=n_blk)
        c = _fit_with_multiplicity(tau_u, pairs, bcnt[blk_of_seg])
        if c is not None:
            out.append(c)
    return np.array(out)


def _ci(cs):
    return (float(np.percentile(cs, 2.5)), float(np.percentile(cs, 97.5)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pkl", nargs="?", default=PKL)
    parser.add_argument("--output", default=os.path.join(OUT, "eval_c_block_bootstrap.png"))
    args = parser.parse_args()
    pkl = args.pkl
    print(f"[输入] {pkl}")
    if sidecar_path(pkl, "_ids").exists():
        tracks, ids = load_pair(pkl, "_ids")
        cs_out = build_pairs_from_tracks(tracks)
    else:
        ids = None
        cs_out = build_pairs_full(pkl)
    frags = cs_out["frags"]
    pairs = cs_out["pairs"]
    if not cs_out["ok"]:
        raise RuntimeError(f"有效片段对不足（{len(pairs['I'])} 个），无法做 bootstrap")
    f_L = cs_out["f_L"]
    eul, ref = cs_out["euler"], cs_out["ref"]
    f_E = eul["f_E"]
    n_seg = len(frags)
    P = len(pairs["I"])
    print(f"[数据] 片段 {n_seg} 条（≥30 帧）| 有效片段对 {P} 个"
          f"（窗口内位置，f_L={f_L:.4f}Hz → 欧拉 f_E={f_E:.4f}Hz, 漂移 U={eul['U_drift']:.1f} mm/s）")

    # ---- 诊断 1：每片段参与多少个对（对间相关的直接证据）----
    deg = np.bincount(np.r_[pairs["I"], pairs["J"]], minlength=n_seg)
    print(f"[相关] 每片段参与对数：中位 {np.median(deg):.0f} | "
          f"均值 {deg.mean():.0f} | max {deg.max()} | "
          f"参与≥50 个对的片段 {(deg >= 50).sum()}/{n_seg}")

    # ---- 诊断 2：片段的时间聚簇（决定是否值得做时间块变体）----
    f_med = np.array([np.median(d["fr"]) for d in frags])
    f_lo, f_hi = int(f_med.min()), int(f_med.max())
    print(f"[时间] 片段中位帧范围 [{f_lo}, {f_hi}]（跨度 "
          f"{(f_hi - f_lo) / FPS:.1f}s ≈ {(f_hi - f_lo) / (FPS / f_E):.0f} 周期）")
    edges = np.linspace(f_lo, f_hi + 1, 21)
    cnt_t, _ = np.histogram(f_med, bins=edges)
    for k in range(20):
        bar = "#" * int(60 * cnt_t[k] / max(cnt_t.max(), 1))
        print(f"       {edges[k]:7.0f}-{edges[k + 1]:7.0f} | {cnt_t[k]:4d} {bar}")

    # ---- 点估计（欧拉相速 c_E = λ·f_E）----
    c2 = cs_out["c_E"]
    n2 = cs_out["n"]
    res_ms = cs_out["res_rms_E_ms"]
    tau_u = cs_out["tau_u_E"]
    print(f"[拟合] 欧拉相速 c_E = {c2:.0f} mm/s（λ={cs_out['lam']:.0f}mm；"
          f"三阶Stokes {ref['c_stokes']:.0f} 偏 {(c2 - ref['c_stokes']) / ref['c_stokes']:+.2%}，"
          f"线性深水 {ref['c_lin']:.0f} 偏 {(c2 - ref['c_lin']) / ref['c_lin']:+.2%}；"
          f"拉格朗日 c_L={cs_out['c_L']:.0f}）| 方向 "
          f"({n2[0]:.3f},{n2[1]:.3f}) | 时滞残差 RMS {res_ms:.1f} ms")

    # ---- 三种 bootstrap + 联合 f_E 片段级 bootstrap（完整统计不确定度，系统误差另计）----
    cs_pair = bootstrap_pair(tau_u, pairs, N_BOOT_PAIR, SEED_PAIR)
    cs_seg = bootstrap_segment(tau_u, pairs, n_seg, N_BOOT_SEG, SEED_SEG)
    cs_joint, fe_joint = bootstrap_segment_joint(
        cs_out["tau_u_L"], f_L, frags, n2, pairs, n_seg, N_BOOT_SEG, SEED_SEG
    )
    # 物理粒子级：跳切把同一粒子切成多段，片段级重采样会伪重复→CI 偏窄
    clus = clusters_from_ids(ids, cs_out["src_idx"]) if ids is not None else None
    cs_part = fe_part = cs_part_joint = None
    if clus is not None:
        n_cl = int(clus.max()) + 1
        print(f"[粒子] {n_seg} 条片段归入 {n_cl} 个物理粒子簇（跳切前原始轨迹并查集），"
              f"多段簇 {(np.bincount(clus) > 1).sum()} 个")
        cs_part = bootstrap_segment(tau_u, pairs, n_seg, N_BOOT_SEG, SEED_SEG, clus)
        cs_part_joint, fe_part = bootstrap_segment_joint(
            cs_out["tau_u_L"], f_L, frags, n2, pairs, n_seg, N_BOOT_SEG, SEED_SEG, clus)
    else:
        print("[粒子] 未找到 *_ids.pkl 边车文件，仅给片段级 CI（可能偏窄）")

    period_fr = FPS / f_E
    rows = []
    cs_blk_main = None
    for mult_T in (1, 2, 4):
        blk_len = mult_T * period_fr
        blk = np.floor((f_med - f_lo) / blk_len).astype(int)
        cs_b = bootstrap_block(tau_u, pairs, blk, N_BOOT_BLK, SEED_BLK)
        lo, hi = _ci(cs_b)
        rows.append((f"轨迹中位时刻分组权重敏感性（{mult_T}T≈"
                     f"{blk_len:.0f}帧, K={int(blk.max()) + 1}）",
                     len(cs_b), float(np.median(cs_b)), lo, hi))
        if mult_T == 2:
            cs_blk_main = cs_b

    lo_p, hi_p = _ci(cs_pair)
    lo_s, hi_s = _ci(cs_seg)
    lo_j, hi_j = _ci(cs_joint) if len(cs_joint) else (lo_s, hi_s)

    # ---- 对比表 ----
    print("\n========== 欧拉相速 c_E 重采样结果（中位时刻分组仅作敏感性检查）==========")
    print(f"{'方法':<34s} | {'次数':>4s} | {'中位':>5s} | "
          f"{'P2.5':>5s} | {'P97.5':>5s} | {'宽度':>4s}")
    print("-" * 74)
    print(f"{'对级 bootstrap（原版, eval_tracks 同款）':<34s} | "
          f"{len(cs_pair):>4d} | {np.median(cs_pair):>5.0f} | "
          f"{lo_p:>5.0f} | {hi_p:>5.0f} | {hi_p - lo_p:>4.0f}")
    print(f"{'片段级 cluster bootstrap':<34s} | "
          f"{len(cs_seg):>4d} | {np.median(cs_seg):>5.0f} | "
          f"{lo_s:>5.0f} | {hi_s:>5.0f} | {hi_s - lo_s:>4.0f}")
    if len(cs_joint):
        lo_fe, hi_fe = _ci(fe_joint)
        print(f"{'片段级联合 bootstrap（含 f_E 方差）':<34s} | "
              f"{len(cs_joint):>4d} | {np.median(cs_joint):>5.0f} | "
              f"{lo_j:>5.0f} | {hi_j:>5.0f} | {hi_j - lo_j:>4.0f}")
    for name, n, med, lo, hi in rows:
        print(f"{name:<34s} | {n:>4d} | {med:>5.0f} | "
              f"{lo:>5.0f} | {hi:>5.0f} | {hi - lo:>4.0f}")
    if cs_part is not None and len(cs_part):
        lo_c, hi_c = _ci(cs_part)
        print(f"{'粒子级 cluster bootstrap':<34s} | "
              f"{len(cs_part):>4d} | {np.median(cs_part):>5.0f} | "
              f"{lo_c:>5.0f} | {hi_c:>5.0f} | {hi_c - lo_c:>4.0f}")
    if cs_part_joint is not None and len(cs_part_joint):
        lo_pj, hi_pj = _ci(cs_part_joint)
        lo_pf, hi_pf = _ci(fe_part)
        print(f"{'粒子级联合 bootstrap（含 f_E 方差）':<34s} | "
              f"{len(cs_part_joint):>4d} | {np.median(cs_part_joint):>5.0f} | "
              f"{lo_pj:>5.0f} | {hi_pj:>5.0f} | {hi_pj - lo_pj:>4.0f}")
    print("-" * 74)
    deff = ((hi_s - lo_s) / max(hi_p - lo_p, 1e-9)) ** 2
    print(f"[设计效应] 片段级/对级 CI 宽度比 "
          f"{(hi_s - lo_s) / max(hi_p - lo_p, 1e-9):.1f}× "
          f"⇒ 对级把有效样本量高估约 {deff:.0f} 倍")
    print(f"[结论] c_E 波数片段级 95% CI [{lo_s:.0f}, {hi_s:.0f}]（半宽 {(hi_s - lo_s) / 2:.1f}）；"
          f"联合(含 f_E) 95% CI [{lo_j:.0f}, {hi_j:.0f}]（半宽 {(hi_j - lo_j) / 2:.1f}，"
          f"f_E 95% CI [{lo_fe:.5f}, {hi_fe:.5f}] Hz；系统误差另计）"
          if len(cs_joint) else
          f"[结论] c_E 统计不确定度 ≈ ±{(hi_s - lo_s) / 4:.0f} mm/s"
          f"（片段级 95% CI [{lo_s:.0f}, {hi_s:.0f}]，半宽 {(hi_s - lo_s) / 2:.0f}；系统误差另计）")
    if cs_part_joint is not None and len(cs_part_joint):
        print(f"[结论-粒子级] c_E 物理粒子级联合(含 f_E) 95% CI [{lo_pj:.0f}, {hi_pj:.0f}]"
              f"（半宽 {(hi_pj - lo_pj) / 2:.1f}；f_E 95% CI [{lo_pf:.5f}, {hi_pf:.5f}] Hz；"
              f"仍未含全部片段共享同一段 20s 记录的共模误差，系统误差另计）")

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = np.concatenate([a for a in (cs_pair, cs_seg, cs_blk_main) if a is not None and len(a)])
    bins = np.linspace(plotted.min() - 5, plotted.max() + 5, 60)
    ax.hist(cs_pair, bins=bins, alpha=0.6, density=True,
            label=f"pair-level CI [{lo_p:.0f},{hi_p:.0f}]")
    ax.hist(cs_seg, bins=bins, alpha=0.6, density=True,
            label=f"segment cluster CI [{lo_s:.0f},{hi_s:.0f}]")
    if cs_blk_main is not None:
        lo_b, hi_b = _ci(cs_blk_main)
        ax.hist(cs_blk_main, bins=bins, alpha=0.45, density=True,
                label=f"median-time groups (2T), weight sensitivity [{lo_b:.0f},{hi_b:.0f}]")
    ax.axvline(c2, color="k", lw=1.5, label=f"Euler c_E={c2:.0f}")
    ax.axvline(ref["c_stokes"], color="g", ls="--", lw=1.2,
               label=f"3rd Stokes {ref['c_stokes']:.0f}")
    ax.axvline(ref["c_lin"], color="b", ls=":", lw=1.2,
               label=f"linear {ref['c_lin']:.0f}")
    ax.set_xlabel("Euler phase speed c_E (mm/s)")
    ax.set_ylabel("density")
    ax.set_title("bootstrap distributions of Euler cross-spectral c_E")
    ax.legend()
    fig.tight_layout()
    png = args.output
    os.makedirs(os.path.dirname(os.path.abspath(png)), exist_ok=True)
    fig.savefig(png, dpi=140)
    print(f"[输出] {png}")


if __name__ == "__main__":
    main()
