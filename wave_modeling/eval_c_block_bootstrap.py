"""互谱相速的重采样诊断。联合区间以本记录、f_L、展开周期及投影方向为条件。
每对权重乘两端轨迹的抽样重数之积。对级和中位时刻分组仅作敏感性对照。
不足 95% 有效的重复不报区间。留一簇重新检查近对和展开，固定原始预处理。
"""

import json
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from particle_processing.archive_pairs import load_pair, sidecar_path
from diag_hovmoller_xcorr import compute_cross_spectral, fit_arrays, unwrap_pairs  # noqa: E402
from run_real_pinn import FPS, PKL, OUT, pca_plane_coords  # noqa: E402

MIN_SEP = 300.0    # 同 eval_tracks
NEAR_SEP = 1000.0  # 同 eval_tracks

N_BOOT_PAIR = 200    # 与 eval_tracks 一致（对级，复现基线）
N_BOOT_SEG = 400     # 片段级 cluster bootstrap 次数（任务要求 300-500）
N_BOOT_BLK = 400     # 时间块变体次数
SEED_PAIR = 1        # 与 eval_tracks 一致
SEED_SEG = 20260730
SEED_BLK = 20260731


def load_tracks_with_clusters(pkl_path):
    """Keep identity and trajectory order bound, including segments later excluded."""
    if sidecar_path(pkl_path, "_ids").exists():
        raw, ids = load_pair(pkl_path, "_ids")
        return raw, clusters_from_ids(ids, np.arange(len(raw)))
    import pickle
    with open(pkl_path, "rb") as f:
        return pickle.load(f), None


def build_pairs_full(pkl_path):
    """统一复用 compute_cross_spectral（窗口内平均位置 + 欧拉参考系）。
    额外返回 cs_out["src_idx"]：每条互谱片段对应的原 3D pkl 索引（与
    load_series→MAD→_frag_series_xy 的过滤链逐步同源）。"""
    raw, clusters = load_tracks_with_clusters(pkl_path)
    return build_pairs_from_tracks(raw, cluster_ids=clusters)


def build_pairs_from_tracks(raw, *, cluster_ids=None):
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
    units = np.asarray(cluster_ids)[src] if cluster_ids is not None else None
    out = compute_cross_spectral(series, min_sep=MIN_SEP, near_sep=NEAR_SEP, cluster_ids=units)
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
    """Compatibility helper for Euler-equivalent lags."""
    _, _, c, n, res, tau = unwrap_pairs(pairs, pairs["TAU"], f_meas)
    return c, n, float(np.sqrt(np.mean(res ** 2)) * 1000), tau


def bootstrap_pair(tau_u, pairs, n_rep, seed):
    """Pair dependence makes this a diagnostic only."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        idx = rng.integers(len(tau_u), size=len(tau_u))
        try:
            c, _, _ = fit_arrays(tau_u[idx], pairs["DU"][idx], pairs["DV"][idx], pairs["W"][idx])
        except ValueError:
            continue
        out.append(c)
    return np.asarray(out)


def _fit_with_multiplicity(tau_u, pairs, seg_cnt):
    """Conditional on fixed wraps. Recheck geometry on distinct supported pairs."""
    mult = seg_cnt[pairs["I"]] * seg_cnt[pairs["J"]]
    m = mult > 0
    if m.sum() < 6:
        return None
    try:
        c, _, _ = fit_arrays(tau_u[m], pairs["DU"][m], pairs["DV"][m], pairs["W"][m] * mult[m])
    except ValueError:
        return None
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
    """Match np.median of explicitly repeated observations for integer counts."""
    vals, weights = np.asarray(vals), np.asarray(weights, dtype=float)
    if vals.ndim != 1 or vals.shape != weights.shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Expected aligned values and nonnegative finite weights")
    m = weights > 0
    if not np.any(m):
        return None
    v, w = vals[m], weights[m]
    order = np.argsort(v)
    v, w = v[order], w[order]
    counts = np.cumsum(w)
    half = counts[-1] / 2
    lo = np.searchsorted(counts, half, side="left")
    hi = np.searchsorted(counts, half, side="right")
    return (float(v[lo]) + float(v[hi])) / 2


def _precompute_hilbert_slopes(frags, nvec):
    """为每条片段预计算 Hilbert 解析相位斜率 s_phi 与沿波向位移斜率 s_xi（与
    diag_hovmoller_xcorr.estimate_euler_freq 严格同口径），便于联合 bootstrap
    同步重采样 f_E(k) = (s_phi + k·s_xi)/(2π) 与波数 k。"""
    if frags and "harmonic_velocity" in frags[0]:
        # Harmonic fits use a joint orbit/drift fit and Doppler only. Leave
        # Hilbert slots empty to use exactly that model in both resamplers.
        drift = np.array([d["harmonic_velocity"] @ nvec for d in frags])
        return np.full(len(frags), np.nan), np.full(len(frags), np.nan), drift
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
    条件为本记录的 f_L、相位展开与轨道漂移或旧版 Hilbert 位移修正的投影方向。"""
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
        if f_e_b is None or not np.isfinite(f_e_b) or f_e_b <= 0:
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


def interval_summary(samples, requested):
    """A conservative reporting rule, not a guarantee of coverage."""
    values = np.asarray(samples)
    values = values[np.isfinite(values) & (values > 0)]
    if not 0 < requested or len(values) > requested:
        raise ValueError("Invalid bootstrap counts")
    rate = len(values) / requested
    available = rate >= 0.95 and len(values) >= 100
    lo, hi = map(float, np.percentile(values, [2.5, 97.5])) if available else (None, None)
    return dict(boot_valid=len(values), boot_requested=requested, boot_success_rate=rate,
                ci_available=available, ci_lo=lo, ci_hi=hi)


def leave_one_cluster_out(result, clusters):
    """Delete each cluster, refit phase wraps and recompute Euler correction.
    Hold PCA, preprocessing and f_L fixed, as for the joint bootstrap.
    """
    pairs = result["pairs"]
    f = result["f_L"]
    labels = np.unique(clusters)
    # Projection and slope are linear. Reuse the full-record duration tier
    # and project both horizontal slopes onto each refitted direction.
    phi, sx, dx = _precompute_hilbert_slopes(result["frags"], (1, 0))
    _, sy, dy = _precompute_hilbert_slopes(result["frags"], (0, 1))
    values = []
    for label in labels:
        keep = clusters != label
        mask = keep[pairs["I"]] & keep[pairs["J"]]
        p = {key: pairs[key][mask] for key in ("SEP", "DU", "DV", "W", "TAU_L")}
        try:
            _, _, c, n, _, _ = unwrap_pairs(p, p["TAU_L"], f)
        except ValueError:
            continue
        freq = phi / (2 * np.pi) + (sx * n[0] + sy * n[1]) * f / c
        valid = keep & (freq >= 0.5) & (freq <= 1.2)
        if valid.any():
            fe = np.median(freq[valid])
        else:
            drift = dx * n[0] + dy * n[1]
            valid = keep & np.isfinite(drift)
            if not valid.any():
                continue
            fe = f + np.median(drift[valid]) * f / c
        if np.isfinite(fe) and fe > 0:
            values.append(float(c * fe / f))
    return dict(loco_valid=len(values), loco_requested=len(labels),
                loco_min=min(values, default=None), loco_max=max(values, default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pkl", nargs="?", default=PKL)
    parser.add_argument("--output", default=os.path.join(OUT, "eval_c_block_bootstrap.png"))
    args = parser.parse_args()
    pkl = args.pkl
    print(f"[输入] {pkl}")
    if sidecar_path(pkl, "_ids").exists():
        tracks, ids = load_pair(pkl, "_ids")
        cs_out = build_pairs_from_tracks(tracks, cluster_ids=clusters_from_ids(ids, np.arange(len(tracks))))
    else:
        ids = None
        cs_out = build_pairs_full(pkl)
    frags = cs_out["frags"]
    pairs = cs_out["pairs"]
    if "slowness_check" in cs_out:
        print("[slowness]", cs_out["slowness_unit"], json.dumps(cs_out["slowness_check"], allow_nan=False))
    if not cs_out["ok"]:
        print("无法辨识相速", cs_out.get("reason", cs_out["status"]))
        return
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
    rows = [
        ("pair sensitivity", cs_pair, N_BOOT_PAIR),
        ("segment", cs_seg, N_BOOT_SEG),
        ("segment joint", cs_joint, N_BOOT_SEG),
    ]
    if cs_part is not None:
        rows.extend([("particle", cs_part, N_BOOT_SEG),
                     ("particle joint", cs_part_joint, N_BOOT_SEG)])
    for mult_T in (1, 2, 4):
        blk = np.floor((f_med - f_lo) / (mult_T * period_fr)).astype(int)
        cs_b = bootstrap_block(tau_u, pairs, blk, N_BOOT_BLK, SEED_BLK)
        rows.append((f"median-time sensitivity {mult_T}T", cs_b, N_BOOT_BLK))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, samples, requested in rows:
        stats = interval_summary(samples, requested)
        label = f"{name} {stats['boot_valid']}/{requested}"
        if stats["ci_available"]:
            label += f" [{stats['ci_lo']:.1f}, {stats['ci_hi']:.1f}]"
        else:
            label += " (interval unavailable)"
        print(label)
        if name in ("segment joint", "particle joint") and stats["ci_available"]:
            fe = fe_joint if name == "segment joint" else fe_part
            print("f_E (Hz)", np.percentile(fe, [2.5, 97.5]))
        if name == "particle joint":
            stats.update(leave_one_cluster_out(cs_out, clus))
            print("[particle_joint]", json.dumps(stats, allow_nan=False))
        if name in ("pair sensitivity", "segment joint", "particle joint", "median-time sensitivity 2T"):
            if len(samples):
                ax.hist(samples, bins=36, alpha=0.45, density=True, label=label)
            else:
                ax.plot([], [], label=label)
    print("条件区间固定本记录、f_L、展开周期和投影方向。仅展示有效重采样的分布。")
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
