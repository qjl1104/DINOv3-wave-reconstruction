"""Estimate and hold out a 1.5 Hz water-wave field for the November SUSTech run.

Fit the reference plane, operating intervals and coherent propagation mode
using training observations only. Connected sets of fragments reusing either
camera's 2D ID go into the same split. Fit the repository Fourier PINN in
original physical units with fixed, independently estimated phase speed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.spatial import Delaunay, QhullError

ROOT = Path("D:/Research/data/SUSTech_20mm_reconstruction_20261119")
FPS = 50.0
F_SET = 1.5
XYZ = ["x_mm", "y_mm", "z_mm"]


def group_split(df):
    """Duration-stratified systematic 20% holdout, independent of elevations."""
    parent = {}

    def find(s):
        parent.setdefault(s, s)
        if parent[s] != s:
            parent[s] = find(parent[s])
        return parent[s]

    for l, r in df[["left_track_id", "right_track_id"]].drop_duplicates().to_numpy():
        parent[find(("r", int(r)))] = find(("l", int(l)))
    groups = df.left_track_id.map(lambda k: find(("l", int(k)))[1]).astype(int)
    counts = groups.value_counts().rename_axis("group").rename("points").reset_index()
    ordered = counts.sort_values(
        ["points", "group"], ascending=[False, True]
    ).group.to_numpy()
    return groups, ordered[1::5]


def plane(xyz):
    center = xyz.mean(axis=0)
    if len(xyz) < 3 or np.linalg.matrix_rank(xyz-center) < 2:
        raise UnresolvedPropagation("unresolved_plane", "Observations cannot span the reference plane")
    _, _, V = np.linalg.svd(xyz - center, full_matrices=False)
    normal = V[-1]
    if np.dot(normal, -center) < 0:
        normal = -normal
    u = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    if np.linalg.norm(u) < 1.e-8:
        raise UnresolvedPropagation("unresolved_plane", "Camera X does not define an in-plane axis")
    u /= np.linalg.norm(u)
    return center, np.array([u, np.cross(normal, u), normal])


def local_harmonics(train, freq, frame_first, frame_last, width=150, stride=25):
    """Linear drift and harmonic on observed rows, no fill of missing points."""
    records = []
    series = [
        (
            sid,
            g.sample_group.iloc[0],
            g.frame.to_numpy(),
            g.t.to_numpy(),
            g[["u", "v"]].to_numpy(),
            g.eta.to_numpy(),
        )
        for sid, g in train.groupby("segment_id")
    ]
    for start in range(int(frame_first), int(frame_last) - width + 2, stride):
        midpoint = start + (width - 1) / 2
        for sid, group, frames, t, uv, eta in series:
            a, b = np.searchsorted(frames, [start, start + width])
            if b - a < 0.8 * width:
                continue
            time = t[a:b]
            phase = 2 * np.pi * freq * time
            X = np.column_stack(
                [np.ones(len(time)), time - time.mean(), np.cos(phase), np.sin(phase)]
            )
            coef = np.linalg.lstsq(X, eta[a:b], rcond=None)[0]
            records.append(
                (
                    midpoint,
                    sid,
                    group,
                    *uv[a:b].mean(0),
                    np.hypot(*coef[2:]),
                    np.arctan2(-coef[3], coef[2]),
                )
            )
    return pd.DataFrame(
        records,
        columns=[
            "center_frame",
            "segment_id",
            "group",
            "u",
            "v",
            "amplitude_mm",
            "phase_rad",
        ],
    )


class UnresolvedPropagation(ValueError):
    """Expected insufficiency of the observations, distinct from corrupt inputs."""
    def __init__(self, status, reason, **diagnostics):
        super().__init__(reason)
        self.status = status
        self.diagnostics = diagnostics


# Same singular-value ratio as the SJTU two-dimensional phase-gradient check.
MAX_SPATIAL_CONDITION = 30.


def _simultaneous(events):
    # Synthetic callers may provide one row per station and no ID column.
    return [g for _, g in events.groupby("center_frame")
            if (g["group"].nunique() if "group" in g else len(g)) >= 3]


def spatial_geometry(events):
    """Remove the free phase origin per window before testing the 2D aperture."""
    groups = _simultaneous(events)
    if len(groups) < 2:
        raise UnresolvedPropagation("insufficient_windows", "Too few simultaneous training groups",
                                    usable_windows=len(groups), required_windows=2)
    blocks = []
    for g in groups:
        # Multiple fragments from one linked identity do not add directions.
        xy = (g.groupby("group")[["u", "v"]].mean() if "group" in g else g[["u", "v"]]).to_numpy()
        blocks.append((xy-xy.mean(axis=0))/np.sqrt(len(xy)))
    design = np.vstack(blocks)
    if not np.isfinite(design).all():
        raise ValueError("Non-finite spatial coordinates")
    sv = np.linalg.svd(design, compute_uv=False)
    rank = int(np.linalg.matrix_rank(design))
    condition = float(sv[0]/sv[1]) if rank == 2 else None
    result = dict(rank=rank, condition=condition, limit=MAX_SPATIAL_CONDITION,
                  usable_windows=len(groups), station_windows=len(design))
    if rank < 2 or condition > MAX_SPATIAL_CONDITION:
        raise UnresolvedPropagation("unresolved_geometry", "Unresolved two-dimensional spatial geometry",
                                    **result)
    return result


def check_deletions(events):
    """Check every group actually used in the phase fit, including its removal."""
    report = spatial_geometry(events)
    ids = np.unique(np.concatenate([g["group"].to_numpy() for g in _simultaneous(events)]))
    if len(ids) < 5:
        raise UnresolvedPropagation("insufficient_groups", "Need five independent contributing groups",
                                    contributing_groups=len(ids))
    conditions = {}
    for held in ids:
        try:
            sub = spatial_geometry(events[events.group != held])
        except UnresolvedPropagation as exc:
            exc.diagnostics["omitted_group"] = int(held)
            raise
        conditions[int(held)] = sub["condition"]
    report.update(contributing_groups=len(ids), worst_deletion_condition=max(conditions.values()))
    return report, conditions


def phase_speed_mm_s(k, frequency):
    norm = np.linalg.norm(k)
    if not np.isfinite(norm) or norm <= 1.e-10:
        raise UnresolvedPropagation("unresolved_gradient", "No finite nonzero phase gradient")
    return float(2*np.pi*frequency/norm)


def intervals(windows):
    env = (
        windows.groupby("center_frame")
        .amplitude_mm.agg(["median", "count"])
        .reset_index()
    )
    if "group" in windows:
        counts = windows.groupby("center_frame")["group"].nunique()
        env["count"] = env.center_frame.map(counts)
    use = env[env["count"] >= 3]
    if use.empty:
        raise UnresolvedPropagation("insufficient_windows", "No window with three simultaneous groups",
                                    usable_windows=0, total_windows=len(env),
                                    max_groups=int(env["count"].max()) if len(env) else 0)
    reference = float(np.percentile(use["median"], 75))
    if not np.isfinite(reference) or reference < 1.0:
        raise UnresolvedPropagation("unresolved_amplitude", "Insufficient training harmonic amplitude.")
    plateau = use[use["median"] >= 0.85 * reference].center_frame.to_numpy()
    chunks = np.split(plateau, np.flatnonzero(np.diff(plateau) > 25) + 1)
    stable = max(chunks, key=len)
    quiet = use[
        (use.center_frame < stable[0]) & (use["median"] <= 0.15 * reference)
    ].center_frame
    if quiet.empty or len(stable) < 5:
        raise UnresolvedPropagation("insufficient_windows", "Insufficient quiet/active windows",
                                    quiet_windows=len(quiet), plateau_windows=len(stable))
    return (
        env,
        int(np.floor(quiet.max())),
        (int(np.ceil(stable[0])), int(np.floor(stable[-1]))),
        reference,
    )


def spatial_fit(events, initial=None):
    spatial_geometry(events)
    groups = _simultaneous(events)
    uv = [g[["u", "v"]].to_numpy() for g in groups]
    phase = [g.phase_rad.to_numpy() for g in groups]

    def coherence(k):
        return np.mean(
            [
                abs(np.mean(np.exp(1j * (theta + xy @ k))))
                for xy, theta in zip(uv, phase)
            ]
        )

    if initial is None:
        # A grid spanning both directions and broad wavelength alternatives.
        angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        rad = 2 * np.pi / np.geomspace(150, 5000, 32)
        seeds = np.vstack(
            [
                np.zeros((1, 2)),
                np.column_stack([np.cos(angles), np.sin(angles)]).repeat(
                    len(rad), axis=0
                )
                * np.tile(rad, len(angles))[:, None],
            ]
        )
        scores = np.mean(
            [
                np.abs(np.exp(1j * (theta[:, None] + xy @ seeds.T)).mean(axis=0))
                for xy, theta in zip(uv, phase)
            ],
            axis=0,
        )
        initial = seeds[np.argmax(scores)]
    result = minimize(
        lambda k: -coherence(k),
        initial,
        method="Nelder-Mead",
        # Absolute steps keep both axes active even for cardinal directions.
        options=dict(xatol=1.0e-8, fatol=1.0e-9, maxiter=200,
                     initial_simplex=np.vstack((initial, initial + np.eye(2) * 0.00025))),
    )
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"Spatial phase optimization failed: {result.message}")
    return result.x, float(-result.fun)


def mode_refine(train, stable, k):
    rows = train[train.frame.between(*stable)].iloc[::3]
    t = rows.t.to_numpy()
    tmid = t.mean()
    uv = rows[["u", "v"]].to_numpy()
    eta = rows.eta.to_numpy()

    def design(freq):
        ph = 2 * np.pi * freq * (t - tmid) - uv @ k
        return np.column_stack([np.ones_like(ph), np.cos(ph), np.sin(ph)])

    search = np.linspace(1.28, 1.72, 111)
    costs = []
    for f in search:
        X = design(f)
        beta = np.linalg.lstsq(X, eta, rcond=None)[0]
        costs.append(np.mean((X @ beta - eta) ** 2))
    f = search[np.argmin(costs)]
    beta = np.linalg.lstsq(design(f), eta, rcond=None)[0]

    def resid(q):
        kx, ky, f, b, c, s = q
        ph = 2 * np.pi * f * (t - tmid) - uv @ [kx, ky]
        return b + c * np.cos(ph) + s * np.sin(ph) - eta

    q = least_squares(
        resid,
        np.r_[k, f, beta],
        loss="soft_l1",
        f_scale=2.0,
        x_scale="jac",
        bounds=(
            [-0.05, -0.05, 1.24, -np.inf, -np.inf, -np.inf],
            [0.05, 0.05, 1.76, np.inf, np.inf, np.inf],
        ),
    )
    if not q.success or not np.isfinite(q.x).all():
        raise RuntimeError(f"Mode refinement failed: {q.message}")
    return q.x[:2], float(q.x[2])


def empirical_coefficients(train, k, f, ffirst, flast):
    # Local variable wave amplitude/phase at each time; coordinate dependence
    # is fixed by the training-only spatial gradient. All windows are retrospective.
    records = []
    for center in range(ffirst, flast + 25, 25):
        part = train[(train.frame - center).abs() <= 50]
        if len(part) < 60:
            continue
        phase = 2 * np.pi * f * part.t.to_numpy() - part[["u", "v"]].to_numpy() @ k
        X = np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])
        coef = np.linalg.lstsq(X, part.eta.to_numpy(), rcond=None)[0]
        records.append((center, *coef))
    return np.asarray(records)


def harmonic_predict(uv, t, frames, k, f, coeff):
    q = [np.interp(frames, coeff[:, 0], coeff[:, j]) for j in (1, 2, 3)]
    phi = 2 * np.pi * f * t - uv @ k
    return q[0] + q[1] * np.cos(phi) + q[2] * np.sin(phi)


def coverage_flag(train, test):
    mask = np.zeros(len(test), dtype=bool)
    tests = test.groupby("frame").indices
    for frame, tr in train.groupby("frame"):
        ix = tests.get(frame)
        if ix is None or len(tr) < 3:
            continue
        try:
            mask[ix] = (
                Delaunay(tr[["u", "v"]].to_numpy()).find_simplex(
                    test.iloc[ix][["u", "v"]].to_numpy()
                )
                >= 0
            )
        except QhullError:
            pass
    return mask


def metric(truth, pred):
    truth, pred = np.asarray(truth), np.asarray(pred)
    if len(truth) == 0:
        return {"n": 0}
    err = pred - truth
    return {
        "n": len(truth),
        "rmse_mm": float(np.sqrt(np.mean(err**2))),
        "mae_mm": float(np.mean(abs(err))),
        "r2": (
            float(1 - np.sum(err**2) / np.sum((truth - truth.mean()) ** 2))
            if np.std(truth) > 0
            else None
        ),
    }


def fit_pinn(train, k, f, c, epochs, output):
    import torch
    if __package__:
        from .pinn_v2 import PINNWaveV2, train_pinn
    else:
        from pinn_v2 import PINNWaveV2, train_pinn

    direction = k / np.linalg.norm(k)
    rotation = np.array([direction, [-direction[1], direction[0]]])
    xyz = np.column_stack([train[["u", "v"]].to_numpy() @ rotation.T, train.t])
    bounds = {
        key: (float(xyz[:, i].min()), float(xyz[:, i].max()))
        for i, key in enumerate("xyt")
    }
    train_sel = train.frame.to_numpy() % 3 == 0
    input_tensor = torch.tensor(xyz[train_sel], dtype=torch.float32)
    target = torch.tensor(train.eta.to_numpy()[train_sel, None], dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(17)
    model = PINNWaveV2(
        bounds,
        hidden_layers=2,
        hidden_units=48,
        num_freqs=32,
        sigmas=(0.33, 0.23, 1.25),
        learn_B=True,
        c_init=c,
        learn_c=False,
    )
    # One Fourier feature starts at the independently fitted training carrier;
    # the other columns are free to represent the build-up, decay, and residuals.
    spatial_span = bounds["x"][1] - bounds["x"][0]
    time_span = bounds["t"][1] - bounds["t"][0]
    carrier = [-np.linalg.norm(k) * spatial_span / (4 * np.pi), 0.0, f * time_span / 2]
    with torch.no_grad():
        model.ff.B[:, 0] = torch.tensor(carrier)
    train_pinn(
        model,
        input_tensor,
        target,
        bounds,
        epochs=epochs,
        lambda_phys=0.35,
        n_colloc=256,
        log_every=max(1, epochs // 4),
        device=device,
        seed=17,
    )
    torch.save(
        {
            "state": model.cpu().state_dict(),
            "bounds": bounds,
            "rotation": rotation.tolist(),
            "architecture": {
                "hidden_layers": 2,
                "hidden_units": 48,
                "num_freqs": 32,
                "sigmas": [0.33, 0.23, 1.25],
            },
            "phase_speed_mm_s": c,
            "learn_c": False,
            "carrier_hz": f,
        },
        output / "sustech_pinn.pt",
    )
    model.to(device).eval()

    @torch.no_grad()
    def predict(uv, t):
        inp = np.column_stack([uv @ rotation.T, t])
        return np.concatenate(
            [
                model.predict(torch.tensor(rows, dtype=torch.float32, device=device))
                .cpu()
                .numpy()
                .ravel()
                for rows in np.array_split(inp, max(1, int(np.ceil(len(inp) / 4096))))
            ]
        )

    return predict


def save_field(train, first, last, stable, predict, output):
    """Export only interpolation cells inside the same-frame training hull."""
    uv = train[["u", "v"]].to_numpy()
    u = np.linspace(uv[:, 0].min(), uv[:, 0].max(), 65)
    v = np.linspace(uv[:, 1].min(), uv[:, 1].max(), 53)
    U, V = np.meshgrid(u, v)
    query = np.c_[U.ravel(), V.ravel()]
    frames = np.arange(first, last + 1, 5, dtype=int)
    values = np.full((len(frames), len(v), len(u)), np.nan, np.float32)
    masks = np.zeros(values.shape, dtype=bool)
    tr_by_frame = train.groupby("frame")
    for i, frame in enumerate(frames):
        if frame not in tr_by_frame.groups:
            continue
        coords = tr_by_frame.get_group(frame)[["u", "v"]].to_numpy()
        if len(coords) < 3:
            continue
        try:
            keep = Delaunay(coords).find_simplex(query) >= 0
        except QhullError:
            continue
        masks[i] = keep.reshape(U.shape)
        if keep.any():
            values[i].ravel()[keep] = predict(
                query[keep], np.full(keep.sum(), (frame - first) / FPS)
            )
    np.savez_compressed(
        output / "supported_surface.npz",
        frames=frames,
        u_mm=u,
        v_mm=v,
        eta_mm=values,
        within_training_hull=masks,
        t_seconds=(frames - first) / FPS,
    )


def surface_plot(points, result, output):
    """Plot three measured-footprint snapshots and the true simultaneous observations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.colors import Normalize

    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update(
        {"font.family": ["Microsoft YaHei"], "axes.unicode_minus": False}
    )
    hold = set(result["holdout_segment_ids"])
    norm = Normalize(-12, 12)
    cmap = "RdBu_r"
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 5.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.073, right=0.91, top=0.80, bottom=0.22, wspace=0.09)
    fig.text(
        0.065,
        0.939,
        "稳态波面在实测覆盖区内的传播",
        fontsize=19,
        color="#19303a",
        weight="bold",
    )
    fig.text(
        0.065,
        0.882,
        "同一坐标和色标下的三个时刻。底色为 PINN 插值，符号颜色来自同帧实测法向位移。",
        fontsize=10.5,
        color="#42565e",
    )
    with np.load(output / "supported_surface.npz") as field:
        frames = field["frames"]
        target = np.mean(result["steady_frames"])
        delta = FPS / result["frequency_fitted_hz"] / 3
        chosen = [int(np.argmin(abs(frames - (target + j * delta)))) for j in range(3)]
        xy = []
        selections = []
        for idx in chosen:
            frame = int(frames[idx])
            sample = points[points.frame == frame]
            xy.append(sample[["u", "v"]].to_numpy())
            selections.append(sample)
        xy = np.vstack(xy)
        bounds = np.column_stack((xy.min(0), xy.max(0)))
        radius = max(bounds[:, 1] - bounds[:, 0]) / 2 + 32
        mid = bounds.mean(axis=1)
        for ax, idx, sample in zip(axs, chosen, selections):
            image = ax.pcolormesh(
                field["u_mm"],
                field["v_mm"],
                field["eta_mm"][idx],
                norm=norm,
                cmap=cmap,
                shading="nearest",
                rasterized=True,
            )
            for held, marker in ((False, "o"), (True, "D")):
                p = sample[sample.segment_id.isin(hold) == held]
                ax.scatter(
                    p.u,
                    p.v,
                    c=p.eta,
                    cmap=cmap,
                    norm=norm,
                    s=36 if held else 21,
                    marker=marker,
                    linewidth=0.85,
                    edgecolor="#202b31",
                    zorder=3,
                )
            ax.set_aspect("equal")
            ax.set_xlim(mid[0] - radius, mid[0] + radius)
            ax.set_ylim(mid[1] - radius, mid[1] + radius)
            ax.set_title(
                f'第 {frames[idx]} 帧  ·  {field["t_seconds"][idx]:.2f} s',
                size=11.5,
                pad=8,
            )
            ax.set_xlabel("u（mm）")
            ax.set_facecolor("#f6f7f7")
            ax.spines[["top", "right"]].set_visible(False)
        axs[0].set_ylabel("v（mm）")
        wave_direction = np.asarray(result["k_uv_rad_per_mm"])
        wave_direction = wave_direction / np.linalg.norm(wave_direction)
        head = np.array([0.82, 0.89])
        axs[0].annotate(
            "",
            xy=head + 0.17 * wave_direction,
            xytext=head,
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": "#244850"},
        )
        axs[0].text(*head, "传播方向", transform=axs[0].transAxes, ha="center",
                    va="bottom", fontsize=9, color="#244850")
        cbax = fig.add_axes([0.924, 0.295, 0.013, 0.42])
        fig.colorbar(image, cax=cbax, label="法向位移（mm）")
    handles = [
        Line2D(
            [],
            [],
            marker=m,
            color="none",
            markerfacecolor="white",
            markeredgecolor="#24333b",
            label=l,
        )
        for m, l in [("o", "训练轨迹实测点"), ("D", "留出轨迹实测点")]
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.065, 0.075),
        ncol=2,
        fontsize=10,
    )
    fig.text(
        0.065,
        0.038,
        "红色为波峰，蓝色为波谷。仅在当帧训练点凸包内显示波面，灰色区域留空。时间从首个共同帧起算。",
        fontsize=9.5,
        color="#526069",
    )
    fig.savefig(output / "稳态波面.png", dpi=180)
    plt.close(fig)


def summarize_plot(result, windows, test, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 6.5), constrained_layout=True)
    first = result["frame_range"][0]
    for _, part in windows.groupby("segment_id"):
        ax.plot(
            (part.center_frame - first) / FPS,
            part.amplitude_mm,
            lw=0.55,
            color="#7497a1",
            alpha=0.38,
        )
    med = windows.groupby("center_frame").amplitude_mm.median()
    ax.plot(
        (med.index - first) / FPS,
        med,
        color="#006f77",
        lw=2,
        label="训练轨迹振幅中位数",
    )
    a, b = result["steady_frames"]
    ax.axvspan(
        (a - first) / FPS,
        (b - first) / FPS,
        color="#c6dcca",
        alpha=0.3,
        label="振幅平台期",
    )
    ax.axhline(11, color="#915327", ls="--", lw=1, label="造波设定振幅 11 mm")
    ax.set(ylabel="1.5 Hz 振幅（mm）", xlabel="距首个共同帧时间（s）")
    ax.legend(frameon=False, loc="lower center", ncol=3, fontsize=9)
    held = test[test.frame.between(a, b)]
    sid = held.segment_id.value_counts().index[0]
    seg = held[held.segment_id == sid].sort_values("frame")
    middle = seg.t.median()
    seg = seg[(seg.t - middle).abs() < 2.3]
    bx.plot(
        seg.t, seg.eta, ".", ms=3, color="#202f36", label=f"留出轨迹 {sid} 的三维观测"
    )
    bx.plot(
        seg.t,
        seg.harmonic_mm,
        color="#c56b2a",
        lw=1.65,
        ls="--",
        label="含振幅变化的行波拟合",
    )
    if "pinn_mm" in seg:
        bx.plot(seg.t, seg.pinn_mm, color="#007681", lw=1.65, label="PINN 同时段插值")
    bx.set(ylabel="水面法向位移（mm）", xlabel="距首个共同帧时间（s）")
    bx.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        fontsize=9,
        bbox_to_anchor=(0.5, 1.18),
    )
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(output / "field_holdout.png", dpi=180)
    plt.close(fig)


def fit_field(raw, output, epochs):
    try:
        return _fit_field(raw, output, epochs)
    except UnresolvedPropagation as exc:
        result = dict(status=exc.status, reason=str(exc), diagnostics=exc.diagnostics,
                      points_sha256=hashlib.sha256(raw).hexdigest(), propagation_supported=False,
                      phase_speed_mm_s=None, heading_deg_from_u_toward_v=None, pinn_epochs=0,
                      inversion_allowed=False, holdout_scores={})
        print(json.dumps(result, allow_nan=False), flush=True)
        return result


def _fit_field(raw, output, epochs):
    if not raw.strip():
        raise UnresolvedPropagation("insufficient_windows", "No stereo observations", usable_windows=0)
    df = pd.read_csv(io.BytesIO(raw))
    if df.empty:
        raise UnresolvedPropagation("insufficient_windows", "No stereo observations", usable_windows=0)
    ids = ["segment_id", "frame", "left_track_id", "right_track_id"]
    if (not set(ids+XYZ).issubset(df) or not np.isfinite(df[ids+XYZ].to_numpy(dtype=float)).all()
            or not np.equal(df[ids], np.floor(df[ids])).all().all()
            or df.duplicated(["segment_id", "frame"]).any()):
        raise ValueError("Expected one finite stereo observation per segment and frame, with integer IDs")
    df = df.sort_values(["segment_id", "frame"]).reset_index(drop=True)
    first, last = int(df.frame.min()), int(df.frame.max())
    df["sample_group"], hold = group_split(df)
    if df.groupby("segment_id").sample_group.nunique().gt(1).any():
        raise ValueError("A segment cannot straddle independent stereo groups")
    is_train = ~df.sample_group.isin(hold)
    df["t"] = (df.frame - first) / FPS
    xyz = df[XYZ].to_numpy()
    if df.loc[is_train, "sample_group"].nunique() < 3:
        raise UnresolvedPropagation("insufficient_groups", "Need at least three independent training groups")
    center, basis = plane(xyz[is_train])
    df[["u", "v", "eta"]] = (xyz - center) @ basis.T
    prelim = local_harmonics(df[is_train], F_SET, first, last)
    _, quiet, _, _ = intervals(prelim)
    quiet_points = (
        df[is_train & (df.frame <= quiet)]
        .groupby("segment_id")[XYZ]
        .median()
        .to_numpy()
    )
    if df.loc[is_train & (df.frame <= quiet), "sample_group"].nunique() < 4:
        raise UnresolvedPropagation("unresolved_plane", "Insufficient independent quiet-water points")
    center, basis = plane(quiet_points)
    df[["u", "v", "eta"]] = (xyz - center) @ basis.T
    train, test = df[is_train].copy(), df[~is_train].copy()
    windows = local_harmonics(train, F_SET, first, last)
    envelope, quiet, stable, ref = intervals(windows)
    envelope.to_csv(output / "training_amplitude_envelope.csv", index=False)
    events = local_harmonics(train, F_SET, *stable, width=100, stride=100)
    k0, _ = spatial_fit(events)
    k, f = mode_refine(train, stable, k0)
    c = phase_speed_mm_s(k, f)
    events = local_harmonics(train, f, *stable, width=100, stride=100)
    geometry, deletions = check_deletions(events)
    kphase, coh = spatial_fit(events)
    phase_speed_mm_s(kphase, f)
    splits = []
    for held in deletions:
        local, s = spatial_fit(events[events.group != held])
        splits.append(
            (
                int(held),
                phase_speed_mm_s(local, f),
                float(np.degrees(np.arctan2(local[1], local[0]))),
                float(s),
            )
        )
    jack = np.asarray(splits)
    heading = np.degrees(np.arctan2(k[1], k[0]))
    jack_angle = (jack[:, 2] - heading + 180) % 360 - 180
    support = (
        coh >= 0.86
        and len(splits) >= 5
        and np.max(np.abs(jack[:, 1] / c - 1)) <= 0.2
        and np.max(np.abs(jack_angle)) <= 18
    )
    print(
        f"Steady frames {stable}. f {f:.4f} Hz, c {c:.1f} mm/s, coherence {coh:.3f}, "
        f"jackknife speed {jack[:,1].min():.1f}..{jack[:,1].max():.1f}, heading {heading:.1f}, support={support}",
        flush=True,
    )
    if not support:
        raise UnresolvedPropagation("unstable_phase", "Coherence or group-deletion stability failed",
                                    geometry=geometry, coherence=float(coh))
    uv = test[["u", "v"]].to_numpy()
    tt = test.t.to_numpy()
    coeff = empirical_coefficients(train, k, f, first, last)
    test["harmonic_mm"] = harmonic_predict(uv, tt, test.frame.to_numpy(), k, f, coeff)
    test["in_train_hull"] = coverage_flag(train, test)
    test["phase"] = np.select(
        [test.frame <= quiet, test.frame < stable[0], test.frame <= stable[1]],
        ["quiet", "build_up", "steady"],
        default="decay",
    )
    predictions = ["harmonic_mm"]
    if support and epochs > 0:
        pred = fit_pinn(train, k, f, c, epochs, output)
        test["pinn_mm"] = pred(uv, tt)
        predictions.append("pinn_mm")
    scores = {}
    for name in predictions:
        scores[name] = {
            label: metric(p.eta, p[name])
            for label, p in [
                ("all", test),
                ("in_hull", test[test.in_train_hull]),
                ("outside_hull", test[~test.in_train_hull]),
                *list(test.groupby("phase")),
            ]
        }
    result = {
        "status": "ok",
        "spatial_geometry": geometry,
        "inversion_allowed": False,
        "frame_range": [first, last],
        "fps": FPS,
        "time_zero": f"first input frame {first}",
        "points_sha256": hashlib.sha256(raw).hexdigest(),
        "quiet_end_frame": quiet,
        "steady_frames": list(stable),
        "steady_rule": "central 150-frame harmonic windows at 0.5 s spacing: longest run >=85% of training window medians' upper quartile; quiet <=15% before it",
        "training_amplitude_reference_mm": ref,
        "frequency_set_hz": F_SET,
        "height_set_mm": 22.0,
        "amplitude_set_mm": 11.0,
        "frequency_fitted_hz": f,
        "k_uv_rad_per_mm": k.tolist(),
        "phase_gradient_window_k": kphase.tolist(),
        "coherence": coh,
        "phase_speed_mm_s": c,
        "wavelength_mm": float(2 * np.pi / np.linalg.norm(k)),
        "heading_deg_from_u_toward_v": float(heading),
        "propagation_in_left_camera_xyz": (
            (k / np.linalg.norm(k)) @ basis[:2]
        ).tolist(),
        "train_leave_one_group_out_phase_speed_range_mm_s": [
            float(jack[:, 1].min()),
            float(jack[:, 1].max()),
        ],
        "train_leave_one_group_out_heading_deviation_deg": [
            float(jack_angle.min()),
            float(jack_angle.max()),
        ],
        "propagation_supported": bool(support),
        "plane_center_left_xyz_mm": center.tolist(),
        "plane_basis_u_v_normal": basis.tolist(),
        "basis_definition": "Normal toward left camera; u is the projection of left-camera positive X into the plane, v=normal cross u. Plane from one median XYZ per quiet training segment.",
        "train_segment_ids": sorted(train.segment_id.unique().tolist()),
        "holdout_segment_ids": sorted(test.segment_id.unique().tolist()),
        "train_groups": sorted(train.sample_group.unique().tolist()),
        "holdout_groups": hold.tolist(),
        "train_points": len(train),
        "holdout_points": len(test),
        "train_hull_holdout_fraction": float(test.in_train_hull.mean()),
        "holdout_scores": scores,
        "pinn_epochs": epochs if support else 0,
        "pinn_scope": None if "pinn_mm" not in predictions else "Same-time withheld groups. Single-frequency effective wave PDE with fixed measured speed. No test-based per-segment offset. PINN Fourier carrier initialized from training mode. No temporal extrapolation.",
    }
    test.to_csv(output / "heldout_predictions.csv", index=False)
    pd.DataFrame(
        splits, columns=["omitted_group", "speed_mm_s", "direction_deg", "coherence"]
    ).to_csv(output / "training_spatial_jackknife.csv", index=False)
    if "pinn_mm" in predictions and (scores["pinn_mm"]["in_hull"].get("r2") or 0) > 0.5:
        save_field(train, first, last, stable, pred, output)
        surface_plot(df, result, output)
    if test.frame.between(*stable).any():
        summarize_plot(result, windows, test, output)
    print(json.dumps(scores, indent=2), flush=True)
    return result


def run_field(points, output, epochs):
    """Publish one input snapshot as an independent set, even for harmonic-only runs."""
    project = str(Path(__file__).resolve().parents[1])
    if not __package__ and project not in sys.path:
        sys.path.insert(0, project)
    from particle_processing.archive_pairs import writer_lock, file_sha256

    if epochs < 0:
        raise ValueError("epochs must be nonnegative")
    raw = points.read_bytes()
    output = output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix="run_") as tmp:
        stage = Path(tmp) / "field"
        stage.mkdir()
        result = fit_field(raw, stage, epochs)
        result["points_path"] = str(points.resolve())
        result["artifacts_sha256"] = {p.name: file_sha256(p) for p in sorted(stage.iterdir())}
        report = stage / "field_results.json"
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
        with writer_lock(output):
            if file_sha256(points) != result["points_sha256"]:
                raise ValueError("Points changed during fitting. No output published.")
            if not output.exists():
                stage.rename(output)
            elif any(output.iterdir()):
                output = output / Path(tmp).name
                stage.rename(output)
            else:
                # Caller pre-created an empty directory. Publish the manifest last.
                for name in result["artifacts_sha256"]:
                    (stage / name).rename(output / name)
                report.rename(output / report.name)
    print(f"Published field results: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, default=ROOT / "reliable_points.csv")
    parser.add_argument("--output", type=Path,
                        help="Default: field beside --points. Nonempty directories get a fresh run_* subdirectory.")
    parser.add_argument("--epochs", type=int, default=1200)
    args = parser.parse_args()
    return run_field(args.points, args.output or args.points.parent / "field", args.epochs)


if __name__ == "__main__":
    main()
