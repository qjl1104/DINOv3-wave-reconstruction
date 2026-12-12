"""Plot per-frame visibility thinning. An unthinned anchor requires a measured p=1 row."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np


REAL_RUN = Path(__file__).resolve().parent / "real_run"
METRICS = (
    ("n_3d_seg", "3D trajectory segments", "Segments with at least 30 frames"),
    ("peak_rate_pct", "Dominant frequency in segments spanning ≥100 frames", "Within 0.79 ± 0.10 Hz (%)"),
    ("c_mm_s", "Eulerian phase speed", "Phase speed (mm/s)"),
    ("eta_std_mm", "Surface elevation after debiasing", "Standard deviation (mm)"),
)


def load_rows(path):
    """Take the latest input configuration, then the last attempt for each p/seed."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    identity = next((row["input_sha256"] for row in reversed(rows) if row.get("input_sha256")), None)
    latest = {}
    for row in rows:
        if identity and row.get("input_sha256") != identity:
            continue
        key = float(row["p"]), int(row["seed"])
        latest.pop(key, None)
        latest[key] = row
    return list(latest.values())


def number(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return np.nan


def verified_interval(row):
    """Legacy intervals without denominator or eligibility are unverified."""
    n, total = number(row, "boot_valid"), number(row, "boot_requested")
    if str(row.get("ci_available")).lower() == "true" and 100 <= n <= total and n >= .95 * total:
        return number(row, "ci_lo"), number(row, "ci_hi")
    return np.nan, np.nan


def anchor_row(rows, external_rows=None):
    """Accept p=1 from this sweep, or from a signed export of the same sweep."""
    requested_reference = None
    if external_rows is not None:
        source_id = {r.get("input_sha256") for r in rows}
        anchor_id = {r.get("input_sha256") for r in external_rows}
        if len(source_id) != 1 or not all(source_id) or source_id != anchor_id:
            raise ValueError("External p=1 reference needs the same signed sweep input_sha256 as the primary CSV")
        requested_reference = next((r.get("reference_sha256") for r in reversed(rows) if float(r["p"]) == 1), None)
        rows = external_rows
    trials = [r for r in rows if float(r["p"]) == 1]
    # The segment sweep may validate p=1 against a different archive on a later run.
    # Only use seeds checked against its most recently requested reference.
    reference = trials[-1].get("reference_sha256") if trials else None
    if requested_reference and reference != requested_reference:
        raise ValueError("External p=1 row was validated against a different reference archive")
    anchors = [r for r in trials if r.get("reference_sha256") == reference and r.get("status") == "ok"]
    if not anchors:
        return None
    for key, *_ in METRICS:
        values = {number(row, key) for row in anchors if np.isfinite(number(row, key))}
        if len(values) > 1:
            raise ValueError(f"p=1 rows disagree on {key}; select one reference with --anchor-csv")
    return anchors[-1]


def retention(row, joint):
    p = float(row["p"])
    if not joint:
        return p
    return float(row["q"]) if row.get("q") else p * p


def draw_metric(ax, rows, key, label, color, joint, missing_y=.045):
    groups = {}
    for row in rows:
        groups.setdefault(retention(row, joint), []).append(row)
    means = {}
    failures = []
    interval_label = "Seed 95% interval"
    point_label = f"{label} seed"
    for x, records in sorted(groups.items()):
        values = []
        for index, row in enumerate(sorted(records, key=lambda r: int(r["seed"]))):
            value = number(row, key)
            if row.get("status") not in {"ok", "insufficient_pairs", "no_segments", "unidentifiable"} or not np.isfinite(value):
                failures.append(x)
                continue
            values.append(value)
            # Offset only in display units so overlapping seeds remain distinguishable.
            dx = (index - (len(records) - 1) / 2) * 4.2
            transform = ax.transData + ScaledTranslation(dx / 72, 0, ax.figure.dpi_scale_trans)
            ax.scatter(x, value, s=24, color=color, alpha=.75, transform=transform,
                       zorder=3, label=point_label)
            ax.update_datalim([(x, value)])
            point_label = "_nolegend_"
            if key == "c_mm_s":
                lo, hi = verified_interval(row)
                if np.isfinite(lo) and np.isfinite(hi) and lo <= hi:
                    ax.vlines(x, lo, hi, transform=transform, color=color, lw=1.1,
                              alpha=.7, label=interval_label)
                    ax.plot([x, x], [lo, hi], linestyle="none", marker="_", markersize=5,
                            transform=transform, color=color, alpha=.7)
                    ax.update_datalim([(x, lo), (x, hi)])
                    interval_label = "_nolegend_"
        if values:
            means[x] = np.mean(values)
    if means:
        ax.plot(list(means), list(means.values()), "D-", color=color, markersize=4.2,
                lw=1, label=f"{label} mean", zorder=4)
    for index, x in enumerate(sorted(set(failures))):
        # The axes-coordinate strip denotes missing output, not a measured zero.
        ax.plot(x, missing_y, marker="x", color=color, transform=ax.get_xaxis_transform(),
                label=f"{label} unavailable" if index == 0 else "_nolegend_")
        if failures.count(x) > 1:
            ax.annotate(str(failures.count(x)), (x, missing_y), xycoords=ax.get_xaxis_transform(),
                        xytext=(4, 3), textcoords="offset points", color=color, fontsize=8)


def plot(rows, visibility, anchor, output, joint):
    shared_particles = joint and any(
        r.get("mode") == "matched-particles" or "retained reference clusters" in (r.get("note") or "")
        for r in rows
    )
    rows = [r for r in rows if float(r["p"]) != 1]
    visibility = [r for r in visibility if float(r["p"]) != 1]
    xs = {retention(row, joint) for row in rows + visibility}
    if anchor is not None:
        xs.add(1.)
    if not xs:
        raise ValueError("No trials or measured p=1 reference to plot")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6), constrained_layout=True)
    title, series = "Framewise visibility thinning", "Framewise"
    if shared_particles:
        title, series = "Shared particle thinning in both cameras", "Particle"
    elif joint:
        title, series = "Independent stereo segment thinning", "Segment"
    if visibility:
        title += " and framewise misses"
    fig.suptitle(title, fontsize=17)
    for ax, (key, title, ylabel) in zip(axes.flat, METRICS):
        if min(xs) > 0:
            ax.set_xscale("log")
            ax.set_xlim(max(xs) * 1.5, min(xs) / 1.5)
        else:
            ax.set_xlim(max(xs) + .06, -.06)
        ax.xaxis.set_major_locator(FixedLocator(sorted(xs)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
        ax.minorticks_off()
        ax.grid(axis="y", alpha=.25)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Joint retention probability q" if joint else "Per-frame retention probability p")
        ax.set_ylabel(ylabel)
        # Reference values for the SJTU regular-wave experiment (nominal amplitude 40 mm).
        if key == "c_mm_s":
            ax.axhline(1997, color="#555555", ls=":", lw=1.1, label="Third-order Stokes (1997)")
            ax.axhline(1977, color="#777777", ls="-.", lw=1, label="Linear deep water (1977)")
        elif key == "eta_std_mm":
            ax.axhline(40 / np.sqrt(2), color="#555555", ls=":", lw=1.1, label="Sinusoid (28.3 mm)")
        elif key == "peak_rate_pct":
            ax.axhline(100, color="#666666", ls=":", lw=1, label="100% peak rate")
        if joint and (min(xs) <= .01 <= max(xs) or any(np.isclose(x, .01) for x in xs)):
            ax.axvline(.01, color="#895e85", ls="--", lw=.9,
                       label="1% joint retention" if key == "n_3d_seg" else "_nolegend_")
        draw_metric(ax, rows, key, series, "#246589", joint)
        if visibility:
            draw_metric(ax, visibility, key, "Framewise", "#bf6816", joint, missing_y=.13)
        if anchor is not None and np.isfinite(number(anchor, key)):
            ax.scatter(1., number(anchor, key), marker="*", s=120, color="#a83d48",
                       zorder=5, label=f"{series} sweep p=1")
            if key == "c_mm_s":
                lo, hi = verified_interval(anchor)
                if np.isfinite(lo) and np.isfinite(hi) and lo <= hi:
                    ax.vlines(1., lo, hi, color="#a83d48", lw=1.2)
        if key == "peak_rate_pct":
            ax.set_ylim(-3, 106)
        else:
            ax.autoscale_view(scalex=False, scaley=True)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            # Two experimental series can both contain seed intervals.
            entries = dict(zip(labels, handles))
            ax.legend(entries.values(), entries.keys(), fontsize=8, loc="best", frameon=False)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


def main(joint=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Primary sweep results CSV")
    parser.add_argument("--output", type=Path, help="Destination figure")
    parser.add_argument("--anchor-csv", type=Path, help="Separate p=1 export with the same signed sweep input_sha256")
    if joint:
        parser.add_argument("--visibility-csv", type=Path, help="Optional framewise sweep to overlay")
    args = parser.parse_args()
    stem = "thin_traj_density_sweep" if joint else "thin_density_sweep"
    source = args.csv or REAL_RUN / (stem + "_results.csv")
    output = args.output or (source.with_suffix(".png") if args.csv else REAL_RUN / (stem + ".png"))
    rows = load_rows(source)
    external = (load_rows(args.anchor_csv)
                if args.anchor_csv is not None and args.anchor_csv.resolve() != source.resolve() else None)
    try:
        anchor = anchor_row(rows, external)
    except ValueError as exc:
        parser.error(str(exc))
    if args.anchor_csv and anchor is None:
        parser.error("--anchor-csv must contain a successful p=1 row")
    visibility = []
    if joint:
        vis = args.visibility_csv
        if vis is None and args.csv is None:
            default = REAL_RUN / "thin_density_sweep_results.csv"
            vis = default if default.is_file() else None
        if vis is not None:
            visibility = load_rows(vis)
    plot(rows, visibility, anchor, output, joint)


if __name__ == "__main__":
    main()
