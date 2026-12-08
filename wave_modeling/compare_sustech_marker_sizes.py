"""Compare real, uninterrupted stereo observations for the two SUSTech disk sizes."""
import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from visualize_sustech_tracks import FPS, XYZ, configure_plot, draw_measured, read_tracks, viewer
from fit_sustech_wave_field import intervals, local_harmonics


BASE = Path("D:/Research/data")
COLORS = {10: "#007678", 20: "#a74825"}


def load_run(folder):
    summary = json.loads((folder / "stereo_summary.json").read_text(encoding="utf8"))
    first, last = summary["frame_first"], summary["frame_last"]
    if summary["fps"] != FPS or summary["sensitivity"]["main"]["gates"]["min_frames"] != 30:
        raise ValueError(f"Unexpected acquisition or selection rules in {folder}.")
    table, tracks, counts, _, _ = read_tracks(folder, first, last)
    for side in ("left", "right"):
        if table.duplicated(["frame", f"{side}_track_id"]).any():
            raise ValueError(f"Duplicated {side} observation.")
    lengths = table.groupby("segment_id").frame.agg(["size", "min", "max"])
    if not ((lengths["max"] - lengths["min"] + 1 == lengths["size"]) & (lengths["size"] >= 30)).all():
        raise ValueError("Expected contiguous confirmed segments.")
    if counts.sum() != summary["sensitivity"]["main"]["reliable_points"]:
        raise ValueError("Point count disagrees with the stereo output.")
    return summary, table, tracks, counts


def uninterrupted_at_start(segments, first, last, seconds):
    offset = round(seconds * FPS)
    final_start = last - offset
    occupancy_change = np.zeros(final_start - first + 2, dtype=int)
    valid = segments[segments.end - segments.start >= offset]
    np.add.at(occupancy_change, valid.start.to_numpy() - first, 1)
    np.add.at(occupancy_change, valid.end.to_numpy() - offset - first + 1, -1)
    return np.cumsum(occupancy_change)[:-1]


def measure(table, first, last, basis):
    subset = table[table.frame.between(first, last)]
    spans = subset.groupby("segment_id").frame.agg(start="min", end="max", samples="size")
    # Repeat the 30-observation requirement after clipping both runs.
    spans = spans[spans.samples >= 30].copy()
    subset = subset[subset.segment_id.isin(spans.index)].copy()
    spans["seconds"] = (spans.end - spans.start) / FPS
    spans["touches_boundary"] = (spans.start == first) | (spans.end == last)
    # A common physical plane facilitates comparisons of the observed footprints.
    subset[["plane_u", "plane_v"]] = subset[XYZ].to_numpy() @ basis[:2].T
    counts = subset.groupby("frame").size().reindex(range(first, last+1), fill_value=0)
    areas = pd.Series(0.0, index=counts.index)
    for f, rows in subset.groupby("frame"):
        if len(rows) >= 3:
            try:
                areas.loc[f] = ConvexHull(rows[["plane_u", "plane_v"]].to_numpy()).volume / 1e6
            except QhullError:
                pass  # Collinear observations have zero plan-view area.
    per_frame = pd.DataFrame({"usable_points": counts, "convex_area_m2": areas})
    segments_over = {s: int((spans.seconds >= s).sum()) for s in (1, 5, 10, 20, 30)}
    forward = []
    for s in (0, 1, 2, 5, 10, 15, 20, 25, 30):
        if s * FPS > last-first:
            continue
        available = uninterrupted_at_start(spans, first, last, s)
        forward.append({"seconds": s, "eligible_starts": len(available),
                        "median": float(np.median(available)), "mean": float(available.mean()),
                        "p10": float(np.quantile(available, .1)), "p90": float(np.quantile(available, .9))})
    values = dict(first=first, last=last, frames=len(counts), duration_s=(last-first)/FPS,
                  segments=len(spans), points=len(subset), point_count_mean=float(counts.mean()),
                  min_median_max=counts.quantile([0,.5,1]).tolist(),
                  p10_p90=counts.quantile([.1,.9]).tolist(),
                  duration_q25_q50_q75_s=spans.seconds.quantile([.25,.5,.75]).tolist(),
                  longest_s=float(spans.seconds.max()),
                  full_span=int(((spans.start == first) & (spans.end == last)).sum()),
                  touches_either_boundary=int(spans.touches_boundary.sum()), segments_at_least_s=segments_over,
                  forward=forward, median_convex_area_m2=float(areas.median()))
    return values, spans, per_frame


def comparison_plot(folder, datasets, first, last):
    fig = plt.figure(figsize=(12,8.8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05,1], left=.085, right=.97, top=.845, bottom=.135,
                            wspace=.27, hspace=.48)
    counts_ax = fig.add_subplot(grid[0,:])
    durations_ax = fig.add_subplot(grid[1,0])
    persist_ax = fig.add_subplot(grid[1,1])
    fig.text(.075,.95,"同一观测时长下，哪种圆片留下更多轨迹？",fontsize=23,weight="bold")
    fig.text(.076,.90,f"共同窗口为相对触发的 {first/FPS:.2f} 至 {last/FPS:.2f} 秒   /   50 fps   /   每段至少 30 个连续双目观测", fontsize=11,color="#506368")
    for mm,(values,spans,frames) in datasets.items():
        color = COLORS[mm]
        counts_ax.step(frames.index/FPS, frames.usable_points, where="mid", color=color, lw=1.65,
                       label=f"{mm} mm　中位 {values['min_median_max'][1]:g} 枚")
        durations = np.sort(spans.seconds.to_numpy())
        durations_ax.step(np.r_[0,durations], np.r_[len(durations),np.arange(len(durations)-1,-1,-1)],
                          where="post", lw=2, color=color, label=f"{mm} mm")
        forward = pd.DataFrame(values["forward"])
        persist_ax.plot(forward.seconds, forward["median"], marker="o", lw=2, ms=5, color=color, label=f"{mm} mm")
    counts_ax.set(title="每帧同时有多少枚圆片能三角化", ylabel="可用点数（枚）", xlabel="相对各自采集触发的时间（s）",
                  xlim=(first/FPS,last/FPS))
    durations_ax.set(title="每组有多少段能跟到给定时长", ylabel="连续片段数", xlabel="连续跟踪时长（s）",
                     xlim=(0,(last-first)/FPS+.2))
    persist_ax.set(title="从某一帧起，还能连续跟多少枚",ylabel="可连续跟踪的枚数（中位数）",xlabel="要求后续不中断的时长（s）")
    for ax in (counts_ax,durations_ax,persist_ax):
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.19)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(13)
        ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
    fig.text(.078,.042,"右下图对所有能容纳指定时长的起始帧取中位数。只有同一编号逐帧都有双目观测才计入，缺一帧即中断。",fontsize=10,color="#506368")
    fig.savefig(folder/"10mm与20mm_点数和时长.png",dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mm,name in ((10,"ten"),(20,"twenty")):
        parser.add_argument(f"--{name}", type=Path, default=BASE/f"SUSTech_{mm}mm_reconstruction_20261119")
    args = parser.parse_args()
    runs = {10: load_run(args.ten), 20: load_run(args.twenty)}
    ten_summary, points, tracks, counts = runs[10]
    twenty_summary = runs[20][0]
    if ten_summary["sensitivity"]["main"]["gates"] != twenty_summary["sensitivity"]["main"]["gates"]:
        raise ValueError("Different 3D gates between diameters.")
    if Path(ten_summary["calibration"]).resolve() != Path(twenty_summary["calibration"]).resolve():
        raise ValueError("Different calibration files between diameters.")
    first = max(run[0]["frame_first"] for run in runs.values())
    last = min(run[0]["frame_last"] for run in runs.values())
    basis = np.array(json.loads((args.twenty/"track_analysis.json").read_text(encoding="utf8"))["plane_axes_rows"])
    configure_plot()
    draw_measured(args.ten,points,tracks,counts,diameter=10)
    viewer(args.ten,points,tracks,diameter=10,first=ten_summary["frame_first"],last=ten_summary["frame_last"])
    with (args.ten/"trajectories_3d_sustech10.pkl").open("wb") as stream:
        pickle.dump([g[["frame", *XYZ]].to_numpy(dtype=float) for _,g in tracks],stream)
    metrics, shared, lengths, occupancy = {}, {}, [], []
    for mm,(summary,table,_,_) in runs.items():
        metrics[mm] = {}
        for name,a,b in (("full",summary["frame_first"],summary["frame_last"]),("common",first,last)):
            values, spans, frames = measure(table,a,b,basis)
            metrics[mm][name] = values
            lengths.append(spans.reset_index().assign(diameter_mm=mm, window=name))
            occupancy.append(frames.rename_axis("frame").reset_index().assign(diameter_mm=mm, window=name))
            if name == "common":
                shared[mm] = values, spans, frames
        # Equal wavemaker settings can still reach the measurement area at different
        # times relative to each acquisition trigger. Compare each actual plateau too.
        first_run, last_run = summary["frame_first"], summary["frame_last"]
        harmonics = local_harmonics(table.assign(eta=table.h, sample_group=table.segment_id),
                                    1.5, first_run, last_run)
        _, _, (steady_a, steady_b), amplitude_ref = intervals(harmonics)
        steady_counts = table.groupby("frame").size().reindex(range(steady_a,steady_b+1),fill_value=0)
        metrics[mm]["wave_plateau"] = dict(first=steady_a,last=steady_b,
                                           amplitude_reference_mm=amplitude_ref,
                                           median_points=float(steady_counts.median()),
                                           mean_points=float(steady_counts.mean()))
    pd.concat(lengths,ignore_index=True).to_csv(args.ten/"comparison_segments.csv",index=False)
    pd.concat(occupancy,ignore_index=True).to_csv(args.ten/"comparison_frames.csv",index=False)
    (args.ten/"diameter_comparison.json").write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf8")
    comparison_plot(args.ten,shared,first,last)
    for mm, windows in metrics.items():
        for name, result in windows.items():
            print(mm, name, {k:v for k,v in result.items() if k != "forward"})
            if "forward" in result:
                print("median continuous markers from random start", [(r["seconds"],r["median"]) for r in result["forward"]])


if __name__ == "__main__":
    main()
