"""Cross-check published tables, optionally including the local untracked artifacts."""
import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load(name):
    return json.loads((HERE/(name+".json")).read_text(encoding="utf-8-sig"))


def check(ok, name):
    if not ok:
        raise ValueError(name)


def compare(actual, expected, name, *, tol=1e-9):
    """Check the complete structure, so a missing or duplicated row cannot silently pass."""
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), name+" keys")
        for k in expected:
            compare(actual[k], expected[k], name+"."+k, tol=tol)
    elif isinstance(expected, list):
        check(isinstance(actual, list) and len(actual) == len(expected), name+" length")
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{name}[{i}]", tol=tol)
    elif isinstance(expected, float):
        check(not isinstance(actual, bool) and math.isfinite(expected) and
              math.isclose(actual, expected, rel_tol=tol, abs_tol=tol), name)
    else:
        check(actual == expected, name)


def check_paired_table(report, name):
    for side in ("before", "after"):
        score = report[side]
        parts = [score["length"][k] for k in ("short", "long", "mixed")]
        check(all(p["points"] >= 0 and ((p["rmse_mm"] is None) if not p["points"] else
                  p["rmse_mm"] >= 0) for p in parts), name+" length strata")
        n = sum(p["points"] for p in parts)
        sse = [p["points"]*(p["rmse_mm"] or 0.)**2 for p in parts]
        check(n == report["test_points"] and sum(sse) > 0, name+" sample counts")
        compare(score["rmse_mm"], math.sqrt(sum(sse)/n), f"{name}.{side}.rmse_mm")
        for p, err in zip(parts, sse):
            compare(p["sse_fraction"], err/sum(sse), name+" SSE share")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_forliu_tables(audit):
    seeds, pcts = (42, 43, 44), (5, 10, 25, 100)
    methods = ("anchor_dino", "anchor_pixel", "dino", "geometry", "pixel")
    strata = ("paired", "2-3", "4+")
    check(len(audit["settings"]) == 12 and audit["checked_inputs"] == 413 and
          len(audit["files_sha256"]) == 36 and audit["folds_per_run"] == 60 and
          {(s["seed"], 100*s["fraction"]) for s in audit["settings"]} == set(product(seeds, pcts)),
          "For Liu inputs")

    def keyed(file, columns, expected):
        rows = read_csv(HERE/("forliu_"+file+".csv"))
        table = {tuple(int(r[k]) if k in ("pct", "seed") else r[k] for k in columns): r for r in rows}
        check(len(rows) == len(table) and set(table) == set(expected), "For Liu "+file+" keys")
        return table

    fields = ("pct", "method", "stratum")
    by_seed = keyed("paired_by_seed", ("seed",)+fields, product(seeds, pcts, methods, strata))
    summary = keyed("paired_summary", fields, product(pcts, methods, strata))
    sensitivity = keyed("centering_sensitivity", ("seed", "stratum"), product(seeds, ("singleton", "2-3", "4+")))
    for key, r in summary.items():
        cohort = [by_seed[(s,)+key] for s in seeds]
        n = sum(int(x["n"]) for x in cohort)
        check(int(r["seeds"]) == len(seeds) and int(r["n"]) == n and
              (key[-1] != "paired" or n == 5487), "For Liu paired counts")
        for seed, x in zip(seeds, cohort):
            k = key[-1]
            size = sum(int(sensitivity[seed, t]["points"]) for t in ("2-3", "4+") if k in (t, "paired"))
            check(int(x["n"]) == size > 0 and min(float(x["old_mm"]), float(x["new_mm"])) >= 0,
                  "For Liu seed strata")
            compare(float(x["delta_mm"]), float(x["new_mm"])-float(x["old_mm"]), "For Liu paired delta")
            if k == "paired":
                for field in ("old_mm", "new_mm"):
                    halves = [by_seed[seed, key[0], key[1], t] for t in ("2-3", "4+")]
                    rmse = math.sqrt(sum(int(y["n"])*float(y[field])**2 for y in halves)/size)
                    compare(float(x[field]), rmse, "For Liu paired "+field)
        # The published estimator gives each seed equal weight, not each observation.
        for field in ("old_mm", "new_mm", "delta_mm"):
            compare(float(r[field]), sum(float(x[field]) for x in cohort)/len(seeds),
                    f"For Liu summary {key} {field}")


def check_pinn_artifacts(folder, native):
    import numpy as np
    import torch
    from particle_processing.archive_pairs import load_pair
    from wave_modeling import run_real_pinn as run
    from wave_modeling.compare_filtered_pinn import paired_interval, pde_check, score, subset_indices
    from wave_modeling.eval_pinn_holdout import evaluate
    from wave_modeling.pinn_v2 import PINNWaveV2

    def model(ck):
        net = PINNWaveV2(ck["bounds"], **(ck["arch"] if "arch" in ck else ck["config"]["arch"]))
        net.load_state_dict(ck["model"], strict=True)
        return net

    raw = folder/"stereo/baseline.pkl"
    cleaned = folder/"stereo/trajectories_3d_v3nf_hung_dino.pkl"
    for tag, report in native.items():
        sub = folder/"final"/tag
        result = evaluate(sub, cleaned if tag.startswith("after") else raw)
        ck = torch.load(sub/"pinn_real.pt", map_location="cpu", weights_only=False)
        result["pde"] = pde_check(model(ck))
        compare(result, report, tag, tol=1e-6)

    ref = torch.load(folder/"before_cluster/pinn_real.pt", map_location="cpu", weights_only=False)
    basis = run.checkpoint_basis(ref, raw)
    data = run.prepare_data_split(raw, **run.SPLIT, split_mode="cluster", basis=basis, verbose=False)
    _, tr, te, groups, split = run.split_trajectories(raw, **run.SPLIT, split_mode="cluster")
    original, ids = load_pair(raw, "_ids")
    filtered, new_ids = load_pair(cleaned, "_ids")
    eligible = subset_indices(original, filtered, ids, new_ids)
    keep = tr[[len(filtered[i]) >= run.SPLIT["min_len"] for i in eligible[tr]]]
    test, series = data["dedup_te"], data["series_te"]
    check(not len(np.intersect1d(groups[keep], groups[te])), "paired cluster separation")
    for name, sub in (("paired", "final/paired"), ("paired_frozen", "paired")):
        p = load(name)
        new = torch.load(folder/sub/"paired_train_only.pt", map_location="cpu", weights_only=False)
        check(new["reference_sha256"] == p["reference_checkpoint_sha256"] and
              new["source_sha256"] == p["filtered_sha256"] and
              new["target_sha256"] == p["target_sha256"] == hashlib.sha256(test.astype("<f8").tobytes()).hexdigest()
              and split == p["original_split"] == ref["split_info"], name+" training identity")
        with np.load(folder/sub/"paired_points.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["test"], test)
            np.testing.assert_array_equal(z["test_idx"], eligible[te])
            np.testing.assert_array_equal(z["train_idx"], eligible[keep])
            np.testing.assert_array_equal(z["train_idx"], new["training_indices"])
            for side, ck in (("before", ref), ("after", new)):
                estimated, pred = score(model(ck), test, series, ck["rot"])
                np.testing.assert_allclose(pred, z[side], atol=1e-4, rtol=1e-5)
                compare(estimated, p[side], name+"."+side, tol=1e-6)
                rmse = float(np.mean((test[:, 2]-z[side])**2)**.5)
                compare(p[side]["rmse_mm"], rmse, name+"."+side+".predictions")
            interval = paired_interval(test, series, groups[te], z["before"], z["after"])
            compare(p["paired_ci95"], interval, name+".paired_ci95")
    print("Recomputed three native holdouts and both paired comparisons on 72,488 frozen targets")


def check_grid_tables(grid):
    values = {}
    for tag in ("r56", "r88", "r56_r88"):
        g = grid[tag]
        for name, window in g["windows"].items():
            f, k, speed = window["f_hz"], window["k_rad_m"], window["apparent_m_s"]
            check(f > 0 and k > 0 and not window["inversion_allowed"], tag+" "+name)
            compare(speed, 2*math.pi*f/k, tag+" phase speed")
            compare(window["linear_deep_limit_m_s"], 9.81/(2*math.pi*f), tag+" linear limit")
            compare(window["apparent_to_limit"], speed/window["linear_deep_limit_m_s"], tag+" speed ratio")
        for method, row in g["scores"].items():
            check(row["n"] == 1391 and row["clusters"] == 12 and row["rmse_mm"] >= abs(row["bias_mm"]),
                  tag+" "+method+" score")
            values[tag+"_"+method] = row["rmse_mm"]
        if "still_offset_only" in g["scores"]:
            raw, calibrated = (g["scores"][k] for k in ("raw", "still_offset_only"))
            delta = g["still"]["offset_mm"]
            compare(calibrated["bias_mm"], raw["bias_mm"]-delta, tag+" offset")
            compare(calibrated["rmse_mm"]**2, raw["rmse_mm"]**2-2*delta*raw["bias_mm"]+delta**2,
                    tag+" offset RMSE")
    for key, delta in grid["exploratory_paired_rmse_reduction"].items():
        control, candidate = key.split("_minus_")
        compare(delta["delta_RMSE"], values[control]-values[candidate], key+" RMSE")


def archived_gradient(xy, t, y):
    """Reproduce the archived December 14 FFT table only. Current diagnostics fit continuous frequencies."""
    import numpy as np
    from wave_modeling.dispersive import linear_limit
    n = max(8192, len(t))
    fq = np.fft.rfftfreq(n, np.diff(t).mean())
    band = np.flatnonzero((fq >= .5) & (fq <= 2.5))
    yc = y-y.mean(axis=0)
    fft = np.fft.rfft(yc*np.hanning(len(t))[:, None], n, axis=0)
    peak = band[np.argmax(np.mean(abs(fft[band])**2, axis=1))]
    f = float(fq[peak])
    order = np.lexsort((xy[:, 0], xy[:, 1]))
    phase = np.angle(fft[peak, order]).reshape(-1, len(np.unique(xy[:, 0])))
    phase = np.unwrap(np.unwrap(phase, axis=0), axis=1).ravel()
    design = np.c_[xy[order], np.ones(len(xy))]
    coef = np.linalg.lstsq(design, phase, rcond=None)[0]
    k = float(np.linalg.norm(coef[:2]))
    speed = 2*np.pi*f/k
    time = np.c_[np.cos(2*np.pi*f*t), np.sin(2*np.pi*f*t), np.ones(len(t))]
    fit = time@np.linalg.lstsq(time, yc, rcond=None)[0]
    limit = linear_limit(f, speed)
    return dict(status="exceeds_linear_limit" if limit["exceeds_limit"] else "within_limit_only",
                f_hz=f, apparent_m_s=speed, k_rad_m=k, inversion_allowed=False,
                time_variance_fraction=float(1-np.sum((yc-fit)**2)/np.sum(yc**2)),
                phase_rms_rad=float(np.mean((design@coef-phase)**2)**.5), **limit)


def check_grid_artifacts(cache_path, prediction_path, report, *, archived):
    import numpy as np
    from wave_modeling.dispersive import grid_diagnostics
    from wave_modeling.eval_dispersive_grid import (SUSTech1123Adapter, compare_grid,
        load_sustech_raw2d_and_clusters, map_sustech_clusters, paired_cluster_bootstrap)
    from wave_modeling.visual_wave.eval_visual_physics_coupling import grid_payload_digest
    ds = SUSTech1123Adapter()
    df = ds.df_primary
    pack = load_sustech_raw2d_and_clusters(ds)
    groups = map_sustech_clusters(df, pack)
    train = map_sustech_clusters(ds.df_tr14, pack)
    check(not len(np.intersect1d(groups, train)), "SUSTech split")
    with np.load(cache_path, allow_pickle=False) as cache, np.load(prediction_path, allow_pickle=False) as z:
        check(str(cache["payload_sha256"]) == grid_payload_digest(cache) == report["grid_payload_sha256"],
              "SUSTech grid payload")
        for key, source, expected in (("frame", "test_frame", df.frame), ("segment", "test_seg_id", df.seg_id),
                                      ("cluster", "test_cluster_id", groups)):
            np.testing.assert_array_equal(z[key], expected)
            np.testing.assert_array_equal(cache[source], expected)
        np.testing.assert_array_equal(z["eta_mm"], df.eta_mm)
        for tag in ("r56", "r88", "r56_r88"):
            fields = {}
            result, predictions, _ = compare_grid(cache, tag, df, groups, report["training_reference"], np.inf, fields)
            for key, arr in fields.items():
                np.testing.assert_allclose(z[key], arr, atol=1e-7, rtol=1e-7)
            for key, pred in predictions.items():
                np.testing.assert_allclose(z[tag+"_"+key], pred, atol=1e-7, rtol=1e-7)
            t, xy, y = z["grid_t_s"], z["grid_xy_m"], z[tag+"_grid_mm"]
            for name, idx in (("full", slice(None)), ("first", slice(None, len(t)//2)),
                              ("second", slice(len(t)//2, None))):
                evaluate = archived_gradient if archived else grid_diagnostics
                result["windows"][name] = evaluate(xy, t[idx], y[idx])
            compare(result, report[tag], tag, tol=1e-7)
        for key, stat in report["exploratory_paired_rmse_reduction"].items():
            control, candidate = key.split("_minus_")
            compare(paired_cluster_bootstrap(z["eta_mm"], z[candidate], z[control], groups), stat, key)
    print("Recomputed SUSTech sample identities, still controls, phase gradients and prediction scores")


def check_forliu_artifacts(folder, reference, audit):
    reference = reference or folder.parent/"round2_20261212/forliu/full"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        subprocess.run([sys.executable, "-B", "-m", "wave_modeling.visual_wave.compare_forliu_paired",
                        "--reference-dir", str(Path(reference).resolve()), "--paired-dir", str(folder/"forliu/paired"),
                        "--output-dir", str(out)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        compare(json.loads((out/"paired_audit.json").read_text(encoding="utf8")), audit, "For Liu audit")
        for name in ("paired_by_seed", "paired_summary", "centering_sensitivity"):
            def rows(path):
                return [{k: v if k in ("stratum", "method") else float(v) for k, v in r.items()}
                        for r in read_csv(path)]
            compare(rows(HERE/("forliu_"+name+".csv")), rows(out/(name+".csv")), name)
    print("Recomputed For Liu scores from 36 artifacts over 12 settings and checked 413 inputs")


def check_temporal(folder, key, source):
    import numpy as np
    from wave_modeling.run_real_pinn import file_sha256
    from wave_modeling.run_real_pinn_honest import prepare_temporal_split, prediction_score

    record = json.loads((folder/(key+".json")).read_text(encoding="utf8"))
    check(record["trajectory_sha256"] == file_sha256(source), key+" temporal source")
    d = prepare_temporal_split(source, train_frac=record["train_frac"], verbose=False)
    score = record["scores"]["b"]
    check(score["primary_target"] == "training_median_only" and d["f_split"] == score["f_split"]
          and score["temporal_counts"] == d["temporal_counts"] and score["n_tr"] == len(d["dedup_tr"]),
          key+" temporal split")
    path = folder/(key+"_points.npz")
    check(score["predictions_sha256"] == file_sha256(path), key+" temporal predictions")
    with np.load(path, allow_pickle=False) as points:
        test, pred, labels = (points[k] for k in ("test", "pred", "target_group"))
        np.testing.assert_array_equal(test, d["dedup_te_all"])
        np.testing.assert_array_equal(labels, d["target_group"])
        for name in ("training_median", "posthoc_relative", "mixed", "legacy_pooled"):
            use = slice(None) if name == "legacy_pooled" else labels == name
            observed = prediction_score(pred[use], test[use, 2])
            expected = score if name == "training_median" else score["diagnostic_scores"][name]
            compare({k: expected[k] for k in observed}, observed, key+" "+name)
    return score


def check_geometry(folder):
    import pandas as pd
    from wave_modeling.fit_sustech_wave_field import metric
    from wave_modeling.run_real_pinn import file_sha256

    info = json.loads((folder/"field_results.json").read_text(encoding="utf8"))
    check(info["points_sha256"] == file_sha256(info["points_path"]), "SUSTech raw stereo points")
    for name, expected in info["artifacts_sha256"].items():
        check(file_sha256(folder/name) == expected, name)
    check(not info["inversion_allowed"], "SUSTech scope")
    if not info["propagation_supported"]:
        check(info["status"] == "insufficient_windows" and info["diagnostics"]["usable_windows"] == 0
              and info["pinn_epochs"] == 0 and info["phase_speed_mm_s"] is None and not info["holdout_scores"],
              "SUSTech unresolved case")
        return info
    geo = info["spatial_geometry"]
    check(geo["rank"] == 2 and max(geo["condition"], geo["worst_deletion_condition"]) <= geo["limit"]
          and geo["contributing_groups"] >= 5 and not set(info["train_groups"]).intersection(info["holdout_groups"]),
          "SUSTech independent groups and aperture")
    compare(info["phase_speed_mm_s"], 2*math.pi*info["frequency_fitted_hz"]/math.hypot(*info["k_uv_rad_per_mm"]),
            "SUSTech phase speed")
    test = pd.read_csv(folder/"heldout_predictions.csv")
    check(set(test.sample_group) == set(info["holdout_groups"]), "SUSTech held-out identities")
    subsets = dict(all=test, in_hull=test[test.in_train_hull], outside_hull=test[~test.in_train_hull])
    subsets.update(dict(list(test.groupby("phase"))))
    for method in ("harmonic_mm", "pinn_mm"):
        stats = {name: metric(v.eta, v[method]) for name, v in subsets.items()}
        compare(stats, info["holdout_scores"][method], "SUSTech "+method, tol=1e-7)
    return info


def check_sjtu_visual(folder, primary):
    import numpy as np
    import pandas as pd
    from wave_modeling.visual_wave.datasets import SJTURegularAdapter
    from wave_modeling.visual_wave.decoders import compute_metrics

    path = folder/"sjtu_visual"
    ds = SJTURegularAdapter(pkl_path=primary, train_frame_step=5, test_frame_step=2)
    meta = json.loads((path/"benchmark_meta.json").read_text(encoding="utf8"))["sjtu"]
    check(meta["temporal_evaluation"] == ds.pinn_meta and max(ds.tr_frames_sel)+ds.dt_frames <= ds.f_split
          < min(ds.te_frames_sel)-ds.dt_frames, "SJTU visual time split")
    frames = []
    for name in ("benchmark_summary", "decoder_ablation", "geometric_leak_audit"):
        df = pd.read_csv(path/(name+".csv"))
        rows = df.loc[df.dataset == "SJTU_Temporal80_20"]
        ds.verify_result_rows(rows)
        frames.append(rows)
    scores, ablations, _ = frames
    expected = {"D0_Ridge", "D1_PCARidge", "D2_PCAResMLP_MSE", "D2b_PCAResMLP_Huber",
                "D3_PCARidge+UV", "D3b_PCAResMLP+UV", "D4_Ridge+ValCal"}
    check(set(ablations.decoder) == expected and len(ablations) == len(expected), "SJTU decoder suite")
    results = {}
    filename = path/"cache_sjtu_extrap.npz"
    with np.load(filename, allow_pickle=False) as cache, np.load(folder/"temporal/after_points.npz") as temporal:
        ds.verify_prediction_cache(cache, filename, path/"cache_sjtu_mlp.pt")
        check({key[len("ablate_"):] for key in cache.files if key.startswith("ablate_")} == expected,
              "SJTU cached decoder predictions")
        strict = temporal["target_group"] == "training_median"
        np.testing.assert_array_equal(temporal["test"][strict], ds.pinn_te_pts)
        np.testing.assert_allclose(cache["pred_pinn"], temporal["pred"][strict][ds.test_pinn_row_idx],
                                   atol=1e-4, rtol=1e-5)
        def rescore(rows, key, prefix=""):
            check(len(rows) == 1, "duplicate or missing "+key)
            check(cache[key].shape == cache["y_te"].shape, key+" test dimensions")
            actual = compute_metrics(cache[key], cache["y_te"])
            for metric in ("RMSE", "R2"):
                compare(float(rows.iloc[0][prefix+metric]), float(actual[metric]), key+" "+metric, tol=1e-6)
            results[key] = dict(rmse_mm=float(actual["RMSE"]), r2=float(actual["R2"]))
        for label, key in (("0_PINNWaveV2 (Blind Coord Extrap)", "pred_pinn"),
                           ("1_MASK_ONLY L6+12 (3f_diff, leak)", "pred_mask3f"),
                           ("Pixel_Delta (FixedBG, 3f_diff)", "pred_pixel3f"),
                           ("2_DINO_FixedBG L6+12 (2f_causal)", "pred_dino_l612_2fc"),
                           ("2_DINO_FixedBG L6+12 (3f_diff)", "pred_dino_l612_3f")):
            rescore(scores[scores.method == label], key)
        rescore(scores[scores.method == "2_DINO_FixedBG L6+12 (3f_diff)"], "pred_dino_wt", "WT_")
        for key in cache.files:
            if key.startswith("ablate_"):
                rescore(ablations[ablations.decoder == key[len("ablate_"):]], key)
    print(f"Verified SJTU visual and temporal alignment on {len(ds.df_test)} guarded marker queries")
    return dict(n=len(ds.df_test), cohort_sha256=ds.provenance["cohort_sha256"],
                temporal_target=ds.provenance["temporal_target"], marked_scene_only=True,
                image_methods_use_test_images=True, scores=results)


def followup_table(folder, native, sjtu_visual):
    """Small, portable table of the metrics validated from the local rerun."""
    def read(name):
        return json.loads((folder/name).read_text(encoding="utf8"))

    def select(record, *keys):
        return {key: record[key] for key in keys}

    physics = read("physics/sjtu_physics.json")["after"]
    sjtu = select(physics, "trajectory_sha256", "segments", "observations", "adjacent",
                  "c_mm_s", "f_e_hz", "phase_rms_ms", "drift_mm_s", "ideal_drift_mm_s")
    clips = read("short.json")
    sjtu["windows"] = [select(row, "first", "frames", "status", "speed_mm_s") for row in clips["real"]]
    sjtu["interpolation"] = dict(**select(native, "target_sha256", "r2", "c_mm_s", "pde"),
                                 direct=native["scores"]["direct"]["by_distance"]["all"],
                                 grid_supported=native["scores"]["grid_supported"])
    temporal = {}
    for key in ("before", "after"):
        record = read(f"temporal/{key}.json")
        b = record["scores"]["b"]
        def score(row):
            return select(row, "n_te", "rmse", "r2")
        temporal[key] = dict(**select(record, "trajectory_sha256", "train_frac", "epochs"),
                             **select(b, "primary_target", "temporal_counts"), primary=score(b),
                             **{k: score(v) for k, v in b["diagnostic_scores"].items()})
    stereo = {}
    for name in ("sustech_1119_20", "sustech_1119_10", "sustech_1123"):
        info = read(f"geometry/{name}/field_results.json")
        row = select(info, "status", "points_sha256", "phase_speed_mm_s", "propagation_supported",
                     "pinn_epochs", "inversion_allowed")
        row["geometry"] = info.get("spatial_geometry", info.get("diagnostics"))
        row["heldout"] = {k: v["all"] for k, v in info["holdout_scores"].items()}
        stereo[name] = row
    grid = read("visual/grid_diagnostics.json")
    vision = dict(off_bin_control=grid["off_bin_control"]["recovered"])
    for tag in ("r56", "r88"):
        vision[tag] = dict(archived=load("grid_diagnostics")[tag]["windows"]["full"],
                           continuous=grid[tag]["windows"]["full"], stereo=grid[tag]["scores"]["raw"],
                           still=grid[tag]["still"]["full_raw"])
    return dict(sjtu=sjtu, temporal=temporal, sjtu_visual=sjtu_visual, sustech_stereo=stereo, sustech_visual=vision)


def check_followup(base, folder):
    """Check the independent rerun without changing the archived reference estimator."""
    import torch
    from run_full_pipeline import production_stages
    from wave_modeling.compare_filtered_pinn import pde_check
    from wave_modeling.eval_pinn_holdout import evaluate
    from wave_modeling.pinn_v2 import PINNWaveV2
    from wave_modeling.run_real_pinn import file_sha256

    pipeline = folder/"pipeline"
    steps = production_stages(pipeline)
    for step in steps:
        if step.outputs:
            check(step.current(), step.label+" receipt")
    primary = Path(steps[3].outputs[0])
    for path in steps[3].outputs:
        check(file_sha256(path) == file_sha256(base/"stereo"/Path(path).name), "stereo replay "+Path(path).name)
    native = evaluate(pipeline, primary)
    original = load("native_holdouts")["after_segment"]
    for key in ("target_sha256", "split", "scores", "coverage", "c_mm_s"):
        compare(native[key], original[key], "full replay "+key, tol=1e-6)
    ck = torch.load(pipeline/"pinn_real.pt", map_location="cpu", weights_only=False)
    model = PINNWaveV2(ck["bounds"], **ck["arch"])
    model.load_state_dict(ck["model"], strict=True)
    native["pde"] = pde_check(model)
    compare(native["pde"], original["pde"], "rerun PDE", tol=1e-6)
    if (folder/"pipeline_holdout.json").is_file():
        local = json.loads((folder/"pipeline_holdout.json").read_text(encoding="utf8"))
        compare(local, native, "exported rerun holdout", tol=1e-6)
    short = json.loads((folder/"short.json").read_text(encoding="utf8"))
    check(short["trajectory_sha256"] == file_sha256(primary), "rerun short-window source")
    for script, signature in short["source_sha256"].items():
        check(file_sha256(ROOT/"wave_modeling"/script) == signature, script)
    for key in ("real", "synthetic"):
        compare(short[key], load("short_filtered")[key], "rerun "+key, tol=1e-6)
    physics = json.loads((folder/"physics/sjtu_physics.json").read_text(encoding="utf8"))
    compare(physics["after"], load("sjtu_physics")["after"], "physical replay", tol=1e-6)
    for name, source in (("before", base/"stereo/baseline.pkl"), ("after", primary)):
        check_temporal(folder/"temporal", name, source)
    visual_scores = check_sjtu_visual(folder, primary)
    for name in ("sustech_1119_20", "sustech_1119_10", "sustech_1123"):
        case = check_geometry(folder/"geometry"/name)
        check(case["propagation_supported"] == (name != "sustech_1123"), name+" propagation decision")
    visual = folder/"visual"
    grid = json.loads((visual/"grid_diagnostics.json").read_text(encoding="utf8"))
    replay = json.loads((visual/"replay_check.json").read_text(encoding="utf8"))
    cache, pred = visual/"visual/visual_physics_grid_cache.npz", visual/"mode_predictions.npz"
    check(file_sha256(cache) == grid["grid_sha256"] and file_sha256(pred) == grid["predictions_sha256"]
          and grid["grid_payload_sha256"] == replay["replay_payload_sha256"]
          and replay["models_sha256"] == load("replay_check")["models_sha256"], "R56/R88 replay identity")
    check_grid_tables(grid)
    for key in ("single_wave_control", "off_bin_control"):
        control = grid[key]
        compare(control["recovered"]["apparent_m_s"], control["input_deep_speed_m_s"], key, tol=1e-6)
        check(control["recovered"]["exceeds_limit"] is False, key+" spurious excess")
    check_grid_artifacts(cache, pred, grid, archived=False)
    compare(followup_table(folder, native, visual_scores), load("followup/summary"), "published followup", tol=1e-6)
    print("Verified fresh production receipts, native scores, temporal strata, SUSTech geometry and current grids")


def verify(folder=None, forliu_reference=None):
    physics, audit = load("sjtu_physics"), load("selection_audit")
    before, after = physics["before"], physics["after"]
    a, b = before["trajectory_sha256"], after["trajectory_sha256"]
    check(a == audit["source_sha256"] and b == audit["fingerprints"]["trajectory_sha256"], "trajectory hashes")
    check(a != b and audit["retained"] + audit["rejected"] == audit["source_points"], "selection totals")
    check(audit["retained"] + audit["rejected_path"] + audit["rejected_epipolar"] == 376971, "rejection counts")
    for row, key in [(before, "original"), (after, "common_after")]:
        counts = audit["minimum_30"][key]
        check(counts["segments"] == row["segments"] and counts["points"] == row["observations"], key)
        for field in ("over15", "over30"):
            check(counts[field] == row["adjacent"][field], key+field)
        check(math.isclose(row["wavelength_mm"]*row["f_e_hz"], row["c_mm_s"], rel_tol=1e-8), "Euler frame")
    check(before["adjacent"]["over15"] == 1742 and after["adjacent"]["over15"] == 0, "adjacent steps")
    check(load("gate_sensitivity")["audit_sha256"] == audit["selection_sidecar_sha256"], "mask replay")
    repeat = load("orbit_holdout")
    check(repeat["source_sha256"] == a and repeat["selection_sidecar_sha256"] == audit["selection_sidecar_sha256"], "block source")
    for key in ("raw", "filtered"):
        rows = [r[key] for r in repeat["blocks"]]
        n = sum(x["n"] for x in rows)
        rms = math.sqrt(sum(x["n"]*x["rms_3d_mm"]**2 for x in rows)/n)
        check(n == repeat["pooled"][key]["n"] == 344507 and math.isclose(rms, repeat["pooled"][key]["rms_3d_mm"]), key)
    for key, digest in (("before", a), ("estimator", a), ("filtered", b)):
        clips = load("short_"+key)
        check(clips["trajectory_sha256"] == digest, key)
        speed = [s["speed_mm_s"] for s in clips["real"] if s["frames"] == 110]
        check(len(speed) == 3 and (min(speed) > 2300 if key == "before" else
              max(abs(v-after["c_mm_s"]) for v in speed) < 4), "110-frame windows")
    passed = [s for s in clips["synthetic"] if s["status"] == "ok"]
    check(len(passed) == 41 and all(abs(s["speed_mm_s"]/s["true_mm_s"]-1) < 1e-6 for s in passed), "synthetic")
    check(load("cleaned_time_deletion")["trajectory_sha256"] == b and load("bootstrap")["boot_valid"] == 400, "resamples")
    cases = [c for c in load("resolution")["cases"] if c["held_out"]]
    check(sum(c["trial_count"] for c in cases) == 500 and sum(c["99"]["false_positive"] for c in cases) == 0, "null trials")
    sparse = load("sparse_selection")["runs"]
    for mode, n, ci in (("matched", 1, 0), ("segments", 5, 2)):
        r = [x["filtered"] for x in sparse if x["mode"] == mode]
        check(len(r) == 5 and sum(x["status"] == "ok" for x in r) == n and
              sum(x.get("ci_available", False) for x in r) == ci, mode)
    check(load("visibility_selection")["method_status"]["new_stereo_and_estimator"]["status"] != "ok", "sampling")
    old_grid = load("support_before")["segment_median"]
    check(old_grid["scores"]["grid_raw"]["by_distance"]["inside"]["n"] -
          old_grid["scores"]["grid_supported"]["n"] == 352, "unsupported corners")
    files = {"stereo/baseline.pkl": a, "stereo/trajectories_3d_v3nf_hung_dino.pkl": b,
             "stereo/trajectories_3d_v3nf_hung_dino_dy.npz": audit["selection_sidecar_sha256"],
             "stereo/trajectories_3d_v3nf_hung_dino_ids.pkl": audit["selected_ids_sha256"]}
    native = load("native_holdouts")
    for mode, score in native.items():
        check(score["trajectory_sha256"] == (b if mode.startswith("after") else a), mode)
        check(score["coverage"]["strict_points"] == score["scores"]["grid_supported"]["n"], mode)
        files["final/"+mode+"/pinn_real.pt"] = score["checkpoint_sha256"]
        files["final/"+mode+"/final_field.npz"] = score["grid_sha256"]
    for name, sub in (("paired", "final/paired"), ("paired_frozen", "paired")):
        p = load(name)
        check_paired_table(p, name)
        check(p["filtered_sha256"] == b and p["baseline_sha256"] == a, name)
        check(p["original_split"]["shared_clusters"] == 0 and p["test_points"] == 72488 and
              p["target_sha256"] == native["before_cluster"]["target_sha256"], "fixed test labels")
        lo, hi = p["paired_ci95"]["after_minus_before_mm"]
        check(lo < 0 < hi and p["paired_ci95"]["test_clusters"] == 187, "paired interval")
        files["before_cluster/pinn_real.pt"] = p["reference_checkpoint_sha256"]
        files[sub+"/paired_train_only.pt"] = p["paired_model_sha256"]
        files[sub+"/paired_points.npz"] = p["paired_points_sha256"]
    grid, replay = load("grid_diagnostics"), load("replay_check")
    check_grid_tables(grid)
    check(grid["grid_payload_sha256"] == replay["replay_payload_sha256"], "grid provenance")
    control = grid["single_wave_control"]
    check(control["nodes"] == 140 and control["frames"] == 256 and
          math.isclose(control["recovered"]["apparent_m_s"], control["input_deep_speed_m_s"], rel_tol=1e-6),
          "single wave on same aperture")
    for variant in ("r56", "r88", "r56_r88"):
        g = grid[variant]
        w = g["windows"]["full"]
        check(g["marked_scene_only"] and not g["inversion_allowed"] and not w["inversion_allowed"], variant)
        check(g["imposed_airy_max_relative_error"] < 1e-10, "imposed dispersion")
        check(w["apparent_m_s"] > 9.81/(2*math.pi*w["f_hz"]) and w["exceeds_limit"], variant)
        check(g["scores"]["raw"]["n"] == 1391 and g["scores"]["raw"]["clusters"] == 12, "stereo cohort")
    files["visual/visual_physics_grid_cache.npz"] = grid["grid_sha256"]
    files["final/sustech/mode_predictions.npz"] = grid["predictions_sha256"]
    for f, digest in replay["models_sha256"].items():
        files["visual/"+f] = digest
    audit = load("forliu_paired_audit")
    check_forliu_tables(audit)
    if folder:
        folder = Path(folder).resolve()
        for path, expected in files.items():
            h = hashlib.sha256()
            with (folder/path).open("rb") as src:
                for chunk in iter(lambda: src.read(1024*1024), b""):
                    h.update(chunk)
            check(h.hexdigest() == expected, path)
        print(f"Verified {len(files)} binary artifacts")
        sys.path.insert(0, str(ROOT))
        check_pinn_artifacts(folder, native)
        check_grid_artifacts(folder/"visual/visual_physics_grid_cache.npz",
                             folder/"final/sustech/mode_predictions.npz", grid, archived=True)
        check_forliu_artifacts(folder, forliu_reference, audit)
    print("Verified SJTU trajectories, short windows, sparsity, paired PINN, SUSTech and For Liu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--forliu-reference", type=Path, help="Original For Liu full prediction directory")
    parser.add_argument("--followup", type=Path, help="Independent full-pipeline and visual rerun directory")
    args = parser.parse_args()
    if args.followup and not args.artifacts:
        parser.error("--followup compares the rerun against the original --artifacts directory")
    verify(args.artifacts, args.forliu_reference)
    if args.followup:
        check_followup(args.artifacts.resolve(), args.followup.resolve())
