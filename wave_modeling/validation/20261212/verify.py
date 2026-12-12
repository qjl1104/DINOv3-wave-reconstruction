"""Validate published numeric tables with the Python standard library."""
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def close(a, b, context):
    check(math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-7), context)


def verify_pinn():
    result = json.loads((ROOT / "pinn_holdouts.json").read_text(encoding="utf-8"))
    for split in ("segment", "cluster"):
        a, b = (result[f"{split}_{method}"] for method in ("median", "harmonic"))
        check(a["target_sha256"] == b["target_sha256"] and a["split"] == b["split"], split)
        if split == "cluster":
            check(a["split"]["shared_clusters"] == 0, "Shared training clusters")
        for run in (a, b):
            for scores in run["scores"].values():
                distance = scores["by_distance"]
                total = distance["all"]
                parts = [distance[k] for k in ("inside", "outside")]
                check(sum(p["n"] for p in parts) == total["n"], "Missing distance cells")
                close(sum(p["n"]*p["rmse_mm"]**2 for p in parts),
                      total["n"]*total["rmse_mm"]**2, "Support RMSE")
                lengths = scores["by_length"]
                check(sum(lengths[k]["points"] for k in ("short", "long", "mixed")) == total["n"],
                      "Missing length strata")


def verify_visual():
    meta = json.loads((ROOT / "traditional/sustech_benchmark_meta.json").read_text(encoding="utf-8"))
    folds = meta["sustech"]["folds"]
    check({f["key"] for f in folds} == {"tr16_fold", "tr14_fold"}, "Missing training window")
    for fold in folds:
        check(set(fold["valid_groups"]).isdisjoint(fold["train_groups"]), "Shared SUSTech cluster")
    for r in (56, 88):
        rows = read_rows(f"r{r}_guarded_checked.csv")
        keys = {(row["frame"], row["seg_id"], row["u_mm"], row["v_mm"]) for row in rows}
        check(len(rows) == len(keys) == 1391, "Incomplete or duplicate stencil rows")
        for row in rows:
            check(row["provenance"] == "v4_signed_grid" and row["fallback"] == "False", "Wrong grid")
            status = ("unsupported" if row["supported"] == "False" else
                      "overlap" if float(row["overlap_weight"]) > 0 else
                      "unknown" if float(row["unknown_weight"]) > 0 else "checked")
            check(status == row["status"], "Inconsistent footprint audit")
            for k in ("visual", "mask_only", "b0"):
                keep = status == "checked" and (k != "b0" or row["b0_footprint"] == "pass")
                check(bool(row[k]) == keep, f"Invalid {k} support")
        summary = {x["subset"]: x for x in read_rows(f"r{r}_stencil_summary.csv") if x["template"] == "Guarded"}
        for name, key in (("all_checked", "visual"), ("checked_with_b0", "b0")):
            valid = [x for x in rows if x[key]]
            tab = summary[name]
            check(len(valid) == int(tab["n"]) > 0, name)
            for channel in ("visual", "mask_only"):
                mse = sum((float(x[channel])-float(x["eta_mm"]))**2 for x in valid)/len(valid)
                close(math.sqrt(mse), tab[f"sync_{channel}_raw_rmse"], name)
            if key == "b0":
                mse = sum((float(x["b0"])-float(x["eta_mm"]))**2 for x in valid)/len(valid)
                close(math.sqrt(mse), tab["b0_rmse"], name)


def verify_forliu():
    groups = {}
    for row in read_rows("forliu_blind_sparse_by_seed.csv"):
        key = (row["sparsity_pct"], row["method"])
        bucket = groups.setdefault(key, {})
        check(row["seed"] not in bucket, "Duplicate method and seed")
        bucket[row["seed"]] = row
    summary = read_rows("forliu_blind_sparse_summary.csv")
    check(len(summary) == len(groups) == 44, "Missing For Liu method")
    for row in summary:
        key = (row["sparsity_pct"], row["method"])
        seeds = groups.pop(key)
        check(set(seeds) == {"42", "43", "44"}, str(key))
        for metric in ("Common_RMSE", "Common_R2", "WT_RMSE"):
            values = [float(x[metric]) for x in seeds.values() if x[metric]]
            if not values and metric == "WT_RMSE" and key[1].startswith("0_"):
                continue
            check(len(values) == 3, str(key))
            close(sum(values)/3, row[metric], f"{metric} {key}")
    meta = json.loads((ROOT / "forliu_blind_sparse_meta.json").read_text(encoding="utf-8"))
    check(len(meta["fold_audit"]) == 12, "Missing inner fold records")
    for setting in meta["fold_audit"]:
        seen = set()
        check(len(setting["folds"]) == 5, "Missing validation fold")
        for fold in setting["folds"]:
            held = set(fold["valid_groups"])
            check(held and held.isdisjoint(seen) and held.isdisjoint(fold["train_groups"]),
                  "Overlapping training or validation clusters")
            seen.update(held)
        for fold in setting["folds"]:
            check(seen == set(fold["train_groups"]) | set(fold["valid_groups"]), "Missing fold group")


if __name__ == "__main__":
    verify_pinn()
    verify_visual()
    verify_forliu()
    print("Verified PINN strata, SUSTech checked predictions and For Liu grouped summaries.")
