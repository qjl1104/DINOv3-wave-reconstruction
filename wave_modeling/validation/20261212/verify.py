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


def verify_forliu_folds(meta):
    """Bind each five-fold record to its outer training groups and held-out identities."""
    seeds, fractions = (42, 43, 44), (.05, .10, .25, 1.)
    expected = {(s, f) for s in seeds for f in fractions}
    check(meta["seeds"] == list(seeds) and meta["fractions"] == list(fractions),
          "Wrong For Liu sampling design")

    def indexed(records):
        table = {(r["seed"], r["fraction"]): r for r in records}
        check(len(records) == len(table) and set(table) == expected,
              "Duplicate, missing or unexpected For Liu setting")
        return table

    def identities(ids):
        check(ids and all(type(i) is int and i >= 0 for i in ids)
              and len(ids) == len(set(ids)), "Invalid or duplicate For Liu group ID")
        return set(ids)

    outer = indexed(meta["swallow_audit"])
    inner = indexed(meta["fold_audit"])
    for seed in seeds:
        test = identities(outer[seed, 1.]["test_groups"])
        previous = set()
        for fraction in fractions:
            row = outer[seed, fraction]
            train = identities(row["train_groups"])
            check(previous <= train and test == identities(row["test_groups"])
                  and train.isdisjoint(test), "Non-nested or overlapping outer groups")
            check(len(train) == row["n_train_groups"] <= row["selected_groups"]
                  and len(test) == row["n_test_groups"]
                  and round(fraction * row["pool_groups"]) == row["selected_groups"],
                  "Inconsistent For Liu group counts")
            previous = train
            folds = inner[seed, fraction]["folds"]
            check(len(folds) == len({f["key"] for f in folds}) == 5,
                  "Duplicate or missing For Liu validation fold")
            seen = set()
            for fold in folds:
                fit = identities(fold["train_groups"])
                held = identities(fold["valid_groups"])
                check(held.isdisjoint(seen) and held.isdisjoint(fit), "Overlapping inner groups")
                check(fit | held == train and test.isdisjoint(fit | held),
                      "For Liu inner identities differ from outer training groups")
                seen.update(held)
            check(seen == train, "Missing inner validation groups")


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
    verify_forliu_folds(meta)


if __name__ == "__main__":
    verify_pinn()
    verify_visual()
    verify_forliu()
    print("Verified PINN strata, SUSTech checked predictions and For Liu grouped summaries.")
