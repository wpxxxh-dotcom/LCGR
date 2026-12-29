"""Recompute paired time-block intervals from aggregate data. Requires NumPy."""
import csv
from pathlib import Path

import numpy as np

from summarize import DURATIONS, YEARS, load_rows


HERE = Path(__file__).resolve().parent
STRATA = [(key, year) for key, years in YEARS.items() for year in years]
SCOPES = ("Overall", "M1", "M2", "GOCE")
REFERENCES = ("linear", "local_mean", "knn", "rf", "saits", "brits", "t1")
MATCHED = ("ridge", "elastic", "huber")
FIELDS = ("n", "lcgr", *REFERENCES, *MATCHED, "elastic_raw", "ridge_near",
          "ridge_history", "gi_raw", "gi", "ga_raw", "ga", "ti_raw", "ti", "ta_raw")


def load_totals():
    with (HERE / "block_totals.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    expected = [(k, y, b, d) for k, y in STRATA for b in range(2, 12) for d in DURATIONS]
    actual = [(r["key"], int(r["year"]), int(r["block"]), int(r["minutes"])) for r in rows]
    if actual != expected:
        raise ValueError("Unexpected block keys or order.")
    data = np.array([[float(row[name]) for name in FIELDS] for row in rows])
    count = data[:, 0]
    if not np.isfinite(data).all() or data.min() < 0 or np.any(count != np.floor(count)):
        raise ValueError("Invalid count or score sum.")
    if np.any(data[count == 0] != 0):
        raise ValueError("An empty block contains scores.")
    return data.reshape(6, 10, 4, -1)


def scenario_means(data, weights):
    # One draw count per dataset-year and 30-day block. All methods and all
    # durations share these counts. Divide only after summing the selected blocks.
    totals = np.einsum("rsb,sbdf->rsdf", weights, data)
    n = totals[..., 0]
    if n.min() <= 0:
        raise ValueError("A resampled scenario is empty.")
    means = {field: totals[..., j] / n for j, field in enumerate(FIELDS) if j}
    return n, means


def check_means(counts, means):
    for row in load_rows():
        index = (0, STRATA.index((row["key"], row["year"])), DURATIONS.index(row["minutes"]))
        if counts[index] != row["n"]:
            raise ValueError("Scenario count mismatch.")
        for key in ("lcgr", *MATCHED):
            np.testing.assert_allclose(means[key][index], row[key], rtol=1e-11, atol=1e-13)


def contrasts(m):
    # Each output column is one paired contrast. Row 0 is the observed estimate.
    def scopes(values):
        return np.column_stack([x.mean(axis=(1, 2)) for x in
                                (values, values[:, :2], values[:, 2:4], values[:, 4:])])

    def durations(values):
        return np.column_stack([values.mean(axis=(1, 2)), values.mean(axis=1)])

    families = {}
    for group, names in (("reference", REFERENCES), ("matched", MATCHED)):
        families[group] = {name: scopes(m[name] - m["lcgr"]) for name in names}
    families["scenario"] = {name: (m[name] - m["lcgr"]).reshape(-1, 24) for name in REFERENCES}
    families["timing"] = {"earlier - local ridge": scopes(m["ridge_history"] - m["ridge_near"])}
    ablation = {}
    for suffix in ("_raw", ""):
        gi, ga, ti = (m[name + suffix] for name in ("gi", "ga", "ti"))
        ta = m["ta_raw" if suffix else "lcgr"]
        for label, values in (("TA - TI", ta-ti), ("TA - GA", ta-ga),
                              ("GA - GI", ga-gi), ("TI - GI", ti-gi),
                              ("interaction", (ta-ti)-(ga-gi))):
            ablation[label + (" raw" if suffix else " clipped")] = scopes(values)
    for name in ("gi", "ga", "ti", "ta"):
        ablation[name + " clipped - raw"] = scopes(m["lcgr" if name == "ta" else name] - m[name + "_raw"])
    families["components"] = ablation
    raw = durations(m["elastic_raw"] - m["ta_raw"])
    clipped = durations(m["elastic"] - m["lcgr"])
    families["duration"] = {"raw": raw, "clipped": clipped, "raw - clipped": raw - clipped}
    return families


def simultaneous(columns):
    matrix = np.column_stack(list(columns.values()))
    point, draws = matrix[0], matrix[1:]
    se = draws.std(axis=0, ddof=1)
    if np.any(se <= 0):
        raise ValueError("No variation in one or more bootstrap contrasts.")
    max_deviation = np.max(np.abs((draws - point) / se), axis=1)
    margin = np.quantile(max_deviation, 0.95) * se
    array = np.stack([point, point - margin, point + margin], axis=-1)
    return dict(zip(columns, np.split(array, len(columns))))


def analyse(data, weights):
    if weights.shape != (2000, 6, 10) or weights.dtype != np.uint8:
        raise ValueError("Invalid bootstrap weights.")
    counts, means = scenario_means(data, np.concatenate([np.ones((1, 6, 10)), weights]))
    check_means(counts, means)
    return {key: simultaneous(col) for key, col in contrasts(means).items()}


def main():
    data = load_totals()
    with np.load(HERE / "paired_weights.npz", allow_pickle=False) as archive:
        for days in (60, 30, 90):
            results = analyse(data, archive[f"days_{days}"])
            print(f"\n{days}-day blocks | 2,000 draws | simultaneous 95% intervals")
            for group, table in results.items():
                if group == "duration" and days != 60:
                    continue
                labels = ("Overall", "15 min", "60 min", "240 min", "720 min") if group == "duration" else SCOPES
                if group == "scenario":
                    separate = np.vstack(list(table.values()))
                    excludes = (separate[:, 1] > 0) | (separate[:, 2] < 0)
                    print(f"\n{group} | {excludes.sum()} of 168 intervals exclude zero")
                    continue
                print(f"\n{group} | {len(labels)*len(table)} contrasts")
                for name, values in table.items():
                    for scope, (point, low, high) in zip(labels, values):
                        print(f"{name:<26} {scope:<8} {point: .6f} [{low: .6f}, {high: .6f}]")


if __name__ == "__main__":
    main()

