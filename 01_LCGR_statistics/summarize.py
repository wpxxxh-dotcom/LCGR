"""Recompute the equal-scenario summaries and ranks from scenario_means.csv."""
import csv
import math
from pathlib import Path
from statistics import fmean


METHODS = ("lcgr", "ridge", "elastic", "huber")
DURATIONS = (15, 60, 240, 720)
YEARS = {"M1": (2001, 2002), "M2": (2001, 2002), "GOCE": (2012, 2013)}


def load_rows():
    source = Path(__file__).with_name("scenario_means.csv")
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["key", "year", "minutes", "n", *METHODS]:
            raise ValueError("Unexpected header in scenario_means.csv")
        rows = list(reader)
    expected = {(k, y, d) for k, years in YEARS.items() for y in years for d in DURATIONS}
    for row in rows:
        for field in ("year", "minutes", "n"):
            row[field] = int(row[field])
        for method in METHODS:
            row[method] = float(row[method])
            if not math.isfinite(row[method]) or row[method] < 0:
                raise ValueError("Each NRMSE must be finite and nonnegative.")
        scenario = (row["key"], row["year"], row["minutes"])
        if row["n"] < 1 or scenario not in expected:
            raise ValueError(f"Invalid or duplicate scenario {scenario}")
        expected.remove(scenario)
    if expected or sum(r["n"] for r in rows) != 432580:
        raise ValueError("Incomplete set of scenarios or unexpected task count.")
    return rows


def summarize(label, rows):
    # The task counts describe the sample. Each scenario has the same weight.
    means = {m: fmean(r[m] for r in rows) for m in METHODS}
    gain = means["elastic"] - means["lcgr"]
    reduction = 100 * gain / means["elastic"]
    ranks = [1 + sum(r[m] < r["lcgr"] for m in METHODS) for r in rows]
    print(f"{label:<9} {len(rows):>2} {sum(r['n'] for r in rows):>7} "
          + " ".join(f"{means[m]:>9.6f}" for m in METHODS)
          + f" {gain:>10.6f} {reduction:>8.2f}% {ranks.count(1):>5} {ranks.count(2):>6}")


def main():
    rows = load_rows()
    print("Group      N   Tasks      LCGR     Ridge   Elastic     Huber    E minus L   Gain   First Second")
    summarize("Overall", rows)
    for duration in DURATIONS:
        summarize(f"{duration} min", [r for r in rows if r["minutes"] == duration])
    print()
    print("Scenarios with another method ahead of LCGR")
    for r in rows:
        better = [m for m in METHODS if r[m] < r["lcgr"]]
        if better:
            best = min(better, key=r.get)
            print(f"{r['key']} {r['year']} {r['minutes']} min | LCGR rank {len(better)+1} | "
                  f"best method {best} | LCGR minus best {r['lcgr']-r[best]:.6f}")


if __name__ == "__main__":
    main()
