"""Check one study gap per dataset, year and duration using local arrays."""

import os

# Set thread counts before NumPy loads its numerical libraries.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lcgr import align_auxiliary, reconstruct_window

ROOT = Path(__file__).resolve().parent


def load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def run_case(data, row, config):
    key, year = row["dataset"], row["year"]
    cfg = config[key]
    names = cfg["names"]
    ti = names.index(row["channel"])
    directory = Path(data) / key / year

    start = int(row["start_seconds"])
    end = start + int(row["minutes"]) * 60
    base = int(np.datetime64(year + "-01-01", "s").astype(np.int64))
    dt, size = cfg["step"], cfg["window"]
    width = int(np.ceil((end - start) / dt))
    offset = (start - base) // dt + width // 2 - size // 2
    grid = base + (offset + np.arange(size)) * dt
    local = slice(offset, offset + size)

    mask = None
    if key == "GOCE":
        matrix = load(directory / "observations.npy")
        valid = load(directory / "observed.npy")
        if (
            valid.dtype.kind != "b"
            or matrix.shape != valid.shape
            or matrix.shape[1] != len(names)
        ):
            raise ValueError("Check GOCE mask, observations and column count.")
        ix = np.flatnonzero(valid[:, ti])
        t, v = base + ix * dt, matrix[ix, ti].astype(float)
        peer = np.arange(len(names)) != ti
        mask = valid[local, ti]
        x = np.where(
            valid[local][:, peer], matrix[local][:, peer].astype(float), np.nan
        )
    else:
        t, v = load(directory / (names[ti] + ".npy"))
        columns = []
        for j, name in enumerate(names):
            if j == ti:
                continue
            # Include the full last grid second and a neighbor on each side.
            times, values = load(directory / (name + ".npy"))
            i, h = np.searchsorted(times, [grid[0], grid[-1] + 1])
            sl = slice(max(0, i - 1), h + 1)
            columns.append(align_auxiliary(times[sl], values[sl], grid))
        x = np.column_stack(columns)

    holdout = (t >= start) & (t < end)
    if int(holdout.sum()) != int(row["n_readings"]):
        raise ValueError("Target record count differs from the reference case.")

    # Use the held-out times for prediction and the values for scoring.
    result = reconstruct_window(
        t[~holdout], v[~holdout], grid, x, start, end, t[holdout], observed_target=mask
    )
    scale = cfg["score_sd"][ti]
    score = float(np.sqrt(np.mean((result.values - v[holdout]) ** 2)) / scale)
    return score, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="Root containing M1, M2 and GOCE folders"
    )
    args = parser.parse_args()
    config = json.loads((ROOT / "channels.json").read_text(encoding="utf-8"))
    with (ROOT / "check_cases.csv").open(encoding="utf-8", newline="") as stream:
        cases = list(csv.DictReader(stream))
    errors = []
    for row in cases:
        actual, result = run_case(args.data, row, config)
        expected = float(row["archived_nrmse"])
        errors.append(abs(actual - expected))
        print(
            row["dataset"],
            row["year"],
            row["channel"],
            row["minutes"],
            f"NRMSE={actual:.12g} abs_diff={errors[-1]:.3g}",
            f"iterations={result.diagnostics['n_iter']}",
        )
    print(f"{len(errors)} cases. Max absolute NRMSE difference: {max(errors):.6g}")
    if len(errors) != 24 or not np.all(np.isfinite(errors)) or max(errors) > 1e-8:
        raise SystemExit(
            "Check data preparation, channel order and numerical environment."
        )


if __name__ == "__main__":
    main()
