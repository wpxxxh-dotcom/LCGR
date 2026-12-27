"""Local cross-channel gap reconstruction for satellite telemetry."""

from dataclasses import dataclass

import numpy as np

from method.reconstruct import reconstruct as _reconstruct


@dataclass
class Reconstruction:
    times: np.ndarray
    values: np.ndarray
    grid_times: np.ndarray
    grid_values: np.ndarray
    diagnostics: dict


def align_auxiliary(times, values, grid):
    """Resample one M1/M2 auxiliary channel using the study's time convention."""
    t, v = np.asarray(times, float), np.asarray(values, float)
    if (
        t.ndim != 1
        or v.shape != t.shape
        or not t.size
        or np.any(np.diff(t) < 0)
        or not np.isfinite(t).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Supply finite, ordered auxiliary readings.")
    return np.interp(grid, np.floor(t), v).astype(np.float32)


def reconstruct_window(
    target_times,
    target_values,
    grid,
    auxiliary,
    start,
    end,
    output_times=None,
    *,
    observed_target=None,
):
    """Fit on nearby observations and return clipped predictions in target units.

    All times are in seconds. The gap starts on the grid and excludes its
    end, which may fall between grid points. Target readings inside the gap
    are discarded before interpolation.

    Each row of auxiliary corresponds to a grid point. Use NaN for missing
    values and exclude the target column. For GOCE, pass a Boolean mask in
    observed_target. Otherwise the fit uses every grid point outside the gap.
    Predictions default to grid times in the gap.
    """
    t, v = np.asarray(target_times, float), np.asarray(target_values, float)
    grid = np.asarray(grid, float)
    x = np.asarray(auxiliary, float)
    if (
        t.ndim != 1
        or v.shape != t.shape
        or not np.isfinite(t).all()
        or np.any(np.diff(t) < 0)
    ):
        raise ValueError("Target times and values must be matching ordered vectors.")
    if grid.ndim != 1 or grid.size < 3 or not np.isfinite(grid).all():
        raise ValueError("Expected a finite local time grid.")
    dt = int(round(grid[1] - grid[0]))
    if dt < 1 or dt > 7200 or 7200 % dt or not np.all(np.diff(grid) == dt):
        raise ValueError("Grid spacing must be uniform and divide 7200 seconds.")
    if x.ndim != 2 or len(x) != len(grid) or not x.shape[1] or np.isinf(x).any():
        raise ValueError(
            "Expected a time-by-channel auxiliary matrix without infinities."
        )
    if not grid[0] < start < end <= grid[-1]:
        raise ValueError("The local window must bracket the gap.")
    a, b = np.searchsorted(grid, [start, end])
    flank_size = 7200 // dt
    if grid[a] != start or a < flank_size or b + flank_size > len(grid):
        raise ValueError(
            "Align the start to the grid and include two hours on each side."
        )

    # A masked reading may contain a finite fill value.
    keep = ((t < start) | (t >= end)) & np.isfinite(v)
    if observed_target is None:
        fit = np.ones(len(grid), dtype=bool)
    else:
        fit = np.asarray(observed_target)
        if fit.shape != grid.shape or fit.dtype.kind != "b":
            raise ValueError("observed_target must be a Boolean vector on the grid.")
        fit = fit.copy()
        keep &= ~np.isin(t, grid[~fit])
    t, v = t[keep], v[keep]
    if len(t) < 2 or t[0] > grid[0] or t[-1] < grid[-1]:
        raise ValueError("Visible target records must span the entire local grid.")

    edge = np.searchsorted(t, start)
    target = np.interp(grid, t, v)
    gap = slice(a, b)
    fit[gap] = False
    if fit.sum() < 2:
        raise ValueError(
            "The regression requires at least two visible support positions."
        )
    if observed_target is not None and not np.isin(grid[fit], t).all():
        raise ValueError("The target mask marks a support time with no target reading.")

    gap_times = grid[gap]
    times = (
        gap_times.copy() if output_times is None else np.asarray(output_times, float)
    )
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or np.any(times < start)
        or np.any(times >= end)
    ):
        raise ValueError("Request finite evaluation times inside [start, end).")

    i, j = np.searchsorted(t, [start - 48 * 86400, start - 3 * 86400])
    prediction, info = _reconstruct(
        target,
        x,
        support=fit,
        gap=gap,
        history=v[i:j],
        flank_size=flank_size,
    )

    # Anchor the interpolation at the nearest observed target on each side.
    values = np.interp(
        times,
        np.r_[t[edge - 1], gap_times, t[edge]],
        np.r_[v[edge - 1], prediction, v[edge]],
    )
    info.update(support_size=int(fit.sum()), history_count=int(j - i))
    return Reconstruction(times.copy(), values, gap_times.copy(), prediction, info)
