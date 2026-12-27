"""Reconstruct a four-hour gap in synthetic telemetry."""

import numpy as np

from lcgr import reconstruct_window


def sample():
    rng = np.random.default_rng(830)
    grid = np.arange(128) * 600
    x = np.column_stack(
        [
            np.sin(np.arange(128) / 9),
            (np.arange(128) % 16 < 7).astype(float),
            rng.normal(size=128),
        ]
    )
    y = 2 + 0.3 * x[:, 0] - 0.7 * x[:, 1] + rng.normal(0, 0.025, len(grid))
    return grid, x, y, grid[52], grid[76]


def main():
    t, x, y, start, end = sample()
    missing = (t >= start) & (t < end)
    result = reconstruct_window(
        t[~missing], y[~missing], t, x, start, end, observed_target=~missing
    )
    print("Visible support:", result.diagnostics["support_size"])
    print("Iterations:", result.diagnostics["n_iter"])
    print("First five predictions:", np.round(result.values[:5], 6))
    rmse = np.sqrt(np.mean((result.values - y[missing]) ** 2))
    print(f"Synthetic RMSE in target units: {rmse:.8f}")


if __name__ == "__main__":
    main()
