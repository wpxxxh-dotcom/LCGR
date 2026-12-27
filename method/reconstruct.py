import numpy as np

from method.student_t_ard import predict


def _standardize_auxiliary(x, support):
    """Estimate fill values, means and scales from the fitting rows."""
    if np.isnan(x).any():
        valid = np.isfinite(x)
        median = np.zeros(x.shape[1])
        for j in range(x.shape[1]):
            use = support & valid[:, j]
            if use.any():
                median[j] = np.median(x[use, j])
        x = np.where(valid, x, median)

    center = x[support].mean(axis=0)
    scale = x[support].std(axis=0)
    return (x - center) / np.where(scale > 0, scale, 1.0)


def reconstruct(target, auxiliary, *, support, gap, history, flank_size):
    """Fit on the support rows and bound the predictions in target units."""
    x = _standardize_auxiliary(auxiliary, support)
    y = target[support]
    # Roundoff can give a constant series such as 0.1 a nonzero standard deviation.
    if np.ptp(y) == 0:
        center, scale = float(y[0]), 1.0
    else:
        center, scale = float(y.mean()), float(y.std()) or 1.0

    fitted, diagnostics = predict(x[support], (y - center) / scale, x[gap])
    prediction = fitted * scale + center

    low, high = float(y.min()), float(y.max())
    if history.size:
        low = min(low, float(history.min()))
        high = max(high, float(history.max()))

    # Pool the two flanks before computing the three-sigma margins.
    a, b = gap.start, gap.stop
    flank = np.r_[target[a - flank_size : a], target[b : b + flank_size]]
    low = max(low, float(flank.min() - 3 * flank.std()))
    high = min(high, float(flank.max() + 3 * flank.std()))
    if low > high:
        raise ValueError("Empty visible range.")
    return np.clip(prediction, low, high), diagnostics
