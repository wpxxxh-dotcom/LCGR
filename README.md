# LCGR | Local cross-channel gap reconstruction

LCGR reconstructs missing satellite telemetry after the target channel resumes.
It fits a local regression to readings on both sides of the gap, then estimates
the missing values from other channels recorded during the interruption.

## Run the four-hour example

From this directory, run the following commands in a virtual environment. The tested versions
are Python 3.13.5, NumPy 2.1.3 and SciPy 1.15.3.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest -v
```

[example.py](example.py) generates 128 readings at ten-minute intervals. It withholds
24 consecutive target values, fits the model on the remaining 104 and compares the
predictions with the withheld values. The script uses a fixed random seed.

```text
Visible support: 104
Iterations: 500
First five predictions: [1.147993 1.177889 1.208972 1.948684 1.981622]
Synthetic RMSE in target units: 0.02671766
```

On this series, the solver reaches 500 iterations before it meets the convergence
criterion. The eight tests in [test_lcgr.py](test_lcgr.py) use synthetic data too.

## Reconstruct a gap

The example uses the same time grid for all channels. To try the Python interface,
use `sample()` to generate the arrays and pass only the visible target readings.

```python
from example import sample
from lcgr import reconstruct_window

grid, X, y, start, end = sample()
visible = (grid < start) | (grid >= end)
result = reconstruct_window(
    grid[visible], y[visible], grid, X, start, end, observed_target=visible
)
print(result.times[:5])
print(result.values[:5])
```

For your own data, the first two arguments are the ordered target times and their
corresponding values. All times use seconds on a common axis. LCGR discards any target
readings in `[start, end)` before interpolation. The visible readings must span the grid.

Choose a uniform `grid` with at least two hours on each side of the gap. The step must
be a positive integer that divides 7,200 seconds. Align `start` with a grid point.
The exclusive endpoint `end` can fall between points. For example, a 15-minute gap
on a ten-minute grid includes the points at 0 and 10 minutes from the start.

### Prepare the channels

Each row of `X` corresponds to a grid time. Each column holds one auxiliary channel.
Keep the target separate. The study used the following settings.

| Dataset | Grid points | Step | Target observations |
| --- | ---: | ---: | --- |
| M1 and M2 | 2,048 | 30 s | Keep the original timestamps. Omit `observed_target` to interpolate the target outside the gap. |
| GOCE | 128 | 600 s | Pass a Boolean `observed_target` mask with one entry per grid point. Each true entry outside the gap must have a target reading. |

For M1 and M2, `align_auxiliary(times, values, grid)` rounds each auxiliary timestamp
down to a whole second, interpolates the readings and returns a `float32` array.
For GOCE, mark missing auxiliary readings with `NaN`. LCGR fills them with the column
median over the rows used for fitting, or zero if the column has no valid value there.

For operational use, check the original readings or masks before interpolation.
If a channel has no valid reading during the gap, remove its column for the entire
window before calling `reconstruct_window`. The function uses every column supplied
for both fitting and prediction. Keep at least one informative auxiliary channel.

### Read the predictions

By default, `result.times` and `result.values` cover the grid points in the gap.
To predict at the target's original sampling times, pass them as `output_times`
within `[start, end)`. LCGR interpolates between the bounded grid predictions and
the nearest observed target readings on either side. The grid estimates remain
available as `result.grid_times` and `result.grid_values`. Both sets of predictions
use the target's original units.

### Fitting and amplitude bounds

[lcgr.py](lcgr.py) selects the fitting rows and aligns the target with the grid.
[reconstruct.py](method/reconstruct.py) standardizes the data using the means and
population standard deviations of those rows. If all fitting targets are equal,
LCGR centers them at zero and returns their common value without iterating.
Otherwise, [student_t_ard.py](method/student_t_ard.py) fits a Student-t regression
with a separate shrinkage parameter for each auxiliary channel.

If available, include target readings from `[start - 48 days, start - 3 days)`.
These readings affect the amplitude bounds only. LCGR takes the range of the
fitting and historical values, then restricts it using the two hours on each
side of the gap. It pools both sides and extends their minimum and maximum
outward by three standard deviations. The predictions are clipped to the
intersection of the two ranges.

### Check convergence

For the example above, `result.diagnostics["hit_max_iter"]` is `True` and
`result.diagnostics["parameter_stop_met"]` is `False`. Every five iterations,
the solver compares the coefficients and the logarithms of the channel precisions,
observation precisions, noise shape and noise rate with their previous values.
It stops when the largest absolute change is at most `1e-4` or after 500 iterations.

For a constant target, `analytic_constant_target` is `True` and `n_iter` is zero.
`support_size` counts the fitting rows and `history_count` counts the earlier
readings used for the bounds.

## Compare with the 24 archived scores

[check_cases.csv](check_cases.csv) lists the first timing case for each combination
of dataset, year and gap duration (15, 60, 240 or 720 minutes). To check these LCGR
scores, prepare the annual telemetry arrays separately from the public score archive.
Replace `DATA_ROOT` with the directory containing the three datasets.

```sh
python check_cases.py DATA_ROOT
```

- **M1 and M2, 2001 and 2002.** Save one numeric array of shape `(2, N)` per channel, for example
  `DATA_ROOT/M1/2001/channel_12.npy`. The first row contains Unix timestamps in seconds
  with subsecond precision. The second contains the readings in recorded order.
- **GOCE, 2012 and 2013.** In each year directory, such as `DATA_ROOT/GOCE/2012/`,
  save the `float32` product means in `observations.npy` and the Boolean mask in
  `observed.npy`. Both arrays start at 00:00 UTC on January 1, with one row every
  600 seconds and columns in the order given in [channels.json](channels.json).

[check_cases.py](check_cases.py) predicts at the withheld timestamps and divides
the RMSE by the target's reference-year standard deviation. It checks the reading
counts and requires all 24 normalized RMSE values to agree with the archive within
an absolute tolerance of `1e-8`. The script checks this subset of LCGR scores
without rerunning the full benchmark or its baselines.

## Data sources

The case records, channel names and reference scales in `check_cases.csv` and
`channels.json` are reformatted extracts from Pengxi Wang (2026),
[Paired reconstruction errors for continuous gaps in ESA Mission 1, Mission 2 and GOCE satellite telemetry](https://doi.org/10.17632/chwzk8vypp.1),
Mendeley Data, V1. The [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)
applies to these extracts.

The original telemetry sources are the [ESA Anomaly Dataset v2](https://doi.org/10.5281/zenodo.15237121)
and the [GOCE Telemetry Data Collection](https://doi.org/10.5270/esa-7nc8pjp).
The GOCE checks use [Patrick Fleith's ten-minute statistics](https://huggingface.co/datasets/patrickfleith/GOCE-satellite-telemtry/tree/988369ef223280a00901be830fb13a88bcea38e8).

## License

The code in this repository is licensed under the GNU General Public License, version 3 only (GPL-3.0-only). See [LICENSE](LICENSE). The case records, channel names, and reference scales extracted in `check_cases.csv` and `channels.json` remain under CC BY 4.0 as described above.
