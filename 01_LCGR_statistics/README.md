# LCGR scenario scores and paired time-block statistics

These aggregate data and two Python scripts accompany *Local cross-channel reconstruction of continuous gaps in satellite telemetry*. They reproduce the matched regression rankings, the relative error reductions and selected simultaneous confidence intervals from 432,580 masked gaps. The files also support comparisons with seven reference methods and the factorial ablation analysis.

## Run the checks

Keep all six files in one directory. Open a terminal there and run

```sh
python summarize.py
python intervals.py
```

The first script uses the Python standard library. The second also requires NumPy. If needed, install NumPy with `python -m pip install numpy` in your own environment. Both scripts were checked with Python 3.13.5 and NumPy 2.1.3. They read local files and print their results to the terminal. Neither script downloads telemetry or fits a model.

## What the results mean

For each task, normalized root-mean-square error (NRMSE) is the root-mean-square reconstruction error divided by the target channel's reference-year standard deviation. Lower values indicate higher accuracy. A scenario combines one dataset, one evaluation year and one gap duration. Tasks have equal weight within a scenario. Each of the 24 scenarios has equal weight in the overall result. Duration-specific means give equal weight to the six scenarios for that duration.

`summarize.py` checks the 24 scenario keys and task counts. It prints mean NRMSE for four estimators evaluated with the same local observations and amplitude bounds. The columns `E minus L` and `Gain` give the elastic net mean minus the LCGR mean and this difference as a percentage of the elastic net mean. Ranks compare the four estimators within each scenario.

| Gap duration | LCGR | Ridge | Elastic net | Huber | Reduction relative to elastic net |
| --- | ---: | ---: | ---: | ---: | ---: |
| All durations | 0.103694 | 0.132427 | 0.120570 | 0.131480 | 14.00% |
| 15 min | 0.080030 | 0.104630 | 0.098312 | 0.103598 | 18.60% |
| 60 min | 0.090211 | 0.115575 | 0.108389 | 0.114597 | 16.77% |
| 240 min | 0.105811 | 0.134676 | 0.125300 | 0.133826 | 15.55% |
| 720 min | 0.138725 | 0.174827 | 0.150280 | 0.173899 | 7.69% |

Percentages use unrounded values. LCGR ranks first in 22 scenarios and second in two. Elastic net leads in the 240- and 720-min scenarios for M2 in 2002.

## Data files

### scenario_means.csv

Each of the 24 rows describes a scenario. The fields `key`, `year`, `minutes` and `n` give the dataset, evaluation year, gap duration and number of tasks. The four remaining fields (`lcgr`, `ridge`, `elastic` and `huber`) give mean NRMSE after applying common amplitude bounds. The methods are LCGR, local ridge regression, elastic net and Huber regression.

### block_totals.csv

The 240 rows are ordered by dataset, year, 30-day block and duration. Preserve this order. The six strata are M1 (2001, 2002), M2 (2001, 2002) and GOCE (2012, 2013), in that order. Each stratum contains ten block positions indexed 2 through 11 and four durations (15, 60, 240 and 720 min).

- `key`, `year`, `block` and `minutes` identify each cell. The task count is `n`. Empty cells have zero counts and zero sums.
- Every other field is a **sum of task NRMSE values**. Divide the sum across the selected blocks by the corresponding task count before averaging scenarios.
- `lcgr` is LCGR after clipping. The original reference methods are `linear` (endpoint interpolation), `local_mean`, `knn`, `rf` (random forest), `saits`, `brits` and `t1`. These are the seven benchmark scores in the original archive.
- `ridge`, `elastic` and `huber` refer to the local comparators after common clipping. `elastic_raw` gives the elastic net result before clipping.
- `ridge_near` and `ridge_history` compare ridge fits in the local window and a window 30 days earlier. This comparison uses relative support positions available in both windows. The four-estimator comparison uses all available local pairs.
- `gi`, `ga` and `ti` are clipped ablation scores. The clipped T-A score is `lcgr`. The four fields `gi_raw`, `ga_raw`, `ti_raw` and `ta_raw` give scores before clipping. G and T denote Gaussian and Student-t observation models. I and A denote shared and channel-specific coefficient precisions.

### paired_weights.npz

Load with `numpy.load("paired_weights.npz", allow_pickle=False)`. The arrays `days_30`, `days_60` and `days_90` each have shape (2000, 6, 10) and dtype uint8. The axes represent bootstrap draw, dataset-year stratum and 30-day block position. Array position zero on the last axis represents block 2. Each entry counts how often a block contributes to a draw. For the longer resampling periods, adjacent 30-day positions in the same group receive the same multiplicity. Each draw is shared across all methods and durations. These arrays preserve the draws used in the analyses.

## Reading the interval output

`intervals.py` checks the original block means against `scenario_means.csv` and recomputes the scenario means for each of 2,000 paired draws. For each contrast, its standard error is the sample standard deviation across draws. Within each family, the script takes the maximum absolute standardized deviation from the observed contrasts for each draw. The 95th percentile of these maxima times each standard error gives the half-width of its simultaneous 95% confidence interval.

The four reporting scopes are the overall mean and one mean per dataset. The script treats the following families separately.

| Output | Contrasts | Definition |
| --- | ---: | --- |
| reference | 28 | Seven reference methods minus LCGR, each at four scopes |
| matched | 12 | Three matched regressions minus LCGR, each at four scopes |
| scenario | 168 | Seven reference methods minus LCGR in each scenario. The output counts intervals excluding zero. |
| timing | 4 | Ridge fitted 30 days earlier minus locally fitted ridge, at four scopes. This refers to the fitting window. |
| components | 56 | Four model differences and one interaction before and after clipping, plus four clipped-minus-raw contrasts, at four scopes |
| duration | 15 | Elastic net minus LCGR before and after clipping and the change in that difference (raw minus clipped), overall and by duration. Printed for 60-day blocks. |

The component interaction is (T-A minus T-I) minus (G-A minus G-I). The main analysis uses 60-day blocks. The 30- and 90-day results assess sensitivity to block length. Positive comparator-minus-LCGR values favour LCGR. Read the component contrasts in the direction printed.

For 60-day blocks, the overall elastic net minus LCGR difference is 0.016876 with a simultaneous 95% interval of [0.013424, 0.020328]. The interaction is -0.009037 [-0.014195, -0.003880] before clipping and -0.005507 [-0.007706, -0.003307] after clipping. Among 168 scenario-level reference comparisons, 155, 160 and 158 intervals exclude zero for 30-, 60- and 90-day blocks, respectively.

## Scope and related records

The aggregate data permit statistical checks without the raw signals. They do not reproduce model training, the individual fits, event matching, input perturbations, timing benchmarks or every sensitivity analysis. A new evaluation on the original telemetry requires the corresponding data, preprocessing and fitting procedures.

- [Original task identifiers and scores, Mendeley Data, Version 1](https://doi.org/10.17632/chwzk8vypp.1). This record covers the seven reference methods and the original controls. The aggregate tables here add the matched local regression results and the fitting-window comparison.
- [LCGR reference implementation, Zenodo, v0.1.0](https://doi.org/10.5281/zenodo.25684939). This separate software record provides the reconstruction code, example, tests and selected score checks.

