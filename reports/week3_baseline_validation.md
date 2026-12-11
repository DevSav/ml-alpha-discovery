# Week 3 baseline validation results

**Status:** Pipeline smoke test on the current 20-stock prototype universe.
**Use:** Engineering check only; not a valid estimate of investable performance.

## Data periods

- Training signals: 2011-01-03 to 2018-11-29 (39241 rows after feature warm-up).
- Validation signals: 2019-01-02 to 2021-12-02 (14740 rows).
- The configured 2022–2025 test period was not used for fitting or evaluation.
- Training target mean used for out-of-sample R² baseline: 0.012234.

## Validation metrics

| model | validation_rows | mean_daily_rank_ic | std_daily_rank_ic | daily_ic_information_ratio | mse | mae | out_of_sample_r2 | fit_seconds | prediction_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Momentum (20-day return) | 14740 | -0.01614 | 0.33126 | -0.04871 |  |  |  | 0.00000 | 0.00000 |
| Ridge | 14740 | 0.06600 | 0.30544 | 0.21608 | 0.00757 | 0.06122 | 0.00937 | 0.02062 | 0.00320 |
| LightGBM | 14740 | 0.01297 | 0.23665 | 0.05481 | 0.00800 | 0.06286 | -0.04689 | 0.18253 | 0.01360 |

The daily IC information ratio is the mean daily Spearman rank IC divided by its sample standard deviation; it is not annualized.

## Limitations

- The universe is a fixed list of current large companies and has survivorship bias.
- No portfolio construction, transaction costs, or execution simulation is included.
- Model settings are fixed rather than tuned; no validation-driven parameter selection was performed.
- These results are only a pipeline smoke test. Formal comparisons require historical membership and delisted securities.
