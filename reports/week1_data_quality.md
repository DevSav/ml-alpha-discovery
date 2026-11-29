# Week 1 data quality review

**Source:** Yahoo Finance daily history, requested with automatic price adjustment enabled.  
**Configured period:** 2010-01-01 through 2025-12-31, inclusive.  
**Universe:** The 20 tickers listed in `configs/data.yaml`.  
**Reviewed file:** `data/raw/prices.parquet`.

## Coverage

- 79,881 daily stock observations across 20 symbols and 4,024 distinct trading dates.
- Nineteen symbols have 4,024 observations each, from 2010-01-04 through 2025-12-31.
- META has 3,425 observations, from 2012-05-18 through 2025-12-31, reflecting its later listing date.
- Every symbol's first and last observed dates are within the requested period.

## Checks

| Check | Result | Assessment |
|---|---:|---|
| Missing values across saved columns | 0 | Pass |
| Duplicate date/symbol rows | 0 | Pass |
| Non-positive close prices | 0 | Pass |
| Negative volume rows | 0 | Pass |
| High below low | 0 | Pass |
| Close outside low/high by more than $0.000001 | 0 | Pass |
| Zero-volume rows | 1 (AMD) | Review this observation |

There are 53 rows where floating-point comparison places the close microscopically outside the reported high/low. The largest difference is approximately `1.42e-14`, which is numerical rounding and is below the check tolerance.

## Large daily moves to review

Five daily returns exceed 25% in absolute value. They are flagged for investigation, not removed automatically.

| Date | Symbol | Daily return |
|---|---|---:|
| 2013-07-25 | META | +29.61% |
| 2016-04-22 | AMD | +52.29% |
| 2016-11-11 | NVDA | +29.81% |
| 2022-02-03 | META | -26.39% |
| 2024-08-02 | INTC | -26.06% |

## Limitations and next checks

- This is a fixed list of companies selected today. It excludes delisted firms and uses current survivors, so it has survivorship bias and is for pipeline development only.
- The checks establish internal consistency, not completeness against an independent exchange calendar. The same-date coverage across symbols is encouraging, but a market-calendar comparison remains a future check.
- Prices were downloaded from Yahoo Finance and can be revised by the provider. Record a dated source snapshot before formal experiments.
- Zero volume and large one-day moves should be reviewed against source records or corporate-event information before modeling.

## Week 1 status

The initial data-ingestion milestone is complete: the configured bars are saved, core quality checks pass, and the exploratory notebook is available at `notebooks/01_exploratory_analysis.ipynb`. Event review, point-in-time universe construction, and independent calendar validation remain outside this prototype milestone.
