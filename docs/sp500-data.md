# Expanded S&P 500 data

The expanded pipeline uses the public [`Johnbrick123/sp500-data`](https://github.com/Johnbrick123/sp500-data)
dataset. This is the final research universe; the earlier 20-stock prototype
has been retired.

## Build the local panel

From the repository folder:

```powershell
python -m pip install -r requirements.txt
python src/sp500_pipeline.py --config configs/sp500.yaml
```

The configuration pins the immutable `snapshot-2026-12` release dated
2026-12-01. DuckDB queries the remote Parquet files and the script saves:

- `data/raw/sp500_prices.parquet`: adjusted close and volume for stocks that
  had an S&P 500 membership interval during the signal period, with extra
  dates before and after the configured signal window.
- `data/raw/sp500_membership_intervals.parquet`: membership intervals used by
  the panel builder.
- `data/processed/sp500_equity_panel.parquet`: features and forward returns
  for member stocks on their in-index signal dates.

The source's `adj_close` is used as the model's `close` series. This makes
momentum and forward-return calculations include the source's adjustments for
corporate actions. Feature history before a company's membership starts is
retained for rolling lookbacks, but those pre-membership dates are not included
as eligible signal rows. Membership end dates are exclusive, matching the
source's `[start, end)` convention.

The 400-calendar-day pre-period is intended to provide at least 252 observed
price rows for the longest feature lookback. The 60-calendar-day post-period
provides future observations for 20-row labels near the configured end date.
The target still means the return over the next 20 observed price rows, not
necessarily 20 calendar days.

## Source limitations

This is a larger, point-in-time universe than today's 20 selected companies,
but it should not be described as fully bias-free or equivalent to CRSP. The
source is community maintained and combines Yahoo-derived data with other
archives and providers. Its maintainers document limitations involving symbol
reuse, Yahoo's restated adjusted history, membership reconstruction, and
halted or carried price observations. Known recycled symbols in the pinned
snapshot are excluded by the ingestion query.

The current local Yahoo audit covers four active symbols and checks price
consistency only; it does not independently validate these historical
constituents or delisted company records. Before making formal claims, review
the pinned source's verification report, inspect its listed problem cases,
and preserve the exact source snapshot used for analysis.
