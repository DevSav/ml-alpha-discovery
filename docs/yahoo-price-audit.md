# Yahoo Finance price audit

This optional audit compares a small sample of daily adjusted closing prices
from the public S&P 500 dataset with prices downloaded from Yahoo Finance.
It also reports dates that appear in only one of the two sources.

## Run it

From the repository folder, install the audit's extra packages and run:

```powershell
python -m pip install -r requirements-yahoo-audit.txt
python scripts/audit_yahoo_prices.py
```

The script checks AAPL, MSFT, XOM, and JPM from 2019 through 2024. It queries
the public Parquet dataset with DuckDB and writes row-by-row comparisons to
`data/yahoo_price_audit.csv`. It needs an internet connection to reach both
GitHub and Yahoo Finance. DuckDB can still transfer part of the remote Parquet
file while finding the selected rows.

## Read the results

The report includes prices present in both sources, missing dates, and the
absolute and relative differences between adjusted closes. A relative
difference above 0.1% is counted in the console summary to help find rows for
manual review; it is a review threshold, not a pass/fail rule.

This is a consistency check, not independent validation: the dataset says that
its daily prices are Yahoo-derived. Yahoo can also revise adjusted history.
The audit therefore records what Yahoo returns when the script is run, but it
cannot prove the dataset is free of source errors, ticker-reuse problems, or
survivorship bias. The sample uses currently recognizable tickers and does
not itself establish that delisted companies have complete histories.
