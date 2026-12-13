"""Compare a small sample of the project prices with Yahoo Finance.

This is a consistency check only. The public S&P 500 dataset being evaluated
also uses Yahoo-derived prices, so matching values are not independent proof.
"""

from pathlib import Path

import pandas as pd
import duckdb
import yfinance as yf


# The published dataset is large. Check a fixed, readable sample across time
# so the audit is repeatable and does not download the full universe.
DATASET_URL = (
    "https://github.com/Johnbrick123/sp500-data/releases/download/data/prices.parquet"
)
SAMPLE_TICKERS = ["AAPL", "MSFT", "XOM", "JPM"]
START_DATE = "2019-01-01"
END_DATE = "2025-01-01"  # Yahoo's end date is exclusive.
OUTPUT_PATH = Path("data/yahoo_price_audit.csv")


def load_dataset_sample() -> pd.DataFrame:
    """Download and filter a small set of rows from the public Parquet file."""
    # DuckDB reads only the selected columns and rows from the remote Parquet
    # file, rather than loading the full 12-million-row dataset into pandas.
    ticker_placeholders = ", ".join("?" for _ in SAMPLE_TICKERS)
    query = f"""
        SELECT ticker, date, adj_close, source
        FROM read_parquet(?)
        WHERE ticker IN ({ticker_placeholders})
          AND date >= ?
          AND date < ?
    """
    connection = duckdb.connect()
    try:
        return connection.execute(
            query,
            [DATASET_URL, *SAMPLE_TICKERS, START_DATE, END_DATE],
        ).df()
    finally:
        connection.close()


def download_yahoo_prices() -> pd.DataFrame:
    """Download Yahoo's adjusted daily close for the same ticker/date sample."""
    # auto_adjust=False leaves Yahoo's dividend-adjusted series in Adj Close.
    # Yahoo data can be revised later, so this audit records today's response.
    downloaded = yf.download(
        SAMPLE_TICKERS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=False,
        actions=True,
        progress=False,
        group_by="ticker",
        threads=False,
    )

    records = []
    for ticker in SAMPLE_TICKERS:
        if ticker not in downloaded.columns.get_level_values(0):
            continue
        ticker_prices = downloaded[ticker]
        if "Adj Close" not in ticker_prices:
            continue
        for date, adjusted_close in ticker_prices["Adj Close"].dropna().items():
            records.append(
                {"ticker": ticker, "date": pd.Timestamp(date).tz_localize(None),
                 "yahoo_adj_close": float(adjusted_close)}
            )
    return pd.DataFrame(records)


def main() -> None:
    """Compare overlapping prices and save row-level results for review."""
    dataset = load_dataset_sample()
    yahoo = download_yahoo_prices()

    # The source has a documented `adj_close` field, used here to align total-
    # return prices as closely as possible with Yahoo's Adj Close.
    comparison = dataset[
        ["ticker", "date", "adj_close", "source"]
    ].merge(yahoo, on=["ticker", "date"], how="outer", indicator=True)
    comparison["absolute_difference"] = (
        comparison["adj_close"] - comparison["yahoo_adj_close"]
    ).abs()
    comparison["relative_difference"] = (
        comparison["absolute_difference"] / comparison["yahoo_adj_close"].abs()
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH, index=False)

    overlap = comparison[comparison["_merge"] == "both"]
    print(f"Rows in audit: {len(comparison)}")
    print(f"Rows available from both sources: {len(overlap)}")
    print(f"Dataset-only rows: {(comparison['_merge'] == 'left_only').sum()}")
    print(f"Yahoo-only rows: {(comparison['_merge'] == 'right_only').sum()}")
    if not overlap.empty:
        print(
            "Median absolute relative difference: "
            f"{overlap['relative_difference'].median():.6%}"
        )
        print(
            "Rows differing by more than 0.1%: "
            f"{(overlap['relative_difference'] > 0.001).sum()}"
        )
    print(f"Detailed results saved to {OUTPUT_PATH}")
    print("Interpret results as a consistency check, not independent validation.")


if __name__ == "__main__":
    main()
