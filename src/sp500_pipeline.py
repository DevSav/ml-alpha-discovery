"""Build a point-in-time S&P 500 feature panel from a pinned public snapshot.

The source is queried remotely with DuckDB, then only historical S&P 500 names
and the configured date window are saved locally as Parquet files.
"""

import argparse
from pathlib import Path

import duckdb
import pandas as pd
import yaml

# Running this file directly adds src/ to Python's import path, matching the
# simple layout used by the original pipeline script.
from dataset import chronological_splits
from normalization import add_cross_sectional_zscores
from technical import FEATURE_COLUMNS, build_features


def load_source_data(config: dict) -> tuple:
    """Query price bars and membership intervals from the configured snapshot."""
    source = config["source"]
    date_range = config["date_range"]

    # Keep extra price history so the first signal date has 252-day features,
    # and the last signal dates have enough future prices for their labels.
    signal_start = pd.Timestamp(date_range["start"])
    signal_end = pd.Timestamp(date_range["end"])
    price_start = signal_start - pd.Timedelta(
        days=int(date_range["lookback_buffer_days"])
    )
    price_end = signal_end + pd.Timedelta(
        days=int(date_range["label_buffer_days"])
    )

    # DuckDB reads only the needed columns and time window from the remote files.
    # Its query also removes known recycled symbols and limits the price set to
    # companies with an S&P 500 membership interval during the signal period.
    connection = duckdb.connect()
    try:
        prices_query = """
            SELECT
                prices.date AS date,
                prices.ticker AS symbol,
                prices.adj_close AS close,
                prices.volume AS volume
            FROM read_parquet(?) AS prices
            WHERE prices.date >= ?
              AND prices.date <= ?
              AND prices.adj_close IS NOT NULL
              AND prices.volume IS NOT NULL
              AND prices.ticker NOT IN (
                  SELECT ticker FROM read_csv_auto(?)
              )
              AND prices.ticker IN (
                  SELECT DISTINCT ticker
                  FROM read_parquet(?)
                  WHERE start <= ?
                    AND ("end" IS NULL OR "end" > ?)
              )
        """
        prices = connection.execute(
            prices_query,
            [
                source["prices_url"],
                price_start,
                price_end,
                source["recycled_tickers_url"],
                source["membership_url"],
                signal_end,
                signal_start,
            ],
        ).df()

        membership_query = """
            SELECT ticker AS symbol, start AS member_start, "end" AS member_end
            FROM read_parquet(?)
            WHERE start <= ?
              AND ("end" IS NULL OR "end" > ?)
        """
        memberships = connection.execute(
            membership_query,
            [source["membership_url"], signal_end, signal_start],
        ).df()
    finally:
        connection.close()

    if prices.empty:
        raise ValueError("The source returned no prices for the configured date range")
    if memberships.empty:
        raise ValueError("The source returned no S&P 500 membership intervals")

    # Normalize date and symbol types before validation and feature calculations.
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.normalize()
    prices["symbol"] = prices["symbol"].astype(str).str.upper()
    memberships["member_start"] = pd.to_datetime(memberships["member_start"])
    memberships["member_end"] = pd.to_datetime(memberships["member_end"])
    memberships["symbol"] = memberships["symbol"].astype(str).str.upper()

    # Fail clearly if the public snapshot contains unusable price rows.
    if prices.duplicated(["date", "symbol"]).any():
        raise ValueError("Source prices contain duplicate date/symbol rows")
    if not prices["close"].gt(0).all():
        raise ValueError("Source adjusted closes must be positive")
    if not prices["volume"].ge(0).all():
        raise ValueError("Source volume must be non-negative")

    return prices.sort_values(["symbol", "date"]).reset_index(drop=True), memberships


def keep_member_signal_rows(
    ticker_panel: pd.DataFrame, ticker_memberships: pd.DataFrame,
    signal_start: pd.Timestamp, signal_end: pd.Timestamp,
) -> pd.DataFrame:
    """Keep signal rows dated inside at least one half-open membership interval."""
    # Membership intervals use [member_start, member_end); an open end means
    # the company is still a member in the pinned source snapshot.
    signal_dates = ticker_panel["date"]
    member_mask = pd.Series(False, index=ticker_panel.index)
    for interval in ticker_memberships.itertuples(index=False):
        in_interval = signal_dates.ge(interval.member_start)
        if pd.notna(interval.member_end):
            in_interval &= signal_dates.lt(interval.member_end)
        member_mask |= in_interval

    # Restrict signal dates to the requested study period. The raw price file
    # also contains earlier/later dates needed for lookbacks and forward labels.
    in_study_period = signal_dates.between(signal_start, signal_end)
    return ticker_panel.loc[member_mask & in_study_period].copy()


def build_sp500_panel(prices: pd.DataFrame, memberships: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Build features and labels only for stocks that were S&P 500 members then."""
    horizon = int(config["target"]["horizon_days"])
    signal_start = pd.Timestamp(config["date_range"]["start"])
    signal_end = pd.Timestamp(config["date_range"]["end"])
    membership_groups = {
        symbol: group for symbol, group in memberships.groupby("symbol", sort=False)
    }
    member_panels = []

    # Process one stock at a time to keep memory use visible and manageable.
    # Feature history includes pre-membership dates; only signal rows are masked
    # to point-in-time index membership after the rolling features are computed.
    for symbol, stock_prices in prices.groupby("symbol", sort=False):
        ticker_memberships = membership_groups.get(symbol)
        if ticker_memberships is None:
            continue
        ticker_panel = build_features(stock_prices, horizon_days=horizon)
        ticker_panel = keep_member_signal_rows(
            ticker_panel, ticker_memberships, signal_start, signal_end
        )
        if not ticker_panel.empty:
            member_panels.append(ticker_panel)

    if not member_panels:
        raise ValueError("No in-universe rows remain after applying membership dates")

    # Cross-sectional ranks and z-scores must use the stocks actually eligible
    # on each signal date, not every stock that ever joined the index.
    panel = pd.concat(member_panels, ignore_index=True)
    panel = add_cross_sectional_zscores(panel, FEATURE_COLUMNS)
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


def run(config_path: str) -> None:
    """Create local raw-price, membership, and processed-panel Parquet files."""
    config_file = Path(config_path).resolve()
    repository_root = config_file.parent.parent
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))

    # Save local copies of the inputs so this pinned snapshot can be reused
    # without fetching the source again for later feature or model iterations.
    prices, memberships = load_source_data(config)
    raw_path = repository_root / config["paths"]["raw_prices"]
    membership_path = repository_root / config["paths"]["membership"]
    panel_path = repository_root / config["paths"]["processed_dataset"]
    for output_path in (raw_path, membership_path, panel_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(raw_path, index=False)
    memberships.to_parquet(membership_path, index=False)

    panel = build_sp500_panel(prices, memberships, config)
    panel.to_parquet(panel_path, index=False)

    # Report split sizes as a quick check that the larger universe was applied.
    target_column = "forward_return_{}d".format(config["target"]["horizon_days"])
    splits = chronological_splits(panel, config["splits"], target_column)
    print("Source snapshot:", config["source"]["snapshot"])
    print("Local price rows: {} across {} symbols".format(len(prices), prices["symbol"].nunique()))
    print("Membership intervals: {}".format(len(memberships)))
    print("Point-in-time panel rows: {} across {} symbols".format(len(panel), panel["symbol"].nunique()))
    print("Saved raw prices:", raw_path)
    print("Saved membership intervals:", membership_path)
    print("Saved feature panel:", panel_path)
    for name, frame in splits.items():
        print("{}: {} labelled rows across {} signal dates".format(
            name, len(frame), frame["date"].nunique()
        ))


def main() -> None:
    """Run the expanded S&P 500 data pipeline from its YAML configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sp500.yaml", help="S&P 500 YAML config")
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
