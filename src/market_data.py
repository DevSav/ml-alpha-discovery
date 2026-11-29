"""Download and validate adjusted daily OHLCV data from Yahoo Finance.

This module keeps data-provider code separate from feature calculations. That
way, a future data source can produce the same simple long-form table.
"""

from typing import Iterable

import numpy as np
import pandas as pd


# Yahoo Finance returns these fields after automatic adjustment for splits and
# dividends. The pipeline stores them in lower case for consistent column names.
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


def download_prices(
    symbols: Iterable[str], start: str, end: str
) -> pd.DataFrame:
    """Download adjusted daily bars; ``end`` is inclusive in this interface.

    Yahoo Finance's ``end`` argument is exclusive, so one day is added before
    requesting data. Fail the whole download if any requested symbol fails to
    avoid silently changing the research universe.
    """
    # Import here so modules that only inspect or process local data do not
    # require Yahoo Finance to be contacted or imported at startup.
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install project dependencies with `pip install -e .`.") from exc

    # Yahoo's API treats its end date as exclusive; add one day to include the
    # final date requested in our configuration.
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frames = []
    failures = []

    # Download separately so each returned table has a clear, predictable shape.
    for symbol in symbols:
        try:
            # auto_adjust=True gives prices adjusted for corporate actions.
            bars = yf.Ticker(symbol).history(
                start=start,
                end=end_exclusive,
                auto_adjust=True,
                actions=False,
            )
            if bars.empty:
                raise ValueError("Yahoo Finance returned no rows")

            # Normalize provider column names before checking required fields.
            bars.columns = [str(column).lower().replace(" ", "_") for column in bars.columns]
            missing = sorted(set(PRICE_COLUMNS) - set(bars.columns))
            if missing:
                raise ValueError("Missing columns: " + ", ".join(missing))

            bars = bars[PRICE_COLUMNS].copy()
            # Yahoo may return timezone-aware dates; store normalized dates
            # without a timezone so they match the rest of the research panel.
            dates = pd.DatetimeIndex(bars.index)
            if dates.tz is not None:
                dates = dates.tz_convert(None)
            bars.index = dates.normalize()
            bars.index.name = "date"
            bars["symbol"] = symbol.upper()
            frames.append(bars.reset_index())
        # Keep collecting errors so one message reports every failed ticker.
        except Exception as exc:
            failures.append("{}: {}".format(symbol, exc))

    if failures:
        raise RuntimeError("Price download failed; no partial dataset written:\n" + "\n".join(failures))

    # Validate only after every requested ticker downloaded successfully.
    prices = pd.concat(frames, ignore_index=True)
    return validate_prices(prices)


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Normalize and validate a long-form daily OHLCV panel."""
    required = {"date", "symbol"}.union(PRICE_COLUMNS)
    missing = sorted(required - set(prices.columns))
    if missing:
        raise ValueError("Price data missing columns: " + ", ".join(missing))

    # Keep only the columns the first pipeline stage promises to downstream code.
    result = prices[["date", "symbol"] + PRICE_COLUMNS].copy()
    result["date"] = pd.to_datetime(result["date"], utc=True).dt.tz_convert(None).dt.normalize()
    result["symbol"] = result["symbol"].astype(str).str.upper()
    # Convert bad provider values to NaN so the checks below can reject them.
    for column in PRICE_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    if result[["date", "symbol"]].isna().any().any():
        raise ValueError("Price data contains missing dates or symbols")
    if result.duplicated(["date", "symbol"]).any():
        raise ValueError("Price data contains duplicate date/symbol rows")
    # Every OHLCV field is required. A missing open, high, or low can hide a bad
    # bar even when the close happens to be present.
    if result[PRICE_COLUMNS].isna().any().any():
        missing_counts = result[PRICE_COLUMNS].isna().sum()
        bad_columns = missing_counts[missing_counts > 0].index.tolist()
        raise ValueError("Price data contains missing values in: " + ", ".join(bad_columns))

    # Reject infinite values and non-positive prices before using them in returns.
    price_fields = ["open", "high", "low", "close"]
    if not np.isfinite(result[PRICE_COLUMNS].to_numpy()).all():
        raise ValueError("Price data contains infinite values")
    if (result[price_fields] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")

    # Basic bar consistency check. A tiny tolerance allows floating-point
    # rounding from adjusted prices, which was observed in the downloaded bars.
    tolerance = 1e-6
    if (result["high"] + tolerance < result["low"]).any():
        raise ValueError("High price is below low price")
    outside_bar = (
        (result["open"] < result["low"] - tolerance)
        | (result["open"] > result["high"] + tolerance)
        | (result["close"] < result["low"] - tolerance)
        | (result["close"] > result["high"] + tolerance)
    )
    if outside_bar.any():
        raise ValueError("Open or close price falls outside the day's low/high range")

    if result["volume"].isna().any() or (result["volume"] < 0).any():
        raise ValueError("Volume must be present and non-negative")

    # Stable ordering makes saved Parquet files and later calculations repeatable.
    return result.sort_values(["symbol", "date"]).reset_index(drop=True)
