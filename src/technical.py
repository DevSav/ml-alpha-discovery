"""Build simple technical features from daily price and volume data.

Each stock is processed separately. This makes the time-series calculations
easy to read and prevents a rolling window from accidentally crossing from
one stock into another.
"""

import numpy as np
import pandas as pd


# These are the raw model inputs built by this module. The normalization stage
# uses this explicit list so prices, labels, and metadata are not standardized.
FEATURE_COLUMNS = [
    "return_5d",
    "return_10d",
    "return_20d",
    "return_60d",
    "return_120d",
    "return_252d",
    "realized_volatility_20d",
    "realized_volatility_60d",
    "downside_volatility_20d",
    "drawdown_20d",
    "average_volume_20d",
    "relative_volume_20d",
    "dollar_volume",
    "average_dollar_volume_20d",
    "volume_volatility_20d",
    "rsi_14d",
    "macd_normalized",
    "moving_average_ratio_20d",
    "moving_average_ratio_50d",
    "moving_average_ratio_200d",
    "bollinger_position_20d",
]


def build_features(prices: pd.DataFrame, horizon_days: int = 20) -> pd.DataFrame:
    """Return one feature row per stock and trading date.

    Features on a row use prices available through that date's close. The
    target is the close-to-close return ending ``horizon_days`` observations
    later. Rows without enough history or a future target remain NaN; split
    preparation decides which of those rows to keep.
    """
    # Fail early on a mistaken horizon instead of generating confusing labels.
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive")

    # Check the small set of inputs this first version depends on.
    required_columns = {"date", "symbol", "close", "volume"}
    missing_columns = sorted(required_columns - set(prices.columns))
    if missing_columns:
        raise ValueError("Input prices missing columns: " + ", ".join(missing_columns))

    # Sort first so every shift and rolling window follows trading-date order.
    prices = prices.sort_values(["symbol", "date"]).copy()
    stock_panels = []

    # Work on one stock at a time. The per-stock index is retained so pandas
    # aligns each calculation with the correct date when columns are assigned.
    for symbol, stock in prices.groupby("symbol", sort=False):
        stock = stock.sort_values("date").copy()
        close = stock["close"]
        volume = stock["volume"]
        daily_returns = close.pct_change()

        # Momentum: cumulative close-to-close returns over each lookback.
        for window in (5, 10, 20, 60, 120, 252):
            name = "return_{}d".format(window)
            stock[name] = close.pct_change(window)

        # Annualized realized volatility, estimated only from trailing returns.
        for window in (20, 60):
            name = "realized_volatility_{}d".format(window)
            trailing_std = daily_returns.rolling(window, min_periods=window).std()
            stock[name] = trailing_std * np.sqrt(252.0)

        # Downside volatility uses only negative daily returns.
        negative_returns = daily_returns.clip(upper=0)
        stock["downside_volatility_20d"] = (
            negative_returns.rolling(20, min_periods=20).std() * np.sqrt(252.0)
        )

        # Drawdown is measured from the highest close in the trailing 20 days.
        trailing_high = close.rolling(20, min_periods=20).max()
        stock["drawdown_20d"] = close / trailing_high - 1.0

        # Volume features use trailing windows that include the current date.
        average_volume = volume.rolling(20, min_periods=20).mean()
        stock["average_volume_20d"] = average_volume
        stock["relative_volume_20d"] = volume / average_volume
        stock["dollar_volume"] = close * volume
        stock["average_dollar_volume_20d"] = stock["dollar_volume"].rolling(
            20, min_periods=20
        ).mean()
        stock["volume_volatility_20d"] = (
            volume.rolling(20, min_periods=20).std() / average_volume
        )

        # RSI uses simple 14-day average gains and losses for this prototype.
        daily_change = close.diff()
        average_gain = daily_change.clip(lower=0).rolling(14, min_periods=14).mean()
        average_loss = (-daily_change.clip(upper=0)).rolling(14, min_periods=14).mean()
        relative_strength = average_gain / average_loss.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + relative_strength))
        # If every recent day was a gain, RSI is 100 rather than missing.
        rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100.0)
        stock["rsi_14d"] = rsi

        # MACD is divided by price so its scale is more comparable across stocks.
        short_ema = close.ewm(span=12, adjust=False).mean()
        long_ema = close.ewm(span=26, adjust=False).mean()
        stock["macd_normalized"] = (short_ema - long_ema) / close

        # Moving-average ratios measure price distance from trailing averages.
        for window in (20, 50, 200):
            average_close = close.rolling(window, min_periods=window).mean()
            name = "moving_average_ratio_{}d".format(window)
            stock[name] = close / average_close - 1.0

        # Bollinger position is the number of two-standard-deviation bands
        # between the 20-day average and the current close.
        mean_20 = close.rolling(20, min_periods=20).mean()
        std_20 = close.rolling(20, min_periods=20).std()
        stock["bollinger_position_20d"] = (close - mean_20) / (2.0 * std_20)

        # The label looks forward; it is kept separate from all input features.
        # target_end makes it possible to purge labels crossing split boundaries.
        stock["target_end"] = stock["date"].shift(-horizon_days)
        target_name = "forward_return_{}d".format(horizon_days)
        future_close = close.shift(-horizon_days)
        stock[target_name] = future_close / close - 1.0

        # Replace impossible infinite values (for example division by zero)
        # with missing values so downstream preparation can handle them clearly.
        stock.replace([np.inf, -np.inf], np.nan, inplace=True)
        stock_panels.append(stock)

    # Restore a predictable row order after concatenating the individual stocks.
    return pd.concat(stock_panels, ignore_index=True).sort_values(
        ["symbol", "date"]
    ).reset_index(drop=True)
