"""Build point-in-time market regime descriptors for the expanded S&P panel.

The script derives market conditions from point-in-time S&P 500 members and
the public FRED 10-year Treasury yield series. It estimates binary regime
thresholds from training dates only, then attaches descriptors by signal date.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


REGIME_COLUMNS = [
    "market_volatility_20d",
    "market_trend_200d",
    "dgs10_change_20d",
    "mean_market_correlation_60d",
    "high_volatility",
    "bear_market",
    "rates_rising",
    "high_market_correlation",
]


def load_rates(rates_path: Path, url: str, series_name: str) -> pd.DataFrame:
    """Load a saved FRED CSV, downloading and preserving it if needed."""
    if not rates_path.exists():
        # Save the first downloaded copy so later runs use the same macro data.
        rates_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            rates = pd.read_csv(url)
        except Exception as error:
            raise RuntimeError(
                "Could not reach FRED. Download its DGS10 CSV and save it as "
                "'{}'; source: {}".format(rates_path, url)
            ) from error
        rates.to_csv(rates_path, index=False)
        metadata_path = rates_path.with_suffix(".source.txt")
        metadata_path.write_text(
            "Source URL: {}\nRetrieved at UTC: {}\n".format(
                url, datetime.now(timezone.utc).isoformat()
            ),
            encoding="utf-8",
        )
    else:
        rates = pd.read_csv(rates_path)

    # FRED's graph CSV uses observation_date and the requested series ID.
    date_column = "observation_date"
    if date_column not in rates or series_name not in rates:
        raise ValueError("FRED CSV is missing {} or {}".format(date_column, series_name))
    rates = rates[[date_column, series_name]].rename(
        columns={date_column: "rate_date", series_name: "dgs10"}
    )
    rates["rate_date"] = pd.to_datetime(rates["rate_date"])
    rates["dgs10"] = pd.to_numeric(rates["dgs10"], errors="coerce")
    return rates.dropna().sort_values("rate_date").reset_index(drop=True)


def mark_membership(
    prices: pd.DataFrame, memberships: pd.DataFrame
) -> pd.DataFrame:
    """Attach the active membership interval for each stock/date price row."""
    # An as-of join selects the latest interval start for the same company.
    # The end-date check below removes rows outside that half-open interval.
    prices = prices.sort_values(["date", "symbol"]).reset_index(drop=True)
    memberships = memberships.sort_values(["member_start", "symbol"]).reset_index(drop=True)
    joined = pd.merge_asof(
        prices,
        memberships,
        left_on="date",
        right_on="member_start",
        by="symbol",
        direction="backward",
        allow_exact_matches=True,
    )
    active = joined["member_start"].notna()
    active &= joined["member_end"].isna() | joined["date"].lt(joined["member_end"])
    return joined.loc[active].copy()


def build_market_regimes(
    raw_prices: pd.DataFrame,
    memberships: pd.DataFrame,
    rates: pd.DataFrame,
    regime_settings: dict,
    training_bounds: dict,
) -> tuple:
    """Calculate continuous market descriptors and training-only state cutoffs."""
    # Compute each security's daily total-return proxy before applying index
    # membership, so a newly added stock retains its own prior price history.
    prices = raw_prices[["date", "symbol", "close"]].copy()
    prices = prices.sort_values(["symbol", "date"])
    prices["daily_return"] = prices.groupby("symbol", sort=False)["close"].pct_change(
        fill_method=None
    )
    prices = prices.replace([np.inf, -np.inf], np.nan)

    # Keep one return for each actual member/date. This prevents a current-only
    # universe from defining past market conditions.
    member_prices = mark_membership(prices, memberships)
    market_returns = member_prices.groupby("date", sort=True)["daily_return"].mean()
    market_returns = market_returns.dropna()
    market_index = (1.0 + market_returns).cumprod()

    # Volatility and trend use only observations up to and including the signal
    # date, so these values would be available after that day's close.
    vol_window = int(regime_settings["market_volatility_window"])
    trend_window = int(regime_settings["market_trend_window"])
    market_volatility = market_returns.rolling(
        vol_window, min_periods=vol_window
    ).std() * np.sqrt(252.0)
    market_trend = market_index / market_index.rolling(
        trend_window, min_periods=trend_window
    ).mean() - 1.0

    # Use each member's rolling correlation with the equal-weight market return
    # as a manageable proxy for broad cross-asset correlation. This is not the
    # exact mean of every pairwise stock correlation.
    correlation_window = int(regime_settings["correlation_window"])
    minimum_days = int(regime_settings["correlation_minimum_days"])
    correlation_by_date = []
    market_on_stock_dates = market_returns
    for symbol, stock in prices.groupby("symbol", sort=False):
        stock = stock.dropna(subset=["daily_return"]).sort_values("date")
        aligned_market = market_on_stock_dates.reindex(stock["date"]).to_numpy()
        stock_returns = pd.Series(
            stock["daily_return"].to_numpy(), index=stock["date"]
        )
        market_returns_for_stock = pd.Series(aligned_market, index=stock["date"])
        rolling_correlation = stock_returns.rolling(
            correlation_window, min_periods=minimum_days
        ).corr(market_returns_for_stock)
        correlation_by_date.append(
            pd.DataFrame(
                {
                    "date": stock["date"].to_numpy(),
                    "symbol": symbol,
                    "stock_market_correlation": rolling_correlation.to_numpy(),
                }
            )
        )
    correlations = pd.concat(correlation_by_date, ignore_index=True)
    member_correlations = mark_membership(correlations, memberships)
    mean_correlation = member_correlations.groupby("date", sort=True)[
        "stock_market_correlation"
    ].mean()

    # Use only the previous published Treasury observation at each market close.
    # This one-session lag avoids assuming the same-day rate was available at the
    # equity signal timestamp. Missing weekends and holidays are handled by asof.
    market_table = pd.DataFrame(
        {
            "date": market_returns.index,
            "market_return": market_returns.to_numpy(),
            "market_volatility_20d": market_volatility.to_numpy(),
            "market_trend_200d": market_trend.to_numpy(),
            "mean_market_correlation_60d": mean_correlation.reindex(
                market_returns.index
            ).to_numpy(),
        }
    ).sort_values("date")
    market_table = pd.merge_asof(
        market_table,
        rates.rename(columns={"rate_date": "date"}).sort_values("date"),
        on="date",
        direction="backward",
        allow_exact_matches=False,
    )
    rate_window = int(regime_settings["interest_rate_change_window"])
    market_table["dgs10_change_20d"] = market_table["dgs10"].diff(rate_window)

    # Calibrate only the two data-dependent high/low cutoffs on training dates.
    training_start = pd.Timestamp(training_bounds["start"])
    training_end = pd.Timestamp(training_bounds["end"])
    training_mask = market_table["date"].between(training_start, training_end)
    vol_threshold = market_table.loc[training_mask, "market_volatility_20d"].median()
    correlation_threshold = market_table.loc[
        training_mask, "mean_market_correlation_60d"
    ].median()
    if pd.isna(vol_threshold) or pd.isna(correlation_threshold):
        raise ValueError("Training dates do not contain enough data to set regime cutoffs")

    # Convert the continuous descriptors into four interpretable state inputs.
    market_table["high_volatility"] = (
        market_table["market_volatility_20d"] > vol_threshold
    ).astype(float)
    market_table["bear_market"] = (market_table["market_trend_200d"] < 0).astype(float)
    market_table["rates_rising"] = (market_table["dgs10_change_20d"] > 0).astype(float)
    market_table["high_market_correlation"] = (
        market_table["mean_market_correlation_60d"] > correlation_threshold
    ).astype(float)

    thresholds = {
        "training_start": str(training_start.date()),
        "training_end": str(training_end.date()),
        "high_volatility_threshold": float(vol_threshold),
        "high_correlation_threshold": float(correlation_threshold),
        "correlation_definition": "mean 60-session correlation of each member with the equal-weight market return",
    }
    return market_table, thresholds


def run(config_path: str) -> pd.DataFrame:
    """Save daily market states and attach them to the S&P 500 feature panel."""
    config_file = Path(config_path).resolve()
    root = config_file.parent.parent
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    data_config_path = root / config["data_config"]
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))

    # Read the local inputs produced by the expanded-universe pipeline.
    prices = pd.read_parquet(root / config["raw_prices"])
    memberships = pd.read_parquet(root / config["membership"])
    panel = pd.read_parquet(root / config["input_panel"])
    memberships = memberships.rename(
        columns={"member_start": "member_start", "member_end": "member_end"}
    )
    memberships["member_start"] = pd.to_datetime(memberships["member_start"])
    memberships["member_end"] = pd.to_datetime(memberships["member_end"])
    rates_path = root / config["fred_rates"]
    rates = load_rates(rates_path, config["fred"]["url"], config["fred"]["series"])

    daily_regimes, thresholds = build_market_regimes(
        prices,
        memberships,
        rates,
        config["regimes"],
        data_config["splits"]["train"],
    )

    # Keep only dates needed by the prepared panel. Any missing regime row is a
    # visible data problem, rather than silently filling from future dates.
    daily_regimes = daily_regimes[
        daily_regimes["date"].between(panel["date"].min(), panel["date"].max())
    ].copy()
    if daily_regimes[REGIME_COLUMNS].isna().any().any():
        missing = daily_regimes[REGIME_COLUMNS].isna().sum()
        raise ValueError("Regime series has missing values:\n" + str(missing[missing > 0]))

    regime_panel = panel.merge(
        daily_regimes[["date"] + REGIME_COLUMNS],
        on="date",
        how="left",
        validate="many_to_one",
    )
    if regime_panel[REGIME_COLUMNS].isna().any().any():
        raise ValueError("Some equity-panel dates have no corresponding market regime")

    output_path = root / config["regime_panel"]
    regimes_path = root / config["daily_regimes"]
    thresholds_path = root / config["threshold_report"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    regimes_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds_path.parent.mkdir(parents=True, exist_ok=True)
    regime_panel.to_parquet(output_path, index=False)
    daily_regimes.to_parquet(regimes_path, index=False)
    thresholds_path.write_text(
        "# Market regime definitions\n\n"
        "Thresholds for high volatility and high market correlation were estimated "
        "from training dates only. Regime values at each signal date use data "
        "available no later than that date.\n\n"
        "- Training period: {} to {}\n"
        "- High-volatility threshold (annualized 20-session market volatility): {:.6f}\n"
        "- High-correlation threshold: {:.6f}\n"
        "- Correlation proxy: {}\n"
        "- Bull/bear: equal-weight market index above/below its 200-session moving average\n"
        "- Rates rising/falling: prior published 10-year Treasury yield change over 20 market sessions\n"
        "- Source: FRED series DGS10; downloaded CSV preserved at `{}`\n".format(
            thresholds["training_start"],
            thresholds["training_end"],
            thresholds["high_volatility_threshold"],
            thresholds["high_correlation_threshold"],
            thresholds["correlation_definition"],
            rates_path.relative_to(root),
        ),
        encoding="utf-8",
    )
    print("Market regime dates:", len(daily_regimes))
    print("S&P 500 panel rows:", len(regime_panel))
    print("Saved regime panel:", output_path)
    print("Saved regime definitions:", thresholds_path)
    return regime_panel


def main() -> None:
    """Run market descriptor construction using the supplied YAML settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/regimes.yaml", help="Market descriptor YAML config")
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
