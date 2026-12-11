"""Small tests for feature timing, targets, normalization, and split purging."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

# The project keeps its simple modules directly under src/ instead of packaging them.
SOURCE_FOLDER = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE_FOLDER))

from dataset import chronological_splits
from normalization import add_cross_sectional_zscores
from technical import FEATURE_COLUMNS, build_features


def make_prices(number_of_days=320):
    """Create repeatable daily prices for two synthetic stocks."""
    dates = pd.bdate_range("2020-01-01", periods=number_of_days)
    rows = []

    # Different bases and smooth changes make each stock's data easy to distinguish.
    for symbol, starting_price in (("AAA", 50.0), ("BBB", 120.0)):
        for day_number, date in enumerate(dates):
            close = starting_price + day_number * 0.1 + np.sin(day_number / 5.0)
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "close": close,
                    "volume": 1000 + (day_number % 17) * 10,
                }
            )

    return pd.DataFrame(rows)


def test_features_at_a_date_do_not_change_when_future_rows_are_removed():
    """A trailing feature must not depend on prices later than its signal date."""
    prices = make_prices()
    signal_date = prices["date"].drop_duplicates().iloc[270]

    # Build once with future observations and once with data ending on signal_date.
    full_panel = build_features(prices, horizon_days=20)
    earlier_prices = prices.loc[prices["date"] <= signal_date].copy()
    earlier_panel = build_features(earlier_prices, horizon_days=20)

    # Compare only inputs: the forward target is expected to change when future rows are removed.
    full_row = full_panel.loc[
        (full_panel["symbol"] == "AAA") & (full_panel["date"] == signal_date), FEATURE_COLUMNS
    ].reset_index(drop=True)
    earlier_row = earlier_panel.loc[
        (earlier_panel["symbol"] == "AAA") & (earlier_panel["date"] == signal_date), FEATURE_COLUMNS
    ].reset_index(drop=True)
    pdt.assert_frame_equal(full_row, earlier_row, check_exact=False)


def test_forward_target_uses_the_same_stock_and_expected_future_date():
    """The target uses each symbol's own close at t and t+horizon."""
    prices = make_prices(number_of_days=30)
    panel = build_features(prices, horizon_days=5)
    first_aaa = panel.loc[panel["symbol"] == "AAA"].iloc[0]
    aaa_prices = prices.loc[prices["symbol"] == "AAA"].reset_index(drop=True)

    expected_return = aaa_prices.loc[5, "close"] / aaa_prices.loc[0, "close"] - 1.0
    assert first_aaa["target_end"] == aaa_prices.loc[5, "date"]
    assert first_aaa["forward_return_5d"] == pytest.approx(expected_return)


def test_cross_sectional_zscores_use_only_the_same_date():
    """Changing a later date cannot alter an earlier date's normalized values."""
    date_one = pd.Timestamp("2020-01-02")
    date_two = pd.Timestamp("2020-01-03")
    panel = pd.DataFrame(
        {
            "date": [date_one, date_one, date_two, date_two],
            "symbol": ["AAA", "BBB", "AAA", "BBB"],
            "signal": [1.0, 3.0, 5.0, 5.0],
        }
    )

    normalized = add_cross_sectional_zscores(panel, ["signal"])

    # With two stocks, [1, 3] has population z-scores [-1, 1].
    date_one_values = normalized.loc[normalized["date"] == date_one, "signal_cs_zscore"]
    assert date_one_values.tolist() == pytest.approx([-1.0, 1.0])

    # A feature with no cross-sectional variation maps to zero rather than infinity.
    date_two_values = normalized.loc[normalized["date"] == date_two, "signal_cs_zscore"]
    assert date_two_values.tolist() == [0.0, 0.0]

    # Change only the future date and confirm the earlier date is unchanged.
    changed_panel = panel.copy()
    changed_panel.loc[changed_panel["date"] == date_two, "signal"] = [500.0, 900.0]
    changed_normalized = add_cross_sectional_zscores(changed_panel, ["signal"])
    changed_date_one_values = changed_normalized.loc[
        changed_normalized["date"] == date_one, "signal_cs_zscore"
    ]
    assert changed_date_one_values.tolist() == pytest.approx(date_one_values.tolist())


def test_chronological_splits_purge_targets_past_each_split_end():
    """Rows with forward labels crossing a split boundary are excluded."""
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2018-12-20", "2018-12-28", "2019-02-04", "2019-02-20", "2019-03-04"]
            ),
            "target_end": pd.to_datetime(
                ["2018-12-28", "2019-01-04", "2019-02-14", "2019-03-04", "2019-03-18"]
            ),
            "forward_return_20d": [0.01, 0.02, 0.03, 0.04, 0.05],
        }
    )
    split_config = {
        "train": {"start": "2018-01-01", "end": "2018-12-31"},
        "validation": {"start": "2019-01-01", "end": "2019-02-28"},
        "test": {"start": "2019-03-01", "end": "2019-03-31"},
    }

    splits = chronological_splits(panel, split_config, "forward_return_20d")

    assert splits["train"]["date"].tolist() == [pd.Timestamp("2018-12-20")]
    assert splits["validation"]["date"].tolist() == [pd.Timestamp("2019-02-04")]
    assert splits["test"]["date"].tolist() == [pd.Timestamp("2019-03-04")]
