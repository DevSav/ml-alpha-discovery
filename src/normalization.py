"""Normalize features across stocks on each prediction date."""

import pandas as pd


def add_cross_sectional_zscores(
    panel: pd.DataFrame, feature_columns: list
) -> pd.DataFrame:
    """Add same-date z-scores while keeping the original feature columns.

    Each stock is compared only with other stocks on the same date. No mean or
    standard deviation is fitted across future dates, so this transformation
    does not use later observations to normalize earlier rows.
    """
    # Validate inputs early so a misspelled feature does not silently disappear.
    required_columns = {"date"}.union(feature_columns)
    missing_columns = sorted(required_columns - set(panel.columns))
    if missing_columns:
        raise ValueError("Panel missing normalization columns: " + ", ".join(missing_columns))

    # Keep the caller's panel intact while adding normalized copies.
    normalized_panel = panel.copy()

    # Normalize one feature at a time so each calculation remains easy to inspect.
    for feature in feature_columns:
        # The mean and population standard deviation are calculated within each date.
        by_date = normalized_panel.groupby("date")[feature]
        daily_mean = by_date.transform("mean")
        daily_std = by_date.transform(lambda values: values.std(ddof=0))

        # A constant feature has no cross-sectional variation. Map its observed
        # values to zero, while leaving its missing values missing.
        zero_variance = daily_std.eq(0) & normalized_panel[feature].notna()
        z_score = (normalized_panel[feature] - daily_mean) / daily_std.mask(daily_std.eq(0))
        z_score = z_score.mask(zero_variance, 0.0)

        # Keep raw values for inspection and add a separate column for model use.
        normalized_panel[feature + "_cs_zscore"] = z_score

    return normalized_panel
