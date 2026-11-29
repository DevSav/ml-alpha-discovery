"""Chronological dataset splits with forward-label horizon purging.

Rows are assigned by the date when the prediction would be made. A row is
removed if its future-return label extends beyond that split's end date.
"""

from typing import Dict

import pandas as pd


def chronological_splits(
    panel: pd.DataFrame, split_config: dict, target_column: str
) -> Dict[str, pd.DataFrame]:
    """Split by signal date and remove rows whose label ends past split end.

    Requiring ``target_end`` to remain inside each split prevents a training
    or validation label from consuming returns from the following period.
    """
    required = {"date", "target_end", target_column}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError("Panel missing split columns: " + ", ".join(missing))

    # Keep the named output explicit: model code can request train, validation,
    # and test data without repeating date comparisons throughout the project.
    result = {}
    for name, bounds in split_config.items():
        # Convert configuration strings once so date comparisons are consistent.
        start = pd.Timestamp(bounds["start"])
        end = pd.Timestamp(bounds["end"])
        if start > end:
            raise ValueError("Split '{}' starts after it ends".format(name))

        # The signal date must be inside the split, the label must finish by the
        # split end, and the target must exist. This is the horizon purge.
        mask = (
            panel["date"].between(start, end)
            & panel["target_end"].le(end)
            & panel[target_column].notna()
        )
        # Copy each split so later model preparation cannot mutate the full panel.
        result[name] = panel.loc[mask].copy().reset_index(drop=True)
    return result
