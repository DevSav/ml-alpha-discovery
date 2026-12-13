"""Build memory-efficient stock histories ending on eligible signal dates."""
from typing import List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class StockSequenceDataset(Dataset):
    """Return fixed-length feature sequences ending at labelled signal dates."""

    def __init__(
        self,
        feature_panel: pd.DataFrame,
        signal_rows: pd.DataFrame,
        feature_columns: List[str],
        target_column: str,
        sequence_length: int,
    ) -> None:
        """Build sequence indexes from the full panel and one dated split.

        The full panel supplies past features for validation sequences. The
        signal rows decide which dates can produce labels for this dataset.
        """
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")

        # The split frame contains only labelled signal rows whose target ends
        # within that split. Its dates are mapped onto the same market calendar.
        signals = signal_rows[["date", "symbol", target_column]].copy()

        # A shared market-date index lets us detect gaps in a stock's history.
        calendar = pd.Index(sorted(feature_panel["date"].drop_duplicates()))
        calendar_codes = pd.Series(np.arange(len(calendar)), index=calendar)
        # Training sequences stop at the training signal end; validation
        # sequences can use earlier training-era features, but never later data.
        last_signal_date = signals["date"].max()
        # Group only row indexes. Iterating a wide DataFrame groupby makes a
        # sorted copy of its entire feature matrix, which can exhaust RAM.
        stock_rows = feature_panel.groupby('symbol', sort=False).indices

        signals["date_code"] = signals["date"].map(calendar_codes).astype(np.int32)
        signals_by_symbol = {
            symbol: group for symbol, group in signals.groupby("symbol", sort=False)
        }

        # Store each stock's feature matrix once. Each sample then references
        # its stock and final row, rather than copying every overlapping window.
        self.stock_features = []
        example_stock_indices = []
        example_end_positions = []
        example_targets = []
        example_date_codes = []
        example_symbols = []

        for symbol, positions in stock_rows.items():
            stock_signals = signals_by_symbol.get(symbol)
            if stock_signals is None:
                continue

            # Copy one company's history at a time; model inputs have always
            # been float32, so this preserves the existing tensor precision.
            stock = feature_panel.iloc[positions][['date'] + feature_columns]
            stock = stock.loc[stock.date.le(last_signal_date)].copy()
            if stock.empty:
                continue
            stock['date_code'] = stock.date.map(calendar_codes).astype(np.int32)
            stock = stock.sort_values("date_code")
            # A validation/test split needs only the trailing window before its
            # first signal, not another stored copy of years of training inputs.
            first_signal = stock_signals['date_code'].min()
            first_position = np.searchsorted(stock['date_code'].to_numpy(), first_signal)
            start_position = max(0, first_position - sequence_length + 1)
            stock = stock.iloc[start_position:]
            values = stock[feature_columns].to_numpy(dtype=np.float32)
            stock_date_codes = stock["date_code"].to_numpy(dtype=np.int32)
            signal_date_codes = stock_signals["date_code"].to_numpy(dtype=np.int32)

            # Locate each signal date in the full feature history. A valid
            # window must cover consecutive market sessions, with the stock
            # present as an S&P 500 member on every one of those sessions.
            end_positions = np.searchsorted(stock_date_codes, signal_date_codes)
            inside_stock_history = end_positions < len(stock_date_codes)
            safe_positions = np.minimum(end_positions, len(stock_date_codes) - 1)
            exact_signal_date = stock_date_codes[safe_positions] == signal_date_codes
            enough_history = end_positions >= sequence_length - 1
            candidate_mask = inside_stock_history & exact_signal_date & enough_history
            candidate_positions = end_positions[candidate_mask]
            candidate_signal_rows = stock_signals.iloc[np.flatnonzero(candidate_mask)]

            if len(candidate_positions) == 0:
                continue

            starts = candidate_positions - sequence_length + 1
            consecutive_dates = (
                stock_date_codes[candidate_positions]
                - stock_date_codes[starts]
                == sequence_length - 1
            )

            # Reject windows with missing feature values instead of filling
            # them using statistics estimated from validation or test data.
            finite_rows = np.isfinite(values).all(axis=1)
            non_finite_prefix = np.concatenate(
                ([0], np.cumsum(~finite_rows, dtype=np.int64))
            )
            complete_windows = (
                non_finite_prefix[candidate_positions + 1]
                - non_finite_prefix[starts]
                == 0
            )
            keep = consecutive_dates & complete_windows
            candidate_positions = candidate_positions[keep]
            candidate_signal_rows = candidate_signal_rows.iloc[np.flatnonzero(keep)]
            if len(candidate_positions) == 0:
                continue

            stock_index = len(self.stock_features)
            self.stock_features.append(values)
            # Numeric chunks avoid millions of temporary Python ints/floats.
            example_symbols.append(np.full(len(candidate_positions), symbol, dtype=object))
            example_stock_indices.append(np.full(len(candidate_positions), stock_index, dtype=np.int32))
            example_end_positions.append(candidate_positions.astype(np.int32))
            example_targets.append(candidate_signal_rows[target_column].to_numpy(dtype=np.float32))
            example_date_codes.append(candidate_signal_rows['date_code'].to_numpy(dtype=np.int32))

        # Compact numeric arrays keep millions of example indexes manageable.
        if not example_targets:
            raise ValueError('No complete sequences were available for this split')
        self.example_stock_indices = np.concatenate(example_stock_indices)
        self.example_end_positions = np.concatenate(example_end_positions)
        self.example_targets = np.concatenate(example_targets)
        self.example_date_codes = np.concatenate(example_date_codes)
        self.example_symbols = np.concatenate(example_symbols)
        self.sequence_length = sequence_length

        if len(self.example_targets) == 0:
            raise ValueError("No complete sequences were available for this split")

    def __len__(self) -> int:
        """Return the number of labelled sequences in this split."""
        return len(self.example_targets)

    def __getitem__(self, index: int) -> tuple:
        """Return sequence features, forward return, and signal-date code."""
        stock_index = self.example_stock_indices[index]
        end_position = self.example_end_positions[index]
        start_position = end_position - self.sequence_length + 1
        sequence = self.stock_features[stock_index][start_position : end_position + 1]
        target = self.example_targets[index]
        date_code = self.example_date_codes[index]
        return (
            torch.from_numpy(sequence),
            torch.tensor(target, dtype=torch.float32),
            torch.tensor(date_code, dtype=torch.int32),
        )
