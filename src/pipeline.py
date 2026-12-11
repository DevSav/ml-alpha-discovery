"""Command-line entry point for the initial price-to-feature pipeline.

The steps are deliberately kept in order and visible here: read configuration,
load raw prices, build features, save the panel, and report split sizes.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

# Running this file directly adds src/ to Python's import path, so these simple
# sibling modules can be imported without installing the repository as a package.
from dataset import chronological_splits
from market_data import download_prices, validate_prices
from normalization import add_cross_sectional_zscores
from technical import FEATURE_COLUMNS, build_features


def run(config_path: str, download: bool = True) -> None:
    # Resolve the config path first; output paths are relative to the repository
    # root, not to whichever directory happened to launch Python.
    config_file = Path(config_path).resolve()
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    root = config_file.parent.parent

    # Read output locations from YAML so paths can be changed without code edits.
    raw_path = root / config["paths"]["raw_prices"]
    processed_path = root / config["paths"]["processed_dataset"]
    # Create directories only when needed; no data files are committed by default.
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    if download:
        # Fetch the full configured universe and save the unchanged input bars.
        prices = download_prices(
            config["universe"], config["date_range"]["start"], config["date_range"]["end"]
        )
        prices.to_parquet(raw_path, index=False)
    else:
        # Reuse a previous download to iterate on feature calculations offline.
        prices = validate_prices(pd.read_parquet(raw_path))

    # Keep the target horizon in one configuration value for both labels and splits.
    horizon = int(config["target"]["horizon_days"])
    panel = build_features(prices, horizon_days=horizon)
    # Normalize each signal date across the stocks available in that date's panel.
    panel = add_cross_sectional_zscores(panel, FEATURE_COLUMNS)
    # Save the complete panel; split-specific filtering happens afterward.
    panel.to_parquet(processed_path, index=False)

    # Print counts to make it obvious if a date split or data download is empty.
    target_column = "forward_return_{}d".format(horizon)
    splits = chronological_splits(panel, config["splits"], target_column)
    print("Saved raw prices: {} ({} rows)".format(raw_path, len(prices)))
    print("Saved feature panel: {} ({} rows)".format(processed_path, len(panel)))
    for name, frame in splits.items():
        print("{}: {} labelled rows".format(name, len(frame)))


def main() -> None:
    # Expose only the two options needed for this first milestone.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml", help="YAML pipeline config")
    parser.add_argument(
        "--reuse-raw", action="store_true", help="Build features from existing raw Parquet data"
    )
    args = parser.parse_args()
    run(args.config, download=not args.reuse_raw)


if __name__ == "__main__":
    main()
