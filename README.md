# Regime-Aware Cross-Asset Transformers for Multi-Factor Alpha Discovery

Research code for the project described in [Project_Proposal.md](Project_Proposal.md). The initial milestone builds a reproducible daily price and technical-feature panel. The research universe is currently a 20-stock prototype and is not suitable for claims about historical investable performance because it has survivorship bias.

## Initial data pipeline

The pipeline downloads adjusted daily OHLCV bars from Yahoo Finance, validates the requested universe, builds point-in-time technical features and a 20-trading-day forward-return target, adds same-date cross-sectional z-scores, and writes raw and processed Parquet files. It also reports chronological split sizes and purges observations whose forward-return windows cross the end of their split.

The configured periods are training through 2018, validation from 2019 through 2021, and testing from 2022 through 2025. These date ranges are research defaults and should be revisited before final experiments. The final test period should remain unused until feature and model choices are fixed.

### Setup

Python 3.9 or newer is required. From the repository root, install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

### Download and build the panel

```powershell
python src/pipeline.py --config configs/data.yaml
```

To rebuild features from the saved raw prices without downloading again:

```powershell
python src/pipeline.py --config configs/data.yaml --reuse-raw
```

Raw and processed data are stored under `data/` and ignored by Git. Yahoo Finance is intended for prototyping; availability, adjustments, and historical coverage should be checked before drawing research conclusions. Fundamental or macroeconomic features are not yet included.

### Week 1 review

- Open [`notebooks/01_exploratory_analysis.ipynb`](notebooks/01_exploratory_analysis.ipynb) in a notebook-capable editor to inspect the saved prices and plots.
- Read [`reports/week1_data_quality.md`](reports/week1_data_quality.md) for the completed coverage and quality review.

## Week 2: Feature engineering

- The pipeline builds momentum, volatility, liquidity, and technical inputs, then adds a cross-sectional z-score for each input using only stocks on the same signal date.
- The forward target is the close-to-close return over the next 20 observed sessions. `target_end` records when that label ends; split preparation removes labels that cross a split boundary.
- [`notebooks/02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb) reviews features, normalization, targets, and split sizes.
- Run the leakage-prevention checks with `python -m pytest` from the repository root.

## Week 3: Baseline models

- Run `python src/baseline.py --config configs/baseline.yaml` to compare 20-day momentum, Ridge, and LightGBM on the validation period.
- The script uses normalized features and trains only on the configured training period. It does not score the 2022–2025 test period.
- Results are written to `reports/week3_baseline_validation.md` and `results/week3_validation_metrics.csv`.
- Until a historical membership and delisted-stock dataset is available, these 20-stock results are engineering smoke checks only.

## Expanding the research universe

The current Yahoo Finance list is a fixed prototype and has survivorship bias. Before formal model comparisons, use historical S&P 500 membership together with active and delisted prices. Sharadar documents both tables, including permanent identifiers and membership change dates, but the history requires a paid subscription: [stock prices](https://sharadar.com/docs/stocks) and [S&P 500 constituents](https://sharadar.com/docs/sp500). This workspace has no Sharadar key or downloaded dataset, so the broader universe and formal model comparison remain pending data access.

## Current scope

- Daily adjusted price and volume ingestion for the proposal's prototype universe.
- Momentum, volatility, liquidity, and technical features using data through each signal date, plus per-date cross-sectional z-scores.
- Forward 20-session close-to-close return target and split-boundary purging.
- No model training, regime labelling, portfolio simulation, or transaction-cost model yet.

## Code style

Keep implementations direct and easy to trace. Prefer a few clear steps over compact pandas expressions or general-purpose abstractions. Add comments and docstrings to explain each processing stage, especially date alignment, target construction, and any choice that affects research validity. Comments should explain why a step exists, not merely repeat the line of code.
