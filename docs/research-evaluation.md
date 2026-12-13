# Research evaluation

If training and robustness experiments have finished, rerun **only portfolios**:

```powershell
python src/research_workflow.py --portfolio-only
```

This reads the six saved final-model prediction files, rebuilds their two rank
ensembles, and evaluates 24 strategy/cost combinations. It does not train models,
export neural predictions, or rerun ablations. Inspect `portfolio_status.csv` and
`backtest_failures.json` under `results/evaluation` before interpreting graphs.
Each strategy has separate trade, event and equity files; unresolved prices have
a separate `_blocked.csv` identifying the exact securities and date.

Run from the repository root:

```powershell
python src/research_workflow.py
```

This audits local inputs, exports stock-level forecasts from the already saved
checkpoints, fits fixed Ridge/LightGBM and momentum baselines, compares them on
identical stock/date rows, and creates portfolio simulations and figures.
Existing holdout aggregate CSVs are regenerated from the same frozen weights.
No new neural training occurs in this command.

Then run the architectural and annual robustness experiments:

```powershell
python src/research_comparisons.py ablations
python src/research_comparisons.py walk-forward
```

Alternatively `python src/research_workflow.py --extended` runs all three stages.
If the base evaluation completed but the extended stage failed, continue with
`python src/research_workflow.py --extended-only`. This starts the ablation stage
again; it does not resume a partially trained epoch or skip completed ablations.
Sequence preparation now reads only required columns, stores model inputs as
float32, and groups row indexes rather than copying the whole feature matrix.
The extended run trains many full models and can take considerably longer than
the original experiment. It uses all three seeds. Original checkpoints stay in
`results/final`; new checkpoints go in `results/ablations` and `results/walk_forward`.

## Audit

`results/evaluation/audit.json` contains price and panel duplicates, invalid
prices, label reconstruction, membership checks, source hashes and a list of
unresolved external checks. Structural failures stop the workflow. Gaps and
large moves have separate CSVs for investigation; they are not automatically
deleted. This audit cannot verify permanent issuer identity, delisting cash
recoveries, or market-calendar completeness from the current local tables.
Those questions require source-event evidence. The macro lag is a conservative
availability assumption, not a reconstruction of historical publication vintages.

## Portfolio simulation

Signals use the previous close, orders execute at the next observed market
session's close, and holdings are marked daily with drifting weights. Positions
rebalance every 20 market sessions. Turnover includes entries, exits, and final
liquidation. Each leg has half gross exposure; a same-universe equal-weight
long-only benchmark is also simulated. Costs are charged on traded notional;
short financing defaults to 300 basis points annually. Sensitivity runs use
0, 10 and 25 basis points per traded notional for the ensemble portfolios.

Prices are adjusted total-return closes, so these are accounting units rather
than literal share counts. There is no assumed access to next-open prices.
Cash earns zero; fills at the close and borrow availability are assumptions.
Documented bank-failure halts are handled using `configs/security_events.csv`.
During these intervals, the last pre-halt adjusted close is a stale accounting
mark, not a tradable price or fair-value estimate. Holdings remain in the book,
borrow fees continue, and orders cannot execute. On the first OTC session the
holding takes the recorded price change and is liquidated at that close, with
execution costs. New positions are excluded from the halt date onward. The
dataset retains the original ticker for OTC continuations. See
[the event review](security-events.md) for sources and limitations.

Rebalances retain trapped positions alongside new targets; gross exposure can
therefore exceed one. Daily output records gross exposure and cash weight.
Cash has zero yield and no debit financing charge. Final liquidation must fully
complete or that strategy is marked blocked. These assumptions can affect returns.

Missing or zero-volume observations outside documented intervals still stop the
affected strategy. Unknown positive-volume stale quotes may remain undetected.
Market impact and actual stock-loan availability remain unmodelled. Review
`backtest_failures.json` before interpreting any equity curves. Successful curves
do not establish full source-data validation.

## Uncertainty and robustness

The workflow averages within-date percentile rankings across the three seeds
to form fixed control and regime ensembles, then intersects all model rows.
It reports paired mean-IC differences with a 60-session moving-block bootstrap
(2,000 replicates), preserving dependence from overlapping targets. Intervals
are descriptive and not adjusted for multiple comparisons or prior model
selection. Regime breakdowns and rolling IC plots use the identical observations.

## Controlled comparisons

Final baselines use the neural models' sequence-eligible training rows and exact
evaluation keys. Architectural ablations disable temporal attention, cross-asset
attention, or ranking loss one at a time; the existing control disables regime
information. Disabled modules retain allocated parameters but do not participate
in the forward pass, so effective capacity differs for structural ablations.
This should be disclosed rather than described as a perfect capacity match.

Annual folds train through two years before the evaluation year, select epochs
on the preceding year, and evaluate that year. Labels are purged at boundaries.
Folds cover 2022–2025; the fixed regime thresholds learned through 2018 precede
every fold. Features use rolling information available on their dates.
These are retrospective robustness experiments because 2022–2025 has already
been inspected. They do not create a fresh untouched holdout.

To analyze any fold or ablation after it finishes, pass its prediction files to:

```powershell
python src/research_evaluation.py uncertainty results/final/regime_17_test_predictions.parquet results/ablations/no_ranking/no_ranking_17_test_predictions.parquet
```

Always compare all seeds and disclose every fold, including negative results.
The implementation was not executed or tested during this change, as requested.
