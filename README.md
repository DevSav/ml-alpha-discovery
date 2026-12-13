# Regime-Aware Cross-Asset Transformers

**[Read the research report (PDF)](Report.pdf)**

I built this project to explore a question that interested me: can a model make
better stock predictions if it knows what kind of market it is operating in?
Relationships that work in a calm, rising market may behave differently when
volatility increases, rates change, or stocks start moving together.

I compared a conventional Transformer with a version conditioned on market
regimes, using historical S&P 500 members. I wanted to look beyond prediction
scores, so I also included simpler baselines, repeated runs, component ablations,
annual retraining, and portfolio simulations with trading costs.

## What I found

The regime-aware model improved some results, but the evidence was mixed. Its
improvement in average ranking quality was not statistically conclusive, and
both long-short portfolios lost money under the central cost assumptions.

| Portfolio | Total return, 2022–2025 | Maximum drawdown |
| --- | ---: | ---: |
| Conventional Transformer, long–short | −11.60% | −15.93% |
| Regime-aware Transformer, long–short | −7.72% | −18.41% |
| Equal-weight stocks, long-only | +26.92% | −21.74% |

These simulations assume 10 basis points of execution cost per traded notional
and 300 basis points of annual short borrowing cost. The long-only benchmark has
different market exposure, so it is not a risk-matched comparison.

For me, the useful outcome is understanding where the approach falls short as
well as where it helps. I do not consider these results evidence of a profitable
trading strategy. The [report](Report.pdf) covers the negative results, uncertainty,
data limitations and execution assumptions in detail.

## How it works

The model reads twenty consecutive feature rows for each stock, uses temporal
attention to summarize its history, then uses cross-asset attention to exchange
information across stocks. The regime-aware version also receives four market
descriptors: volatility, market trend, Treasury-yield direction and correlation
with the market.

The experiment uses 21 technical features, a combined regression and ranking
objective, and three random seeds. Ridge, LightGBM and momentum provide simpler
reference models. Training covers 2010–2018, validation covers 2019–2021, and
the original evaluation covers 2022–2025. Because that evaluation period has
already been inspected, the later robustness experiments are retrospective.

I have kept the implementation explicit and commented so the research is easier
to follow. The [notebook](notebooks/research_walkthrough.ipynb) walks through the
final workflow; its charts use locally generated results. To read the findings
without running anything, start with **[Report.pdf](Report.pdf)**.

## Run the project

Run these commands from the repository root. Large datasets, predictions and
model checkpoints are not included on GitHub. A fresh clone needs the data
preparation and training steps; an existing completed run does not.

### Step 1: Install the libraries

```powershell
python -m pip install -r requirements.txt
```

### Step 2: Prepare the data and market conditions

```powershell
python src/sp500_pipeline.py --config configs/sp500.yaml
python src/build_regimes.py --config configs/regimes.yaml
```

The [data guide](docs/sp500-data.md) explains the pinned public source and its
limitations. If the Treasury-yield download fails, save the
[FRED CSV](https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&cosd=2008-01-01&coed=2025-12-31)
as `data/raw/fred_dgs10.csv`, then rerun the second command.

### Step 3: Train the final models

```powershell
python src/final_model.py
```

This trains both models across three seeds, selecting checkpoints by validation
performance. It uses CUDA when available and CPU otherwise. Settings are in
`configs/final.yaml`. Rerunning training replaces existing checkpoints.

### Step 4: Evaluate and run the robustness experiments

```powershell
python src/research_workflow.py --extended
```

This audits the inputs, scores saved checkpoints, fits matched baselines, compares
predictions, simulates portfolios, and trains ablations and annual folds. It can
take a long time. Omit `--extended` to skip the additional model training.
See the [evaluation guide](docs/research-evaluation.md) for individual stages.

### Step 5: Explore the results

```powershell
python scripts/build_report_assets.py
```

This creates local tables and figures from the saved evaluation outputs without
rerunning models. Then open the [notebook](notebooks/research_walkthrough.ipynb)
in a Jupyter-compatible editor and run its display cells. The generated `report/`
folder stays local; GitHub contains only the finished report PDF.

If only the portfolio results need rebuilding:

```powershell
python src/research_workflow.py --portfolio-only
```

Check `results/evaluation/portfolio_status.csv` and `backtest_failures.json` before
interpreting the curves. The [event review](docs/security-events.md) explains how
bank-failure halts and OTC exits are handled.

## Find your way around

| Path | Contents |
| --- | --- |
| [Report.pdf](Report.pdf) | The complete research paper |
| `src/` | Data preparation, features, models and evaluation |
| `configs/` | Data splits, training settings and reviewed event dates |
| `notebooks/` | One explanatory walkthrough |
| `docs/` | Data sources and research assumptions |
| `scripts/` | Result figures and an optional Yahoo price-consistency audit |
| `tests/` | Feature and time-alignment checks |

The project draws on Gu, Kelly and Xiu's work on machine learning in asset pricing
and MASTER's market-guided stock forecasting. It is not a replication of either
paper, and I do not claim that market conditioning itself is a new idea. Full
references and the scope of the comparison are in the [report](Report.pdf).
