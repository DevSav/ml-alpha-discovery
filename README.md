# Regime-aware equity return research

This project compares conventional and regime-conditioned Transformers for ranking
historical S&P 500 members by future returns. It includes matched Ridge, LightGBM
and momentum baselines, three seeds, component ablations, annual retraining, and
portfolio simulations with costs and documented halt handling.

**Finding:** regime conditioning produced mixed predictive evidence. At the central
cost assumptions, both long-short ensembles lost money. This is an exploratory
research result, not a validated trading strategy.

## Read the completed project

- [IEEE LaTeX report](report/main.tex): methods, results, figures, references and limitations.
- [Report instructions](report/README.md): open in Overleaf or compile locally.
- [Research notebook](notebooks/research_walkthrough.ipynb): one explanatory walkthrough
  that reads saved results, with no automatic training.

If your experiments have finished, **you do not need to train again**. Refresh the
paper's tables and graphs only when results change:

```powershell
python scripts/build_report_assets.py
```

Then run the notebook cells to display them. The checked-in `report/data`, `tables`
and `figures` also make the paper readable without downloading the large dataset.
The asset script requires the full local evaluation outputs.

## Reproduce the research

Run commands from this repository's root. Each step writes its named outputs;
training again replaces checkpoints. Existing completed runs can be left in place.

### Step 1: Install dependencies

```powershell
python -m pip install -r requirements.txt
```

No package installation with `pip install -e` is needed. Open the notebook in your
existing Jupyter-compatible editor.

### Step 2: Prepare the historical data and market conditions

```powershell
python src/sp500_pipeline.py --config configs/sp500.yaml
python src/build_regimes.py --config configs/regimes.yaml
```

Skip these when the prepared data exists. The [data guide](docs/sp500-data.md)
describes the pinned community source and its limitations. If the FRED download
fails, save the [Treasury-yield CSV](https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&cosd=2008-01-01&coed=2025-12-31)
as `data/raw/fred_dgs10.csv`, then rerun the second command.

### Step 3: Train the final models

```powershell
python src/final_model.py
```

This trains control and regime models using three seeds, with validation early
stopping. Settings are in `configs/final.yaml`. PyTorch uses CUDA when available
and CPU otherwise. Training may take a long time.

### Step 4: Evaluate and run robustness experiments

```powershell
python src/research_workflow.py --extended
```

This scores the saved checkpoints, fits matched baselines, audits the data,
compares predictions, simulates portfolios, and trains ablations and annual folds.
The 2022–2025 evaluation period has already been inspected; these comparisons
are retrospective. See the [evaluation guide](docs/research-evaluation.md).

Use the base command without `--extended` to omit the extra training. Use
`--extended-only` to start at ablations after the base workflow has finished;
it starts those experiments again rather than resuming individual epochs.

### Step 5: Review portfolios and prepare the report

To rebuild only portfolios from saved predictions:

```powershell
python src/research_workflow.py --portfolio-only
python scripts/build_report_assets.py
```

Inspect `results/evaluation/portfolio_status.csv` and `backtest_failures.json`.
Read the [security event review](docs/security-events.md) before interpreting
wealth curves. The report uses daily execution simulations, not the older
label-based cohort diagnostics that remain among local saved outputs.

## Repository layout

| Folder | Purpose |
| --- | --- |
| `src/` | Data, features, sequences, final model, comparisons and evaluation |
| `configs/` | Data splits, market descriptors, final training and event dates |
| `notebooks/` | One readable walkthrough |
| `report/` | IEEE paper, generated tables, figures and portable result summaries |
| `docs/` | Data, evaluation and event assumptions |
| `scripts/` | Paper assets and optional Yahoo consistency audit |
| `tests/` | Existing feature/alignment checks; not run during this cleanup |
| `data/`, `results/` | Preserved local datasets, predictions and checkpoints; large files excluded from Git |

The retired 20-stock pipeline and preliminary model scripts/configs/guides have
been removed. Their local outputs were preserved as historical evidence. The
shared sequence builder is now `src/sequences.py`; its implementation is unchanged.
