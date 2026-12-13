"""Run the research evaluation commands in a visible, reproducible order."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
import matplotlib.pyplot as plt
from research_evaluation import OUT, audit, backtest, uncertainty

ROOT = Path(__file__).resolve().parents[1]


def command(script, *arguments):
    """Stop immediately when a dependent preparation or training stage fails."""
    args = [sys.executable, str(ROOT / 'src' / script), *arguments]
    print(' '.join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def ensemble(folder, name):
    """Average within-date percentile ranks across all three seeds on common keys."""
    joined = None
    for seed in [17, 23, 41]:
        part = pd.read_parquet(folder / f'{name}_{seed}_test_predictions.parquet')
        part[f's{seed}'] = part.groupby('date').prediction.rank(pct=True)
        columns = ['date', 'symbol', f's{seed}'] + (['target'] if joined is None else [])
        joined = part[columns] if joined is None else joined.merge(part[columns], on=['date', 'symbol'], validate='one_to_one')
    joined['prediction'] = joined[['s17', 's23', 's41']].mean(axis=1)
    path = folder / f'{name}_ensemble_predictions.parquet'
    joined[['date', 'symbol', 'target', 'prediction']].to_parquet(path, index=False)
    return path


def run_extended():
    """Continue with ablations and annual folds using existing saved predictions."""
    regime = ensemble(ROOT / 'results/final', 'regime')
    gc.collect()
    command('research_comparisons.py', 'ablations')
    ablation_predictions = [ensemble(ROOT / 'results/ablations' / name, name)
                            for name in ['no_temporal', 'no_cross_asset', 'no_ranking']]
    uncertainty([regime] + ablation_predictions, OUT / 'ablations')
    gc.collect()
    command('research_comparisons.py', 'walk-forward')
    for year in range(2022, 2026):
        fold = ROOT / f'results/walk_forward/{year}'
        reference = ensemble(fold, 'control')
        conditioned = ensemble(fold, 'regime')
        uncertainty([reference, conditioned] + [fold / f'{name}_test_predictions.parquet' for name in ['ridge', 'lightgbm', 'momentum']], OUT / str(year))


def run_portfolios():
    """Rebuild only portfolios from saved forecasts and record each outcome."""
    OUT.mkdir(parents=True, exist_ok=True)
    folder = ROOT / 'results/final'
    required = [folder / f'{name}_{seed}_test_predictions.parquet'
                for name in ['control', 'regime'] for seed in [17, 23, 41]]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError('Missing saved predictions: ' + ', '.join(missing))
    runs = required + [ensemble(folder, name) for name in ['control', 'regime']]
    failures, statuses = [], []
    # Keep successful strategies separate from failed ones. Persist progress
    # after each simulation so an interruption cannot conceal earlier failures.
    status_path = OUT / 'portfolio_status.csv'
    failure_path = OUT / 'backtest_failures.json'
    if status_path.exists():
        status_path.unlink()
    failure_path.write_text('[]')
    for path in runs:
        costs = [0., 10., 25.] if 'ensemble' in path.name else [10.]
        for cost in costs:
            for strategy in ['long_short', 'equal_weight']:
                row = dict(file=str(path), cost_bps=cost, strategy=strategy)
                print(f'Portfolio: {path.stem}, {strategy}, cost {cost:g} bps', flush=True)
                try:
                    backtest(path, cost_bps=cost, strategy=strategy)
                    statuses.append(dict(row, status='complete', error=''))
                except ValueError as error:
                    failures.append(dict(row, error=str(error)))
                    statuses.append(dict(row, status='blocked', error=str(error)))
                    print(str(error), flush=True)
                pd.DataFrame(statuses).to_csv(status_path, index=False)
                failure_path.write_text(json.dumps(failures, indent=2))
    print('Portfolio reports:', OUT)
    print('Completed:', len(statuses) - len(failures), '| Blocked:', len(failures))
    return failures


def main(extended=False, extended_only=False, portfolio_only=False):
    """Generate audit, matched comparisons, uncertainty, and portfolio reports."""
    OUT.mkdir(parents=True, exist_ok=True)
    if portfolio_only:
        run_portfolios()
        return
    if extended_only:
        # Skip completed audit, inference, baselines, and portfolio stages.
        required = [ROOT / f'results/final/regime_{seed}_test_predictions.parquet' for seed in [17, 23, 41]]
        if not all(path.exists() for path in required):
            raise FileNotFoundError('Run the base workflow first; saved regime predictions are missing')
        run_extended()
        print('Extended reports:', OUT)
        return
    audit()
    checks = json.loads((OUT / 'audit.json').read_text())['checks']
    fatal = ['duplicate_prices', 'duplicate_panel', 'invalid_prices', 'label_end_mismatch', 'label_value_mismatch', 'outside_membership', 'panel_rows_missing_raw_price']
    fatal += ['sampled_feature_prefix_mismatch', 'sampled_normalization_mismatch']
    if any(checks[key] for key in fatal):
        raise ValueError('Audit found structural failures; inspect results/evaluation/audit.json before proceeding')
    # This scores existing weights to recover stock-level predictions; it does
    # not select new checkpoints or change model settings from holdout results.
    command('final_model.py', '--test')
    command('research_comparisons.py', 'baselines')
    folder = ROOT / 'results/final'
    control = ensemble(folder, 'control')
    regime = ensemble(folder, 'regime')
    seed_rows = []
    for path in sorted(folder.glob('*_test_predictions.parquet')):
        data = pd.read_parquet(path)
        correlations = [day.prediction.corr(day.target, method='spearman') for _, day in data.groupby('date')]
        seed_rows.append({'run': path.stem, 'mean_rank_ic': pd.Series(correlations).mean()})
    seed_summary = pd.DataFrame(seed_rows)
    seed_summary.to_csv(OUT / 'all_seeds.csv', index=False)
    seed_summary.plot.bar(x='run', y='mean_rank_ic', legend=False, title='All frozen seeds: holdout rank IC')
    plt.axhline(0, color='black', linewidth=1)
    plt.tight_layout()
    plt.savefig(OUT / 'all_seeds.png')
    plt.close()
    baselines = list((ROOT / 'results/matched_baselines').glob('*_predictions.parquet'))
    uncertainty([control, regime] + baselines)
    # Report every seed, not just the best-performing run. Cost sensitivity is
    # evaluated on the fixed ensembles; failures remain visible in a log.
    failures = run_portfolios()
    if extended:
        del data
        gc.collect()
        run_extended()
    print('Reports and graphs:', OUT)
    print('Backtests requiring event review:', len(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--extended', action='store_true', help='Also train ablations and annual walk-forward folds (long running)')
    stages.add_argument('--extended-only', action='store_true', help='Start at ablations using previously exported predictions')
    stages.add_argument('--portfolio-only', action='store_true', help='Rebuild portfolios from saved predictions; no training or inference')
    args = parser.parse_args()
    main(args.extended, args.extended_only, args.portfolio_only)
