"""Run matched baselines, architectural ablations, and retrospective annual folds."""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import yaml
from dataset import chronological_splits
from technical import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def baselines(data_config, reference, output):
    """Fit fixed baselines on sequence-eligible training rows and exact test keys."""
    # The experiment launcher does not need to hold PyTorch in memory while
    # separate training processes run. Import it only for baseline preparation.
    from final_model import DateSequences, STATES
    from sklearn.linear_model import Ridge
    from lightgbm import LGBMRegressor
    settings = yaml.safe_load(Path(data_config).read_text())
    features = [f + '_cs_zscore' for f in FEATURE_COLUMNS]
    target = 'forward_return_20d'
    columns = ['date', 'symbol', 'target_end', target, 'return_20d'] + features + STATES
    panel = pd.read_parquet(ROOT / 'data/processed/sp500_regime_panel.parquet', columns=columns,
                            filters=[('date', '<=', pd.Timestamp(settings['splits']['test']['end']))])
    for column in features + STATES:
        panel[column] = panel[column].astype(np.float32)
    split = chronological_splits(panel, {'train': settings['splits']['train']}, target)['train']
    signals = split.dropna(subset=features + STATES + [target])
    history = panel.loc[panel.date <= signals.date.max()]
    length = yaml.safe_load((ROOT / 'configs/final.yaml').read_text())['sequence_length']
    sequence_data = DateSequences(history, signals, features, target, length)
    # Match the neural model's complete-window eligibility for training as well
    # as scoring. The baselines use final-date features on those same examples.
    selected = np.concatenate(sequence_data.groups)
    calendar = np.array(sorted(history.date.unique()))
    keys = pd.DataFrame({'date': calendar[sequence_data.samples.example_date_codes[selected]],
                         'symbol': sequence_data.samples.example_symbols[selected]})
    training = keys.merge(signals, on=['date', 'symbol'], validate='one_to_one')
    ref = pd.read_parquet(reference)
    evaluation = ref[['date', 'symbol', 'target']].merge(panel[['date', 'symbol', target] + features + ['return_20d']], on=['date', 'symbol'], validate='one_to_one')
    if len(evaluation) != len(ref) or not np.allclose(evaluation.target, evaluation[target], atol=1e-6):
        raise ValueError('Reference predictions do not match panel labels')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, model in [('ridge', Ridge(alpha=1.)), ('lightgbm', LGBMRegressor(n_estimators=250, learning_rate=.05, num_leaves=15, min_child_samples=100, random_state=7, verbosity=-1))]:
        model.fit(training[features], training[target])
        result = evaluation[['date', 'symbol', 'target']].copy()
        result['prediction'] = model.predict(evaluation[features])
        result.to_parquet(output / f'{name}_test_predictions.parquet', index=False)
    result = evaluation[['date', 'symbol', 'target']].copy()
    result['prediction'] = evaluation.return_20d
    result.to_parquet(output / 'momentum_test_predictions.parquet', index=False)


def neural(data_path, output, variant, score=False):
    """Run one configured training or checkpoint-scoring command visibly."""
    command = [sys.executable, str(ROOT / 'src/final_model.py'), '--data-config', str(data_path), '--output', str(output), '--variant', variant]
    if score:
        command.append('--test')
    print(' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def walk_forward():
    """Retrain annually with a preceding validation year and purged labels.

    These folds reuse an already inspected period and are retrospective robustness
    checks. Fixed regime cutoffs were estimated through 2018, before every fold.
    """
    base = yaml.safe_load((ROOT / 'configs/sp500.yaml').read_text())
    for year in range(2022, 2026):
        folder = ROOT / f'results/walk_forward/{year}'
        folder.mkdir(parents=True, exist_ok=True)
        base['splits'] = {
            'train': {'start': '2010-01-01', 'end': f'{year-2}-12-31'},
            'validation': {'start': f'{year-1}-01-01', 'end': f'{year-1}-12-31'},
            'test': {'start': f'{year}-01-01', 'end': f'{year}-12-31'}}
        data_path = folder / 'data.yaml'
        data_path.write_text(yaml.safe_dump(base))
        neural(data_path, folder, 'both')
        neural(data_path, folder, 'both', score=True)
        baselines(data_path, folder / 'control_17_test_predictions.parquet', folder)


def ablations():
    """Remove one component at a time; save new runs outside original results."""
    for variant in ['no_temporal', 'no_cross_asset', 'no_ranking']:
        folder = ROOT / 'results/ablations' / variant
        neural(ROOT / 'configs/sp500.yaml', folder, variant)
        neural(ROOT / 'configs/sp500.yaml', folder, variant, score=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['baselines', 'walk-forward', 'ablations'])
    args = parser.parse_args()
    if args.stage == 'baselines':
        baselines(ROOT / 'configs/sp500.yaml', ROOT / 'results/final/control_17_test_predictions.parquet', ROOT / 'results/matched_baselines')
    elif args.stage == 'walk-forward':
        walk_forward()
    else:
        ablations()
