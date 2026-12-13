"""Train temporal/cross-asset Transformers and evaluate a frozen holdout once."""

import argparse
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import yaml
from sequences import StockSequenceDataset
from dataset import chronological_splits
from technical import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
STATES = ['high_volatility', 'bear_market', 'rates_rising', 'high_market_correlation']


class DateSequences(Dataset):
    """Gather complete stock sequences into one cross-section per signal date."""

    def __init__(self, history, signals, features, target, length):
        self.samples = StockSequenceDataset(history, signals, features, target, length)
        codes = self.samples.example_date_codes
        calendar = sorted(history.date.unique())
        self.groups = []
        self.dates = []
        self.regimes = []
        states = history[['date'] + STATES].groupby('date').first()
        for code in np.unique(codes):
            indexes = np.flatnonzero(codes == code)
            if len(indexes) < 10:
                continue
            date = pd.Timestamp(calendar[code])
            self.groups.append(indexes)
            self.dates.append(date)
            self.regimes.append(torch.tensor(states.loc[date].values, dtype=torch.float32))

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        rows = [self.samples[int(i)] for i in self.groups[index]]
        return torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows]), self.regimes[index]


class ResearchTransformer(nn.Module):
    """Encode each stock's history, then exchange information across stocks."""

    def __init__(self, features, length, regime, width=64, temporal=True, cross_asset=True):
        super().__init__()
        self.use_regime = regime
        self.use_temporal = temporal
        self.use_cross_asset = cross_asset
        self.project = nn.Linear(features, width)
        self.position = nn.Parameter(torch.randn(length, width) * .02)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 4, .1, batch_first=True), 2)
        self.cross_asset = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 4, .1, batch_first=True), 2)
        # Both controls have identical parameter counts. The control receives
        # zeros here, so only the conditioned model gets market-state information.
        self.gate = nn.Linear(4, width * 2)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, sequence, state):
        """Return a score per stock using observations through the signal close."""
        projected = self.project(sequence) + self.position
        encoded = self.temporal(projected) if self.use_temporal else projected
        stocks = encoded[:, -1]
        context = state if self.use_regime else torch.zeros_like(state)
        scale, offset = self.gate(context).chunk(2)
        stocks = stocks * (1 + .1 * torch.tanh(scale)) + .1 * offset
        if self.use_cross_asset:
            stocks = self.cross_asset(stocks.unsqueeze(0)).squeeze(0)
        return self.head(stocks).squeeze(-1)


def objective(prediction, target, ranking_weight):
    """Combine return calibration with within-date pairwise ranking."""
    left = torch.randint(len(target), (4096,), device=target.device)
    right = torch.randint(len(target), (4096,), device=target.device)
    direction = torch.sign(target[left] - target[right])
    valid = direction != 0
    rank = torch.nn.functional.softplus(-direction[valid] * (prediction[left[valid]] - prediction[right[valid]])).mean() if valid.any() else prediction.sum() * 0
    return torch.nn.functional.mse_loss(prediction, target) + ranking_weight * rank


def evaluate(model, data, device, prediction_path=None):
    """Produce daily rank correlations and a cohort portfolio diagnostic."""
    model.eval()
    records = []
    predictions = []
    with torch.no_grad():
        for i in range(len(data)):
            x, y, state = data[i]
            scores = model(x.to(device), state.to(device)).cpu().numpy()
            actual = y.numpy()
            if prediction_path is not None:
                predictions.append(pd.DataFrame(dict(
                    date=data.dates[i],
                    symbol=data.samples.example_symbols[data.groups[i]],
                    prediction=scores, target=actual)))
            order = np.argsort(scores)
            count = max(1, len(order) // 10)
            records.append(dict(date=data.dates[i], rank_ic=pd.Series(scores).corr(pd.Series(actual), method='spearman'),
                                long_return=actual[order[-count:]].mean(), short_return=actual[order[:count]].mean(), stocks=len(actual)))
    if prediction_path is not None:
        pd.concat(predictions, ignore_index=True).to_parquet(prediction_path, index=False)
    return pd.DataFrame(records)


def run(test=False, export_validation=False, config_path='configs/final.yaml', data_path='configs/sp500.yaml', output_path='results/final', variant='both'):
    """Select checkpoints on validation; test only with an explicit CLI flag."""
    cfg = yaml.safe_load((ROOT / config_path).read_text())
    data_cfg = yaml.safe_load((ROOT / data_path).read_text())
    features = [f + '_cs_zscore' for f in FEATURE_COLUMNS]
    target = 'forward_return_20d'
    end = data_cfg['splits']['test' if test else 'validation']['end']
    # Read only model inputs and label metadata; raw features and later dates
    # need not occupy memory during sequence construction.
    columns = ['date', 'symbol', 'target_end', target] + features + STATES
    panel = pd.read_parquet(ROOT / 'data/processed/sp500_regime_panel.parquet',
                            columns=columns, filters=[('date', '<=', pd.Timestamp(end))])
    for column in features + STATES:
        panel[column] = panel[column].astype(np.float32)
    if panel[STATES].isna().any().any():
        raise ValueError('Missing regime descriptors; rebuild the regime panel before training')
    split_names = ['test'] if test else ['validation'] if export_validation else ['train', 'validation']
    metadata = panel[['date', 'symbol', 'target_end', target]]
    splits = chronological_splits(metadata, {n: data_cfg['splits'][n] for n in split_names}, target)
    datasets = {}
    for name, rows in splits.items():
        print('Preparing', name, 'sequences...', flush=True)
        datasets[name] = DateSequences(panel, rows, features, target, cfg['sequence_length'])
        print(name, 'dates:', len(datasets[name]), flush=True)
    del panel, metadata, splits, rows
    gc.collect()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output = ROOT / output_path
    output.mkdir(parents=True, exist_ok=True)
    names = ['control', 'regime'] if variant == 'both' else [variant]
    for name in names:
        conditioned = name != 'control'
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ResearchTransformer(len(features), cfg['sequence_length'], conditioned,
                                        temporal=name != 'no_temporal', cross_asset=name != 'no_cross_asset').to(device)
            checkpoint = output / f'{name}_{seed}.pt'
            if not test and not export_validation:
                optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=.01)
                loader = DataLoader(datasets['train'], batch_size=None, shuffle=True, generator=torch.Generator().manual_seed(seed))
                best, stale = -np.inf, 0
                for epoch in range(cfg['epochs']):
                    model.train()
                    for x, y, state in loader:
                        optimizer.zero_grad()
                        loss = objective(model(x.to(device), state.to(device)), y.to(device), 0. if name == 'no_ranking' else cfg['ranking_weight'])
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                    validation = evaluate(model, datasets['validation'], device)
                    score = validation.rank_ic.mean()
                    print(name, seed, epoch + 1, 'validation rank IC', score, flush=True)
                    if np.isfinite(score) and score > best:
                        best, stale = score, 0
                        torch.save(model.state_dict(), checkpoint)
                        validation.to_csv(output / f'{name}_{seed}_validation.csv', index=False)
                    else:
                        stale += 1
                    if stale >= cfg['patience']:
                        break
            else:
                model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                split = 'test' if test else 'validation'
                result = evaluate(model, datasets[split], device, output / f'{name}_{seed}_{split}_predictions.parquet')
                result.to_csv(output / f'{name}_{seed}_{split}.csv', index=False)
                if export_validation:
                    continue
                # Non-overlapping signal cohorts approximate a 20-session hold.
                # Close-to-close labels are not executable next-open returns.
                # Costs are a fixed round-trip assumption, not measured turnover.
                cohorts = result.iloc[::20].copy()
                cohorts['net_return'] = .5 * (cohorts.long_return - cohorts.short_return) - cfg['round_trip_cost_bps'] / 10000
                cohorts['wealth'] = (1 + cohorts.net_return).cumprod()
                cohorts.to_csv(output / f'{name}_{seed}_cohorts.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Score frozen checkpoints on the final holdout')
    parser.add_argument('--export-validation', action='store_true', help='Export existing validation checkpoint predictions without training')
    parser.add_argument('--config', default='configs/final.yaml')
    parser.add_argument('--data-config', default='configs/sp500.yaml')
    parser.add_argument('--output', default='results/final')
    parser.add_argument('--variant', choices=['both', 'control', 'regime', 'no_temporal', 'no_cross_asset', 'no_ranking'], default='both')
    args = parser.parse_args()
    if args.test and args.export_validation:
        parser.error('Choose either --test or --export-validation')
    run(args.test, args.export_validation, args.config, args.data_config, args.output, args.variant)
