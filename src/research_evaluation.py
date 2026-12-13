"""Audit inputs, simulate delayed execution, and quantify matched prediction uncertainty.

Run individual stages from the CLI. This never trains a neural model.
"""
import argparse
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from build_regimes import mark_membership
from technical import FEATURE_COLUMNS, build_features
from normalization import add_cross_sectional_zscores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/evaluation'


def audit():
    """Record integrity, label alignment, coverage, and unresolved event checks."""
    prices = pd.read_parquet(ROOT / 'data/raw/sp500_prices.parquet').sort_values(['symbol', 'date'])
    panel = pd.read_parquet(ROOT / 'data/processed/sp500_regime_panel.parquet')
    memberships = pd.read_parquet(ROOT / 'data/raw/sp500_membership_intervals.parquet')
    checks = {'duplicate_prices': int(prices.duplicated(['date', 'symbol']).sum()),
              'duplicate_panel': int(panel.duplicated(['date', 'symbol']).sum()),
              'invalid_prices': int((~np.isfinite(prices.close) | prices.close.le(0)).sum()),
              'missing_volume': int(prices.volume.isna().sum()),
              'zero_volume': int(prices.volume.eq(0).sum())}
    # Reconstruct each label directly from raw observations, before membership
    # filtering. A membership exit must not shorten the prediction horizon.
    prices['expected_end'] = prices.groupby('symbol').date.shift(-20)
    prices['expected_return'] = prices.groupby('symbol').close.shift(-20) / prices.close - 1
    joined = panel.merge(prices[['date', 'symbol', 'expected_end', 'expected_return']], on=['date', 'symbol'], validate='one_to_one')
    checks['panel_rows_missing_raw_price'] = len(panel) - len(joined)
    both_missing = joined.target_end.isna() & joined.expected_end.isna()
    checks['label_end_mismatch'] = int((~both_missing & joined.target_end.ne(joined.expected_end)).sum())
    checks['label_value_mismatch'] = int((~np.isclose(joined.forward_return_20d, joined.expected_return, equal_nan=True)).sum())
    checks['outside_membership'] = len(panel) - len(mark_membership(panel[['date', 'symbol']], memberships))
    # Sampled prefix recomputation checks whether removing future raw prices
    # changes saved past features. This is a diagnostic, not full source proof.
    symbols = sorted(prices.symbol.unique())[::max(1, prices.symbol.nunique() // 12)][:12]
    cutoff = pd.Timestamp('2018-12-31')
    prefix = prices.loc[prices.symbol.isin(symbols) & prices.date.le(cutoff)]
    rebuilt = build_features(prefix, horizon_days=20)
    recent = rebuilt.loc[rebuilt.date.ge(cutoff - pd.Timedelta(days=60)), ['date', 'symbol'] + FEATURE_COLUMNS]
    compared = panel.merge(recent, on=['date', 'symbol'], suffixes=('', '_prefix'), validate='one_to_one')
    checks['sampled_prefix_rows'] = len(compared)
    checks['sampled_feature_prefix_mismatch'] = sum(int((~np.isclose(compared[f], compared[f + '_prefix'], equal_nan=True, atol=1e-8)).sum()) for f in FEATURE_COLUMNS)
    # Recompute normalization on complete cross-sections at evenly spaced dates.
    dates = sorted(panel.date.unique())[::max(1, panel.date.nunique() // 12)]
    sample = panel.loc[panel.date.isin(dates)]
    normalized = add_cross_sectional_zscores(sample, FEATURE_COLUMNS)
    checks['sampled_normalization_mismatch'] = sum(int((~np.isclose(sample[f + '_cs_zscore'], normalized[f + '_cs_zscore'], equal_nan=True, atol=1e-8)).sum()) for f in FEATURE_COLUMNS)
    # A global observed calendar diagnoses gaps; it is not an independent
    # exchange-calendar completeness check.
    calendar = pd.Index(sorted(prices.date.unique()))
    prices['session'] = calendar.get_indexer(prices.date)
    prices['session_gap'] = prices.groupby('symbol').session.diff()
    prices.loc[prices.session_gap.gt(1), ['date', 'symbol', 'session_gap']].to_csv(OUT / 'price_gaps.csv', index=False)
    daily = prices.groupby('symbol').close.pct_change(fill_method=None)
    prices.loc[daily.abs().gt(.25), ['date', 'symbol', 'close', 'volume']].to_csv(OUT / 'large_moves.csv', index=False)
    checks['gaps_over_one_session'] = int(prices.session_gap.gt(1).sum())
    checks['large_moves_over_25pct'] = int(daily.abs().gt(.25).sum())
    # Preserve hashes so later revisions cannot silently masquerade as the same run.
    hashes = {}
    for path in (ROOT / 'data/raw').glob('sp500*.parquet'):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        hashes[path.name] = digest.hexdigest()
    (OUT / 'audit.json').write_text(json.dumps({'checks': checks, 'sha256': hashes,
        'unresolved': ['Independent exchange calendar', 'Permanent issuer identities and ticker recycling',
                       'Delisting recovery values and corporate-action verification',
                       'Historical macro release vintages; prior-date lag is an assumption',
                       'Source OHLC and halt flags absent from normalized raw file']}, indent=2))
    print(json.dumps(checks, indent=2))


def backtest(prediction_path, cost_bps=10., borrow_bps=300., strategy=None):
    """Simulate 20-session rebalances at the following close with daily holdings.

    Adjusted closes imply total-return marks. Borrow costs and execution costs
    are explicit assumptions; actual borrow availability is not known.
    """
    # Remove only this simulation's generated artifacts before rebuilding.
    # A failed rerun must not leave an old successful curve presented as current.
    strategies = [strategy] if strategy else ['long_short', 'equal_weight']
    for strategy in strategies:
        stem = Path(prediction_path).stem + '_' + strategy + f'_cost{cost_bps:g}_borrow{borrow_bps:g}'
        for suffix in ['_equity.csv', '_trades.csv', '_events.csv', '_blocked.csv', '.png']:
            artifact = OUT / (stem + suffix)
            if artifact.exists():
                artifact.unlink()
    pred = pd.read_parquet(prediction_path)
    if pred.duplicated(['date', 'symbol']).any():
        raise ValueError('Duplicate predictions')
    raw = pd.read_parquet(ROOT / 'data/raw/sp500_prices.parquet')
    # Do not let the next-session execution lag extend beyond the evaluation
    # year. Incomplete final holding windows are left out explicitly.
    study_end = pd.Timestamp(f'{pd.to_datetime(pred.date).max().year}-12-31')
    raw = raw.loc[raw.date.le(study_end)]
    close = raw.pivot(index='date', columns='symbol', values='close').sort_index()
    volume = raw.pivot(index='date', columns='symbol', values='volume').reindex_like(close)
    calendar = close.index
    # Only documented halt intervals receive stale accounting marks. Never
    # forward-fill other gaps. Reopening prices come from the original dataset.
    events = pd.read_csv(ROOT / 'configs/security_events.csv', parse_dates=['halt_start', 'resume_date'])
    halted = pd.DataFrame(False, index=calendar, columns=close.columns)
    for event in events.itertuples():
        if event.symbol not in close.columns or event.halt_start > calendar[-1]:
            continue
        prior = close.loc[close.index < event.halt_start, event.symbol].dropna()
        if prior.empty or not np.isfinite(prior.iloc[-1]) or prior.iloc[-1] <= 0:
            raise ValueError(f'No valid pre-halt mark for {event.symbol}')
        interval = (calendar >= event.halt_start) & (calendar < event.resume_date)
        close.loc[interval, event.symbol] = prior.iloc[-1]
        halted.loc[interval, event.symbol] = True
    signals = sorted(pred.date.unique())
    # Use the market calendar for holding lengths, including dates on which
    # there were no eligible model signals. All final cohorts must finish.
    scheduled = {}
    next_signal = -1
    for signal in signals:
        position = calendar.get_indexer([signal])[0]
        if position < next_signal or position < 0:
            continue
        if position + 21 >= len(calendar):
            break
        scheduled[position + 1] = pd.Timestamp(signal)
        next_signal = position + 20
    if not scheduled:
        raise ValueError('No complete execution windows')
    final_session = max(scheduled) + 20
    # Carry floating weights between trades. This captures weight drift and
    # charges turnover against actual pre-trade holdings, not target weights.
    for strategy in strategies:
        stem = Path(prediction_path).stem + '_' + strategy + f'_cost{cost_bps:g}_borrow{borrow_bps:g}'
        weights = pd.Series(0., index=close.columns)
        wealth = 1.
        ledger, days, event_log = [], [], []
        for session in range(min(scheduled), final_session + 1):
            date = calendar[session]
            held = weights.ne(0)
            if held.any():
                previous = close.iloc[session - 1][held]
                current = close.iloc[session][held]
                frozen = halted.iloc[session][held]
                invalid = (~np.isfinite(previous) | previous.le(0) | ~np.isfinite(current) | current.le(0)
                           | ((volume.iloc[session][held].le(0) | volume.iloc[session][held].isna()) & ~frozen))
                if invalid.any():
                    blocked = OUT / (stem + '_blocked.csv')
                    pd.DataFrame({'symbol': invalid.index[invalid], 'date': date}).to_csv(blocked, index=False)
                    raise ValueError(f'Unresolved held-security price/volume: {blocked.name}')
                for symbol in frozen.index[frozen]:
                    event_log.append(dict(date=date, symbol=symbol, event='halt: stale mark, trading blocked', adjusted_close=current[symbol]))
                asset_returns = current / previous - 1
                gross_return = float((weights[held] * asset_returns).sum())
                if 1 + gross_return <= 0:
                    raise ValueError('Portfolio insolvency')
                weights.loc[held] *= (1 + asset_returns) / (1 + gross_return)
                wealth *= 1 + gross_return
            else:
                gross_return = 0.
            # Daily short financing accrues on the short notional after marks.
            borrowing = -weights.clip(upper=0).sum() * borrow_bps / 10000 / 252
            turnover = 0.
            # Exit failed banks at their first recorded OTC close. This policy
            # uses the loss on reopening, never a backdated zero-price exit.
            reopened = events.loc[events.resume_date.eq(date), 'symbol']
            if session in scheduled or session == final_session or weights.reindex(reopened).fillna(0).ne(0).any():
                desired = weights.copy()
                if session in scheduled or session == final_session:
                    desired[:] = 0.
                if session in scheduled and session != final_session:
                    signal = scheduled[session]
                    section = pred.loc[pred.date.eq(signal)].set_index('symbol')
                    # Once the failure halt begins, no new orders in that name.
                    excluded = events.loc[events.halt_start.le(date), 'symbol']
                    section = section.loc[~section.index.isin(excluded)]
                    names = section.index
                    if len(names) < 10:
                        raise ValueError(f'Too few eligible securities on {date}')
                    tradable = close.loc[date, names].notna() & volume.loc[date, names].gt(0)
                    if not tradable.all():
                        blocked = OUT / (stem + '_blocked.csv')
                        pd.DataFrame({'symbol': names[~tradable], 'date': date}).to_csv(blocked, index=False)
                        raise ValueError(f'Unresolved execution prices/volume: {blocked.name}')
                    if strategy == 'equal_weight':
                        desired.loc[names] = 1 / len(names)
                    else:
                        order = section.prediction.sort_values().index
                        count = max(1, len(order) // 10)
                        desired.loc[order[:count]] = -.5 / count
                        desired.loc[order[-count:]] = .5 / count
                for symbol in reopened:
                    if symbol in desired.index and weights[symbol] != 0:
                        desired[symbol] = 0.
                        event_log.append(dict(date=date, symbol=symbol, event='OTC exit at recorded close', adjusted_close=close.loc[date, symbol]))
                # Retain trapped holdings even if a rebalance asks to sell.
                # Cash absorbs the difference; gross exposure may exceed 1.
                frozen = halted.iloc[session]
                desired.loc[frozen] = weights.loc[frozen]
                if session == final_session and desired.ne(0).any():
                    raise ValueError('Final liquidation blocked by a documented halt')
                delta = desired - weights
                turnover = delta.abs().sum()
                for symbol in delta.index[delta.abs().gt(1e-10)]:
                    ledger.append(dict(date=date, symbol=symbol, weight_change=delta[symbol],
                                       signal_date=scheduled.get(session), adjusted_execution_close=close.loc[date, symbol]))
                weights = desired
            costs = turnover * cost_bps / 10000 + borrowing
            if costs >= 1:
                raise ValueError('Costs exhausted equity')
            wealth *= 1 - costs
            # Costs reduce cash/equity; risky notionals remain unchanged.
            weights /= 1 - costs
            days.append(dict(date=date, gross_return=gross_return, costs=costs,
                             turnover=turnover, net_return=(1 + gross_return) * (1 - costs) - 1, wealth=wealth,
                             gross_exposure=weights.abs().sum(), cash_weight=1 - weights.sum()))
        stem = Path(prediction_path).stem + '_' + strategy + f'_cost{cost_bps:g}_borrow{borrow_bps:g}'
        result = pd.DataFrame(days)
        result.to_csv(OUT / (stem + '_equity.csv'), index=False)
        pd.DataFrame(ledger).to_csv(OUT / (stem + '_trades.csv'), index=False)
        pd.DataFrame(event_log, columns=['date', 'symbol', 'event', 'adjusted_close']).to_csv(OUT / (stem + '_events.csv'), index=False)
        result.plot(x='date', y='wealth', title=f'{strategy}: next-close execution, assumed costs')
        plt.tight_layout()
        plt.savefig(OUT / (stem + '.png'))
        plt.close()


def uncertainty(paths, destination=None):
    """Compute paired date-block bootstrap differences on identical stock rows."""
    destination = OUT if destination is None else Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, path in enumerate(paths):
        frame = pd.read_parquet(path)[['date', 'symbol', 'prediction', 'target']]
        frames.append(frame.rename(columns={'prediction': f'p{i}', 'target': f'y{i}'}))
    common = frames[0]
    for frame in frames[1:]:
        common = common.merge(frame, on=['date', 'symbol'], validate='one_to_one')
    if common.empty:
        raise ValueError('No common observations')
    for i in range(1, len(frames)):
        if not np.allclose(common.y0, common[f'y{i}'], atol=1e-6):
            raise ValueError('Targets differ across models')
    records = []
    for date, daily in common.groupby('date'):
        if len(daily) >= 10:
            records.append(dict(date=date, **{f'p{i}': daily[f'p{i}'].corr(daily.y0, method='spearman') for i in range(len(paths))}))
    ic = pd.DataFrame(records).set_index('date').dropna()
    ic.to_csv(destination / 'matched_daily_ic.csv')
    # Sixty-session blocks retain dependence from overlapping 20-session labels.
    rng = np.random.default_rng(42)
    summaries = []
    for i in range(1, len(paths)):
        difference = (ic[f'p{i}'] - ic.p0).to_numpy()
        if len(difference) < 120:
            raise ValueError('Too few dates for a 60-session block bootstrap')
        boot = []
        for _ in range(2000):
            starts = rng.integers(0, len(difference) - 60 + 1, size=int(np.ceil(len(difference) / 60)))
            sample = np.concatenate([difference[s:s+60] for s in starts])[:len(difference)]
            boot.append(sample.mean())
        summaries.append(dict(reference=str(paths[0]), model=str(paths[i]), mean_difference=difference.mean(),
                              lower_95=np.quantile(boot, .025), upper_95=np.quantile(boot, .975), common_rows=len(common), dates=len(ic)))
    pd.DataFrame(summaries).to_csv(destination / 'paired_uncertainty.csv', index=False)
    states = pd.read_parquet(ROOT / 'data/processed/daily_market_regimes.parquet').set_index('date')
    joined = ic.join(states[['high_volatility', 'bear_market', 'rates_rising', 'high_market_correlation']])
    breakdown = []
    for state in ['high_volatility', 'bear_market', 'rates_rising', 'high_market_correlation']:
        for value, group in joined.groupby(state):
            for i, path in enumerate(paths):
                breakdown.append(dict(state=state, value=value, model=str(path), dates=len(group), mean_ic=group[f'p{i}'].mean()))
    pd.DataFrame(breakdown).to_csv(destination / 'regime_breakdown.csv', index=False)
    ic.rolling(60).mean().plot(figsize=(12, 5), title='Matched 60-session average rank IC')
    plt.tight_layout()
    plt.savefig(destination / 'rolling_rank_ic.png')
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['audit', 'backtest', 'uncertainty'])
    parser.add_argument('predictions', nargs='*')
    parser.add_argument('--cost-bps', type=float, default=10.)
    parser.add_argument('--borrow-bps', type=float, default=300.)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'audit':
        audit()
    elif args.stage == 'backtest':
        if len(args.predictions) != 1:
            parser.error('Backtest requires one prediction file')
        backtest(args.predictions[0], args.cost_bps, args.borrow_bps)
    else:
        if len(args.predictions) < 2:
            parser.error('Uncertainty requires a reference file and at least one comparator')
        uncertainty(args.predictions)
