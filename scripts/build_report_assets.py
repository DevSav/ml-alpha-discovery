"""Build paper tables and figures from saved results, without training or testing."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/evaluation'
REPORT = ROOT / 'report'
NAMES = {'control': 'Control', 'regime': 'Regime', 'ridge': 'Ridge',
         'lightgbm': 'LightGBM', 'momentum': 'Momentum',
         'no_temporal': 'No temporal', 'no_cross_asset': 'No cross-asset',
         'no_ranking': 'No ranking'}


def model_name(path):
    """Convert a saved Windows or Unix prediction path to a portable model label."""
    name = str(path).replace('\\', '/').split('/')[-1]
    for ending in ['_ensemble_predictions.parquet', '_test_predictions.parquet']:
        name = name.replace(ending, '')
    return NAMES[name]


def write_table(name, headers, rows):
    """Save plain LaTeX tabular content; captions live in the paper."""
    lines = ['\\begin{tabular}{' + 'l' + 'r' * (len(headers) - 1) + '}', '\\hline']
    lines.append(' & '.join(headers) + r' \\')
    lines.append('\\hline')
    lines.extend(' & '.join(map(str, row)) + r' \\' for row in rows)
    lines += ['\\hline', '\\end{tabular}']
    (REPORT / 'tables' / (name + '.tex')).write_text('\n'.join(lines) + '\n')


def save_figure(name):
    """Save a vector paper figure and a notebook-friendly PNG."""
    plt.tight_layout()
    for extension in ['pdf', 'png']:
        plt.savefig(REPORT / 'figures' / f'{name}.{extension}', dpi=180, bbox_inches='tight')
    plt.close()


def main():
    """Summarize only completed saved runs and preserve their input hashes."""
    for folder in ['figures', 'tables', 'data']:
        (REPORT / folder).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9})
    inputs = []

    def read(relative):
        """Track each input so the exported paper has a precise source manifest."""
        path = RESULTS / relative
        inputs.append(path)
        return pd.read_csv(path)

    # Pairwise output records the column ordering used by matched_daily_ic.
    paired = read('paired_uncertainty.csv')
    ic = read('matched_daily_ic.csv')
    names = [model_name(paired.reference.iloc[0])] + [model_name(p) for p in paired.model]
    prediction = pd.DataFrame({'model': names, 'mean_ic': ic.drop(columns='date').mean().values})
    prediction['difference'] = [0.] + paired.mean_difference.tolist()
    prediction['lower_95'] = [np.nan] + paired.lower_95.tolist()
    prediction['upper_95'] = [np.nan] + paired.upper_95.tolist()
    prediction.to_csv(REPORT / 'data/prediction.csv', index=False)
    write_table('prediction', ['Model', 'Mean IC', r'$\Delta$ IC', '95\% interval'], [
        [r.model, f'{r.mean_ic:.4f}', '--' if i == 0 else f'{r.difference:+.4f}',
         '--' if i == 0 else f'[{r.lower_95:.4f}, {r.upper_95:.4f}]']
        for i, r in enumerate(prediction.itertuples())])
    plt.figure(figsize=(3.4, 2.3))
    for i, row in enumerate(prediction.iloc[1:].itertuples()):
        plt.plot([row.lower_95, row.upper_95], [i, i], color='steelblue')
        plt.scatter(row.difference, i, color='black', s=18)
    plt.yticks(range(len(names) - 1), names[1:])
    plt.axvline(0, color='grey', linestyle='--')
    plt.xlabel('Mean rank IC difference versus control')
    save_figure('uncertainty')

    seeds = read('all_seeds.csv')
    seeds.to_csv(REPORT / 'data/seeds.csv', index=False)
    seed_rows = []
    for seed in [17, 23, 41]:
        values = [seeds.loc[seeds.run.eq(f'{name}_{seed}_test_predictions'), 'mean_rank_ic'].iloc[0]
                  for name in ['control', 'regime']]
        seed_rows.append([seed] + [f'{value:.4f}' for value in values])
    write_table('seeds', ['Seed', 'Control IC', 'Regime IC'], seed_rows)

    ablations = read('ablations/paired_uncertainty.csv')
    ablations['model'] = ablations.model.map(model_name)
    ablations['reference'] = 'Regime'
    ablations.to_csv(REPORT / 'data/ablations.csv', index=False)
    write_table('ablations', ['Variant', r'$\Delta$ IC', '95\% interval'], [
        [r.model, f'{r.mean_difference:+.4f}', f'[{r.lower_95:.4f}, {r.upper_95:.4f}]']
        for r in ablations.itertuples()])

    annual_rows, annual_intervals = [], []
    for year in range(2022, 2026):
        comparisons = read(f'{year}/paired_uncertainty.csv')
        annual = read(f'{year}/matched_daily_ic.csv')
        order = [model_name(comparisons.reference.iloc[0])] + [model_name(p) for p in comparisons.model]
        means = dict(zip(order, annual.drop(columns='date').mean()))
        annual_rows.append(dict(year=year, **means))
        conditioned = comparisons.loc[comparisons.model.map(model_name).eq('Regime')].iloc[0]
        annual_intervals.append([year, f'{conditioned.mean_difference:+.4f}',
                                 f'[{conditioned.lower_95:.4f}, {conditioned.upper_95:.4f}]'])
    annual = pd.DataFrame(annual_rows)
    annual.to_csv(REPORT / 'data/annual.csv', index=False)
    write_table('annual', ['Year', 'Control', 'Regime', 'Ridge', 'LGBM', 'Mom.'], [
        [int(r['year'])] + [f'{r[n]:.4f}' for n in ['Control', 'Regime', 'Ridge', 'LightGBM', 'Momentum']]
        for _, r in annual.iterrows()])
    write_table('annual_intervals', ['Year', r'$\Delta$ IC', '95\% interval'], annual_intervals)
    annual.plot(x='year', y=['Control', 'Regime', 'Ridge', 'LightGBM', 'Momentum'],
                marker='o', figsize=(6.8, 2.5))
    plt.xticks(annual.year)
    plt.axhline(0, color='grey', linewidth=.7)
    plt.xlabel('Evaluation year (separately retrained models)')
    plt.ylabel('Mean daily rank IC')
    plt.legend(ncol=3, fontsize=8)
    save_figure('annual')

    # Read already simulated wealth. No model or portfolio is rerun here.
    status = read('portfolio_status.csv')
    if len(status) != 24 or not status.status.eq('complete').all():
        raise ValueError('The paper requires all 24 completed portfolio simulations')
    portfolio_rows = []
    plt.figure(figsize=(3.4, 2.6))
    for model in ['control', 'regime']:
        for cost in [0, 10, 25]:
            for strategy in ['long_short', 'equal_weight']:
                filename = f'{model}_ensemble_predictions_{strategy}_cost{cost}_borrow300_equity.csv'
                equity = read(filename)
                wealth = equity.wealth
                # Include starting wealth 1 when measuring peak-to-trough loss.
                peak = wealth.cummax().clip(lower=1.)
                portfolio_rows.append(dict(model=NAMES[model], strategy=strategy, cost_bps=cost,
                    total_return=wealth.iloc[-1] - 1, annual_return=wealth.iloc[-1] ** (252 / len(equity)) - 1,
                    max_drawdown=(wealth / peak - 1).min(), sessions=len(equity),
                    start=equity.date.iloc[0], end=equity.date.iloc[-1]))
                if cost == 10 and (strategy == 'long_short' or model == 'control'):
                    label = NAMES[model] + ' long-short' if strategy == 'long_short' else 'Equal-weight long-only'
                    plt.plot(pd.to_datetime(equity.date), wealth, label=label, linewidth=1)
    plt.ylabel('Wealth (initial capital = 1)')
    plt.xlabel('Execution date')
    plt.legend(fontsize=7)
    plt.gcf().autofmt_xdate()
    save_figure('wealth')
    portfolios = pd.DataFrame(portfolio_rows)
    portfolios.to_csv(REPORT / 'data/portfolios.csv', index=False)
    standard = portfolios.loc[portfolios.cost_bps.eq(10) &
                              (portfolios.strategy.eq('long_short') | portfolios.model.eq('Control'))]
    write_table('portfolios', ['Portfolio', 'Total', 'Annual', 'Max DD'], [
        [r.model + ' L/S' if r.strategy == 'long_short' else 'Equal-weight long',
         f'{100*r.total_return:.2f}\\%', f'{100*r.annual_return:.2f}\\%', f'{100*r.max_drawdown:.2f}\\%']
        for r in standard.itertuples()])
    cost_rows = []
    for cost in [0, 10, 25]:
        cost_rows.append([cost] + [f'{100*portfolios.loc[portfolios.model.eq(model) & portfolios.cost_bps.eq(cost) & portfolios.strategy.eq("long_short"), "total_return"].iloc[0]:.2f}\\%'
                                   for model in ['Control', 'Regime']])
    write_table('costs', ['Execution cost (bps)', 'Control L/S', 'Regime L/S'], cost_rows)

    # Preserve the audit and hashes alongside the paper, even though large
    # datasets and checkpoints remain local and excluded from Git.
    audit_path = RESULTS / 'audit.json'
    inputs.append(audit_path)
    (REPORT / 'data/audit.json').write_text(audit_path.read_text())
    inputs += [ROOT / 'configs/final.yaml', ROOT / 'configs/sp500.yaml',
               ROOT / 'configs/regimes.yaml', ROOT / 'configs/security_events.csv',
               ROOT / 'report/data/regime_definitions.md']
    manifest = {str(path.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in inputs}
    (REPORT / 'data/source_hashes.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # LaTeX working files stay local; a fresh public clone has only Report.pdf.
    # Generate notebook assets regardless, and package sources only if present.
    if (REPORT / 'main.tex').exists():
        with ZipFile(ROOT / 'report.zip', 'w', compression=ZIP_DEFLATED) as archive:
            archive.write(REPORT / 'main.tex', 'main.tex')
            if (REPORT / 'README.md').exists():
                archive.write(REPORT / 'README.md', 'README.md')
            for folder in ['figures', 'tables', 'data']:
                for path in sorted((REPORT / folder).rglob('*')):
                    if path.is_file():
                        archive.write(path, str(path.relative_to(REPORT)))
        print('Local Overleaf archive:', ROOT / 'report.zip')
    print('Saved report tables, figures and source hashes to', REPORT)


if __name__ == '__main__':
    main()
