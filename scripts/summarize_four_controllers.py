import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = ['Nominal MPC', 'Robust MPC', 'Calibrated nominal MPC', 'Calibrated robust MPC']
COLORS = ['#377eb8', '#d95f02', '#1b9e77', '#9467bd']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or args.root / 'four_controller_summary'
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.root / 'paper_results_robust_margin_calibration/tables/matched_heldout_runs.csv')
    if set(df.Controller) != set(ORDER) or df.duplicated(['Controller', 'Scenario']).any() or any(set(g.Scenario) != set(range(100)) for _, g in df.groupby('Controller')):
        raise ValueError('Expected 100 matched scenarios for each controller')
    df['Excess'] = np.maximum(df.Maximum_C - .024, 0)
    rows = []
    for tol in (0, 1e-7, 1e-6, 5e-6, 1e-5):
        for name in ORDER:
            g = df[df.Controller == name]
            rows.append(dict(Controller=name, Tolerance=tol, N=len(g), Internal_exceedances=int((g.Maximum_C > .024 + tol).sum()), Physical_exceedances=int((g.Maximum_C > .0245 + tol).sum())))
    pd.DataFrame(rows).to_csv(out / 'tolerance_sensitivity.csv', index=False)
    df.groupby('Controller').Excess.agg(['size', 'mean', 'median', 'max']).assign(P95=df.groupby('Controller').Excess.quantile(.95)).loc[ORDER].to_csv(out / 'severity_summary.csv')
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, color in zip(ORDER, COLORS):
        g = df[df.Controller == name].sort_values('Scenario')
        ax[0].plot(g.Scenario, g.Maximum_C, '.', color=color, label=name, alpha=.7)
    for y, label in ((.024, 'Internal threshold'), (.0245, 'Physical threshold')):
        ax[0].axhline(y, linestyle='--', color='gray', label=label)
    ax[0].set(xlabel='Held-out scenario', ylabel='Sampled peak occupancy')
    ax[0].legend(fontsize=7)
    rates = [100 * (df.loc[df.Controller == name, 'Maximum_C'] > .024001).mean() for name in ORDER]
    ax[1].bar(range(4), rates, color=COLORS)
    ax[1].set_xticks(range(4), ['Nominal', 'Robust', 'Calibrated\nnominal', 'Calibrated\nrobust'])
    ax[1].set(ylabel='Internal exceedance rate (%)', ylim=(0, 100))
    for i, a in enumerate(ax):
        a.text(-.12, 1.03, f'({chr(97+i)})', transform=a.transAxes, fontweight='bold')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'Supplementary_Figure_S4.{ext}', dpi=600, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
