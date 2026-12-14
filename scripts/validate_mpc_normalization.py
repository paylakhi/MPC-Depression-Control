#!/usr/bin/env python3

from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def import_baseline(path: Path):
    spec = importlib.util.spec_from_file_location('mpc_baseline_normalization_validation', str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def integrate(base, x0, params, years, months_per_year=12):
    t_eval = np.linspace(0, years, int(round(years*months_per_year))+1)
    sol = solve_ivp(lambda t, x: base.dynamics(t, x, params, 0.0),
                    (0., years), np.asarray(x0, dtype=float),
                    method='DOP853', t_eval=t_eval, rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y.T


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base-script', type=Path, default=Path(__file__).with_name('run_mpc_depression_paper.py'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--years', type=float, default=5.)
    args = parser.parse_args()
    if args.years <= 0:
        parser.error('--years must be positive')
    base_path = args.base_script.expanduser().resolve()
    if not base_path.is_file():
        parser.error(f'Baseline script not found: {base_path}; supply --base-script')
    out = (args.out or (base_path.parent / 'normalization_validation')).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    base = import_baseline(base_path)
    for attr in ['PARAMS','X0','INITIAL_MILLIONS','dynamics','COMPARTMENTS','D_INDEX','C_INDEX','DT']:
        if not hasattr(base, attr):
            raise RuntimeError(f'Baseline missing required attribute {attr}')
    scale = float(np.sum(base.INITIAL_MILLIONS))
    if not np.isclose(np.sum(base.X0), 1.):
        raise RuntimeError('Unexpected X0 normalization; inspect baseline manually')
    p_current = dict(base.PARAMS)
    p_alternative = dict(base.PARAMS)
    p_alternative['Lambda'] = p_current['Lambda'] / scale
    t, current = integrate(base, base.X0, p_current, args.years)
    _, alternative = integrate(base, base.X0, p_alternative, args.years)

    # Mathematical scale-equivalence checks (same dynamics, scaled initial state
    # and recruitment). These should match to numerical precision.
    p_raw_current = dict(p_current)
    p_raw_current['Lambda'] *= scale
    _, raw_current = integrate(base, base.INITIAL_MILLIONS, p_raw_current, args.years)
    _, raw_alternative = integrate(base, base.INITIAL_MILLIONS, p_current, args.years)
    invariance_current = float(np.max(np.abs(raw_current / scale - current)))
    invariance_alternative = float(np.max(np.abs(raw_alternative / scale - alternative)))

    def balance_residual(traj, params):
        return max(abs(float(np.sum(base.dynamics(0, x, params, 0.))) -
                       (params['Lambda'] - params['mu'] * float(np.sum(x)) -
                        params['sigma'] * float(x[base.D_INDEX]))) for x in traj)

    rows = []
    for i, name in enumerate(base.COMPARTMENTS):
        rows.append(dict(state=name, initial=float(current[0,i]),
                         final_current=float(current[-1,i]),
                         final_alternative=float(alternative[-1,i]),
                         final_absolute_difference=float(abs(current[-1,i]-alternative[-1,i])),
                         maximum_absolute_difference=float(np.max(np.abs(current[:,i]-alternative[:,i])))))
    with (out / 'normalization_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (out / 'normalization_trajectories.csv').open('w', newline='') as f:
        fieldnames = ['year'] + [f'{name}_current' for name in base.COMPARTMENTS] + [f'{name}_alternative' for name in base.COMPARTMENTS]
        writer = csv.DictWriter(f, fieldnames=fieldnames); writer.writeheader()
        for j, year in enumerate(t):
            writer.writerow({'year':float(year), **{f'{name}_current':float(current[j,i]) for i,name in enumerate(base.COMPARTMENTS)},
                             **{f'{name}_alternative':float(alternative[j,i]) for i,name in enumerate(base.COMPARTMENTS)}})

    fig, axes = plt.subplots(2,2,figsize=(11,7.5))
    for ax, (label, idx) in zip(axes.flat, [('Secondary depression (D)',base.D_INDEX),
                                            ('Pharmacological occupancy (C)',base.C_INDEX),
                                            ('Susceptible (S)',0), ('Total population (N)',None)]):
        yc = current.sum(axis=1) if idx is None else current[:,idx]
        ya = alternative.sum(axis=1) if idx is None else alternative[:,idx]
        ax.plot(t,yc,label='Current MPC Lambda')
        ax.plot(t,ya,'--',label='Alternative Lambda / 48.2')
        ax.set(xlabel='Years',ylabel='Normalized model state',title=label)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Uncontrolled-model sensitivity to recruitment scaling',fontsize=13)
    fig.tight_layout()
    fig.savefig(out/'normalization_comparison.png',dpi=220,bbox_inches='tight')
    fig.savefig(out/'normalization_comparison.pdf',bbox_inches='tight')
    plt.close(fig)

    report = {
        'baseline_script':str(base_path),
        'baseline_sha256':hashlib.sha256(base_path.read_bytes()).hexdigest(),
        'years':args.years,
        'initial_population_millions':scale,
        'monthly_step_years':float(base.DT),
        'current_Lambda':float(p_current['Lambda']),
        'alternative_Lambda':float(p_alternative['Lambda']),
        'initial_normalized_total':float(np.sum(base.X0)),
        'final_total_current':float(np.sum(current[-1])),
        'final_total_alternative':float(np.sum(alternative[-1])),
        'max_abs_state_difference':float(np.max(np.abs(current-alternative))),
        'max_abs_D_difference':float(np.max(np.abs(current[:,base.D_INDEX]-alternative[:,base.D_INDEX]))),
        'max_abs_C_difference':float(np.max(np.abs(current[:,base.C_INDEX]-alternative[:,base.C_INDEX]))),
        'balance_residual_current':float(balance_residual(current,p_current)),
        'balance_residual_alternative':float(balance_residual(alternative,p_alternative)),
        'scale_equivalence_error_current':invariance_current,
        'scale_equivalence_error_alternative':invariance_alternative,
        'interpretation':'Sensitivity experiment only. Neither model is proven to match empirical recruitment units. No MPC was rerun.'
    }
    (out/'normalization_validation_summary.json').write_text(json.dumps(report,indent=2))
    print('\nNORMALIZATION VALIDATION')
    for key,val in report.items():
        print(f'{key}: {val}')
    print('\nFiles written to:',out)
    print('No existing MPC outputs were changed.')

if __name__ == '__main__':
    main()
