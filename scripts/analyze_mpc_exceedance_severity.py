#!/usr/bin/env python3

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REF=.024
PHYS=.0245

def savefig(fig,out,stem):
    fig.tight_layout()
    fig.savefig(out/f'{stem}.png',dpi=300,bbox_inches='tight')
    fig.savefig(out/f'{stem}.pdf',bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--margin-dir',type=Path,default=Path(__file__).with_name('paper_results_calibrated_margin'))
    ap.add_argument('--out',type=Path,default=Path(__file__).with_name('paper_results_severity_analysis'))
    ap.add_argument('--bootstrap',type=int,default=5000)
    args=ap.parse_args()
    out=args.out.expanduser();out.mkdir(parents=True,exist_ok=True)
    path=args.margin_dir/'tables'/'heldout_three_controller_runs.csv'
    if not path.exists():raise FileNotFoundError(f'Missing {path}. Run completed calibrated-margin experiment first.')
    df=pd.read_csv(path)
    needed={'Scenario','Controller','Maximum_C','D_burden','Total_solve_seconds'}
    if not needed.issubset(df):raise ValueError(f'Missing columns: {sorted(needed-set(df))}')
    if df.duplicated(['Scenario','Controller']).any():raise ValueError('Duplicate held-out scenario/controller records')
    expected={'Nominal MPC','Robust MPC','Calibrated nominal MPC'}
    if set(df.Controller)!=expected:raise ValueError(f'Expected {expected}, got {set(df.Controller)}')
    counts=df.groupby('Controller').Scenario.nunique()
    if len(set(counts))!=1:raise ValueError('Controller scenario counts differ')
    common=set.intersection(*(set(g.Scenario) for _,g in df.groupby('Controller')))
    if len(common)!=counts.iloc[0]:raise ValueError('Controllers do not share exactly the same scenario IDs')
    df['Excess_internal']=np.maximum(df.Maximum_C-REF,0.)
    df['Excess_physical']=np.maximum(df.Maximum_C-PHYS,0.)
    df['Excess_internal_pp']=100*df.Excess_internal
    df['Excess_internal_per_million_initial']=1e6*df.Excess_internal
    df['Excess_internal_relative_pct']=100*df.Excess_internal/REF
    df['Internal_hit_1e6']=(df.Excess_internal>1e-6)
    df['Physical_hit_1e6']=(df.Excess_physical>1e-6)
    df.to_csv(out/'scenario_level_severity.csv',index=False,float_format='%.12g')
    rows=[]
    for name,g in df.groupby('Controller'):
        positive=g.Excess_internal[g.Excess_internal>0]
        rows.append(dict(Controller=name,N=len(g),Internal_violations_1e6=int(g.Internal_hit_1e6.sum()),
            Physical_violations_1e6=int(g.Physical_hit_1e6.sum()),
            Mean_excess=float(g.Excess_internal.mean()),Median_excess=float(g.Excess_internal.median()),
            P95_excess=float(g.Excess_internal.quantile(.95)),Max_excess=float(g.Excess_internal.max()),
            Median_excess_given_positive=float(positive.median()) if len(positive) else 0.,
            P95_excess_given_positive=float(positive.quantile(.95)) if len(positive) else 0.,
            Mean_burden=float(g.D_burden.mean()),Mean_solver_seconds=float(g.Total_solve_seconds.mean()),
            P95_peak_C=float(g.Maximum_C.quantile(.95))))
    summary=pd.DataFrame(rows);summary.to_csv(out/'severity_summary.csv',index=False,float_format='%.12g')
    rng=np.random.default_rng(42718)
    wide=df.pivot(index='Scenario',columns='Controller',values=['Excess_internal','D_burden','Maximum_C'])
    comparisons=[('Robust MPC','Nominal MPC'),('Calibrated nominal MPC','Robust MPC'),('Calibrated nominal MPC','Nominal MPC')]
    paired=[]
    for a,b in comparisons:
        for metric in ['Excess_internal','D_burden','Maximum_C']:
            diff=(wide[(metric,a)]-wide[(metric,b)]).to_numpy()
            boot=np.mean(diff[rng.integers(0,len(diff),size=(args.bootstrap,len(diff)))],axis=1)
            paired.append(dict(Comparison=f'{a} minus {b}',Metric=metric,N=len(diff),Mean_difference=float(diff.mean()),
                CI95_low=float(np.quantile(boot,.025)),CI95_high=float(np.quantile(boot,.975))))
    pd.DataFrame(paired).to_csv(out/'paired_bootstrap_severity.csv',index=False,float_format='%.12g')
    colors={'Nominal MPC':'#377eb8','Robust MPC':'#d95f02','Calibrated nominal MPC':'#1b9e77'}
    fig,ax=plt.subplots(1,2,figsize=(11,4.4))
    for name,g in df.groupby('Controller'):
        x=np.sort(g.Excess_internal.to_numpy())
        ax[0].plot(x,np.arange(1,len(x)+1)/len(x),label=name,color=colors[name],lw=2)
        ax[1].scatter(g.D_burden,1e6*g.Excess_internal,s=20,alpha=.65,label=name,color=colors[name])
    ax[0].set(xlabel='Maximum positive occupancy exceedance above 0.024',ylabel='Empirical cumulative fraction',title='Distribution of exceedance severity')
    ax[1].set(xlabel='Cumulative depression burden (fraction-years)',ylabel='Peak exceedance (per million initial population)',title='Scenario-level burden vs exceedance')
    for a in ax:a.grid(alpha=.2);a.legend(fontsize=8)
    savefig(fig,out,'figure_severity_distribution')
    sweep_path=args.margin_dir/'tables'/'margin_sweep_runs.csv'
    if sweep_path.exists():
        sweep=pd.read_csv(sweep_path)
        sweep=sweep[(sweep.Split=='heldout') & sweep.Controller.astype(str).str.startswith('Nominal margin')].copy()
        if not sweep.empty:
            sweep['Excess']=np.maximum(sweep.Maximum_C-REF,0)
            sweep['Hit']=sweep.Excess>1e-6
            frontier=sweep.groupby('Planning_capacity').agg(N=('Scenario','nunique'),Mean_burden=('D_burden','mean'),
                Internal_violation_rate=('Hit','mean'),Mean_excess=('Excess','mean'),P95_excess=('Excess',lambda x:x.quantile(.95)),
                Mean_solver_seconds=('Total_solve_seconds','mean')).reset_index().sort_values('Planning_capacity')
            frontier.to_csv(out/'nominal_margin_frontier_posthoc.csv',index=False,float_format='%.12g')
            fig,ax=plt.subplots(1,2,figsize=(11,4.3))
            ax[0].plot(100*frontier.Internal_violation_rate,frontier.Mean_burden,'o-',color='#377eb8',label='Nominal margin sweep')
            ax[1].plot(1e6*frontier.P95_excess,frontier.Mean_burden,'o-',color='#377eb8',label='Nominal margin sweep')
            for a,b,unit in [(ax[0],'Internal_violation_rate',100),(ax[1],'P95_excess',1e6)]:
                for _,r in frontier.iterrows():a.annotate(f'{r.Planning_capacity:.5f}',(unit*r[b],r.Mean_burden),fontsize=7,xytext=(3,3),textcoords='offset points')
            for name in expected:
                r=summary.set_index('Controller').loc[name]
                g=df[df.Controller==name]
                ax[0].scatter([100*g.Internal_hit_1e6.mean()],[r.Mean_burden],s=80,label=name,color=colors[name],zorder=4)
                ax[1].scatter([1e6*r.P95_excess],[r.Mean_burden],s=80,label=name,color=colors[name],zorder=4)
            ax[0].set(xlabel='Internal exceedance frequency (%)',ylabel='Mean burden (fraction-years)',title='Burden vs frequency')
            ax[1].set(xlabel='95th percentile peak excess (per million)',ylabel='Mean burden (fraction-years)',title='Burden vs severity')
            for a in ax:a.grid(alpha=.2);a.legend(fontsize=7)
            savefig(fig,out,'figure_margin_tradeoff_posthoc')
            print('Saved exploratory held-out margin frontier (NOT a margin-selection analysis).')
    (out/'interpretation_notes.txt').write_text('Exceedance severity uses common 0.024 reference for ALL controllers.\n'
        'Values in per-million initial population are normalized-unit rescalings, NOT validated patient counts.\n'
        'Held-out margin frontier is descriptive/post-hoc; only independently selected margin supports unbiased selected-controller evaluation.\n'
        'Maximum_C is a 9-point-per-month sampled peak, not a certified continuous-time maximum.\n'
        'Bootstrap intervals reflect scenario sampling only, not structural or clinical uncertainty.\n')
    print('\nSEVERITY SUMMARY\n'+summary.to_string(index=False))
    print('\nOutputs:',out)
if __name__=='__main__':main()
