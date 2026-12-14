#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, importlib.util, json, logging, os, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GRID_FULL=[.02400,.023975,.02395,.023925,.02390,.023875,.02385,.023825,.02380,.023775,.02375,.02370]
TOLERANCES=[0.,1e-7,1e-6,5e-6,1e-5]
COLORS={'Robust MPC':'#D95F02','Nominal MPC':'#377EB8','Calibrated nominal MPC':'#1B9E77'}


def load_py(path):
    spec=importlib.util.spec_from_file_location('mpc_calibration_baseline',str(path))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    os.replace(tmp,path)


def atomic_csv(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    df.to_csv(tmp,index=False,float_format='%.12g')
    os.replace(tmp,path)


def read_params(path,base):
    df=pd.read_csv(path)
    if 'Scenario' in df.columns:df=df.sort_values('Scenario')
    missing=set(base.PARAMS)-set(df.columns)
    if missing:raise ValueError(f'{path}: missing parameter columns {missing}')
    return [{k:float(row[k]) for k in base.PARAMS} for _,row in df.iterrows()]


def collect_rows(out):
    rows=[]
    for f in sorted((out/'checkpoints').glob('*.json')):
        rows.append(json.loads(f.read_text()))
    return pd.DataFrame(rows)


def bootstrap_differences(df,ref,comp,nboot=5000,seed=762):
    rng=np.random.default_rng(seed)
    a=df[df.Controller==ref].set_index('Scenario')
    b=df[df.Controller==comp].set_index('Scenario')
    common=a.index.intersection(b.index)
    if len(common)==0:raise ValueError('No paired scenarios')
    rows=[]
    for metric in ['D_burden','Final_D','Effort','Maximum_C','Total_solve_seconds']:
        dif=(a.loc[common,metric]-b.loc[common,metric]).to_numpy(float)
        boot=np.mean(dif[rng.integers(0,len(dif),size=(nboot,len(dif)))],axis=1)
        rows.append(dict(Metric=metric,Comparison=f'{ref} minus {comp}',N=len(dif),
                         Mean_difference=float(np.mean(dif)),CI_low=float(np.quantile(boot,.025)),
                         CI_high=float(np.quantile(boot,.975))))
    return pd.DataFrame(rows)


def summarize(df,tol):
    d=df.copy()
    d['Internal_violation']=d.Maximum_C> .024+tol
    d['Physical_violation']=d.Maximum_C> .0245+tol
    g=d.groupby(['Split','Controller','Planning_capacity'],dropna=False)
    return g.agg(N=('Scenario','count'),Mean_burden=('D_burden','mean'),
        SD_burden=('D_burden','std'),Mean_final_D=('Final_D','mean'),
        Mean_effort=('Effort','mean'),Mean_peak_C=('Maximum_C','mean'),
        Max_peak_C=('Maximum_C','max'),Internal_violations=('Internal_violation','sum'),
        Internal_violation_rate=('Internal_violation','mean'),
        Physical_violations=('Physical_violation','sum'),
        Physical_violation_rate=('Physical_violation','mean'),
        Mean_solve_seconds=('Total_solve_seconds','mean')).reset_index()


def make_figures(out,summary,chosen,heldout,paired):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,
        'axes.titlesize':11,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    folder=out/'figures';folder.mkdir(exist_ok=True)
    cal=summary[(summary.Split=='calibration')&(summary.Controller.str.startswith('Nominal margin'))].sort_values('Planning_capacity')
    h=summary[summary.Split=='heldout']
    fig,ax=plt.subplots(1,3,figsize=(14,4.3))
    ax[0].plot(cal.Planning_capacity,cal.Internal_violation_rate*100,'o-',color='#377EB8')
    ax[0].axhline(100*chosen['allowed_risk'],color='#666666',ls='--',label='Calibration risk target')
    ax[0].axvline(chosen['margin'],color='#1B9E77',ls=':',label='Selected margin')
    ax[0].set(xlabel='Nominal planning capacity',ylabel='Internal exceedance rate (%)',title='Calibration safety')
    ax[0].legend(fontsize=8)
    ax[1].plot(cal.Planning_capacity,cal.Mean_burden,'o-',color='#377EB8')
    ax[1].axvline(chosen['margin'],color='#1B9E77',ls=':')
    ax[1].set(xlabel='Nominal planning capacity',ylabel='Mean depression burden',title='Calibration performance')
    order=['Nominal MPC','Robust MPC','Calibrated nominal MPC']
    colors=[COLORS[x] for x in order]
    means=[];rates=[]
    for name in order:
        sub=h[h.Controller==name]
        means.append(float(sub.Mean_burden.iloc[0]) if len(sub) else np.nan)
        rates.append(float(sub.Internal_violation_rate.iloc[0])*100 if len(sub) else np.nan)
    xx=np.arange(3)
    ax[2].bar(xx,means,color=colors,alpha=.85)
    ax[2].set_xticks(xx,['Nominal','Robust','Calibrated'],rotation=12)
    ax[2].set(ylabel='Mean depression burden',title='Independent held-out test')
    for a in ax:
        a.grid(alpha=.18,axis='y')
    for i,a in enumerate(ax):a.text(-.12,1.05,f'({chr(97+i)})',transform=a.transAxes,fontweight='bold')
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(folder/f'figure_calibration_main.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2))
    axs[0].bar(xx,rates,color=colors,alpha=.85)
    axs[0].set_xticks(xx,['Nominal','Robust','Calibrated'],rotation=12)
    axs[0].set(ylabel='Internal exceedance rate (%)',title='Held-out capacity exceedances')
    for i,x in enumerate(rates):axs[0].text(i,x+0.8,f'{x:.1f}%',ha='center',fontsize=9)
    axs[0].set_ylim(0,max(rates)*1.25+1)
    for name,color in COLORS.items():
        z=heldout[heldout.Controller==name].sort_values('Scenario')
        if not z.empty:
            axs[1].scatter(z.Scenario,z.Maximum_C,s=11,alpha=.6,label=name,color=color)
    axs[1].axhline(.024,color='black',ls='--',lw=1,label='Internal reference')
    axs[1].axhline(.0245,color='gray',ls=':',lw=1,label='Physical reference')
    axs[1].set(xlabel='Held-out scenario ID',ylabel='Fine-grid peak occupancy',title='Individual scenario peaks')
    axs[1].legend(fontsize=7)
    for i,a in enumerate(axs):a.text(-.12,1.05,f'({chr(97+i)})',transform=a.transAxes,fontweight='bold')
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(folder/f'figure_calibration_supplement.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--quick',action='store_true',help='5 calibration scenarios, 5 held-out scenarios, 4 margins')
    group.add_argument('--full',action='store_true',help='100 independent calibration and 100 held-out scenarios')
    ap.add_argument('--resume',action='store_true',help='reuse completed checkpoints')
    ap.add_argument('--base-script',type=Path,default=Path(__file__).with_name('run_mpc_depression_paper.py'))
    ap.add_argument('--extensions-dir',type=Path,default=Path(__file__).with_name('paper_results_extensions_full'))
    ap.add_argument('--out',type=Path,default=Path(__file__).with_name('paper_results_calibrated_margin'))
    ap.add_argument('--calibration-n',type=int,default=None)
    ap.add_argument('--heldout-n',type=int,default=None)
    ap.add_argument('--feedback',type=int,choices=[1,3,6],default=6)
    ap.add_argument('--tolerance',type=float,default=1e-6)
    ap.add_argument('--target-risk',type=float,default=.05,help='Max empirical calibration exceedance rate')
    ap.add_argument('--seed',type=int,default=20270223,help='Calibration seed, distinct from extension seed')
    ap.add_argument('--progress-every',type=int,default=10)
    args=ap.parse_args()
    if not 0<=args.target_risk<=1:ap.error('--target-risk must be between 0 and 1')
    if args.tolerance<0:ap.error('--tolerance must be nonnegative')
    if args.feedback not in [1,3,6]:ap.error('Unsupported feedback')
    out=args.out.expanduser().resolve()
    for sub in ['tables','figures','checkpoints','logs']:(out/sub).mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(),logging.FileHandler(out/'logs'/'calibration.log')])
    base_path=args.base_script.expanduser().resolve()
    ext=args.extensions_dir.expanduser().resolve()
    cfg_path=ext/'config.json'
    if not cfg_path.exists():raise FileNotFoundError(f'Extensions config not found: {cfg_path}')
    ecfg=json.loads(cfg_path.read_text())
    if sha(base_path)!=ecfg['baseline_sha256']:
        raise RuntimeError('Baseline script hash differs from the extension results. Use the exact baseline script used to generate those results.')
    base=load_py(base_path)
    heldout_file=ext/'tables'/'test_scenarios_uncertainty_20pct.csv'
    design_file=ext/'tables'/'design_scenarios_uncertainty_20pct.csv'
    heldout_all=read_params(heldout_file,base)
    design=read_params(design_file,base)
    if len(design)!=11:raise RuntimeError('Expected nominal plus 10 design scenarios')
    n_cal=args.calibration_n or (5 if args.quick else 100)
    n_held=args.heldout_n or (5 if args.quick else 100)
    if n_cal<1 or n_held<1 or n_held>len(heldout_all):raise ValueError('Invalid sample sizes')
    margins=[.024,.0239,.02385,.0238] if args.quick else GRID_FULL
    # Ensure no accidental calibration-test leakage: calibration RNG seed is
    # distinct from extension test generator and explicitly compare vectors.
    calibration=base.scenarios_test(n_cal,level=.2,seed=args.seed)
    cal_keys={tuple(p[k] for k in base.UNCERTAIN) for p in calibration}
    held_keys={tuple(p[k] for k in base.UNCERTAIN) for p in heldout_all[:n_held]}
    if cal_keys & held_keys:raise RuntimeError('Calibration/held-out scenario overlap detected')
    config=dict(base_sha256=sha(base_path),extensions_config_sha256=sha(cfg_path),
        heldout_scenarios_sha256=sha(heldout_file),design_scenarios_sha256=sha(design_file),
        n_cal=n_cal,n_held=n_held,margins=margins,feedback=args.feedback,
        tolerance=args.tolerance,target_risk=args.target_risk,seed=args.seed,
        simulation_months=12,uncertainty_level=.2,
        selection='lowest mean calibration burden among empirical-risk-feasible nominal margins; no held-out selection',
        safety_note='empirical sampled exceedances, not guaranteed robust invariance')
    dest=out/'config.json'
    if dest.exists() and json.loads(dest.read_text())!=config:
        raise RuntimeError('Output directory belongs to a different configuration. Use a fresh --out directory.')
    if not dest.exists():atomic_json(dest,config)
    atomic_csv(pd.DataFrame(calibration).assign(Scenario=range(n_cal)),out/'tables'/'calibration_scenarios.csv')
    atomic_csv(pd.DataFrame(heldout_all[:n_held]).assign(Scenario=range(n_held)),out/'tables'/'heldout_scenarios.csv')
    jobs=[]
    for i in range(n_cal):
        for margin in margins:jobs.append(('calibration',i,float(margin)))
    # Run all candidate margins on heldout to enable a transparent *post-hoc*
    # frontier. Selection is made solely from calibration data below.
    for i in range(n_held):
        for margin in margins:jobs.append(('heldout',i,float(margin)))
    logging.info('Prepared %d safety-margin simulations (%d calibration, %d held-out)',len(jobs),n_cal,n_held)
    errors=[]
    for j,(split,i,margin) in enumerate(jobs,1):
        key=f'{split}_s{i:04d}_cap{round(margin*1e7):07d}_fb{args.feedback}'
        cp=out/'checkpoints'/f'{key}.json'
        if cp.exists():continue
        try:
            true_params=(calibration if split=='calibration' else heldout_all)[i]
            row=base.run_policy(f'Nominal margin ({margin:.5f})',true_params,[base.PARAMS],
                margin,args.feedback,12,i,output_dir=out,save_trajectory=False)
            row.update(Split=split,Planning_capacity=margin)
            atomic_json(cp,row)
            logging.info('OK %d/%d %s peak=%.8f burden=%.8f',j,len(jobs),key,row['Maximum_C'],row['D_burden'])
        except Exception as exc:
            errors.append(dict(Job=key,Error=str(exc),Traceback=traceback.format_exc()))
            logging.error('FAIL %d/%d %s: %s',j,len(jobs),key,exc)
            atomic_csv(pd.DataFrame(errors),out/'tables'/'failed_jobs.csv')
        if j%args.progress_every==0:
            d=collect_rows(out)
            if not d.empty:atomic_csv(d,out/'tables'/'margin_sweep_runs.csv')
    d=collect_rows(out)
    if not d.empty:atomic_csv(d,out/'tables'/'margin_sweep_runs.csv')
    expected=len(jobs)
    if len(d)!=expected or errors:
        raise RuntimeError(f'Only {len(d)}/{expected} margin simulations completed; fix failures and rerun --resume')
    # Reference robust results from original extension checkpoints, *never*
    # recalculated with a different scenario generator or design set.
    robust_rows=[];nominal_rows=[]
    for i in range(n_held):
        for controller,destination in [('Robust_MPC',robust_rows),('Nominal_MPC',nominal_rows)]:
            name=(f'uncertainty_lev200_p024500_cap024000_m012_fb{args.feedback}'
                  f'_s{i:04d}_{controller}.json')
            f=ext/'checkpoints'/name
            if not f.exists():raise FileNotFoundError(f'Missing matched extension reference checkpoint: {f}')
            row=json.loads(f.read_text())
            if row['Scenario']!=i or row['Feedback_months']!=args.feedback or row['Months']!=12:
                raise RuntimeError(f'Unexpected reference metadata in {f}')
            row.update(Split='heldout',Planning_capacity=.024)
            destination.append(row)
    ref=pd.DataFrame(robust_rows+nominal_rows)
    atomic_csv(ref,out/'tables'/'matched_extension_references.csv')
    cal=d[d.Split=='calibration'].copy()
    cal_summary=summarize(cal,args.tolerance)
    allowed=cal_summary[cal_summary.Internal_violation_rate<=args.target_risk+1e-12]
    if allowed.empty:
        atomic_csv(cal_summary,out/'tables'/'calibration_summary.csv')
        raise RuntimeError('No candidate nominal margin meets calibration risk target; expand the margin grid and rerun in a new --out directory.')
    chosen_row=allowed.sort_values(['Mean_burden','Planning_capacity'],ascending=[True,False]).iloc[0]
    chosen_margin=float(chosen_row.Planning_capacity)
    selection=dict(margin=chosen_margin,allowed_risk=args.target_risk,
        calibration_rate=float(chosen_row.Internal_violation_rate),
        calibration_mean_burden=float(chosen_row.Mean_burden),n_cal=n_cal,
        selection_rule='minimum calibration burden subject to empirical internal exceedance rate <= target')
    atomic_json(out/'tables'/'selected_margin.json',selection)
    logging.info('Selected nominal capacity %.6f using calibration only (risk %.1f%%)',
        chosen_margin,100*selection['calibration_rate'])
    held=d[d.Split=='heldout'].copy()
    # Selected margin label remains fixed before any held-out metric is calculated.
    chosen=held[np.isclose(held.Planning_capacity,chosen_margin,rtol=0,atol=1e-12)].copy()
    chosen.Controller='Calibrated nominal MPC'
    heldout=pd.concat([ref,chosen],ignore_index=True)
    summary=summarize(pd.concat([d,ref],ignore_index=True),args.tolerance)
    held_summary=summarize(heldout,args.tolerance)
    atomic_csv(summary,out/'tables'/'all_margin_summary.csv')
    atomic_csv(held_summary,out/'tables'/'heldout_three_controller_summary.csv')
    atomic_csv(heldout,out/'tables'/'heldout_three_controller_runs.csv')
    bootstrap=pd.concat([
        bootstrap_differences(heldout,'Robust MPC','Calibrated nominal MPC'),
        bootstrap_differences(heldout,'Robust MPC','Nominal MPC')],ignore_index=True)
    atomic_csv(bootstrap,out/'tables'/'paired_bootstrap_comparisons.csv')
    tol_rows=[]
    for tol in TOLERANCES:
        for controller,g in heldout.groupby('Controller'):
            tol_rows.append(dict(Tolerance=tol,Controller=controller,N=len(g),
                Internal_violation_rate=float(np.mean(g.Maximum_C>.024+tol)),
                Physical_violation_rate=float(np.mean(g.Maximum_C>.0245+tol)),
                Max_internal_exceedance=float(max(0.,g.Maximum_C.max()-.024))))
    atomic_csv(pd.DataFrame(tol_rows),out/'tables'/'heldout_tolerance_sensitivity.csv')
    make_figures(out,summary,selection,heldout,bootstrap)
    logging.info('COMPLETE. Selected margin %.6f; held-out summary:\n%s',chosen_margin,held_summary.to_string(index=False))
    logging.info('Results: %s',out)

if __name__=='__main__':main()
