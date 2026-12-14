#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, importlib.util, json, logging, os, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LEVELS=(.05,.10,.20,.30)
TOLS=(0.,1e-7,1e-6,5e-6,1e-5)
PHYSICAL_GRID=(.0245,.0242,.0240,.0238)
FEEDBACKS=(1,3,6)


def load_baseline(path):
    if not path.is_file():
        raise FileNotFoundError(f'Baseline script not found: {path}. Put both scripts in the same folder or use --base-script.')
    spec=importlib.util.spec_from_file_location('mpc_depression_baseline',path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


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


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_plot():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,
      'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,
      'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})


def save_figure(fig,out,name):
    fig.tight_layout()
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight')
    plt.close(fig)


def seed_for(level):
    # Distinct, reproducible streams per uncertainty level; no overlap with baseline seed.
    return 20270101+int(round(level*10000))


def generate_jobs(n, n_long, long_months, feedbacks, stress_n, stress_feedback, buffer):
    jobs=[]
    # Matched nominal vs robust comparisons at each uncertainty magnitude.
    for level in LEVELS:
        for i in range(n):
            for fb in feedbacks:
                for controller in ('Nominal MPC','Robust MPC'):
                    jobs.append(dict(experiment='uncertainty',level=level,scenario=i,
                        feedback=fb,controller=controller,months=12,
                        physical=.0245,design_capacity=.024))
    # Physical stress: keep both controllers under the same hypothetical
    # internal planning limit = min(0.024, physical-buffer).
    for physical in PHYSICAL_GRID:
        capacity=min(.024,physical-buffer)
        if capacity<=0:raise ValueError('Invalid physical capacity/buffer')
        for i in range(stress_n):
            for fb in stress_feedback:
                for controller in ('Nominal MPC','Robust MPC'):
                    jobs.append(dict(experiment='physical_stress',level=.20,scenario=i,
                        feedback=fb,controller=controller,months=12,
                        physical=physical,design_capacity=capacity))
    # Long horizon uses the same initial state, but reoptimizes repeatedly.
    for i in range(n_long):
        for fb in feedbacks:
            for controller in ('Nominal MPC','Robust MPC'):
                jobs.append(dict(experiment='long_horizon',level=.20,scenario=i,
                    feedback=fb,controller=controller,months=long_months,
                    physical=.0245,design_capacity=.024))
    return jobs


def job_key(job):
    return (f"{job['experiment']}_lev{int(round(job['level']*1000)):03d}"
        f"_p{int(round(job['physical']*1e6)):06d}"
        f"_cap{int(round(job['design_capacity']*1e6)):06d}"
        f"_m{job['months']:03d}_fb{job['feedback']}"
        f"_s{job['scenario']:04d}_"
        f"{job['controller'].replace(' ','_')}")


def run_one(base,job,design_cache,test_cache):
    level=job['level']
    true_params=test_cache[level][job['scenario']]
    if job['controller']=='Nominal MPC':
        design=[base.PARAMS]
    else:
        design=design_cache[level]
    # base.run_policy computes fine-grid maximum but hardcodes its original
    # internal/physical thresholds in reported exceedance columns.
    # Recalculate both from Maximum_C for THIS job below.
    row=base.run_policy(job['controller'],true_params,design,
        job['design_capacity'],job['feedback'],job['months'],job['scenario'],
        output_dir=base_output_dummy,save_trajectory=False)
    peak=float(row['Maximum_C'])
    row.update(Experiment=job['experiment'],Uncertainty_level=level,
        Physical_capacity=job['physical'],Planning_capacity=job['design_capacity'],
        Physical_exceedance=max(0.,peak-job['physical']),
        Internal_exceedance=max(0.,peak-job['design_capacity']),
        Reference_internal_exceedance=max(0.,peak-.024),
        Physical_margin=job['physical']-peak,
        Planning_margin=job['design_capacity']-peak)
    return row

# base.run_policy requires an output_dir even when save_trajectory=False.
base_output_dummy=Path('.')


def collect(out):
    records=[]
    for f in sorted((out/'checkpoints').glob('*.json')):
        records.append(json.loads(f.read_text()))
    if not records:return pd.DataFrame()
    return pd.DataFrame(records)


def aggregate(df,out):
    if df.empty:return
    tol=1e-6
    d=df.copy()
    d['Physical_violation']=d.Physical_exceedance>tol
    d['Planning_violation']=d.Internal_exceedance>tol
    d['Reference_internal_violation']=d.Reference_internal_exceedance>tol
    grouped=d.groupby(['Experiment','Uncertainty_level','Months','Feedback_months',
                          'Controller','Physical_capacity','Planning_capacity'],dropna=False)
    summary=grouped.agg(N=('Scenario','count'),Mean_burden=('D_burden','mean'),
        SD_burden=('D_burden','std'),Mean_final_D=('Final_D','mean'),
        Mean_effort=('Effort','mean'),Mean_peak_C=('Maximum_C','mean'),
        Max_peak_C=('Maximum_C','max'),Max_physical_exceedance=('Physical_exceedance','max'),
        Max_planning_exceedance=('Internal_exceedance','max'),
        Physical_violation_rate=('Physical_violation','mean'),
        Planning_violation_rate=('Planning_violation','mean'),
        Reference_internal_violation_rate=('Reference_internal_violation','mean'),
        Mean_solve_seconds=('Total_solve_seconds','mean')).reset_index()
    for c in ('Physical_violation_rate','Planning_violation_rate','Reference_internal_violation_rate'):
        summary[c]*=100
    atomic_csv(summary,out/'tables'/'experiment_summary.csv')
    # Capacity tolerance sensitivity, using observed continuous-time sampled peaks.
    rows=[]
    for tol in TOLS:
        g=d.copy()
        g['physical_hit']=(g.Maximum_C>g.Physical_capacity+tol)
        g['planning_hit']=(g.Maximum_C>g.Planning_capacity+tol)
        g['reference_hit']=(g.Maximum_C>.024+tol)
        tmp=g.groupby(['Experiment','Uncertainty_level','Months','Feedback_months',
                       'Controller','Physical_capacity','Planning_capacity'],dropna=False).agg(
            N=('Scenario','count'),Physical_rate=('physical_hit','mean'),
            Planning_rate=('planning_hit','mean'),Reference_internal_rate=('reference_hit','mean')).reset_index()
        tmp['Tolerance']=tol
        for c in ('Physical_rate','Planning_rate','Reference_internal_rate'):tmp[c]*=100
        rows.append(tmp)
    atomic_csv(pd.concat(rows,ignore_index=True),out/'tables'/'capacity_tolerance_sensitivity.csv')
    # Paired robust-minus-nominal effect sizes and scenario bootstrap intervals.
    pairs=[];rng=np.random.default_rng(80119)
    keys=['Experiment','Uncertainty_level','Months','Feedback_months','Physical_capacity','Planning_capacity']
    for group_key,g in d.groupby(keys):
        nom=g[g.Controller=='Nominal MPC'].set_index('Scenario')
        rob=g[g.Controller=='Robust MPC'].set_index('Scenario')
        matched=nom.index.intersection(rob.index)
        if len(matched)==0:continue
        for metric in ('D_burden','Maximum_C','Physical_exceedance','Internal_exceedance',
                       'Total_solve_seconds','Effort'):
            diff=(rob.loc[matched,metric].to_numpy()-nom.loc[matched,metric].to_numpy())
            boot=np.mean(diff[rng.integers(len(diff),size=(1000,len(diff)))],axis=1)
            row=dict(zip(keys,group_key));row.update(Metric=metric,N=len(diff),
                Robust_minus_nominal=float(np.mean(diff)),
                CI_low=float(np.quantile(boot,.025)),CI_high=float(np.quantile(boot,.975)))
            pairs.append(row)
    atomic_csv(pd.DataFrame(pairs),out/'tables'/'paired_robust_vs_nominal_bootstrap.csv')
    return summary


def make_plots(out):
    p=out/'tables'/'experiment_summary.csv'
    if not p.exists():return
    setup_plot();d=pd.read_csv(p);fd=out/'figures';fd.mkdir(exist_ok=True)
    # Figure 1: uncertainty response across levels, by feedback interval.
    z=d[d.Experiment=='uncertainty']
    if not z.empty:
        fig,axs=plt.subplots(2,2,figsize=(11,8))
        for controller,color in [('Nominal MPC','#386cb0'),('Robust MPC','#e6550d')]:
            for fb,ls in [(1,'-'),(3,'--'),(6,':')]:
                g=z[(z.Controller==controller)&(z.Feedback_months==fb)].sort_values('Uncertainty_level')
                label=f'{controller}, {fb}-mo feedback'
                for ax,metric in zip(axs.flat,['Mean_burden','Reference_internal_violation_rate',
                                               'Max_peak_C','Mean_solve_seconds']):
                    ax.plot(100*g.Uncertainty_level,g[metric],color=color,ls=ls,marker='o',label=label)
        for i,(ax,title,ylabel) in enumerate(zip(axs.flat,
            ['Depression burden','Common internal threshold exceedance','Worst-case peak occupancy','Optimization time'],
            ['Mean burden (fraction-years)','Violation rate (%)','Max fine-grid C','Mean solve time (s)'])):
            ax.set(title=title,xlabel='Parameter uncertainty (±%)',ylabel=ylabel)
            ax.grid(alpha=.2);ax.text(-.12,1.05,f'({chr(97+i)})',transform=ax.transAxes,fontweight='bold')
        axs[0,0].legend(fontsize=7,ncol=2)
        save_figure(fig,fd,'figure_extension_1_uncertainty_sensitivity')
    # Figure 2: physical stress at 6-month feedback.
    z=d[(d.Experiment=='physical_stress')&(d.Feedback_months==6)]
    if not z.empty:
        fig,axs=plt.subplots(1,3,figsize=(14,4.2))
        for name,color in [('Nominal MPC','#386cb0'),('Robust MPC','#e6550d')]:
            g=z[z.Controller==name].sort_values('Physical_capacity')
            for ax,metric in zip(axs,['Physical_violation_rate','Mean_burden','Max_physical_exceedance']):
                ax.plot(g.Physical_capacity,g[metric],'-o',color=color,label=name)
        for i,(ax,title,ylabel) in enumerate(zip(axs,
            ['Physical-capacity violations','Depression burden','Worst observed exceedance'],
            ['Violation rate (%)','Mean burden','Maximum exceedance'])):
            ax.set(xlabel='Hypothetical physical capacity (fraction)',ylabel=ylabel,title=title)
            ax.grid(alpha=.2);ax.text(-.12,1.06,f'({chr(97+i)})',transform=ax.transAxes,fontweight='bold')
        axs[0].legend(fontsize=8);save_figure(fig,fd,'figure_extension_2_physical_stress')
    # Figure 3: long-horizon comparison.
    z=d[d.Experiment=='long_horizon']
    if not z.empty:
        fig,axs=plt.subplots(1,3,figsize=(14,4.2))
        for name,color in [('Nominal MPC','#386cb0'),('Robust MPC','#e6550d')]:
            g=z[z.Controller==name].sort_values('Feedback_months')
            for ax,metric in zip(axs,['Mean_burden','Reference_internal_violation_rate','Mean_solve_seconds']):
                ax.plot(g.Feedback_months,g[metric],'-o',color=color,label=name)
        for i,(ax,title,ylabel) in enumerate(zip(axs,
            ['Long-term depression burden','Long-term internal exceedance','Computational cost'],
            ['Cumulative burden (fraction-years)','Violation rate (%)','Total solve time (s)'])):
            ax.set(xlabel='Feedback interval (months)',ylabel=ylabel,title=title)
            ax.grid(alpha=.2);ax.text(-.12,1.06,f'({chr(97+i)})',transform=ax.transAxes,fontweight='bold')
        axs[0].legend(fontsize=8);save_figure(fig,fd,'figure_extension_3_long_horizon')
    # Supplement: tolerance curves, avoid hiding tiny exceedances.
    tp=out/'tables'/'capacity_tolerance_sensitivity.csv'
    if tp.exists():
        t=pd.read_csv(tp)
        z=t[(t.Experiment=='uncertainty')&(t.Uncertainty_level==.2)&(t.Feedback_months==6)]
        if not z.empty:
            fig,ax=plt.subplots(figsize=(7,4.5))
            for name,color in [('Nominal MPC','#386cb0'),('Robust MPC','#e6550d')]:
                g=z[z.Controller==name].sort_values('Tolerance')
                ax.plot(np.arange(len(g)),g.Reference_internal_rate,'-o',color=color,label=name)
            ax.set_xticks(range(len(TOLS)),['0','1e-7','1e-6','5e-6','1e-5'])
            ax.set(xlabel='Allowed exceedance tolerance',ylabel='Internal violation rate (%)',
                   title='Sensitivity to violation tolerance (±20%, 6-month feedback)')
            ax.legend();ax.grid(alpha=.2)
            save_figure(fig,fd,'supp_extension_tolerance_sensitivity')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--quick',action='store_true',help='2 test scenarios per level, 2 stress, 2 long; 24 months')
    mode.add_argument('--full',action='store_true',help='100 scenarios per level, 100 stress, 20 long; 60 months')
    ap.add_argument('--resume',action='store_true',help='reuse completed matching checkpoints')
    ap.add_argument('--figures-only',action='store_true')
    ap.add_argument('--base-script',type=Path,default=Path(__file__).with_name('run_mpc_depression_paper.py'))
    ap.add_argument('--out',type=Path,default=Path(__file__).with_name('paper_results_extensions'))
    ap.add_argument('--n-test',type=int,default=None,help='scenario count PER uncertainty level')
    ap.add_argument('--n-stress',type=int,default=None)
    ap.add_argument('--n-long',type=int,default=None)
    ap.add_argument('--long-months',type=int,default=None)
    ap.add_argument('--buffer',type=float,default=.0002,help='planning limit=min(0.024,physical-buffer)')
    ap.add_argument('--progress-every',type=int,default=10)
    args=ap.parse_args()
    out=args.out.expanduser().resolve()
    for sub in ('tables','figures','checkpoints','logs'):(out/sub).mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
       handlers=[logging.StreamHandler(),logging.FileHandler(out/'logs'/'extension_run.log')])
    if args.figures_only:
        make_plots(out);return
    n=args.n_test or (2 if args.quick else 100)
    n_stress=args.n_stress or (2 if args.quick else 100)
    n_long=args.n_long or (2 if args.quick else 20)
    long_months=args.long_months or (24 if args.quick else 60)
    if min(n,n_stress,n_long,long_months)<1:raise ValueError('Scenario counts and months must be positive')
    if not 0<args.buffer<min(PHYSICAL_GRID):raise ValueError('Invalid capacity buffer')
    base=load_baseline(args.base_script.resolve())
    source_sha=fingerprint(args.base_script.resolve())
    config=dict(baseline_sha256=source_sha,n_test=n,n_stress=n_stress,n_long=n_long,
        long_months=long_months,buffer=args.buffer,levels=LEVELS,physical_grid=PHYSICAL_GRID,
        feedbacks=FEEDBACKS,tolerances=TOLS,scenario_generator='independent uniform parameter perturbations',
        robust_design='nominal plus 10 independently perturbed design scenarios per uncertainty level',
        long_horizon_interpretation='12-month prediction horizon repeatedly applied over longer simulation',
        physical_capacity_interpretation='hypothetical normalized stress limits, not validated clinical capacities',
        fine_grid='9 points/month; sampled peaks, not mathematical maxima')
    cfg=out/'config.json'
    if cfg.exists():
        existing=json.loads(cfg.read_text())
        if existing!=json.loads(json.dumps(config)):
            raise RuntimeError('Output directory belongs to a different configuration or baseline version. Use a fresh --out directory.')
        if not args.resume:
            logging.warning('Existing configuration found; completed checkpoints will be reused automatically')
    else:atomic_json(cfg,config)
    # The design is regenerated for each uncertainty level; test and design seeds differ.
    design_cache={}
    test_cache={}
    for level in LEVELS:
        design_cache[level]=[base.PARAMS.copy()]+base.scenarios_test(10,level=level,seed=712300+int(level*10000))
        count=max(n,n_stress if level==.2 else 0,n_long if level==.2 else 0)
        test_cache[level]=base.scenarios_test(count,level=level,seed=seed_for(level))
        atomic_csv(pd.DataFrame(test_cache[level]).assign(Scenario=np.arange(count)),
            out/'tables'/f'test_scenarios_uncertainty_{int(level*100):02d}pct.csv')
        atomic_csv(pd.DataFrame(design_cache[level]).assign(Scenario=np.arange(11)),
            out/'tables'/f'design_scenarios_uncertainty_{int(level*100):02d}pct.csv')
    jobs=generate_jobs(n,n_long,long_months,FEEDBACKS,n_stress,(6,),args.buffer)
    logging.info('Prepared %d independent closed-loop jobs',len(jobs))
    errors=[];completed=0;skipped=0
    for j,job in enumerate(jobs,1):
        key=job_key(job);cp=out/'checkpoints'/f'{key}.json'
        if cp.exists():
            skipped+=1;continue
        try:
            row=run_one(base,job,design_cache,test_cache)
            atomic_json(cp,row);completed+=1
            logging.info('OK %d/%d %s peak=%.8f burden=%.8f',j,len(jobs),key,row['Maximum_C'],row['D_burden'])
        except Exception as exc:
            logging.error('FAIL %d/%d %s: %s',j,len(jobs),key,exc)
            errors.append(dict(Job=key,Error=str(exc),Traceback=traceback.format_exc()))
            atomic_csv(pd.DataFrame(errors),out/'tables'/'failed_jobs.csv')
        if j%args.progress_every==0:
            df=collect(out)
            if not df.empty:atomic_csv(df,out/'tables'/'all_extension_runs.csv')
    df=collect(out)
    if df.empty:raise RuntimeError('No completed jobs. Inspect logs.')
    atomic_csv(df,out/'tables'/'all_extension_runs.csv')
    aggregate(df,out)
    make_plots(out)
    logging.info('Done: %d new, %d reused, %d failed; outputs: %s',completed,skipped,len(errors),out)
    if errors:raise SystemExit(f'{len(errors)} simulations failed; see tables/failed_jobs.csv')

if __name__=='__main__':main()
