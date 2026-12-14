#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_module(path):
    spec=importlib.util.spec_from_file_location('mpc_lambda_base',str(path))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def write_json(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(tmp,path)

def write_csv(df,path):
    tmp=path.with_suffix('.tmp')
    df.to_csv(tmp,index=False,float_format='%.12g')
    os.replace(tmp,path)

def load_scenarios(path, base):
    df=pd.read_csv(path)
    if 'Scenario' in df: df=df.sort_values('Scenario').reset_index(drop=True)
    missing=set(base.PARAMS)-set(df.columns)
    if missing: raise ValueError(f'{path} missing columns: {sorted(missing)}')
    return [{k:float(r[k]) for k in base.PARAMS} for _,r in df.iterrows()]

def paired_table(df):
    keys=['Scenario','Controller']
    metrics=['D_burden','Final_D','Maximum_C','Effort','Total_solve_seconds',
             'Internal_violation','Physical_violation','Internal_exceedance']
    out=[]
    for controller in ['Nominal MPC','Robust MPC']:
        a=df[(df.Assumption=='current')&(df.Controller==controller)].set_index('Scenario')
        b=df[(df.Assumption=='alternative')&(df.Controller==controller)].set_index('Scenario')
        common=sorted(a.index.intersection(b.index))
        for i in common:
            record={'Scenario':int(i),'Controller':controller}
            for m in metrics:
                record[m+'_current']=float(a.at[i,m]);record[m+'_alternative']=float(b.at[i,m])
                record[m+'_delta_alternative_minus_current']=float(b.at[i,m]-a.at[i,m])
            out.append(record)
    return pd.DataFrame(out)

def summary(df):
    return df.groupby(['Assumption','Controller'],sort=False).agg(
        N=('Scenario','size'),Mean_burden=('D_burden','mean'),
        Mean_final_D=('Final_D','mean'),Mean_peak_C=('Maximum_C','mean'),
        Maximum_peak_C=('Maximum_C','max'),Mean_effort=('Effort','mean'),
        Internal_violations=('Internal_violation','sum'),
        Internal_violation_rate=('Internal_violation','mean'),
        Physical_violations=('Physical_violation','sum'),
        Physical_violation_rate=('Physical_violation','mean'),
        Mean_optimization_seconds=('Total_solve_seconds','mean'),
        Maximum_internal_exceedance=('Internal_exceedance','max')).reset_index()

def figures(df,paired,out,base):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    folder=out/'figures';folder.mkdir(exist_ok=True)
    colors={'Nominal MPC':'#2877B8','Robust MPC':'#D65A2C'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for controller,color in colors.items():
        q=paired[paired.Controller==controller]
        if q.empty:continue
        axes[0].scatter(q['Maximum_C_current'],q['Maximum_C_alternative'],s=25,
                        alpha=.8,color=color,label=controller)
        axes[1].scatter(q['D_burden_current'],q['D_burden_alternative'],s=25,
                        alpha=.8,color=color,label=controller)
    for ax,metric in zip(axes,['Peak occupancy C','Cumulative D burden']):
        lim=np.array([*ax.get_xlim(),*ax.get_ylim()]);lo=float(lim.min());hi=float(lim.max())
        ax.plot([lo,hi],[lo,hi],'k--',lw=1,alpha=.5)
        ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
        ax.set_xlabel('Current Lambda');ax.set_ylabel('Alternative Lambda');ax.set_title(metric)
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(folder/f'paired_current_vs_alternative.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    s=summary(df)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    labels=['Nominal MPC','Robust MPC'];xx=np.arange(2);width=.35
    for offset,assumption in [(-width/2,'current'),(width/2,'alternative')]:
        z=s[s.Assumption==assumption].set_index('Controller').reindex(labels)
        axes[0].bar(xx+offset,100*z.Internal_violation_rate,width,label=assumption)
        axes[1].bar(xx+offset,z.Mean_burden,width,label=assumption)
    axes[0].set_ylabel('Internal threshold exceedance (%)')
    axes[1].set_ylabel('Mean cumulative D burden')
    for ax in axes:
        ax.set_xticks(xx,labels);ax.grid(axis='y',alpha=.2);ax.legend()
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(folder/f'controller_summary.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base-script',type=Path,default=Path(__file__).with_name('run_mpc_depression_paper.py'))
    ap.add_argument('--extensions-dir',type=Path,default=Path(__file__).with_name('paper_results_extensions_full'))
    ap.add_argument('--out',type=Path,default=Path(__file__).with_name('paper_results_lambda_sensitivity'))
    ap.add_argument('--n',type=int,default=10,help='First N original held-out scenarios (10 first, then 100)')
    ap.add_argument('--feedback',type=int,choices=[1,3,6],default=6)
    ap.add_argument('--months',type=int,default=12)
    ap.add_argument('--resume',action='store_true',help='Reuse completed per-run checkpoints')
    ap.add_argument('--allow-baseline-hash-mismatch',action='store_true',
                    help='Not recommended: override protection against using changed baseline code')
    args=ap.parse_args()
    base_path=args.base_script.expanduser().resolve()
    ext=args.extensions_dir.expanduser().resolve()
    out=args.out.expanduser().resolve()
    if not base_path.is_file():ap.error(f'Missing baseline script: {base_path}')
    if args.n<1 or args.months<1:ap.error('--n and --months must be positive')
    cfg_file=ext/'config.json'
    design_file=ext/'tables'/'design_scenarios_uncertainty_20pct.csv'
    test_file=ext/'tables'/'test_scenarios_uncertainty_20pct.csv'
    for f in [cfg_file,design_file,test_file]:
        if not f.is_file():ap.error(f'Missing {f}. Supply --extensions-dir pointing to the unzipped original extension results.')
    ext_cfg=json.loads(cfg_file.read_text())
    current_hash=digest(base_path)
    if ext_cfg.get('baseline_sha256')!=current_hash and not args.allow_baseline_hash_mismatch:
        raise RuntimeError('Baseline SHA256 does not match extension config. Restore original baseline script; do not mix different code versions.')
    base=load_module(base_path)
    if args.months!=12:
        print('WARNING: original held-out design was generated for 12-month experiments; requested different duration.')
    design=load_scenarios(design_file,base)
    tests=load_scenarios(test_file,base)
    if len(design)!=11:raise RuntimeError(f'Expected 11 robust design scenarios, got {len(design)}')
    if args.n>len(tests):ap.error(f'Only {len(tests)} saved held-out scenarios; requested {args.n}')
    if not np.isclose(base.DT,1/12):raise RuntimeError('Unexpected baseline DT')
    if not np.isclose(base.INTERNAL,.024):raise RuntimeError('Unexpected baseline internal threshold')
    factor=float(base.TOTAL_INITIAL_MILLIONS)
    current_lambda=float(base.PARAMS['Lambda'])
    alternate_lambda=current_lambda/factor
    out.mkdir(parents=True,exist_ok=True)
    (out/'checkpoints').mkdir(exist_ok=True)
    (out/'tables').mkdir(exist_ok=True)
    immutable=dict(baseline_sha256=current_hash,extension_config_sha256=digest(cfg_file),
                   design_scenarios_sha256=digest(design_file),test_scenarios_sha256=digest(test_file),
                   feedback=args.feedback,months=args.months,initial_scale=factor,
                   lambda_current=current_lambda,lambda_alternative=alternate_lambda,
                   internal_limit=base.INTERNAL,physical_limit=base.PHYSICAL,tolerance=base.TOL,
                   design_scenarios=len(design),
                   note='Exploratory sensitivity, not evidence that either recruitment scaling is correct; margins not recalibrated')
    cfg_dest=out/'config.json'
    if cfg_dest.exists() and json.loads(cfg_dest.read_text())!=immutable:
        raise RuntimeError('Existing output directory has different configuration; choose a new --out.')
    if not cfg_dest.exists():write_json(cfg_dest,immutable)
    write_csv(pd.DataFrame(tests[:args.n]).assign(Scenario=np.arange(args.n)),out/'tables'/'tested_scenarios.csv')
    total=2*2*args.n; done=0;errors=[];start=time.time()
    for assumption,lam in [('current',current_lambda),('alternative',alternate_lambda)]:
        # IMPORTANT: adjust Lambda in BOTH the true plant and controller's nominal/robust models.
        design_scaled=[dict(p,Lambda=lam) for p in design]
        for i in range(args.n):
            true_params=dict(tests[i],Lambda=lam)
            for controller in ['Nominal MPC','Robust MPC']:
                cp=out/'checkpoints'/f'{assumption}_scenario{i:04d}_{controller.replace(" ","_")}.json'
                if cp.exists():
                    if not args.resume:raise RuntimeError(f'{cp} exists; use --resume to reuse results')
                    done+=1;continue
                try:
                    model_scenarios=[dict(base.PARAMS,Lambda=lam)] if controller=='Nominal MPC' else design_scaled
                    row=base.run_policy(controller,true_params,model_scenarios,base.INTERNAL,
                                        args.feedback,args.months,i,output_dir=out,save_trajectory=False)
                    row.update(Assumption=assumption,Lambda_used=lam)
                    write_json(cp,row)
                    done+=1
                    print(f'[{done}/{total}] {assumption} scenario={i} {controller}: '
                          f'burden={row["D_burden"]:.8f} peak_C={row["Maximum_C"]:.8f} '
                          f'violation={row["Internal_violation"]} elapsed={time.time()-start:.1f}s',flush=True)
                except Exception as exc:
                    errors.append({'Assumption':assumption,'Scenario':i,'Controller':controller,'Error':repr(exc)})
                    print(f'ERROR {assumption} scenario {i} {controller}: {exc}',flush=True)
    write_json(out/'errors.json',errors)
    rows=[]
    for assumption in ['current','alternative']:
        for i in range(args.n):
            for controller in ['Nominal MPC','Robust MPC']:
                cp=out/'checkpoints'/f'{assumption}_scenario{i:04d}_{controller.replace(" ","_")}.json'
                if cp.exists():rows.append(json.loads(cp.read_text()))
    df=pd.DataFrame(rows)
    if df.empty:raise RuntimeError('No completed runs')
    write_csv(df,out/'tables'/'closed_loop_all.csv')
    s=summary(df);write_csv(s,out/'tables'/'controller_summary.csv')
    paired=paired_table(df);write_csv(paired,out/'tables'/'paired_current_vs_alternative.csv')
    if not paired.empty:figures(df,paired,out,base)
    complete=len(df)==total and not errors
    write_json(out/'run_summary.json',dict(requested_scenarios=args.n,completed_runs=len(df),
              expected_runs=total,complete=complete,errors=errors,configuration=immutable,
              elapsed_seconds=time.time()-start))
    print('\n=== Controller summary ===\n',s.to_string(index=False),flush=True)
    print(f'\nSaved outputs: {out}\nComplete: {complete}',flush=True)
    if not complete:sys.exit(1)

if __name__=='__main__':main()
