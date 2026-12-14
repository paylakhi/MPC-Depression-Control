#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_GRID=[.024,.023975,.02395,.023925,.0239,.023875,.02385,.023825,.0238,.023775,.02375,.0237]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    spec=importlib.util.spec_from_file_location('mpc_robust_margin_base',str(p))
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def save_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(q,p)
def save_csv(p,df):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');df.to_csv(q,index=False,float_format='%.12g');os.replace(q,p)
def read_params(p,base):
    d=pd.read_csv(p)
    if 'Scenario' in d:d=d.sort_values('Scenario')
    if not set(base.PARAMS).issubset(d.columns):raise ValueError(f'Missing parameter columns in {p}')
    return [{k:float(r[k]) for k in base.PARAMS} for _,r in d.iterrows()]
def checkpoint(out,split,i,cap):return out/'checkpoints'/f'{split}_s{i:04d}_cap{round(cap*1e7):07d}.json'
def evaluate(base,out,split,i,cap,params,design,resume):
    f=checkpoint(out,split,i,cap)
    if f.exists():
        if not resume:raise RuntimeError(f'{f} exists; use --resume')
        r=json.loads(f.read_text())
        if r['Scenario']!=i or abs(r['Planning_capacity']-cap)>1e-12:raise RuntimeError(f'Invalid checkpoint {f}')
        return r
    r=base.run_policy('Calibrated robust MPC',params,design,cap,6,12,i,out,False)
    r.update(Split=split,Planning_capacity=float(cap),Design_scenarios=len(design))
    save_json(f,r);return r

def summarize(d,reference,tol):
    z=d.copy();z['Excess']=np.maximum(z.Maximum_C-reference,0.)
    z['Violation']=(z.Maximum_C>reference+tol).astype(int)
    return z.groupby('Planning_capacity').agg(N=('Scenario','size'),Mean_burden=('D_burden','mean'),
      Mean_excess=('Excess','mean'),P95_excess=('Excess',lambda x:float(x.quantile(.95))),
      Max_excess=('Excess','max'),Violations=('Violation','sum'),Risk=('Violation','mean'),
      Mean_solve_seconds=('Total_solve_seconds','mean')).reset_index()

def load_reference(margin_dir,n,chosen):
    f=margin_dir/'tables'/'heldout_three_controller_runs.csv'
    if not f.exists():return None,f
    d=pd.read_csv(f)
    d=d[d.Controller.isin(['Nominal MPC','Calibrated nominal MPC','Robust MPC']) & (d.Scenario<n)].copy()
    if len(d)!=3*n or d.groupby('Controller').Scenario.nunique().min()!=n:raise RuntimeError('Existing matched reference file is incomplete')
    if chosen is not None:
        z=d[d.Controller=='Calibrated nominal MPC']
        if 'Planning_capacity' in z and not np.allclose(z.Planning_capacity.astype(float),chosen,atol=1e-12):
            raise RuntimeError('Calibrated nominal reference has unexpected selected margin')
    return d,f

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    here=Path(__file__).resolve().parent
    ap.add_argument('--base-script',type=Path,default=here/'run_mpc_depression_paper.py')
    ap.add_argument('--extensions-dir',type=Path,default=here/'paper_results_extensions_full')
    ap.add_argument('--margin-dir',type=Path,default=here/'paper_results_calibrated_margin')
    ap.add_argument('--out',type=Path,default=here/'paper_results_robust_margin_calibration')
    ap.add_argument('--quick',action='store_true',help='5 calibration scenarios, 5 held-out scenarios, 4 limits; software test only')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--target-risk',type=float,default=.05)
    ap.add_argument('--tolerance',type=float,default=1e-6)
    ap.add_argument('--calibration-n',type=int,default=None)
    ap.add_argument('--heldout-n',type=int,default=None)
    ap.add_argument('--seed',type=int,default=20270223,help='Must match original nominal-margin calibration seed')
    ap.add_argument('--limits',type=float,nargs='+',default=None)
    args=ap.parse_args()
    if not 0<=args.target_risk<=1 or args.tolerance<0:ap.error('Invalid risk/tolerance')
    limits=sorted(set(args.limits if args.limits else ([.024,.0239,.02385,.0238] if args.quick else DEFAULT_GRID)),reverse=True)
    if any(not 0<x<=.024 for x in limits):ap.error('All limits must be positive and <= .024')
    ncal=args.calibration_n if args.calibration_n is not None else (5 if args.quick else 100)
    ntest=args.heldout_n if args.heldout_n is not None else (5 if args.quick else 100)
    if min(ncal,ntest)<1:ap.error('Scenario counts must be positive')
    basepath=args.base_script.resolve();ext=args.extensions_dir.resolve();margin=args.margin_dir.resolve();out=args.out.resolve()
    cfg=ext/'config.json';testfile=ext/'tables'/'test_scenarios_uncertainty_20pct.csv';designfile=ext/'tables'/'design_scenarios_uncertainty_20pct.csv'
    for p in [basepath,cfg,testfile,designfile]:
        if not p.exists():raise FileNotFoundError(str(p))
    ecfg=json.loads(cfg.read_text())
    if ecfg.get('baseline_sha256')!=digest(basepath):raise RuntimeError('Baseline script hash differs from original experiment')
    base=load(basepath)
    if not np.isclose(base.INTERNAL,.024) or not np.isclose(base.PHYSICAL,.0245):raise RuntimeError('Unexpected reference capacities')
    tests=read_params(testfile,base);design=read_params(designfile,base)
    if len(design)!=11 or ntest>len(tests):raise RuntimeError('Expected 11 robust design scenarios and enough held-out scenarios')
    cal=base.scenarios_test(ncal,level=.2,seed=args.seed)
    if {tuple(p[k] for k in base.UNCERTAIN) for p in cal}&{tuple(p[k] for k in base.UNCERTAIN) for p in tests[:ntest]}:
        raise RuntimeError('Calibration/test scenario overlap')
    # When comparing to the nominal margin experiment, verify the actual calibration
    # scenarios (not merely the seed), and require identical protocol for full runs.
    nominal_cfg=margin/'config.json'
    nominal_selected=margin/'tables'/'selected_margin.json'
    nominal_margin=None
    if nominal_cfg.exists():
        nc=json.loads(nominal_cfg.read_text())
        if (nc.get('seed')!=args.seed or nc.get('n_cal')!=ncal or nc.get('n_held')!=ntest or
            abs(nc.get('tolerance',-1)-args.tolerance)>1e-15 or
            abs(nc.get('target_risk',-1)-args.target_risk)>1e-15):
            raise RuntimeError('Nominal calibration protocol differs. For fair comparison use identical seed, n, tolerance, and risk target; --quick needs separate nominal quick results.')
        f=margin/'tables'/'calibration_scenarios.csv'
        if f.exists():
            original=read_params(f,base)
            # Allow for rounding in the saved 12-significant-digit CSV.
            if len(original)!=ncal:
                raise RuntimeError(f'Calibration scenario counts differ: nominal={len(original)}, robust={ncal}')
            differences=[abs(a[k]-b[k]) for a,b in zip(original,cal) for k in base.PARAMS]
            max_diff=max(differences,default=0.)
            if any(not np.isclose(a[k],b[k],rtol=2e-11,atol=1e-13)
                   for a,b in zip(original,cal) for k in base.PARAMS):
                raise RuntimeError(f'Nominal and robust calibration scenarios differ; max absolute difference={max_diff:.3g}. Check seeds, source code, and files.')
            print(f'Calibration scenarios verified against nominal CSV (maximum rounding difference {max_diff:.3g}).',flush=True)
        if nominal_selected.exists():nominal_margin=float(json.loads(nominal_selected.read_text())['margin'])
    if not args.quick and (not nominal_cfg.exists() or nominal_margin is None):
        raise RuntimeError('Full comparison requires existing completed paper_results_calibrated_margin, including selected_margin.json')
    immutable=dict(base_sha256=digest(basepath),extensions_config_sha256=digest(cfg),test_sha256=digest(testfile),
       design_sha256=digest(designfile),nominal_config_sha256=digest(nominal_cfg) if nominal_cfg.exists() else None,
       limits=limits,ncal=ncal,ntest=ntest,seed=args.seed,feedback=6,months=12,design_count=11,
       reference=base.INTERNAL,physical=base.PHYSICAL,tolerance=args.tolerance,target_risk=args.target_risk,
       selection='minimum calibration burden among robust margins satisfying empirical reference-threshold risk',
       note='No held-out selection; no certified safety; finite grid peak sampling')
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'config.json'
    if dest.exists() and json.loads(dest.read_text())!=immutable:raise RuntimeError('Output directory configuration mismatch; choose a fresh --out')
    if not dest.exists():save_json(dest,immutable)
    save_csv(out/'tables'/'calibration_scenarios.csv',pd.DataFrame(cal).assign(Scenario=range(ncal)))
    save_csv(out/'tables'/'heldout_scenarios.csv',pd.DataFrame(tests[:ntest]).assign(Scenario=range(ntest)))
    rows=[];errors=[];total=ncal*len(limits)
    for j,cap in enumerate(limits):
        for i,p in enumerate(cal):
            try:
                r=evaluate(base,out,'calibration',i,cap,p,design,args.resume);rows.append(r)
                print(f'CAL limit={cap:.6f} {i+1}/{ncal}: peak={r["Maximum_C"]:.9f} burden={r["D_burden"]:.8f}',flush=True)
            except Exception as e:
                errors.append(dict(Split='calibration',Limit=cap,Scenario=i,Error=str(e),Traceback=traceback.format_exc()))
        save_csv(out/'tables'/'calibration_runs_partial.csv',pd.DataFrame(rows))
    if errors:
        save_csv(out/'tables'/'errors.csv',pd.DataFrame(errors));raise RuntimeError(f'{len(errors)} calibration failures; rerun --resume')
    if len(rows)!=total:raise RuntimeError('Incomplete calibration')
    d=pd.DataFrame(rows);save_csv(out/'tables'/'calibration_runs.csv',d)
    s=summarize(d,base.INTERNAL,args.tolerance);save_csv(out/'tables'/'calibration_summary.csv',s)
    feasible=s[s.Risk<=args.target_risk+1e-12]
    if feasible.empty:
        save_json(out/'selection.json',dict(status='NO_FEASIBLE_ROBUST_MARGIN',risk_target=args.target_risk,
            candidate_limits=limits,calibration_n=ncal))
        print('No robust planning limit met calibration risk target. No held-out robust controller selected.',flush=True)
        return
    best=feasible.sort_values(['Mean_burden','Mean_solve_seconds','Planning_capacity'],ascending=[True,True,False]).iloc[0]
    selected=float(best.Planning_capacity)
    save_json(out/'selection.json',dict(status='SELECTED',selected_robust_limit=selected,
        calibration_risk=float(best.Risk),calibration_mean_burden=float(best.Mean_burden),
        calibration_n=ncal,target_risk=args.target_risk,nominal_selected_limit=nominal_margin))
    print(f'SELECTED robust limit {selected:.6f} from calibration only. Evaluating untouched held-out scenarios.',flush=True)
    held=[];errors=[]
    for i,p in enumerate(tests[:ntest]):
        try:
            r=evaluate(base,out,'heldout',i,selected,p,design,args.resume);held.append(r)
            print(f'TEST {i+1}/{ntest}: peak={r["Maximum_C"]:.9f} burden={r["D_burden"]:.8f}',flush=True)
        except Exception as e:errors.append(dict(Split='heldout',Scenario=i,Error=str(e),Traceback=traceback.format_exc()))
    if errors:
        save_csv(out/'tables'/'errors.csv',pd.DataFrame(errors));raise RuntimeError(f'{len(errors)} held-out failures; rerun --resume')
    h=pd.DataFrame(held);save_csv(out/'tables'/'selected_robust_heldout_runs.csv',h)
    ref,refpath=load_reference(margin,ntest,nominal_margin)
    if ref is None:
        print(f'NOTE: No matched nominal reference at {refpath}. Robust results saved; no comparative claims.',flush=True)
        combined=h.copy()
    else:
        combined=pd.concat([ref,h],ignore_index=True)
    combined['Excess']=np.maximum(combined.Maximum_C-base.INTERNAL,0.)
    combined['Violation']=(combined.Maximum_C>base.INTERNAL+args.tolerance).astype(int)
    combined['Physical_violation']=(combined.Maximum_C>base.PHYSICAL+args.tolerance).astype(int)
    save_csv(out/'tables'/'matched_heldout_runs.csv',combined)
    summ=combined.groupby('Controller').agg(N=('Scenario','size'),Mean_burden=('D_burden','mean'),
       Mean_peak_C=('Maximum_C','mean'),Violations=('Violation','sum'),Risk=('Violation','mean'),
       Mean_excess=('Excess','mean'),P95_excess=('Excess',lambda x:float(x.quantile(.95))),
       Max_excess=('Excess','max'),Physical_violations=('Physical_violation','sum'),
       Mean_solve_seconds=('Total_solve_seconds','mean')).reset_index()
    save_csv(out/'tables'/'matched_heldout_summary.csv',summ)
    if ref is not None:
        paired=[];rng=np.random.default_rng(729)
        robust=combined[combined.Controller=='Calibrated robust MPC'].set_index('Scenario')
        for other in ['Calibrated nominal MPC','Nominal MPC','Robust MPC']:
            b=combined[combined.Controller==other].set_index('Scenario')
            idx=robust.index.intersection(b.index)
            if len(idx)!=ntest:raise RuntimeError(f'Missing matched scenarios for {other}')
            for metric in ['D_burden','Excess','Maximum_C','Total_solve_seconds']:
                dif=(robust.loc[idx,metric]-b.loc[idx,metric]).to_numpy(float)
                boots=np.mean(dif[rng.integers(0,len(dif),size=(3000,len(dif)))],axis=1)
                paired.append(dict(Comparison='Calibrated robust MPC minus '+other,Metric=metric,N=len(dif),
                    Mean_difference=float(dif.mean()),CI_low=float(np.quantile(boots,.025)),CI_high=float(np.quantile(boots,.975))))
        save_csv(out/'tables'/'paired_bootstrap.csv',pd.DataFrame(paired))
    (out/'figures').mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2))
    axs[0].plot(s.Planning_capacity,100*s.Risk,'o-');axs[0].axhline(100*args.target_risk,ls='--',color='gray')
    axs[0].axvline(selected,ls=':',color='black');axs[0].set(xlabel='Robust MPC planning limit',ylabel='Calibration exceedance rate (%)',title='Calibration-only selection')
    axs[1].plot(s.Planning_capacity,s.Mean_burden,'o-');axs[1].axvline(selected,ls=':',color='black')
    axs[1].set(xlabel='Robust MPC planning limit',ylabel='Mean calibration burden',title='Burden–capacity trade-off')
    fig.tight_layout()
    for suffix in ['png','pdf']:fig.savefig(out/'figures'/f'robust_margin_calibration.{suffix}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    print('COMPLETE: results at',out,flush=True)
    print(summ.to_string(index=False),flush=True)
if __name__=='__main__':main()
