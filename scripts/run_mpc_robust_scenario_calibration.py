#!/usr/bin/env python3

import argparse, hashlib, importlib.util, json, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):
    spec=importlib.util.spec_from_file_location('mpc_robust_tuning_base',str(path))
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod
def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def read_scenarios(path,base):
    d=pd.read_csv(path).sort_values('Scenario')
    if not set(base.PARAMS).issubset(d):raise ValueError(f'Missing parameter columns in {path}')
    return [{k:float(r[k]) for k in base.PARAMS} for _,r in d.iterrows()]
def export(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.12g');tmp.replace(path)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-script',type=Path,default=Path(__file__).with_name('run_mpc_depression_paper.py'))
    ap.add_argument('--extensions-dir',type=Path,default=Path(__file__).with_name('paper_results_extensions_full'))
    ap.add_argument('--margin-dir',type=Path,default=Path(__file__).with_name('paper_results_calibrated_margin'))
    ap.add_argument('--out',type=Path,default=Path(__file__).with_name('paper_results_robust_calibration'))
    ap.add_argument('--quick',action='store_true',help='5 calibration and 5 held-out scenarios; exploratory software test only')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--calibration-n',type=int,default=None)
    ap.add_argument('--heldout-n',type=int,default=None)
    ap.add_argument('--counts',type=int,nargs='+',default=[5,11,21],help='Design counts from 1 to 21')
    ap.add_argument('--target-risk',type=float,default=.05)
    ap.add_argument('--tolerance',type=float,default=1e-6)
    ap.add_argument('--calibration-seed',type=int,default=20270317)
    ap.add_argument('--extra-design-seed',type=int,default=20270318)
    args=ap.parse_args()
    if any(k<1 or k>21 for k in args.counts) or len(set(args.counts))!=len(args.counts):ap.error('Counts must be unique integers in 1..21')
    if not 0<=args.target_risk<=1 or args.tolerance<0:ap.error('Invalid risk or tolerance')
    ncal=args.calibration_n or (5 if args.quick else 100)
    ntest=args.heldout_n or (5 if args.quick else 100)
    basepath=args.base_script.expanduser().resolve();ext=args.extensions_dir.expanduser().resolve();out=args.out.expanduser().resolve()
    cfgpath=ext/'config.json';testpath=ext/'tables'/'test_scenarios_uncertainty_20pct.csv';designpath=ext/'tables'/'design_scenarios_uncertainty_20pct.csv'
    for p in [basepath,cfgpath,testpath,designpath]:
        if not p.exists():raise FileNotFoundError(f'Missing required file {p}')
    extcfg=json.loads(cfgpath.read_text())
    if extcfg.get('baseline_sha256')!=digest(basepath):raise RuntimeError('Baseline SHA mismatch: use exact script that generated extension results')
    base=load(basepath)
    tests=read_scenarios(testpath,base);design=read_scenarios(designpath,base)
    if len(design)!=11:raise ValueError('Expected 11 saved design scenarios')
    if ntest>len(tests) or ncal<1:raise ValueError('Invalid scenario counts')
    calibration=base.scenarios_test(ncal,level=.2,seed=args.calibration_seed)
    a={tuple(p[k] for k in base.UNCERTAIN) for p in calibration}
    b={tuple(p[k] for k in base.UNCERTAIN) for p in tests[:ntest]}
    if a&b:raise RuntimeError('Calibration/test scenario overlap')
    extra=base.scenarios_test(10,level=.2,seed=args.extra_design_seed)
    all_design=design+extra
    if len(all_design)!=21:raise RuntimeError('Design count mismatch')
    config=dict(baseline_sha256=digest(basepath),extensions_config_sha256=digest(cfgpath),
        test_scenarios_sha256=digest(testpath),design_scenarios_sha256=digest(designpath),
        counts=sorted(args.counts),ncal=ncal,ntest=ntest,feedback=6,months=12,
        calibration_seed=args.calibration_seed,extra_design_seed=args.extra_design_seed,
        target_risk=args.target_risk,tolerance=args.tolerance,internal_reference=.024,
        selection='lowest mean burden among empirical calibration risk feasible counts; ties lower solve time',
        note='independent empirical calibration; no probabilistic guarantee')
    out.mkdir(parents=True,exist_ok=True)
    for s in ['checkpoints','tables','figures']:(out/s).mkdir(exist_ok=True)
    cf=out/'config.json'
    if cf.exists() and json.loads(cf.read_text())!=config:raise RuntimeError('Existing output has different configuration; choose new --out')
    if not cf.exists():atomic(cf,config)
    export(pd.DataFrame(calibration).assign(Scenario=range(ncal)),out/'tables'/'calibration_scenarios.csv')
    export(pd.DataFrame(all_design).assign(Scenario=range(21)),out/'tables'/'nested_design_scenarios.csv')
    def run(split,k,i,p):
        cp=out/'checkpoints'/f'{split}_k{k:02d}_s{i:04d}.json'
        if cp.exists():
            if not args.resume:raise RuntimeError(f'Checkpoint exists: {cp}; use --resume')
            return json.loads(cp.read_text())
        # Reuse original extension held-out 11-scenario run without recomputation.
        if split=='heldout' and k==11:
            f=ext/'checkpoints'/f'uncertainty_lev200_p024500_cap024000_m012_fb6_s{i:04d}_Robust_MPC.json'
            if f.exists():
                r=json.loads(f.read_text());r.update(Split=split,Design_scenarios=k,Source='reused_original_extension')
                atomic(cp,r);return r
        r=base.run_policy(f'Robust MPC k={k}',p,all_design[:k],.024,6,12,i,out,False)
        r.update(Split=split,Design_scenarios=k,Source='new_optimization')
        atomic(cp,r);return r
    errors=[];calrows=[]
    for k in sorted(args.counts):
        for i,p in enumerate(calibration):
            try:
                r=run('calibration',k,i,p);calrows.append(r)
                print(f'CAL k={k} {i+1}/{ncal}: peak={r["Maximum_C"]:.9f} burden={r["D_burden"]:.8f}',flush=True)
            except Exception as e:
                errors.append(dict(Split='calibration',Count=k,Scenario=i,Error=str(e),Traceback=traceback.format_exc()))
                print('ERROR',k,i,e,flush=True)
        if calrows:export(pd.DataFrame(calrows),out/'tables'/'calibration_runs_partial.csv')
    if errors:
        export(pd.DataFrame(errors),out/'tables'/'errors.csv')
        raise RuntimeError(f'{len(errors)} calibration jobs failed. Fix and rerun --resume.')
    cal=pd.DataFrame(calrows)
    cal['Violation']=cal.Maximum_C>.024+args.tolerance
    cal['Excess']=np.maximum(cal.Maximum_C-.024,0)
    summ=cal.groupby('Design_scenarios').agg(N=('Scenario','count'),Mean_burden=('D_burden','mean'),
        Risk=('Violation','mean'),Mean_excess=('Excess','mean'),P95_excess=('Excess',lambda x:x.quantile(.95)),
        Mean_solver_seconds=('Total_solve_seconds','mean')).reset_index()
    export(summ,out/'tables'/'calibration_summary.csv')
    feasible=summ[summ.Risk<=args.target_risk+1e-12]
    if feasible.empty:
        atomic(out/'selection.json',dict(status='NO_FEASIBLE_DESIGN',target_risk=args.target_risk,counts=args.counts))
        print('No robust scenario count met calibration risk target; no held-out model selected.')
        return
    chosen=feasible.sort_values(['Mean_burden','Mean_solver_seconds','Design_scenarios']).iloc[0]
    k=int(chosen.Design_scenarios)
    atomic(out/'selection.json',dict(status='SELECTED',count=k,calibration_risk=float(chosen.Risk),
        calibration_mean_burden=float(chosen.Mean_burden),target_risk=args.target_risk))
    print(f'INDEPENDENTLY SELECTED ROBUST DESIGN COUNT = {k}',flush=True)
    held=[]
    for i,p in enumerate(tests[:ntest]):
        try:
            held.append(run('heldout',k,i,p))
            print(f'HELDOUT k={k} {i+1}/{ntest}',flush=True)
        except Exception as e:
            errors.append(dict(Split='heldout',Count=k,Scenario=i,Error=str(e),Traceback=traceback.format_exc()))
    if errors:
        export(pd.DataFrame(errors),out/'tables'/'errors.csv')
        raise RuntimeError('Held-out jobs failed; rerun --resume')
    result=pd.DataFrame(held)
    result['Internal_excess_reference']=np.maximum(result.Maximum_C-.024,0)
    result['Internal_violation_reference']=result.Maximum_C>.024+args.tolerance
    export(result,out/'tables'/'selected_robust_heldout_runs.csv')
    # Reuse the three-controller matched reference file if it exists.
    reference=args.margin_dir/'tables'/'heldout_three_controller_runs.csv'
    if reference.exists():
        ref=pd.read_csv(reference)
        ref=ref[ref.Scenario.isin(result.Scenario)].copy()
        ref=ref[ref.Controller.isin(['Nominal MPC','Calibrated nominal MPC'])]
        if len(ref)==2*ntest and set(ref.Scenario)==set(result.Scenario):
            result2=result.copy();result2.Controller=f'Calibrated robust MPC (k={k})'
            comp=pd.concat([ref,result2],ignore_index=True)
            comp['Internal_excess_reference']=np.maximum(comp.Maximum_C-.024,0)
            comp['Internal_violation_reference']=comp.Maximum_C>.024+args.tolerance
            export(comp,out/'tables'/'matched_three_controller_comparison.csv')
            agg=comp.groupby('Controller').agg(N=('Scenario','count'),Mean_burden=('D_burden','mean'),
                Mean_peak_C=('Maximum_C','mean'),Internal_violation_rate=('Internal_violation_reference','mean'),
                Mean_excess=('Internal_excess_reference','mean'),Mean_solver_seconds=('Total_solve_seconds','mean')).reset_index()
            export(agg,out/'tables'/'matched_three_controller_summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.1))
    ax[0].plot(summ.Design_scenarios,100*summ.Risk,'o-');ax[0].axhline(100*args.target_risk,color='gray',ls='--')
    ax[0].axvline(k,color='black',ls=':');ax[0].set(xlabel='Robust design scenarios',ylabel='Calibration exceedance rate (%)',title='Calibration risk')
    ax[1].plot(summ.Design_scenarios,summ.Mean_burden,'o-');ax[1].axvline(k,color='black',ls=':')
    ax[1].set(xlabel='Robust design scenarios',ylabel='Mean burden (fraction-years)',title='Calibration burden')
    fig.tight_layout()
    for suffix in ['png','pdf']:fig.savefig(out/'figures'/f'robust_scenario_calibration.{suffix}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print('Completed. Outputs:',out)
if __name__=='__main__':main()
