#!/usr/bin/env python3

import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse,json,hashlib,sys,platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import run_mpc_depression_paper as b
import matplotlib.pyplot as plt
NAMES=['Calibrated nominal MPC','Calibrated robust MPC']
LEVELS=[(1,9),(2,33),(4,65)]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False)); t.replace(p)
def read(p): return json.loads(p.read_text())
def params(p):
    d=pd.read_csv(p).set_index('Scenario',verify_integrity=True).sort_index()
    return {int(i):{k:float(r[k]) for k in b.PARAMS} for i,r in d.iterrows()}
def main():
    h=Path(__file__).resolve().parent; ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--extensions-dir',type=Path,default=h/'paper_results_extensions_full'); ap.add_argument('--robust-dir',type=Path,default=h/'paper_results_robust_margin_calibration'); ap.add_argument('--out',type=Path,default=h/'paper_results_numerical_convergence'); ap.add_argument('--n',type=int,default=20); ap.add_argument('--quick',action='store_true'); ap.add_argument('--resume',action='store_true'); a=ap.parse_args()
    n=1 if a.quick else a.n; out=a.out; r=a.robust_dir; e=a.extensions_dir
    if not 1<=n<=100: ap.error('n must be 1–100')
    cfg=read(r/'config.json'); sel=read(r/'selection.json'); test=e/'tables/test_scenarios_uncertainty_20pct.csv'; design=e/'tables/design_scenarios_uncertainty_20pct.csv'; ref=r/'tables/matched_heldout_runs.csv'
    for p,key in [(b.__file__,'base_sha256'),(test,'test_sha256'),(design,'design_sha256')]:
        if sha(p)!=cfg[key]: raise RuntimeError(f'Original input hash mismatch: {p}')
    caps=[sel['nominal_selected_limit'],sel['selected_robust_limit']]
    if sel['status']!='SELECTED' or not np.allclose(caps,[.02385,.02395],rtol=0,atol=1e-12) or cfg['feedback']!=6 or cfg['months']!=12 or cfg['tolerance']!=b.TOL: raise RuntimeError('Unexpected original protocol')
    tests=params(test); saved=params(r/'tables/heldout_scenarios.csv'); designs=list(params(design).values())
    if len(tests)!=100 or len(designs)!=11 or set(tests)!=set(saved): raise RuntimeError('Scenario mismatch')
    for i in tests:
        if not np.allclose(list(tests[i].values()),list(saved[i].values()),rtol=2e-11,atol=1e-13): raise RuntimeError('Scenario values differ')
    ids=sorted(tests)[:n]; old=pd.read_csv(ref); old=old[old.Controller.isin(NAMES)&old.Scenario.isin(ids)].set_index(['Controller','Scenario'],verify_integrity=True)
    if len(old)!=2*n: raise RuntimeError('Missing reference rows')
    config=dict(ids=ids,caps=caps,levels=[list(x) for x in LEVELS],script=sha(__file__),base=sha(b.__file__),test=sha(test),design=sha(design),reference=sha(ref),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform())
    p=out/'config.json'
    if p.exists():
        if not a.resume or read(p)!=config: raise RuntimeError('Use --resume with identical configuration or new --out')
    else: save(p,config)
    b.save_df(pd.DataFrame([dict(Scenario=i,**tests[i]) for i in ids]),out/'tables/scenarios.csv')
    original_predict=b.predict; original_integrate=b.integrate_month; rows=[]; errors=[]
    for sub,points in LEVELS:
        def predict(x,controls,p):
            if sub==1: return original_predict(x,controls,p)
            z=np.empty((len(controls)+1,7)); z[0]=x
            for k,u in enumerate(controls):
                y=z[k].copy()
                for _ in range(sub): y=b.rk4(y,float(u),p,dt=b.DT/sub)
                z[k+1]=y
            return z
        def integrate(x,u,p): return original_integrate(x,u,p,points=points)
        b.predict=predict; b.integrate_month=integrate
        for j,name in enumerate(NAMES):
            for i in ids:
                f=out/'checkpoints'/f'rk{sub}_c{j}_s{i:03d}.json'
                try:
                    if f.exists(): row=read(f)
                    else:
                        row=b.run_policy(name,tests[i],[b.PARAMS] if j==0 else designs,caps[j],6,12,i,out,False)
                        row.update(RK4_substeps=sub,Sampling_points=points); save(f,row)
                    rows.append(row); print(f'RK4={sub} points={points} {name} scenario={i}: burden={row["D_burden"]:.10f} peak={row["Maximum_C"]:.10f}',flush=True)
                except Exception as exc:
                    errors.append(dict(RK4_substeps=sub,Controller=name,Scenario=i,Error=str(exc))); print(errors[-1],flush=True)
        b.save_df(pd.DataFrame(rows),out/'tables/runs_partial.csv')
    b.predict=original_predict; b.integrate_month=original_integrate
    if errors:
        b.save_df(pd.DataFrame(errors),out/'tables/errors.csv'); raise RuntimeError('Incomplete experiment; inspect errors and resume')
    d=pd.DataFrame(rows); b.save_df(d,out/'tables/convergence_runs.csv'); baseline=d[d.RK4_substeps==1].set_index(['Controller','Scenario']).sort_index(); old=old.sort_index()
    checks=pd.DataFrame(dict(Burden_difference=baseline.D_burden-old.D_burden,Peak_difference=baseline.Maximum_C-old.Maximum_C,Classification_changed=baseline.Internal_violation!=old.Internal_violation)).reset_index(); b.save_df(checks,out/'tables/baseline_reproduction.csv')
    s=d.groupby(['RK4_substeps','Sampling_points','Controller']).agg(N=('Scenario','size'),Mean_burden=('D_burden','mean'),Mean_peak_C=('Maximum_C','mean'),Max_peak_C=('Maximum_C','max'),Internal_violations=('Internal_violation','sum'),Physical_violations=('Physical_violation','sum'),Mean_excess=('Internal_exceedance','mean'),Max_excess=('Internal_exceedance','max'),Mean_solver_seconds=('Total_solve_seconds','mean'),Min_predicted_slack=('Min_predicted_slack','min')).reset_index(); b.save_df(s,out/'tables/convergence_summary.csv')
    rng=np.random.default_rng(73129); paired=[]; changes=[]; gaps={}
    def stats(x):
        x=np.asarray(x,float); draws=x[rng.integers(len(x),size=(5000,len(x)))].mean(axis=1)
        return dict(Mean=float(x.mean()),CI_low=float(np.quantile(draws,.025)),CI_high=float(np.quantile(draws,.975)),Max_abs=float(np.max(np.abs(x))),N_changed=int(np.count_nonzero(x)))
    metrics=['D_burden','Maximum_C','Final_D','Effort','Internal_exceedance','Internal_violation','Physical_violation','Total_solve_seconds']
    for sub,points in LEVELS:
        q=d[d.RK4_substeps==sub].set_index(['Controller','Scenario']).sort_index(); nom=q.loc[NAMES[0]]; rob=q.loc[NAMES[1]]; gaps[sub]=rob.D_burden-nom.D_burden
        for m in metrics:
            row=dict(RK4_substeps=sub,Metric=m,N=n,**stats(rob[m]-nom[m]))
            if m=='D_burden': row['Relative_burden_reduction_pct']=-100*gaps[sub].mean()/nom.D_burden.mean()
            paired.append(row)
            if sub!=1:
                for name in NAMES: changes.append(dict(RK4_substeps=sub,Controller=name,Metric=m,N=n,**stats(q.loc[name,m]-baseline.loc[name,m])))
    b.save_df(pd.DataFrame(paired),out/'tables/paired_controller_differences.csv'); b.save_df(pd.DataFrame(changes),out/'tables/refinement_vs_baseline.csv'); b.save_df(pd.DataFrame([dict(Comparison=f'{hi} minus {lo}',N=n,**stats(gaps[hi]-gaps[lo])) for lo,hi in [(1,2),(2,4),(1,4)]]),out/'tables/burden_gap_stability.csv')
    b.plot_style(); fig,ax=plt.subplots(2,2,figsize=(10,7)); x=[1,2,4]
    for name,color in zip(NAMES,['#1b9e77','#9467bd']):
        z=s[s.Controller==name].sort_values('RK4_substeps'); ax[0,0].plot(x,z.Mean_burden,'o-',label=name,color=color); ax[1,0].plot(x,100*z.Internal_violations/n,'o-',color=color); ax[1,1].plot(x,z.Mean_solver_seconds,'o-',color=color)
    g=pd.DataFrame(paired); g=g[g.Metric=='D_burden'].sort_values('RK4_substeps'); y=g.Mean.to_numpy()*1e6; ax[0,1].plot(x,y,'o-'); ax[0,1].vlines(x,g.CI_low*1e6,g.CI_high*1e6); ax[0,1].axhline(0,color='gray',ls='--')
    for i,(axis,label) in enumerate(zip(ax.flat,['Mean burden (fraction-years)','Robust − nominal burden (×10⁻⁶)','Internal exceedances (%)','Mean optimizer time (s)'])):
        axis.set(xlabel='RK4 substeps / month',ylabel=label,xticks=x); axis.text(-.13,1.05,f'({chr(97+i)})',transform=axis.transAxes,fontweight='bold'); axis.grid(alpha=.2)
    ax[0,0].legend(fontsize=8); fig.tight_layout(); (out/'figures').mkdir(exist_ok=True); fig.savefig(out/'figures/numerical_convergence.pdf'); fig.savefig(out/'figures/numerical_convergence.png',dpi=600); plt.close(fig); print(s.to_string(index=False)); print('Completed. Inspect baseline_reproduction.csv before interpretation.')
if __name__=='__main__': main()
