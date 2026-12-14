#!/usr/bin/env python3

from __future__ import annotations
import argparse, json, logging, os, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

PARAMS = dict(Lambda=7.816e-4,beta1=.5665,beta2=.1567,lambda1=.2145,
              lambda2=.7000,psi1=.0045,psi2=.0200,gamma1=.6000,
              gamma2=.9219,sigma=.0100,mu=.0125,omega=.0050)
COMPARTMENTS=['S','B','P','D','M','C','R']
INITIAL_MILLIONS=np.array([40.,2.,1.,3.2,.5,.5,1.])
TOTAL_INITIAL_MILLIONS=float(INITIAL_MILLIONS.sum())
X0=INITIAL_MILLIONS/TOTAL_INITIAL_MILLIONS
D_INDEX,C_INDEX=3,5
DT=1/12
HORIZON=12
W_D,W_U,W_DU=1.,.05,.01
UNCERTAIN=['beta1','beta2','lambda1','lambda2']
SEED_DESIGN=42
SEED_TEST=20261120
INTERNAL=.024
PHYSICAL=.0245
TOL=1e-6
MARGINS=[.024,.02395,.0239,.02385,.0238,.02375]
FEEDBACKS=[1,3,6]
COLORS={'Nominal MPC':'#386cb0','Robust MPC':'#e6550d',
        'Safety-margin MPC (0.02390)':'#31a354',
        'Safety-margin MPC (0.02380)':'#756bb1',
        'No intervention':'#636363'}


def dynamics(t,y,p,u=0.):
    S,B,P,D,M,C,R=y
    N=max(float(np.sum(y)),1e-12)
    u=float(np.clip(u,0,1))
    return np.array([
        p['Lambda']-p['beta1']*B*S/N-p['beta2']*D*S/N-p['mu']*S,
        p['beta1']*B*S/N-p['mu']*B,
        p['beta2']*D*S/N-p['lambda1']*B*P/N-(p['lambda2']+p['mu']+p['psi1'])*P,
        p['lambda1']*B*P/N+p['lambda2']*P+p['omega']*R-(p['psi2']+u+p['mu']+p['sigma'])*D,
        p['psi1']*P-(p['gamma1']+p['mu'])*M,
        (p['psi2']+u)*D-(p['gamma2']+p['mu'])*C,
        p['gamma1']*M+p['gamma2']*C-(p['mu']+p['omega'])*R
    ])


def rk4(x,u,p,dt=DT):
    k1=dynamics(0,x,p,u)
    k2=dynamics(0,x+dt*k1/2,p,u)
    k3=dynamics(0,x+dt*k2/2,p,u)
    k4=dynamics(0,x+dt*k3,p,u)
    return x+dt*(k1+2*k2+2*k3+k4)/6


def predict(x,controls,p):
    out=np.empty((len(controls)+1,7));out[0]=x
    for k,u in enumerate(controls):out[k+1]=rk4(out[k],float(u),p)
    return out


def scenario_cost(states,controls,previous_u):
    """Exact final notebook Step 10D objective: D at pre-step states, normalized;
    W_DU switching penalty is NOT multiplied by DT in the source notebook."""
    controls=np.asarray(controls)
    return float(W_D*DT*np.sum((states[:-1,D_INDEX]/X0[D_INDEX])**2)
                 +W_U*DT*np.sum(controls**2)
                 +W_DU*np.sum(np.diff(np.r_[previous_u,controls])**2))


def solve_mpc(x,previous_u,scenarios,capacity,guess=None):
    if guess is None:guess=np.full(HORIZON,.5)
    guess=np.clip(np.asarray(guess,dtype=float),0,1)
    def cost(u):
        return max(scenario_cost(predict(x,u,p),u,previous_u) for p in scenarios)
    def slack(u):
        return np.concatenate([capacity-predict(x,u,p)[1:,C_INDEX] for p in scenarios])
    tic=time.perf_counter()
    res=minimize(cost,guess,method='SLSQP',bounds=[(0,1)]*HORIZON,
                 constraints=[{'type':'ineq','fun':slack}],
                 options={'maxiter':200,'ftol':1e-8,'disp':False})
    duration=time.perf_counter()-tic
    min_slack=float(np.min(slack(res.x)))
    if not res.success or min_slack < -1e-7:
        raise RuntimeError(f'SLSQP failed: {res.message}; slack={min_slack:.3e}')
    return res,duration,min_slack


def integrate_month(x,u,p,points=9):
    sol=solve_ivp(lambda t,y:dynamics(t,y,p,u),(0,DT),x,method='DOP853',
                  rtol=1e-10,atol=1e-12,dense_output=True)
    if not sol.success:raise RuntimeError(sol.message)
    ts=np.linspace(0,DT,points)
    fine=sol.sol(ts).T
    return fine[-1],fine,ts


def scenarios_design():
    rng=np.random.default_rng(SEED_DESIGN)
    out=[PARAMS.copy()]
    for _ in range(10):
        p=PARAMS.copy()
        for key in UNCERTAIN:p[key]*=rng.uniform(.8,1.2)
        out.append(p)
    return out


def scenarios_test(n,level=.2,seed=SEED_TEST):
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(n):
        p=PARAMS.copy()
        for key in UNCERTAIN:p[key]*=rng.uniform(1-level,1+level)
        out.append(p)
    return out


def save_df(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    df.to_csv(temp,index=False,float_format='%.12g')
    os.replace(temp,path)


def run_policy(name,true_params,design,capacity,feedback,months,scenario_id,
               output_dir,save_trajectory=False):
    x=X0.copy(); states=[x.copy()]; controls=[]; times=[];slacks=[];records=[]
    previous_u=0.;guess=np.full(HORIZON,.5)
    fine_time=[0.];fine_states=[x.copy()]
    for month in range(0,months,feedback):
        res,seconds,min_slack=solve_mpc(x,previous_u,design,capacity,guess)
        times.append(seconds);slacks.append(min_slack)
        n_apply=min(feedback,months-month)
        for j in range(n_apply):
            u=float(res.x[j]);x_next,fine,local_t=integrate_month(x,u,true_params)
            if np.min(fine)<-1e-8:raise RuntimeError('Negative state during integration')
            for k in range(1,len(local_t)):
                fine_time.append((month+j)*DT+local_t[k]);fine_states.append(fine[k].copy())
            records.append(dict(Scenario=scenario_id,Controller=name,Feedback_months=feedback,
                                Month=month+j+1,Applied_u=u,Optimization_time_seconds=seconds if j==0 else 0.,
                                Predicted_min_slack=min_slack if j==0 else np.nan))
            controls.append(u);states.append(x_next.copy());previous_u=u;x=x_next
        guess=np.r_[res.x[n_apply:],np.repeat(res.x[-1],n_apply)]
    states=np.asarray(states);controls=np.asarray(controls)
    fine_states=np.asarray(fine_states);fine_time=np.asarray(fine_time)
    # Fine-time peak checks are evaluated on a dense grid, not a formal continuous maximum.
    # RK4 prediction is distinct from DOP853 truth integration.
    max_c=float(np.max(fine_states[:,C_INDEX]));monthly_max=float(np.max(states[:,C_INDEX]))
    burden=float(np.sum(0.5 * (fine_states[1:, D_INDEX] + fine_states[:-1, D_INDEX]) * np.diff(fine_time)))
    bal=np.array([np.sum(dynamics(0,z,true_params,0))-
                  (true_params['Lambda']-true_params['mu']*sum(z)-true_params['sigma']*z[D_INDEX])
                  for z in fine_states])
    row=dict(Scenario=scenario_id,Controller=name,Feedback_months=feedback,
             Internal_design_capacity=capacity,Months=months,
             Final_D=float(states[-1,D_INDEX]),D_burden=burden,
             Effort=float(DT*np.sum(controls**2)),Maximum_C=max_c,
             Monthly_maximum_C=monthly_max,
             Internal_exceedance=max(0.,max_c-INTERNAL),
             Physical_exceedance=max(0.,max_c-PHYSICAL),
             Internal_violation=int(max_c>INTERNAL+TOL),
             Physical_violation=int(max_c>PHYSICAL+TOL),
             Min_state=float(np.min(fine_states)),
             Max_population_balance_residual=float(np.max(np.abs(bal))),
             Total_solve_seconds=float(sum(times)),Number_optimizations=len(times),
             Min_predicted_slack=float(min(slacks)))
    if save_trajectory:
        traj=pd.DataFrame(fine_states,columns=COMPARTMENTS)
        traj.insert(0,'Time_years',fine_time)
        safe_name=name.replace(' ','_').replace('(','').replace(')','').replace('.','p')
        stem=f'{safe_name}_fb{feedback}_scenario{scenario_id}'
        save_df(traj,output_dir/'trajectories'/f'{stem}.csv')
        save_df(pd.DataFrame(records),output_dir/'controls'/f'{stem}.csv')
    return row


def run_no_control(months,out):
    sol=solve_ivp(lambda t,y:dynamics(t,y,PARAMS,0),(0,months*DT),X0,
                  method='DOP853',rtol=1e-10,atol=1e-12,
                  t_eval=np.linspace(0,months*DT,months*30+1))
    if not sol.success:raise RuntimeError(sol.message)
    df=pd.DataFrame(sol.y.T,columns=COMPARTMENTS);df.insert(0,'Time_years',sol.t)
    save_df(df,out/'tables'/'no_control_trajectory.csv')
    return df


def paired_bootstrap(df,metrics,n_boot=2000):
    rng=np.random.default_rng(90531); rows=[]
    for fb in sorted(df.Feedback_months.unique()):
        group=df[df.Feedback_months==fb]
        for competitor in sorted(set(group.Controller)-{'Robust MPC'}):
            p=group[group.Controller.isin(['Robust MPC',competitor])].pivot(
                index='Scenario',columns='Controller',values=metrics)
            if len(p)==0:continue
            p=p.dropna()
            for metric in metrics:
                dif=(p[(metric,'Robust MPC')]-p[(metric,competitor)]).to_numpy()
                draws=np.mean(dif[rng.integers(0,len(dif),(n_boot,len(dif)))],axis=1)
                rows.append(dict(Feedback_months=fb,Comparator=competitor,Metric=metric,
                                 N=len(dif),Mean_robust_minus_comparator=float(dif.mean()),
                                 CI_low=float(np.quantile(draws,.025)),CI_high=float(np.quantile(draws,.975))))
    return pd.DataFrame(rows)


def plot_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,
       'axes.titlesize':11,'axes.titleweight':'semibold','axes.spines.top':False,
       'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
       'savefig.dpi':300,'figure.dpi':120})


def export(fig,folder,stem):
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f'{stem}.pdf',bbox_inches='tight')
    fig.savefig(folder/f'{stem}.png',bbox_inches='tight',dpi=300)
    plt.close(fig)


def panel(ax,label):ax.text(-.12,1.07,label,transform=ax.transAxes,fontweight='bold',fontsize=13)


def make_figures(out):
    plot_style();fdir=out/'figures';tdir=out/'tables'
    data=pd.read_csv(tdir/'closed_loop_all.csv')
    base=pd.read_csv(tdir/'no_control_trajectory.csv')
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    for i,comp in enumerate(['D','C']):
        axs[i].plot(base.Time_years,base[comp],label='No intervention',color='#666666',lw=2)
        axs[i].set_xlabel('Time (years)');axs[i].set_ylabel(f'{comp} (fraction of initial population)')
        axs[i].grid(alpha=.2);panel(axs[i],f'({chr(97+i)})')
    axs[0].set_title('Uncontrolled secondary depression')
    axs[1].set_title('Uncontrolled pharmacological occupancy')
    fig.tight_layout();export(fig,fdir,'figure_1_uncontrolled_model')
    subset=data[(data.Months==12)&(data.Controller.isin(['Nominal MPC','Robust MPC']))]
    if len(subset):
        fig,axs=plt.subplots(2,2,figsize=(11,8))
        for fb in FEEDBACKS:
            z=subset[subset.Feedback_months==fb]
            for controller in ['Nominal MPC','Robust MPC']:
                g=z[z.Controller==controller]
                if g.empty:continue
                ls='-' if controller=='Nominal MPC' else '--'
                axs[0,0].plot([fb],[g.D_burden.mean()],marker='o',linestyle='none',
                              color=COLORS[controller],label=controller if fb==1 else None)
                axs[0,1].plot([fb],[g.Maximum_C.mean()],marker='o',linestyle='none',
                              color=COLORS[controller],label=controller if fb==1 else None)
        for controller in ['Nominal MPC','Robust MPC']:
            g=subset[subset.Controller==controller].groupby('Feedback_months').agg(
                burden=('D_burden','mean'),occupancy=('Maximum_C','mean'),
                violations=('Internal_violation','mean'),seconds=('Total_solve_seconds','mean'))
            axs[0,0].plot(g.index,g.burden,color=COLORS[controller],lw=1.7)
            axs[0,1].plot(g.index,g.occupancy,color=COLORS[controller],lw=1.7)
            axs[1,0].plot(g.index,100*g.violations,marker='o',color=COLORS[controller],lw=1.7)
            axs[1,1].plot(g.index,g.seconds,marker='o',color=COLORS[controller],lw=1.7)
        axs[0,1].axhline(INTERNAL,color='gray',ls=':',label='Common internal limit')
        axs[0,1].axhline(PHYSICAL,color='black',ls='--',label='Physical limit')
        for a,l,title in zip(axs.flat,['Mean burden (fraction-years)','Mean fine-grid peak C',
                     'Internal violation rate (%)','Total optimization time (s)'],
                     ['Depression burden','Treatment occupancy','Internal-limit exceedance','Computational cost']):
            a.set_xlabel('Feedback interval (months)');a.set_ylabel(l);a.set_title(title)
            a.grid(alpha=.2)
        for i,a in enumerate(axs.flat):panel(a,f'({chr(97+i)})')
        axs[0,0].legend(fontsize=9);axs[0,1].legend(fontsize=8)
        fig.tight_layout();export(fig,fdir,'figure_2_closed_loop_feedback')
    pareto=data[(data.Feedback_months==6)&(data.Months==12)]
    if len(pareto):
        summary=pareto.groupby('Controller').agg(burden=('D_burden','mean'),
                    viol=('Internal_violation','mean'),peak=('Maximum_C','mean'),
                    seconds=('Total_solve_seconds','mean')).reset_index()
        fig,axs=plt.subplots(1,2,figsize=(11,4.5))
        for _,r in summary.iterrows():
            name=r.Controller
            color=COLORS.get(name,'#555555')
            axs[0].scatter(r.burden,100*r.viol,s=65,color=color)
            axs[1].scatter(r.burden,r.peak,s=65,color=color)
            axs[0].annotate(name.replace('Safety-margin MPC','Margin'),(r.burden,100*r.viol),
                            xytext=(5,5),textcoords='offset points',fontsize=7)
            axs[1].annotate(name.replace('Safety-margin MPC','Margin'),(r.burden,r.peak),
                            xytext=(5,5),textcoords='offset points',fontsize=7)
        axs[1].axhline(INTERNAL,color='gray',ls=':',label='Internal limit')
        axs[1].axhline(PHYSICAL,color='black',ls='--',label='Physical limit')
        axs[0].set_ylabel('Internal-limit violation rate (%)')
        axs[1].set_ylabel('Mean fine-grid peak occupancy')
        for i,a in enumerate(axs):
            a.set_xlabel('Mean depression burden (fraction-years)')
            a.grid(alpha=.2);panel(a,f'({chr(97+i)})')
        axs[1].legend(fontsize=8);fig.tight_layout()
        export(fig,fdir,'figure_3_safety_performance_pareto')
    if (tdir/'open_loop_out_of_sample.csv').exists():
        o=pd.read_csv(tdir/'open_loop_out_of_sample.csv')
        fig,axs=plt.subplots(1,2,figsize=(11,4.3))
        for name,g in o.groupby('Controller'):
            axs[0].hist(g.Objective,bins=25,alpha=.5,label=name)
            axs[1].hist(g.Maximum_C,bins=25,alpha=.5,label=name)
        axs[1].axvline(INTERNAL,color='gray',ls=':');axs[1].axvline(PHYSICAL,color='black',ls='--')
        for i,a in enumerate(axs):
            a.set_xlabel('Objective' if i==0 else 'Maximum occupancy')
            a.set_ylabel('Scenario count');a.grid(alpha=.2);panel(a,f'({chr(97+i)})')
        axs[0].legend();fig.tight_layout();export(fig,fdir,'supp_figure_1_open_loop')
    # Example trajectory panels: scenario 0, six-month feedback, all saved controllers
    paths=sorted((out/'trajectories').glob('*_fb6_scenario0.csv'))
    if paths:
        fig,axs=plt.subplots(1,2,figsize=(11,4.3))
        for path in paths:
            tr=pd.read_csv(path);label=path.stem.replace('_fb6_scenario0','').replace('_',' ')
            axs[0].plot(tr.Time_years,tr.D,label=label,lw=1.7)
            axs[1].plot(tr.Time_years,tr.C,label=label,lw=1.7)
        axs[1].axhline(INTERNAL,color='gray',ls=':',label='Internal limit')
        axs[1].axhline(PHYSICAL,color='black',ls='--',label='Physical limit')
        for i,a in enumerate(axs):
            a.set_xlabel('Time (years)');a.set_ylabel('Secondary depression' if i==0 else 'Treatment occupancy')
            a.grid(alpha=.2);panel(a,f'({chr(97+i)})')
        axs[1].legend(fontsize=7,loc='best');fig.tight_layout()
        export(fig,fdir,'supp_figure_2_example_fine_time_trajectories')


def run_open_loop(out,design,test):
    logging.info('Open-loop comparison: %d independent scenarios',len(test))
    solutions={}
    for name,scenario_set in [('Nominal MPC',[PARAMS]),('Robust MPC',design)]:
        res,seconds,slack=solve_mpc(X0,0,scenario_set,INTERNAL)
        solutions[name]=res.x.copy()
        save_df(pd.DataFrame({'Month':np.arange(1,HORIZON+1),'Control':res.x}),
                out/'tables'/f'open_loop_controls_{name.replace(" ","_")}.csv')
    rows=[]
    for i,p in enumerate(test):
        for name,u in solutions.items():
            states=predict(X0,u,p)
            peak=float(states[:,C_INDEX].max())
            rows.append(dict(Scenario=i,Controller=name,Objective=scenario_cost(states,u,0),
                             Maximum_C=peak,Final_D=float(states[-1,D_INDEX]),
                             Internal_exceedance=max(0,peak-INTERNAL),
                             Physical_exceedance=max(0,peak-PHYSICAL)))
    save_df(pd.DataFrame(rows),out/'tables'/'open_loop_out_of_sample.csv')


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--quick',action='store_true',help='2 test scenarios; validation smoke test')
    mode.add_argument('--full',action='store_true',help='100 test scenarios; long run')
    mode.add_argument('--figures-only',action='store_true')
    parser.add_argument('--resume',action='store_true',help='skip completed per-scenario jobs')
    parser.add_argument('--out',default='/home/spaylakh/MPC_Depression/paper_results')
    parser.add_argument('--n-test',type=int,default=None)
    parser.add_argument('--months',type=int,default=12,help='Closed-loop evaluation months (default 12)')
    parser.add_argument('--open-loop-test',type=int,default=None)
    args=parser.parse_args()
    out=Path(args.out).expanduser();out.mkdir(parents=True,exist_ok=True)
    for folder in ['tables','figures','trajectories','controls','checkpoints','logs']:
        (out/folder).mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(),logging.FileHandler(out/'logs'/'run.log')])
    if args.figures_only:
        make_figures(out);logging.info('Figures regenerated');return
    n=args.n_test if args.n_test is not None else (2 if args.quick else 100 if args.full else 10)
    n_open=args.open_loop_test if args.open_loop_test is not None else (20 if args.quick else 200)
    if args.months<1:raise ValueError('months must be positive')
    config=dict(n_test=n,n_open_loop=n_open,months=args.months,design_seed=SEED_DESIGN,
        test_seed=SEED_TEST,uncertainty_level=.2,design_scenarios=11,
        internal_capacity=INTERNAL,physical_capacity=PHYSICAL,
        margins=MARGINS,feedback_intervals=FEEDBACKS,
        model_source='MPCdepression.ipynb',
        objective='Step 10D overwritten robust_scenario_cost; normalized D squared; W_DU not multiplied by DT',
        burden='manual trapezoidal integration of D over fine-time DOP853 trajectory (NumPy-version compatible)',
        states='fractions of initial 48.2 million population',
        fine_time_points_per_month=9,
        physical_capacity_note='capacity thresholds are normalized fractions, NOT millions',
        limitations='scenario-sampled robust optimization; no formal invariant-set proof')
    config_path=out/'config.json'
    if args.resume and config_path.exists():
        old=json.loads(config_path.read_text())
        if old!=config:raise RuntimeError('Existing run config differs; use a fresh --out directory')
    else:
        config_path.write_text(json.dumps(config,indent=2))
    design=scenarios_design();test=scenarios_test(n)
    save_df(pd.DataFrame(design).assign(Scenario=['Nominal']+[f'Design_{i}' for i in range(1,len(design))]),
            out/'tables'/'design_scenarios.csv')
    save_df(pd.DataFrame(test).assign(Scenario=np.arange(n)),out/'tables'/'independent_test_scenarios.csv')
    save_df(pd.DataFrame(list(PARAMS.items()),columns=['Parameter','Value']),out/'tables'/'model_parameters.csv')
    save_df(pd.DataFrame({'Compartment':COMPARTMENTS,'Initial_millions':INITIAL_MILLIONS,
                         'Initial_fraction':X0}),out/'tables'/'initial_conditions.csv')
    run_no_control(args.months,out)
    if not args.resume or not (out/'tables'/'open_loop_out_of_sample.csv').exists():
        run_open_loop(out,design,scenarios_test(n_open))
    policies=[('Nominal MPC',[PARAMS],INTERNAL),('Robust MPC',design,INTERNAL)]
    policies += [(f'Safety-margin MPC ({margin:.5f})',[PARAMS],margin) for margin in MARGINS if margin<INTERNAL]
    errors=[]
    total=n*len(FEEDBACKS)*len(policies)
    logging.info('Starting %d closed-loop runs, %d scenarios x %d feedback x %d controllers',
                 total,n,len(FEEDBACKS),len(policies))
    for i,p in enumerate(test):
        for fb in FEEDBACKS:
            for name,scenario_set,capacity in policies:
                stem=f's{i:04d}_fb{fb}_{name.replace(" ","_").replace("(","").replace(")","").replace(".","p")}'
                cp=out/'checkpoints'/f'{stem}.json'
                if args.resume and cp.exists():continue
                try:
                    row=run_policy(name,p,scenario_set,capacity,fb,args.months,i,out,
                                   save_trajectory=(i==0))
                    tmp=cp.with_suffix('.tmp');tmp.write_text(json.dumps(row));os.replace(tmp,cp)
                    logging.info('OK scenario=%d feedback=%d controller=%s burden=%.7f peakC=%.7f',
                                 i,fb,name,row['D_burden'],row['Maximum_C'])
                except Exception as exc:
                    logging.error('FAIL %s: %s',stem,exc)
                    errors.append(dict(Job=stem,Error=str(exc),Traceback=traceback.format_exc()))
        # Checkpoint-aggregated CSV after every scenario, survives disconnection
        rows=[json.loads(f.read_text()) for f in sorted((out/'checkpoints').glob('*.json'))]
        save_df(pd.DataFrame(rows),out/'tables'/'closed_loop_all.csv')
        if errors:save_df(pd.DataFrame(errors),out/'tables'/'failed_jobs.csv')
    data=pd.read_csv(out/'tables'/'closed_loop_all.csv')
    data['Physical_margin']=PHYSICAL-data['Maximum_C']
    data['Internal_margin']=INTERNAL-data['Maximum_C']
    summary=data.groupby(['Feedback_months','Controller'],as_index=False).agg(
        N=('Scenario','count'),Mean_D_burden=('D_burden','mean'),
        Mean_final_D=('Final_D','mean'),Mean_effort=('Effort','mean'),
        Mean_peak_C=('Maximum_C','mean'),Maximum_peak_C=('Maximum_C','max'),
        Minimum_physical_margin=('Physical_margin','min'),
        Internal_violation_rate=('Internal_violation','mean'),
        Physical_violation_rate=('Physical_violation','mean'),
        Maximum_internal_exceedance=('Internal_exceedance','max'),
        Maximum_physical_exceedance=('Physical_exceedance','max'),
        Mean_solve_seconds=('Total_solve_seconds','mean'),
        Maximum_balance_residual=('Max_population_balance_residual','max'),
        Minimum_state=('Min_state','min'))
    for col in ['Internal_violation_rate','Physical_violation_rate']:summary[col]*=100
    save_df(summary,out/'tables'/'table_1_controller_comparison.csv')
    if data.groupby(['Scenario','Feedback_months','Controller']).size().max()!=1:
        logging.warning('Duplicate scenario/controller records found')
    boot=paired_bootstrap(data,['D_burden','Maximum_C','Internal_violation','Physical_violation'])
    save_df(boot,out/'tables'/'table_2_paired_bootstrap_ci.csv')
    six=data[data.Feedback_months==6]
    pareto=six.groupby('Controller',as_index=False).agg(
        N=('Scenario','count'),Mean_burden=('D_burden','mean'),
        Mean_effort=('Effort','mean'),Mean_peak_C=('Maximum_C','mean'),
        Internal_violation_rate=('Internal_violation','mean'),
        Physical_violation_rate=('Physical_violation','mean'),
        Mean_solve_seconds=('Total_solve_seconds','mean'))
    pareto['Internal_violation_rate']*=100;pareto['Physical_violation_rate']*=100
    save_df(pareto,out/'tables'/'table_3_six_month_pareto.csv')
    make_figures(out)
    if errors:logging.warning('%d failed jobs; see tables/failed_jobs.csv',len(errors))
    else:logging.info('All %d closed-loop jobs finished; results saved in %s',total,out)

if __name__=='__main__':main()
