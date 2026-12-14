#!/usr/bin/env python3

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FormatStrFormatter

ORDER=['Nominal MPC','Robust MPC','Calibrated nominal MPC','Calibrated robust MPC']
COLORS=dict(zip(ORDER,['#377eb8','#d95f02','#1b9e77','#9467bd']))
MARKERS=dict(zip(ORDER,['o','s','^','D']))
REF=.024
TOL=1e-6

def check(condition,message):
    if not condition: raise ValueError(message)

def save(fig,axes,out,name):
    for i,a in enumerate(axes):
        a.text(-.12,1.05,f'({chr(97+i)})',transform=a.transAxes,fontweight='bold')
        a.grid(alpha=.18); a.set_axisbelow(True)
    fig.tight_layout(pad=1.5)
    for ext in ('png','pdf'):
        p=out/f'{name}.{ext}'; fig.savefig(p,dpi=600,bbox_inches='tight'); print('Saved',p)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,default=None)
    args=p.parse_args(); root=args.root
    nominal=root/'paper_results_calibrated_margin'/'tables'
    robust=root/'paper_results_robust_margin_calibration'/'tables'
    out=args.out or root/'paper_figures_updated'; out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(robust/'matched_heldout_runs.csv')
    check(set(df.Controller)==set(ORDER),'Expected all four controllers')
    check(not df.duplicated(['Controller','Scenario']).any(),'Duplicate scenario/controller')
    check(len(df)==400 and all(set(g.Scenario)==set(range(100)) for _,g in df.groupby('Controller')),'Expected 100 matched scenarios per controller')
    check(np.isfinite(df[['Maximum_C','D_burden']]).all().all(),'Nonfinite held-out results')
    check((df.Feedback_months==6).all() and (df.Months==12).all(),'Unexpected feedback or horizon')
    old=pd.read_csv(nominal/'heldout_three_controller_runs.csv')
    cols=['Controller','Scenario','Maximum_C','D_burden']
    a=old[cols].sort_values(cols[:2]).reset_index(drop=True)
    b=df[df.Controller.isin(ORDER[:3])][cols].sort_values(cols[:2]).reset_index(drop=True)
    check(a[cols[:2]].equals(b[cols[:2]]) and np.allclose(a[cols[2:]],b[cols[2:]],rtol=1e-10,atol=1e-12),'Original three-controller results do not match')
    df['Excess']=np.maximum(df.Maximum_C-REF,0); df['Hit']=df.Excess>TOL
    summary=df.groupby('Controller').agg(N=('Scenario','size'),Mean_burden=('D_burden','mean'),Exceedances=('Hit','sum'),Risk=('Hit','mean'),P95_excess=('Excess',lambda x:x.quantile(.95)),Max_excess=('Excess','max')).loc[ORDER]
    summary.to_csv(out/'figure_controller_summary.csv'); print(summary.to_string())
    cal=pd.read_csv(nominal/'all_margin_summary.csv'); cal=cal[(cal.Split=='calibration')&cal.Controller.str.startswith('Nominal margin')].sort_values('Planning_capacity')
    chosen=json.loads((nominal/'selected_margin.json').read_text())
    check(len(cal)==12 and (cal.N==100).all(),'Expected 12 nominal calibration limits with 100 scenarios each')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,3,figsize=(14,4.5))
    ax[0].plot(cal.Planning_capacity,100*cal.Internal_violation_rate,'o-',color=COLORS[ORDER[0]])
    ax[0].axhline(100*chosen['allowed_risk'],color='#666666',ls='--',label='Calibration risk target')
    ax[0].axvline(chosen['margin'],color=COLORS[ORDER[2]],ls=':',label='Selected limit')
    ax[0].set(xlabel='Nominal planning capacity',ylabel='Internal exceedance rate (%)',title='Calibration safety'); ax[0].legend(fontsize=8)
    ax[1].plot(cal.Planning_capacity,cal.Mean_burden,'o-',color=COLORS[ORDER[0]])
    ax[1].axvline(chosen['margin'],color=COLORS[ORDER[2]],ls=':')
    ax[1].set(xlabel='Nominal planning capacity',ylabel='Mean depression burden',title='Calibration performance')
    for a in ax[:2]: a.xaxis.set_major_formatter(FormatStrFormatter('%.5f'))
    # Dot plot instead of truncated bars: makes small differences visible without implying a zero baseline.
    ax[2].scatter(range(4),summary.Mean_burden,c=[COLORS[n] for n in ORDER],s=65,zorder=3)
    for i,v in enumerate(summary.Mean_burden): ax[2].annotate(f'{v:.6f}',(i,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    ax[2].set_xticks(range(4),['Nominal','Robust','Calibrated\nnominal','Calibrated\nrobust']); ax[2].set(xlim=(-.55,3.55),ylabel='Mean depression burden',title='Independent held-out test'); ax[2].margins(y=.25)
    ax[2].yaxis.set_major_formatter(FormatStrFormatter('%.5f'))
    save(fig,ax,out,'Figure_3_updated')
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    xmax=df.Excess.max()*1.04
    for name in ORDER:
        g=df[df.Controller==name]; x=np.sort(g.Excess.to_numpy()); y=np.arange(1,len(x)+1)/len(x)
        ax[0].step(np.r_[0,x,xmax],np.r_[0,y,1],where='post',label=name,color=COLORS[name],lw=1.8,ls='--' if name==ORDER[3] else '-')
        ax[1].scatter(g.D_burden,1e6*g.Excess,s=23,alpha=.65,label=name,color=COLORS[name],marker=MARKERS[name])
    ax[0].set(xlabel='Maximum positive occupancy exceedance above 0.024',ylabel='Empirical cumulative fraction',title='Distribution of exceedance severity'); ax[0].ticklabel_format(axis='x',style='sci',scilimits=(0,0)); ax[0].set_xlim(-xmax*.015,xmax)
    ax[1].set(xlabel='Cumulative depression burden (fraction-years)',ylabel='Peak exceedance (per million initial population)',title='Scenario-level burden vs exceedance')
    for a in ax:a.legend(fontsize=8)
    save(fig,ax,out,'Figure_4_updated')
    sweep=pd.read_csv(nominal/'margin_sweep_runs.csv'); sweep=sweep[(sweep.Split=='heldout')&sweep.Controller.str.startswith('Nominal margin')].copy()
    check(len(sweep)==1200 and not sweep.duplicated(['Planning_capacity','Scenario']).any() and all(set(g.Scenario)==set(range(100)) for _,g in sweep.groupby('Planning_capacity')),'Incomplete nominal held-out sweep')
    sweep['Excess']=np.maximum(sweep.Maximum_C-REF,0); sweep['Hit']=sweep.Excess>TOL
    frontier=sweep.groupby('Planning_capacity').agg(Mean_burden=('D_burden','mean'),Risk=('Hit','mean'),P95_excess=('Excess',lambda x:x.quantile(.95))).reset_index().sort_values('Planning_capacity')
    frontier.to_csv(out/'nominal_margin_frontier_posthoc.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    for a,metric,scale,xlabel,title in zip(ax,['Risk','P95_excess'],[100,1e6],['Internal exceedance frequency (%)','95th percentile peak excess (per million)'],['Burden vs frequency','Burden vs severity']):
        a.plot(scale*frontier[metric],frontier.Mean_burden,'o-',ms=4,color=COLORS[ORDER[0]],label='Nominal margin sweep')
        for _,r in frontier.iterrows(): a.annotate(f'{r.Planning_capacity:.6f}',(scale*r[metric],r.Mean_burden),fontsize=7,xytext=(5,3),textcoords='offset points')
        for name in ORDER:
            r=summary.loc[name]; a.scatter(scale*r[metric],r.Mean_burden,s=65,label=name,color=COLORS[name],marker=MARKERS[name],zorder=4)
        a.set(xlabel=xlabel,ylabel='Mean burden (fraction-years)',title=title); a.legend(fontsize=7,loc='upper right'); a.margins(x=.08,y=.1)
    save(fig,ax,out,'Figure_5_updated')
    print('Finished. No MPC simulations were run.')

if __name__=='__main__': main()
