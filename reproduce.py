#!/usr/bin/env python3
"""Reconstruct the paper's reported summaries and six figures from saved raw CSVs.
No statistical estimation or resimulation is performed here.
"""
from pathlib import Path
import argparse
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
NS = [150, 200, 300, 400]
PS = [50, 100, 200]
SC = ['S1', 'S2', 'S3']
CS = [0, 2, 3, 4, 5, 6, 7, 8]
ALT = CS[1:]
RHO = [0., .35, .60]


def read_files(files):
    files = sorted(files)
    if not files:
        raise FileNotFoundError('No input CSVs found')
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def check_grid(d, keys, expected, reps, repeat):
    actual = d.groupby(keys, dropna=False).size().to_dict()
    expected = set(expected)
    if set(actual) != expected or any(v != reps for v in actual.values()):
        raise ValueError(f'Unexpected grid or replication counts: {keys}')
    if d.duplicated(keys + [repeat]).any():
        raise ValueError(f'Duplicate replication keys: {keys}')
    if repeat == 'rep_index' and not d.groupby(keys)[repeat].agg(lambda s: set(s) == set(range(reps))).all():
        raise ValueError(f'Unexpected replication indices: {keys}')


def summarize(d, keys):
    out = d.groupby(keys, as_index=False).agg(reps=('reject','size'), rejection=('reject','mean'), mean_abs_tau_error=('abs_tau_error','mean'))
    out['mcse'] = np.sqrt(out.rejection*(1-out.rejection)/out.reps)
    return out


def semiraw(root, grid):
    d = read_files((root/grid).rglob('*_raw.csv'))
    if not (d.failed.eq(0).all() and d.Bboot.eq(500).all() and d.R.eq(5).all()):
        raise ValueError(f'Unexpected failed fits or calibration settings: {grid}')
    if not d.reject.isin([0,1]).all():
        raise ValueError(f'Invalid rejection indicator: {grid}')
    if grid != 'runtime_study':
        if d.loc[d.C_delta.gt(0), ['khat','k0']].isna().any().any():
            raise ValueError('Missing alternative location estimate')
        # Mean absolute error over ALL alternative replications, not conditional on rejection.
        d['abs_tau_error'] = np.where(d.C_delta.gt(0), (d.khat-d.k0).abs()/d.n, np.nan)
    return d


def style():
    plt.rcParams.update({'font.family':'serif','font.size':9,'mathtext.fontset':'cm','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':120})


def curves(ax, d, group, order, metric, labels=None, rejection=False):
    signals = CS if rejection else ALT
    for i, value in enumerate(order):
        g = d[d[group].eq(value)].set_index('C_delta').reindex(signals)
        if g[metric].isna().any():
            raise ValueError(f'Missing plot data for {group}={value}, {metric}')
        ax.plot(signals,g[metric],marker=['o','s','^','D'][i%4],markersize=3,linewidth=1.1,label=(labels or {}).get(value,str(value)))
    ax.set_xticks(signals)
    ax.set_xlabel(r'$C_\delta$')
    if rejection:
        ax.axhline(.05,linestyle='--',color='0.5',linewidth=.8); ax.set_ylim(0,1.04)
    else:
        ax.set_ylim(bottom=0)


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(out/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=ROOT/'archived_results')
    ap.add_argument('--out',type=Path,default=ROOT/'reproduced')
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    root=a.input/'semiparametric'; style()
    raw=semiraw(root,'np_grid'); extras=raw[~raw.C_delta.isin(CS)]; raw=raw[raw.C_delta.isin(CS)].copy()
    check_grid(raw,['n','p','scenario','C_delta'],itertools.product(NS,PS,SC,CS),500,'rep_index')
    assert raw.tau0.eq(.5).all()
    main=summarize(raw,['n','p','scenario','tau0','C_delta']); main.to_csv(a.out/'semiparametric_rejection.csv',index=False)
    loc=semiraw(root,'location_grid'); check_grid(loc,['scenario','tau0','C_delta'],itertools.product(SC,[.25,.75],ALT),500,'rep_index')
    assert loc.n.eq(200).all() and loc.p.eq(100).all()
    loc=summarize(loc,['n','p','scenario','tau0','C_delta']); mid=main.query('n == 200 and p == 100'); loc=pd.concat([loc,mid[mid.C_delta.gt(0)]],ignore_index=True)
    loc.to_csv(a.out/'location_by_tau.csv',index=False)
    main.query('p == 100 and C_delta > 0').to_csv(a.out/'location_by_n.csv',index=False)
    null=mid[mid.C_delta.eq(0)].copy(); table=pd.concat([loc]+[null.assign(tau0=t) for t in [.25,.5,.75]],ignore_index=True)
    table=table.pivot(index=['tau0','scenario'],columns='C_delta',values='rejection').reindex(columns=CS)
    table.to_csv(a.out/'location_rejection_table.csv',float_format='%.3f')
    fig,ax=plt.subplots(3,4,figsize=(10,6.5),sharey=True)
    for i,p in enumerate(PS):
        for j,n in enumerate(NS):
            x=ax[i,j]; curves(x,main[(main.n==n)&(main.p==p)],'scenario',SC,'rejection',rejection=True);x.set_title(f'n = {n}, p = {p}')
            if j==0:x.set_ylabel('Rejection probability')
    ax[0,0].legend(fontsize=7);save(fig,a.out,'semiparametric_rejection')
    fig,ax=plt.subplots(2,3,figsize=(9,5))
    for j,s in enumerate(SC):
        curves(ax[0,j],main[(main.p==100)&(main.scenario==s)],'n',NS,'mean_abs_tau_error');ax[0,j].set_title(s)
        curves(ax[1,j],loc[loc.scenario==s],'tau0',[.25,.5,.75],'mean_abs_tau_error')
    for x in ax[:,0]: x.set_ylabel('Mean absolute error');x.legend(fontsize=7)
    save(fig,a.out,'localization_performance')
    error=semiraw(root,'error_grid').rename(columns={'error_design':'error_family'}); check_grid(error,['error_family','C_delta'],itertools.product(['normal','t3','contaminated_normal'],CS),500,'rep_index')
    dep=semiraw(root,'dependence_grid'); check_grid(dep,['rho_x','C_delta'],itertools.product([0.,.6],CS),500,'rep_index')
    base=mid[mid.scenario.eq('S2')]
    es=pd.concat([summarize(error,['error_family','C_delta']),base.assign(error_family='t5')],ignore_index=True)
    ds=pd.concat([summarize(dep,['rho_x','C_delta']),base.assign(rho_x=.35)],ignore_index=True)
    es[['error_family','C_delta','reps','rejection','mcse']].to_csv(a.out/'error_rejection.csv',index=False)
    ds[['rho_x','C_delta','reps','rejection','mcse']].to_csv(a.out/'dependence_rejection.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(8,3.4));curves(ax[0],es,'error_family',['normal','t5','t3','contaminated_normal'],'rejection',{'normal':'Normal','t5':r'$t_5$','t3':r'$t_3$','contaminated_normal':'Contaminated normal'},True);curves(ax[1],ds,'rho_x',RHO,'rejection',rejection=True)
    ax[0].set_ylabel('Rejection probability');ax[0].set_title('Error distribution');ax[1].set_title('Temporal dependence')
    for x in ax:x.legend(fontsize=7)
    save(fig,a.out,'error_dependence_rejection')
    # Paired linear comparisons: merge/check the same DGP id and seed across methods.
    comp=read_files([a.input/m/f'n{n}'/'results.csv' for m in ['horvath','liu'] for n in [200,300]])
    methods=['Proposed','JBES2024','Liu2026_BootstrapII']; labels={'Proposed':'Proposed','JBES2024':'Horváth et al. (2024)','Liu2026_BootstrapII':'Liu et al. (2026)'}
    check_grid(comp,['method','n','rho_x','C_delta'],itertools.product(methods,[200,300],RHO,CS),500,'id')
    assert comp.status.eq('ok').all() and comp.p.eq(100).all() and comp.reject.isin([0,1]).all()
    assert comp.loc[comp.C_delta.gt(0),['k0','khat']].notna().all().all()
    paired=comp.groupby('id').agg(methods=('method','nunique'),seeds=('seed','nunique'),k0s=('k0','nunique'),rows=('method','size'))
    assert len(paired)==24000 and paired.methods.eq(3).all() and paired.seeds.eq(1).all() and paired.k0s.eq(1).all() and paired.rows.eq(3).all()
    comp['abs_tau_error']=np.where(comp.C_delta.gt(0),(comp.khat-comp.k0).abs()/comp.n,np.nan)
    cmp=summarize(comp,['method','n','p','rho_x','C_delta']);cmp.to_csv(a.out/'linear_comparison.csv',index=False)
    for metric,filename,rejection in [('rejection','linear_rejection_size_power',True),('mean_abs_tau_error','linear_mean_localization',False)]:
        fig,ax=plt.subplots(2,3,figsize=(9,5),sharey=True)
        for i,n in enumerate([200,300]):
            for j,rho in enumerate(RHO):
                x=ax[i,j];curves(x,cmp[(cmp.n==n)&(cmp.rho_x==rho)],'method',methods,metric,labels,rejection);x.set_title(f'n = {n}, ρ = {rho:.2f}')
                if j==0:x.set_ylabel('Rejection probability' if rejection else 'Mean absolute error')
        ax[0,0].legend(fontsize=6);save(fig,a.out,filename)
    runtime=semiraw(root,'runtime_study');check_grid(runtime,['n','p'],itertools.product(NS,PS),30,'rep_index')
    assert runtime.scenario.eq('S2').all() and runtime.C_delta.eq(5).all()
    # Timing driver records full wall-clock time in runtime_sec.
    col='runtime_sec'
    if col not in runtime: raise ValueError(f'Expected {col}; got {runtime.columns.tolist()}')
    rt=runtime.groupby(['n','p'],as_index=False).agg(reps=(col,'size'),mean_runtime_sec=(col,'mean'),sd_runtime_sec=(col,'std'));rt.to_csv(a.out/'runtime_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(5,3.4))
    for p in PS:
        d=rt[rt.p==p];ax.plot(d.n,d.mean_runtime_sec,marker='o',label=f'p = {p}')
    ax.set_yscale('log');ax.set_xticks(NS);ax.set_xlabel('Sample size n');ax.set_ylabel('Mean running time (seconds)');ax.legend();save(fig,a.out,'runtime_scalability')
    print(f'Validated reported main rows: {len(raw):,}; unreported C=1 rows retained but excluded: {len(extras):,}')
    print(f'Validated paired linear rows: {len(comp):,}; runtime rows: {len(runtime):,}')
    print(f'Saved summaries and 6 regenerated figures to {a.out}')

if __name__=='__main__': main()
