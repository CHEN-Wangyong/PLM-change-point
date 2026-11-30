#!/usr/bin/env python3
"""Liu et al. (2026) full Bootstrap-II on EXACT original Paper3 v4 common_dgp.

Only new comparison is evaluated. Prior Proposed and JBES results never touched.
One process per (n, rho_x, replicate) seed family; all Cs share X and eps.
Stage2 statistic is used unchanged (including full two-segment Bootstrap refits).
Tuning c_node/c_seg are declared implementation constants, not authors' documented choices.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from common_dgp import generate_family, family_seed
from liu2026_stage2 import statistic, VERSION as METHOD_VERSION

VERSION='liu-paper3-v4-stage3-1'
FIELDS=['id','method','n','p','rho_x','C_delta','seed','k0','status','reject','pvalue',
        'T','critical','khat','m','lambda_cv','lambda_used','eigmin','runtime_s','error',
        'sigma2','lambda_node','lambda_left_at_khat','lambda_right_at_khat',
        'bootstrap_B','critical_order_rank','localization_error','bootstrap_seed']
METHOD='Liu2026_BootstrapII'


def floats(s):
    x=tuple(float(z.strip()) for z in s.split(',') if z.strip())
    if not x or len(set(x))!=len(x): raise ValueError('Require nonempty, distinct numeric grid')
    return x


def cid(n,rho,rep,C):
    # EXACT run_compare.py original condition IDs
    return f'n{n}_rho{rho:.3f}_rep{rep:05d}_C{C:.3f}'


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def read_results(path):
    if not path.exists():return {}
    with path.open(newline='',encoding='utf-8') as f:
        rd=csv.DictReader(f)
        if rd.fieldnames!=FIELDS:raise ValueError('Different output CSV schema')
        data={}
        for row in rd:
            if row['id'] in data:raise ValueError('Duplicate condition ID in saved results')
            data[row['id']]=row
        return data


def atomic_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
        for key in sorted(rows):w.writerow(rows[key])
    os.replace(temp,path)


def bootstrap_seed(dataset_seed,C):
    # C is a nonnegative grid value, integers in the original experiment.
    # Unique deterministic seed for each (rep, C). Independent of job count.
    scaled=int(round(C*1_000_000))
    if abs(C*1_000_000-scaled)>1.e-6:
        raise ValueError('C_delta must be representable at 6 decimal digits')
    seq=np.random.SeedSequence([int(dataset_seed),scaled,2026,2])
    return int(seq.generate_state(1,dtype=np.uint32)[0])


def empty_row(n,rho,rep,C,seed,k0):
    return dict.fromkeys(FIELDS,'') | dict(id=cid(n,rho,rep,C),method=METHOD,
        n=n,p=100,rho_x=rho,C_delta=C,seed=seed,k0=k0,status='error')


def run_family(task,opts):
    n,rho,rep,cs=task
    seed=family_seed(opts['seedbase'],n,rho,rep)
    k0=n//2
    # This module is present in the original comparison's requirements.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=opts['blas_threads']):
        try:
            fam=generate_family(seed=seed,n=n,p=100,rho_x=rho,Cs=cs,
                                tau0=0.5,spatial_rho=0.3)
            k0=int(fam['k0'])
        except Exception as exc:
            ans=[]
            for C in cs:
                row=empty_row(n,rho,rep,C,seed,k0)
                row['error']='DGP generation: '+repr(exc)
                ans.append(row)
            return ans
        ans=[]
        X=fam['X']
        for C in cs:
            row=empty_row(n,rho,rep,C,seed,k0)
            try:
                bs=bootstrap_seed(seed,C)
                start=time.perf_counter()
                z=statistic(X,fam['y'][C],B=opts['B'],seed=bs,
                    trim=opts['trim'],step=opts['scan_step'],
                    c_node=opts['c_node'],c_seg=opts['c_seg'],alpha=opts['alpha'])
                elapsed=time.perf_counter()-start
                row.update(status='ok',reject=int(z['reject']),pvalue=z['p_diagnostic'],
                    T=z['T_G'],critical=z['critical'],khat=z['khat'],m=100,
                    lambda_used=z['lambda_left_at_khat'],runtime_s=elapsed,
                    sigma2=z['sigma2'],lambda_node=z['lambda_node'],
                    lambda_left_at_khat=z['lambda_left_at_khat'],
                    lambda_right_at_khat=z['lambda_right_at_khat'],
                    bootstrap_B=opts['B'],critical_order_rank=z['critical_order_rank'],
                    localization_error=abs(int(z['khat'])-k0)/n,
                    bootstrap_seed=bs)
            except Exception as exc:
                row['error']=repr(exc)
            ans.append(row)
        return ans


def summarize(rows,root):
    groups={}
    for row in rows.values():
        key=(int(row['n']),float(row['rho_x']),float(row['C_delta']))
        groups.setdefault(key,[]).append(row)
    cols=['method','n','p','rho_x','C_delta','n_attempted','n_success','n_errors',
          'empirical_size','empirical_power','rejection_probability','mcse',
          'n_rejected_for_localization','median_localization_error_given_rejection','mean_runtime_s']
    summary=[]
    for (n,rho,C),rr in sorted(groups.items()):
        good=[r for r in rr if r['status']=='ok']
        rejs=[r for r in good if int(r['reject'])==1]
        nr=len(good);k=len(rejs)
        rate=k/nr if nr else None
        loc=np.median([float(r['localization_error']) for r in rejs]) if C>0 and rejs else None
        summary.append(dict(method=METHOD,n=n,p=100,rho_x=rho,C_delta=C,
            n_attempted=len(rr),n_success=nr,n_errors=len(rr)-nr,
            empirical_size=rate if C==0 else '',
            empirical_power=rate if C>0 else '',rejection_probability=rate,
            mcse=float(np.sqrt(rate*(1-rate)/nr)) if nr else '',
            n_rejected_for_localization=k if C>0 else '',
            median_localization_error_given_rejection=loc if loc is not None else '',
            mean_runtime_s=float(np.mean([float(r['runtime_s']) for r in good])) if nr else ''))
    f=root/'summary_size_power_localization.csv';tmp=f.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=cols);w.writeheader();w.writerows(summary)
    os.replace(tmp,f)


def main():
    ap=argparse.ArgumentParser(description='Full Bootstrap-II on the EXACT v4 Paper3 shared DGP, Monte Carlo parallel')
    ap.add_argument('--n',type=int,default=200,choices=[200,300])
    ap.add_argument('--reps',type=int,default=500)
    ap.add_argument('--rhos',default='0,0.35,0.60')
    ap.add_argument('--Cs',default='0,2,3,4,5,6,7,8')
    ap.add_argument('--seedbase',type=int,default=20261115)
    ap.add_argument('--B',type=int,default=100)
    ap.add_argument('--alpha',type=float,default=0.05)
    ap.add_argument('--trim',type=float,default=0.15)
    ap.add_argument('--scan-step',type=int,default=1)
    ap.add_argument('--c-node',type=float,default=1.,help='Implementation choice; NOT verified official tuning')
    ap.add_argument('--c-seg',type=float,default=1.,help='Implementation choice; NOT verified official tuning')
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--blas-threads',type=int,default=1)
    ap.add_argument('--out',default='outputs/liu_stage3_n200')
    ap.add_argument('--stop-on-error',action='store_true')
    ap.add_argument('--size-only',action='store_true',help='Compute C_delta=0 only, retaining full Cs config for later power runs')
    a=ap.parse_args()
    try:
        rhos=floats(a.rhos);Cs=floats(a.Cs)
        if any(not 0<=r<1 for r in rhos):raise ValueError('rho_x must be in [0,1)')
        if any(c<0 for c in Cs):raise ValueError('C_delta must be nonnegative')
        if not a.reps>=1 or not a.jobs>=1 or not a.blas_threads>=1:raise ValueError('Bad reps/jobs/threads')
        if a.size_only and 0. not in Cs:raise ValueError('--size-only needs C=0 in --Cs')
        if not (0<a.trim<.5 and 0<a.alpha<1 and a.c_node>0 and a.c_seg>0 and a.scan_step>=1):raise ValueError('Bad tuning')
        import math
        if math.ceil((a.B+1)*(1-a.alpha))>a.B:raise ValueError('B too small for exact critical rule')
    except ValueError as exc:ap.error(str(exc))
    root=Path(a.out).expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_name('common_dgp.py')
    core=Path(__file__).with_name('liu2026_stage2.py')
    cfg=dict(version=VERSION,method_version=METHOD_VERSION,n=a.n,p=100,rhos=list(rhos),Cs=list(Cs),
        reps=a.reps,seedbase=a.seedbase,B=a.B,alpha=a.alpha,
        trim=a.trim,scan_step=a.scan_step,c_node=a.c_node,c_seg=a.c_seg,
        tau0=.5,spatial_rho=.3,dgp_id='stationary_Gaussian_AR1_linear_v2',
        common_dgp_sha256=sha256(source),liu_core_sha256=sha256(core))
    cfgpath=root/'config.json'
    if cfgpath.exists():
        old=json.loads(cfgpath.read_text(encoding='utf-8'))
        # Allow reps to increase from pilot to formal; other settings frozen.
        if any(v!=old.get(k) for k,v in cfg.items() if k!='reps'):
            raise ValueError('Existing output was produced with different DGP/statistic/tuning; choose another --out')
        if old['reps']>a.reps:raise ValueError('Cannot decrease --reps on same output')
    cfgpath.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    data=read_results(root/'results.csv')
    tasks=[]
    for rho in rhos:
        for rep in range(a.reps):
            pending=tuple(c for c in Cs if (not a.size_only or c==0.) and data.get(cid(a.n,rho,rep,c),{}).get('status')!='ok')
            if pending:tasks.append((a.n,rho,rep,pending))
    opts=dict(seedbase=a.seedbase,B=a.B,alpha=a.alpha,trim=a.trim,scan_step=a.scan_step,
              c_node=a.c_node,c_seg=a.c_seg,blas_threads=a.blas_threads)
    print(f'Pending {len(tasks)} seed-families; method={METHOD}; workers={a.jobs}',flush=True)
    def accept(ans):
        for r in ans:
            data[r['id']]=r
            if r['status']!='ok':print('FAILED',r['id'],r['error'],file=sys.stderr,flush=True)
        atomic_csv(root/'results.csv',data)
        summarize(data,root)
        if a.stop_on_error and any(r['status']!='ok' for r in ans):raise RuntimeError('Some tests failed; results already saved')
    if a.jobs==1:
        for idx,task in enumerate(tasks,1):
            accept(run_family(task,opts));print(f'Completed families {idx}/{len(tasks)}',flush=True)
    else:
        iterator=iter(tasks)
        with ProcessPoolExecutor(max_workers=a.jobs,mp_context=get_context('spawn')) as pool:
            inflight={}
            def refill():
                while len(inflight)<2*a.jobs:
                    try: task=next(iterator)
                    except StopIteration:break
                    inflight[pool.submit(run_family,task,opts)]=task
            refill();i=0
            while inflight:
                done,_=wait(inflight,return_when=FIRST_COMPLETED)
                for future in done:
                    task=inflight.pop(future)
                    try:ans=future.result()
                    except BaseException as exc:
                        n,rho,rep,Cs_pending=task
                        seed=family_seed(a.seedbase,n,rho,rep)
                        ans=[]
                        for C in Cs_pending:
                            r=empty_row(n,rho,rep,C,seed,n//2)
                            r['error']='Worker crash: '+repr(exc)
                            ans.append(r)
                    accept(ans);i+=1
                    if i%10==0 or i==len(tasks):print(f'Completed families {i}/{len(tasks)}',flush=True)
                refill()
    print('Saved',root/'results.csv','and',root/'summary_size_power_localization.csv',flush=True)

if __name__=='__main__':main()
