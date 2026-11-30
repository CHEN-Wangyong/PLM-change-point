#!/usr/bin/env python3
"""Paired JBES/Proposed Monte Carlo comparison, optionally parallel by seed.

Each worker owns one (rho_x, replicate) family and all signal strengths Cs.
The parent is the ONLY writer to results.csv; BB reference cache uses flock.
Unchanged original Proposed core and semiparametric_runner are bundled.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
import csv
import json
import sys
from pathlib import Path
import numpy as np
from common_dgp import generate_family, family_seed
from jbes_test import BrownianBridgeCache, jbes_test

FIELDS=['id','method','n','p','rho_x','C_delta','seed','k0','status','reject','pvalue',
        'T','critical','khat','m','lambda_cv','lambda_used','eigmin','runtime_s','error']
METHOD_JBES='JBES2024'
METHOD_PROP='Proposed'
# Process-local, not shared across workers: avoids repeatedly reloading bridge arrays.
_BRIDGE_CACHE={}


def parse_floats(x):
    ans=[float(a.strip()) for a in x.split(',') if a.strip()]
    if not ans or len(set(ans))!=len(ans):raise ValueError('Require distinct values')
    return tuple(ans)


def read_rows(path:Path):
    if not path.exists():return {}
    with path.open(newline='',encoding='utf-8') as f:
        rd=csv.DictReader(f)
        if rd.fieldnames!=FIELDS:raise ValueError('Existing CSV has incompatible schema')
        rows=list(rd)
    result={}
    for r in rows:
        key=(r['id'],r['method'])
        if key in result:raise ValueError('Duplicate dataset/method rows')
        result[key]=r
    return result


def save_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    tmp.replace(path)


def cid(n,rho,rep,C):
    return f'n{n}_rho{rho:.3f}_rep{rep:05d}_C{C:.3f}'


def validate_config(path,config):
    if path.exists():
        old=json.loads(path.read_text())
        if old!=config:raise ValueError('Output has a different calibration/DGP config. Use new --out folder.\nOld: '+str(old))
    else:path.write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')


def row_common(item,method,n,rho,C,seed,k0):
    return dict(id=item,method=method,n=n,p=100,rho_x=rho,C_delta=C,seed=seed,
                k0=k0,status='error',reject='',pvalue='',T='',critical='',
                khat='',m='',lambda_cv='',lambda_used='',eigmin='',runtime_s='',error='')


def _worker_bb(folder,opts):
    key=(str(folder),int(opts['bb_reps']),int(opts['bb_grid']))
    if key not in _BRIDGE_CACHE:
        _BRIDGE_CACHE[key]=BrownianBridgeCache(folder,reps=opts['bb_reps'],grid=opts['bb_grid'])
    return _BRIDGE_CACHE[key]


def run_seed_family(task,opts):
    """Run one independent family in one process; never writes results.csv.

    Task=(rho,rep,Cs,todo) with todo[C] listing unfinished methods.
    The same X and identical innovation stream serves both tests and all Cs.
    """
    rho,rep,Cs,todo=task
    n=opts['n'];seed=family_seed(opts['seedbase'],n,rho,rep)
    # scipy/sklearn may otherwise spawn many BLAS threads PER worker on macOS.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=opts['blas_threads']):
        return _run_seed_family_impl(rho,rep,Cs,todo,seed,opts)


def _run_seed_family_impl(rho,rep,Cs,todo,seed,opts):
    n=opts['n'];root=Path(opts['out']);k0=n//2
    records=[]
    try:
        family=generate_family(seed=seed,n=n,p=100,rho_x=rho,Cs=Cs)
        k0=int(family['k0'])
    except Exception as e:
        for C in Cs:
            for method in todo[C]:
                r=row_common(cid(n,rho,rep,C),method,n,rho,C,seed,k0)
                r['error']=f'generate_family: {e!r}'
                records.append(r)
        return records
    propresults={}
    prop_error=None
    if any(METHOD_PROP in todo[C] for C in Cs):
        try:
            from proposed_adapter import run_proposed_family
            propresults=run_proposed_family(family,Cs,core_dir=opts['core_dir'],Bboot=opts['Bboot'])
        except Exception as e:
            prop_error=e
    bb=_worker_bb(root/'bb_cache',opts) if any(METHOD_JBES in todo[C] for C in Cs) else None
    for C in Cs:
        for method in todo[C]:
            r=row_common(cid(n,rho,rep,C),method,n,rho,C,seed,k0)
            try:
                if method==METHOD_JBES:
                    val=jbes_test(family['X'],family['y'][C],seed=seed+int(C*1007),bb=bb)
                    r.update(status='ok',reject=val.reject,pvalue=val.pvalue,T=val.T,
                        critical=val.critical,khat=val.khat,m=val.m,lambda_cv=val.lambda_cv,
                        lambda_used=val.lambda_used,eigmin=val.eigmin,runtime_s=val.runtime_s)
                elif method==METHOD_PROP:
                    if prop_error is not None:raise prop_error
                    val=propresults[C]
                    if int(val['failed'])!=0:raise RuntimeError('Proposed precision estimate failed')
                    r.update(status='ok',reject=int(val['reject']),pvalue=float(val['pvalue']),
                        T=float(val['T']),critical=float(val['crit']),khat=int(val['khat']),
                        m=100,runtime_s=float(val['runtime']))
                else:raise ValueError('Unknown method '+str(method))
            except Exception as ex:
                r['error']=repr(ex)
            records.append(r)
    return records


def iter_tasks(n,rhos,Cs,reps,methods,data):
    for rho in rhos:
        for rep in range(reps):
            ids={c:cid(n,rho,rep,c) for c in Cs}
            todo={c:[m for m in methods if (ids[c],m) not in data or data[(ids[c],m)]['status']!='ok'] for c in Cs}
            if any(todo.values()):yield (rho,rep,Cs,todo)


def run_workload(tasks,opts,root,data,*,jobs=1,stop_on_error=False):
    """Bounded work queue, single atomic CSV writer, checkpoint each finished seed.

    Number of unfinished jobs in flight <= 2*jobs to keep memory bounded.
    The core statistic is never run concurrently in threads in one process.
    """
    csv_path=root/'results.csv'
    errors=0;done=0;processed=0
    def accept(records):
        nonlocal errors,done,processed
        processed+=1
        for r in records:
            data[(r['id'],r['method'])]=r
            if r['status']=='ok':done+=1
            else:
                errors+=1
                print('FAILED',r['id'],r['method'],r['error'],file=sys.stderr,flush=True)
        save_rows(csv_path,data)
        print('Completed seed-family',processed,'| successful method-conditions',done,
              '| errors',errors,'| stored',len(data),flush=True)
        if errors and stop_on_error:raise RuntimeError('Worker reported errors; completed records saved. Rerun after addressing error.')
    if jobs==1:
        for task in tasks:
            accept(run_seed_family(task,opts))
    else:
        iterator=iter(tasks)
        with ProcessPoolExecutor(max_workers=jobs,mp_context=get_context("spawn")) as pool:
            futures={}
            def submit_more():
                while len(futures)<2*jobs:
                    try:task=next(iterator)
                    except StopIteration:break
                    futures[pool.submit(run_seed_family,task,opts)]=task
            submit_more()
            while futures:
                completed,_=wait(futures,return_when=FIRST_COMPLETED)
                for fut in completed:
                    task=futures.pop(fut)
                    try:records=fut.result()
                    except BaseException as ex:
                        rho,rep,Cs,todo=task;n=opts['n'];seed=family_seed(opts['seedbase'],n,rho,rep)
                        records=[]
                        for C in Cs:
                            for method in todo[C]:
                                row=row_common(cid(n,rho,rep,C),method,n,rho,C,seed,n//2)
                                row['error']='Worker crash: '+repr(ex)
                                records.append(row)
                    accept(records)
                submit_more()
    return done,errors


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--methods',choices=['both','jbes','proposed'],default='both')
    ap.add_argument('--core-dir',default=None,help='Optional override; bundled original v103_core.py is used by default')
    ap.add_argument('--n',type=int,default=200)
    ap.add_argument('--reps',type=int,default=2)
    ap.add_argument('--rhos',default='0,0.35')
    ap.add_argument('--Cs',default='0,5')
    ap.add_argument('--seedbase',type=int,default=20261115)
    ap.add_argument('--out',default='outputs/n200')
    ap.add_argument('--bb-reps',type=int,default=10000,help='10000 formal; 500 quick pilot')
    ap.add_argument('--bb-grid',type=int,default=1000,help='1000 formal; 200 quick pilot')
    ap.add_argument('--Bboot',type=int,default=500,help='Original Proposed multiplier bootstrap')
    ap.add_argument('--jobs',type=int,default=1,help='Independent (rho, replicate) worker processes; 4-8 recommended with sufficient RAM')
    ap.add_argument('--blas-threads',type=int,default=1,help='BLAS threads per worker (default 1 to avoid CPU oversubscription)')
    ap.add_argument('--stop-on-error',action='store_true')
    args=ap.parse_args()
    try:
        Cs=parse_floats(args.Cs);rhos=parse_floats(args.rhos)
        if args.n<100 or args.reps<1 or args.Bboot<20 or args.bb_reps<30 or args.bb_grid<30:raise ValueError('Invalid sample sizes')
        if args.jobs<1 or args.blas_threads<1:raise ValueError('Require --jobs >= 1, --blas-threads >= 1')
        if not 0 in Cs:raise ValueError('Include C_delta=0 to estimate size')
        if any(c<0 for c in Cs) or any(not 0<=r<1 for r in rhos):raise ValueError('Invalid C/rho')
    except ValueError as e:ap.error(str(e))
    if args.methods in ('both','proposed'):
        from proposed_adapter import load_core_and_runner
        try:load_core_and_runner(args.core_dir)
        except (RuntimeError,FileNotFoundError) as ex:ap.error(str(ex))
    methods=[METHOD_JBES,METHOD_PROP] if args.methods=='both' else [METHOD_JBES if args.methods=='jbes' else METHOD_PROP]
    root=Path(args.out).expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    config=dict(n=args.n,p=100,tau0=.5,spatial_rho=.3,seedbase=args.seedbase,
       bb_reps=args.bb_reps,bb_grid=args.bb_grid,bb_seed=8102024,
       alpha=.05,kappa=.35,h=1,lasso_factor=2,lasso_folds=10,Bboot=args.Bboot,
       dgp_id='stationary_Gaussian_AR1_linear_v2')
    validate_config(root/'config.json',config)
    data=read_rows(root/'results.csv')
    tasks=list(iter_tasks(args.n,rhos,Cs,args.reps,methods,data))
    print('Work:',len(tasks),'seed-families | requested process workers:',args.jobs,
          '| BLAS threads/worker:',args.blas_threads,flush=True)
    opts=dict(n=args.n,seedbase=args.seedbase,out=str(root),bb_reps=args.bb_reps,
              bb_grid=args.bb_grid,Bboot=args.Bboot,core_dir=args.core_dir,
              blas_threads=args.blas_threads)
    done,errors=run_workload(tasks,opts,root,data,jobs=args.jobs,stop_on_error=args.stop_on_error)
    print('Results:',root/'results.csv','rows=',len(data),'new successes=',done,'new errors=',errors)
    print('Next: python summarize.py --input '+str(root/'results.csv'))

if __name__=='__main__':main()
