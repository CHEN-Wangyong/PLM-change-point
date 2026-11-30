"""Liu, Zhang & Liu (2026), Statistica Sinica: Bootstrap-II, independent Python reconstruction.

Reference: https://doi.org/10.5705/ss.202023.0212
Equations (2.5)-(2.6), (2.9), (2.15), (2.18)-(2.25).
No part of the full-process Bootstrap-II is omitted.

IMPORTANT: finite-sample tuning constants are documented IMPLEMENTATION CHOICES,
not claims about authors' RegCpt implementation. This is not official code.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import numpy as np
from sklearn.linear_model import Lasso

VERSION = 'stage2-2026-11-16-v1'


def fit_lasso(x, y, lam):
    # sklearn minimizes ||y-Xb||^2/(2*m)+alpha*||b||_1, as in (2.9).
    return Lasso(alpha=float(lam), fit_intercept=False, max_iter=12000,
                 tol=1e-7, selection='cyclic').fit(x,y).coef_


def theta_nodewise(x, c_node):
    n,p=x.shape
    theta=np.zeros((p,p), dtype=float)
    lam=float(c_node)*np.sqrt(np.log(max(p,2))/n)
    for j in range(p):
        mask=np.arange(p)!=j
        gam=fit_lasso(x[:,mask], x[:,j], lam)
        resid=x[:,j]-x[:,mask]@gam
        tau2=float(np.mean(resid**2)+lam*np.abs(gam).sum())
        if tau2 <= 1e-12: raise ValueError(f'Non-positive nodewise tau2 for j={j}')
        theta[j,j]=1/tau2
        theta[j,mask]=-gam/tau2
    omega=theta@(x.T@x/n)@theta.T
    if np.any(np.diag(omega)<=0): raise ValueError('Nonpositive omega diagonal')
    return theta,np.diag(omega)


def scan_debiased(x,y,theta,ks,c_seg):
    # Distinct lambda_1(k), lambda_2(k) for every split, including bootstrap refits.
    n,p=x.shape
    dl=np.empty((len(ks),p)); l=np.empty_like(dl); r=np.empty_like(dl)
    penalty=np.empty((len(ks),2))
    for i,k in enumerate(ks):
        a1=float(c_seg)*np.sqrt(np.log(max(p,2))/k)
        a2=float(c_seg)*np.sqrt(np.log(max(p,2))/(n-k))
        b1=fit_lasso(x[:k],y[:k],a1)
        b2=fit_lasso(x[k:],y[k:],a2)
        d1=b1+theta@(x[:k].T@(y[:k]-x[:k]@b1))/k
        d2=b2+theta@(x[k:].T@(y[k:]-x[k:]@b2))/(n-k)
        dl[i]=d1-d2; l[i]=b1; r[i]=b2
        penalty[i]=a1,a2
    return dl,l,r,penalty


def empirical_critical(boot, alpha):
    # Eq. (2.24): inf{t: count(T*_b<=t)/(B+1) >= 1-alpha}
    b=len(boot)
    rank=int(math.ceil((b+1)*(1-alpha)))
    if rank > b:
        raise ValueError('B too small for Eq. (2.24) at this alpha')
    return float(np.sort(boot)[rank-1]),rank


def statistic(x,y,B,seed,trim,step,c_node,c_seg,alpha):
    n,p=x.shape
    ks=np.arange(max(1,int(math.ceil(n*trim))),
                 min(n-1,int(math.floor(n*(1-trim))))+1,step,dtype=int)
    if len(ks)==0: raise ValueError('Empty scan grid')
    rng=np.random.default_rng(seed)
    theta,omega=theta_nodewise(x,c_node)
    D,L,R,pen=scan_debiased(x,y,theta,ks,c_seg)
    weights=np.sqrt(n)*(ks/n)*(1-ks/n)
    # Eq. (2.18) uses the unstandardized full-set argmax.
    loc=int(np.argmax(np.max(weights[:,None]*np.abs(D),axis=1)))
    khat=int(ks[loc]); b1=L[loc]; b2=R[loc]
    fit=np.r_[x[:khat]@b1,x[khat:]@b2]
    sigma2=float(np.mean((y-fit)**2))  # Eq. (2.19); NO df correction
    if sigma2<=1e-12: raise ValueError('Nonpositive estimated error variance')
    denom=np.sqrt(sigma2*omega)
    tg=float(np.max(weights[:,None]*np.abs(D)/denom))
    # Eq. (2.23), separate from weighted statistic. Do NOT omit the signal subtraction.
    fac=np.where(ks<=khat,(n-khat)/(n-ks),khat/ks)
    signal=fac[:,None]*(b1-b2)[None,:]
    boot=np.empty(B)
    for b in range(B):
        yb=fit+rng.normal(0,np.sqrt(sigma2),size=n)  # Eq. (2.21)
        db,_,_,_=scan_debiased(x,yb,theta,ks,c_seg)  # Eq. (2.22), FULL REFIT
        boot[b]=np.max(weights[:,None]*np.abs(db-signal)/denom)  # Eq. (2.23)
    critical,rank=empirical_critical(boot,alpha)
    reject=bool(tg>=critical)  # Eq. (2.25), including equality
    # Diagnostic p-value only; not used to decide rejection.
    p_diagnostic=float((1+np.count_nonzero(boot>=tg))/(B+1))
    return dict(T_G=tg,critical=critical,critical_order_rank=rank,
                reject=reject,p_diagnostic=p_diagnostic,khat=khat,
                sigma2=sigma2,lambda_node=c_node*np.sqrt(np.log(max(p,2))/n),
                lambda_left_at_khat=float(pen[loc,0]),
                lambda_right_at_khat=float(pen[loc,1]),B=B)


def dgp(seed,n,p,rho_x,spatial_r,s,beta_value,model):
    rng=np.random.default_rng(seed)
    r=0 if model=='author_independent' else (0.5 if model=='author_toeplitz' else spatial_r)
    cov=r**np.abs(np.subtract.outer(np.arange(p),np.arange(p)))
    chol=np.linalg.cholesky(cov)
    innov=rng.standard_normal((n,p))@chol.T
    if model.startswith('author_'):
        x=innov
        beta=np.zeros(p)
        idx=rng.choice(min(p,50),size=s,replace=False)
        beta[idx]=rng.uniform(0,2,size=s)
    else:
        x=innov.copy()
        for t in range(1,n):
            x[t]=rho_x*x[t-1]+np.sqrt(1-rho_x*rho_x)*innov[t]
        beta=np.zeros(p);beta[:s]=beta_value
    y=x@beta+rng.standard_normal(n)
    return x,y


def worker(task):
    i,cfg=task
    state=np.random.SeedSequence([cfg['seed'],i]).generate_state(2,dtype=np.uint32)
    x,y=dgp(int(state[0]),cfg['n'],cfg['p'],cfg['rho_x'],cfg['spatial_r'],
            cfg['s'],cfg['beta_value'],cfg['model'])
    ans=statistic(x,y,cfg['B'],int(state[1]),cfg['trim'],cfg['scan_step'],
                  cfg['c_node'],cfg['c_seg'],cfg['alpha'])
    ans['rep']=i
    return ans


def write_atomic(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def snapshot(cfg,rows,t0,prev_elapsed):
    arr=[rows[i] for i in sorted(rows)]
    return dict(version=VERSION,config=cfg,completed_reps=len(arr),
                empirical_size=float(np.mean([z['reject'] for z in arr])) if arr else None,
                elapsed_seconds=prev_elapsed+time.monotonic()-t0,results=arr)


def main():
    ap=argparse.ArgumentParser(description='Liu 2026 full-process Bootstrap-II reproduction')
    ap.add_argument('--model',choices=['author_independent','author_toeplitz','our_linear'],default='author_independent')
    ap.add_argument('--n',type=int,default=200)
    ap.add_argument('--p',type=int,default=100)
    ap.add_argument('--rho-x',type=float,default=0)
    ap.add_argument('--spatial-r',type=float,default=0.3)
    ap.add_argument('--s',type=int,default=5)
    ap.add_argument('--beta-value',type=float,default=1)
    ap.add_argument('--B',type=int,default=100)
    ap.add_argument('--reps',type=int,default=500)
    ap.add_argument('--trim',type=float,default=0.15)
    ap.add_argument('--scan-step',type=int,default=1)
    ap.add_argument('--alpha',type=float,default=0.05)
    ap.add_argument('--c-node',type=float,default=1.0,help='USER-SPECIFIED penalty constant, NOT an author-reported constant')
    ap.add_argument('--c-seg',type=float,default=1.0,help='USER-SPECIFIED penalty constant, NOT an author-reported constant')
    ap.add_argument('--seed',type=int,default=20261116)
    ap.add_argument('--workers',type=int,default=max(1,min(12,(os.cpu_count() or 2)-1)))
    ap.add_argument('--out',default='liu2026_stage2_results.json')
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    if not (a.n>=10 and a.p>=2 and 1<=a.s<=a.p and a.B>=1 and a.reps>=1 and
            0<a.alpha<1 and 0<a.trim<0.5 and a.c_node>0 and a.c_seg>0 and
            0<=a.rho_x<1 and 0<=a.spatial_r<1 and a.workers>=1 and a.scan_step>=1):
        ap.error('Invalid experiment configuration')
    if math.ceil((a.B+1)*(1-a.alpha))>a.B:
        ap.error('B too small for literal Eq. (2.24) critical value')
    cfg={k:v for k,v in vars(a).items() if k not in ('out','resume','workers')}
    path=Path(a.out).expanduser().resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    rows={}; previous=0.
    if path.exists():
        if not a.resume: ap.error('Output exists; choose new --out or pass --resume')
        old=json.loads(path.read_text(encoding='utf-8'))
        if old.get('version')!=VERSION: ap.error('Version mismatch; cannot resume old implementation')
        for key,val in cfg.items():
            if key!='reps' and old['config'].get(key)!=val: ap.error(f'Cannot resume, {key} differs')
        rows={int(q['rep']):q for q in old['results']}
        if any(i>=a.reps for i in rows): ap.error('Stored reps exceed requested reps')
        previous=float(old.get('elapsed_seconds',0))
    missing=[i for i in range(a.reps) if i not in rows]
    t0=time.monotonic()
    write_atomic(path,snapshot(cfg,rows,t0,previous))
    if not missing: print('All repetitions completed.');return
    print(f'{VERSION}; model={a.model}, {a.workers} processes, {len(missing)} pending',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn')) as pool:
        future_map={pool.submit(worker,(i,cfg)):i for i in missing}
        for fut in as_completed(future_map):
            result=fut.result()
            rows[result['rep']]=result
            ss=snapshot(cfg,rows,t0,previous)
            write_atomic(path,ss)
            print(f"{len(rows)}/{a.reps}: rep={result['rep']}, T={result['T_G']:.3f}, "
                  f"size={ss['empirical_size']:.4f}",flush=True)

if __name__=='__main__':
    mp.freeze_support()
    main()
