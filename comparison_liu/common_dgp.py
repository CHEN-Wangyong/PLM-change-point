"""Common high-dimensional LINEAR regression DGP for JBES and Proposed.

This is a single-change DGP, not the JBES authors' H1-H3 DGP.
Both methods receive IDENTICAL X and y in each Monte Carlo condition.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=8)
def _cholesky_and_precision(p: int, spatial_rho: float):
    ix=np.arange(p)
    Q=float(spatial_rho)**np.abs(ix[:,None]-ix[None,:])
    L=np.linalg.cholesky(Q)
    O=np.linalg.inv(Q)
    L.flags.writeable=False
    O.flags.writeable=False
    return L,O


def generate_family(*, seed:int, n:int=200, p:int=100, rho_x:float=0.,
                    Cs=(0., 5.), tau0:float=0.5, spatial_rho:float=0.3):
    if p!=100: raise ValueError('This protocol fixes covariate dimension p=100')
    if n<100 or not 0<=rho_x<1 or not 0<tau0<1: raise ValueError('Invalid n,rho_x,tau0')
    cs=tuple(float(x) for x in Cs)
    if not cs or any(c<0 for c in cs) or len(cs)!=len(set(cs)):
        raise ValueError('Cs must contain distinct nonnegative values')
    rng=np.random.default_rng(int(seed))
    L,omega=_cholesky_and_precision(p,float(spatial_rho))
    innovation=rng.standard_normal((n,p))@L.T
    X=np.empty_like(innovation)
    X[0]=innovation[0]
    fac=np.sqrt(1-rho_x**2)
    for t in range(1,n):X[t]=rho_x*X[t-1]+fac*innovation[t]
    eps=rng.standard_normal(n)
    beta0=np.zeros(p); beta0[:5]=1.
    direction=np.zeros(p); direction[:5]=[1.,-1.,1.,-1.,1.]
    k0=int(np.floor(n*tau0))
    xbeta0=X@beta0
    unit=np.sqrt(np.log(p)/n)*direction
    xdelta=X@unit
    y={c: xbeta0+eps+np.r_[np.zeros(k0),c*xdelta[k0:]] for c in cs}
    return dict(X=X,y=y,eps=eps,beta0=beta0,delta_unit=unit,k0=k0,
                n=n,p=p,seed=seed,rho_x=rho_x,tau0=tau0,Omega=omega,
                spatial_rho=spatial_rho)


def family_seed(seedbase:int,n:int,rho_x:float,rep:int)->int:
    # Reproducible, independent across simulation cells; does NOT depend on C.
    return int(seedbase+int(n)*1000000+int(round(rho_x*10000))*1000+int(rep))
