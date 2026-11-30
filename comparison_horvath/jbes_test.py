"""Independent implementation from Horvath, Kokoszka & Lu (2024, JBES).

Journal of Business & Economic Statistics 42:1331-1343, DOI 10.1080/07350015.2024.2310025
Eq. (2.4), (3.1), (3.2), (4.1), (4.3); Section 4 high-dimensional settings.

Not the authors' MATLAB source. Reproduces the stated algorithm in Python with
sklearn LassoCV (MATLAB/R solvers may have different regularization grids).
No bootstrap data calibration or alternative-specific tuning is introduced.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import time
import os
import fcntl
import numpy as np
from sklearn.linear_model import Lasso, LassoCV
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

@dataclass
class JBESResult:
    T:float
    critical:float
    pvalue:float
    reject:int
    khat:int
    m:int
    lambda_cv:float
    lambda_used:float
    eigmin:float
    runtime_s:float


def estimate_sparse_model(X:np.ndarray,y:np.ndarray,*,seed:int,folds=10,
                          penalty_factor=2.0,selection_tol=1e-8):
    """Full-sample sparse model; intercept unpenalized as in paper (2.4)."""
    n,p=X.shape
    if n<=folds or p<1 or y.shape!=(n,): raise ValueError('Invalid Lasso input')
    scaler=StandardScaler(with_mean=True,with_std=True)
    xs=scaler.fit_transform(X)
    cv=KFold(n_splits=folds,shuffle=True,random_state=int(seed))
    # Objective 1/(2n)||y-intercept-X beta||^2 + alpha*||beta||_1.
    # scikit-learn >=1.7 deprecates n_alphas; integer 'alphas' is equivalent.
    # Keep the same 100-point CV path across installed sklearn versions.
    sklearn_major_minor=tuple(int(x) for x in SKLEARN_VERSION.split('.')[:2])
    grid_kw={'alphas':100} if sklearn_major_minor >= (1,7) else {'n_alphas':100}
    fit_cv=LassoCV(cv=cv,fit_intercept=True,
                   max_iter=12000,tol=1e-5,selection='cyclic',n_jobs=1,
                   **grid_kw).fit(xs,y)
    a_cv=float(fit_cv.alpha_)
    a_used=float(penalty_factor*a_cv)
    model=Lasso(alpha=a_used,fit_intercept=True,max_iter=25000,tol=1e-7).fit(xs,y)
    active=np.flatnonzero(np.abs(model.coef_)>selection_tol)
    residual=y-model.predict(xs)
    # Eq. (2.3): intercept is always in the selected regression, even if zero.
    selected=np.column_stack([np.ones(n),X[:,active]])
    return selected,residual,active,a_cv,a_used


def bartlett_hac(score:np.ndarray,bandwidth:int=1)->np.ndarray:
    """Paper eq. (3.4): gamma_hat(l)=mean_{n-|l|}(s_t s_{t+l}^T),
    Bartlett K(l/h)=(1-|l|/h)_+. For h=1 only lag 0 has nonzero weight.
    """
    n,m=score.shape
    if bandwidth<1:raise ValueError('bandwidth must be >=1')
    H=score.T@score/n
    for lag in range(1,min(n,bandwidth)):
        w=1-lag/bandwidth
        if w>0:
            cross=score[:-lag].T@score[lag:]/(n-lag)
            H+=w*(cross+cross.T)
    return .5*(H+H.T)


def observed_statistic(Xsel:np.ndarray, residual:np.ndarray, *,kappa=.35,h=1):
    """Discrete weighted score CUSUM, including all k=1,..,n-1."""
    n,m=Xsel.shape
    score=Xsel*residual[:,None]
    cov=bartlett_hac(score,bandwidth=h)
    chol=np.linalg.cholesky(cov)  # refuse singular, no unpublished ridge correction
    C=np.cumsum(score,axis=0)[:-1]
    k=np.arange(1,n)
    # The full sum is essential: C[-1] is only sum through n-1.
    full=score.sum(axis=0)
    U=(C-(k/n)[:,None]*full)/np.sqrt(n)
    whitened=np.linalg.solve(chol,U.T).T
    t=k/(n+1)
    v=np.sqrt(np.sum(whitened**2,axis=1))/(t*(1-t))**kappa
    pos=int(np.argmax(v))
    return float(v[pos]),int(k[pos]),float(np.linalg.eigvalsh(cov)[0])


class BrownianBridgeCache:
    """Paper eq. (4.3): independent bridges, 1000 grid intervals and 10000 paths.

    Cached for each (n,m,grid,reps,seed,kappa), because Lasso varies m.
    """
    def __init__(self,folder:Path,*,reps=10000,grid=1000,seed=8102024,
                 kappa=.35,alpha=.05):
        if reps<30 or grid<30 or not 0<alpha<1:raise ValueError('Invalid bridge configuration')
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.reps=int(reps);self.grid=int(grid);self.seed=int(seed)
        self.kappa=float(kappa);self.alpha=float(alpha)
        self.memory={}

    def _file(self,n:int,m:int)->Path:
        code=f'{n}|{m}|{self.reps}|{self.grid}|{self.seed}|{self.kappa:.12g}'
        return self.folder/(hashlib.sha256(code.encode()).hexdigest()[:24]+'.npy')

    def maxima(self,n:int,m:int)->np.ndarray:
        """Thread/process-safe on-disk cache for shared Monte Carlo replicates.

        A per-cache-key flock prevents different simulation workers from
        writing the same .npy file at once.  Save via os.replace so a killed
        writer cannot leave a half-written cache at the final pathname.
        """
        key=(int(n),int(m))
        if key in self.memory:return self.memory[key]
        path=self._file(*key)
        lock_path=path.with_suffix('.lock')
        with lock_path.open('a+b') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            try:
                if path.is_file():
                    val=np.load(path,allow_pickle=False)
                    if val.shape!=(self.reps,) or not np.all(np.isfinite(val)):
                        raise ValueError('Invalid existing Brownian bridge cache')
                else:
                    rng=np.random.default_rng(self.seed+104729*n+1009*m)
                    t=np.arange(1,self.grid,dtype=float)/self.grid
                    sel=(t>=1/(n+1))&(t<=1-1/(n+1))
                    if not np.any(sel):raise ValueError('Grid too coarse for n')
                    weights=(t[sel]*(1-t[sel]))**self.kappa
                    val=np.empty(self.reps,dtype=float)
                    for st in range(0,self.reps,128):
                        B=min(128,self.reps-st)
                        dw=rng.standard_normal((B,self.grid,m),dtype=np.float64)/np.sqrt(self.grid)
                        W=np.cumsum(dw,axis=1)
                        bridge=W[:,:-1,:]-t[None,:,None]*W[:,-1:, :]
                        sq=np.sum(bridge[:,sel,:]**2,axis=2)
                        val[st:st+B]=np.max(np.sqrt(sq)/weights[None,:],axis=1)
                    tmp=path.with_name(f'{path.name}.{os.getpid()}.tmp')
                    try:
                        with tmp.open('wb') as f:
                            np.save(f,val,allow_pickle=False)
                        os.replace(tmp,path)
                    finally:
                        tmp.unlink(missing_ok=True)
            finally:
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
        self.memory[key]=val
        return val

    def calibrate(self,n,m,T):
        z=self.maxima(n,m)
        critical=float(np.quantile(z,1-self.alpha))
        pvalue=float((1+np.count_nonzero(z>=T))/(len(z)+1))
        return critical,pvalue,int(T>critical)


def jbes_test(X:np.ndarray,y:np.ndarray,*,seed:int,bb:BrownianBridgeCache,
              kappa=.35,h=1,folds=10,penalty_factor=2.):
    st=time.perf_counter()
    X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float)
    if X.ndim!=2 or len(y)!=len(X) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Invalid X/y')
    selected,resid,active,alpha_cv,alpha_used=estimate_sparse_model(
        X,y,seed=seed,folds=folds,penalty_factor=penalty_factor)
    T,khat,emin=observed_statistic(selected,resid,kappa=kappa,h=h)
    critical,pvalue,reject=bb.calibrate(len(y),selected.shape[1],T)
    return JBESResult(T,critical,pvalue,reject,khat,selected.shape[1],
                      alpha_cv,alpha_used,emin,time.perf_counter()-st)
