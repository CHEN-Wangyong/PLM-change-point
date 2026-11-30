#!/usr/bin/env python3
import time, math
import numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.linalg import splu
from sklearn.linear_model import Lasso
from joblib import Parallel, delayed

# -----------------------------------------------------------------------------
# Joint common-unique precision LP (embedded for portability)
# -----------------------------------------------------------------------------
def joint_common_unique_safe(Slist, lam1, lam2, nu=None, n_jobs=1, time_limit=8.0):
    Slist=np.asarray(Slist,float); G,p,_=Slist.shape
    if nu is None: nu=G**-0.5
    q=p*(G+1)
    w=np.r_[np.ones(p),np.full(G*p,nu)]
    c=np.r_[np.zeros(q),w]
    Iq=sparse.eye(q,format='csr')
    Aabs=sparse.vstack([sparse.hstack([Iq,-Iq]), sparse.hstack([-Iq,-Iq])],format='csr')
    babs=np.zeros(2*q)
    L=[]
    for g,S in enumerate(Slist):
        blocks=[]
        for h in range(G+1):
            if h==0 or h==g+1: blocks.append(sparse.csr_matrix(S))
            else: blocks.append(sparse.csr_matrix((p,p)))
        L.append(sparse.hstack(blocks,format='csr'))
    Aavg=sum(L)/G
    Aeq_left=sparse.lil_matrix((p,q))
    for g in range(G):
        Aeq_left[:,p+g*p:p+(g+1)*p]=sparse.eye(p)
    Aeq=sparse.hstack([Aeq_left.tocsr(), sparse.csr_matrix((p,q))],format='csr')
    beq=np.zeros(p)
    Aloc=sparse.vstack(L,format='csr')
    Ainv=sparse.vstack([Aavg,-Aavg,Aloc,-Aloc],format='csr')
    Ainv=sparse.hstack([Ainv,sparse.csr_matrix((Ainv.shape[0],q))],format='csr')
    Aub=sparse.vstack([Aabs,Ainv],format='csr')
    bounds=[(None,None)]*q+[(0,None)]*q
    def solve(j):
        e=np.zeros(p);e[j]=1
        binv=np.r_[lam1+e,lam1-e,np.tile(lam2+e,G),np.tile(lam2-e,G)]
        bub=np.r_[babs,binv]
        opts={'presolve':True,'time_limit':float(time_limit)}
        res=linprog(c,A_ub=Aub,b_ub=bub,A_eq=Aeq,b_eq=beq,bounds=bounds,method='highs-ds',options=opts)
        if not res.success:
            res=linprog(c,A_ub=Aub,b_ub=bub,A_eq=Aeq,b_eq=beq,bounds=bounds,method='highs-ipm',options=opts)
        if not res.success:
            return None
        z=res.x[:q];m=z[:p]
        return np.stack([m+z[p+g*p:p+(g+1)*p] for g in range(G)])
    if n_jobs==1:
        cols=[solve(j) for j in range(p)]
    else:
        cols=Parallel(n_jobs=n_jobs,prefer='threads')(delayed(solve)(j) for j in range(p))
    if any(x is None for x in cols): return None
    O=np.stack(cols,axis=2)
    for g in range(G):
        for i in range(p):
            for j in range(i+1,p):
                v=O[g,i,j] if abs(O[g,i,j])<=abs(O[g,j,i]) else O[g,j,i]
                O[g,i,j]=O[g,j,i]=v
    return O

R_DEFAULT=5
Q0_DEFAULT=0.15
ETA_GRID=np.array([1.2,2.4,4.8,9.6,19.2,38.4,76.8,153.6],float)
LASSO_CS=np.array([.18,.25,.32,.40,.50,.62,.75,.90],float)

# -----------------------------------------------------------------------------
# Exact helpers for the frozen v103 method
# -----------------------------------------------------------------------------
def soft(x,a):
    return np.sign(x)*np.maximum(np.abs(x)-a,0.0)

def path_from_blocks(O,blocks,n):
    O=np.asarray(O,float); p=O.shape[1]; out=np.empty((n,p,p),float)
    for g,b in enumerate(blocks): out[np.asarray(b,int)]=O[g]
    return out

def calc_stat_boot(score,q0=.15,B=500,xi=None,alpha=.05):
    """Frozen v103 CUSUM + adjacent-difference Gaussian multiplier bootstrap."""
    score=np.asarray(score,float); n,p=score.shape
    lo=max(2,int(math.ceil(q0*n)))
    hi=min(n-1,int(math.floor((1-q0)*n)))
    ks=np.arange(lo,hi+1,dtype=int)
    cs=np.cumsum(score,axis=0); total=cs[-1]
    C=(cs[ks-1]-(ks[:,None]/n)*total)/math.sqrt(n)
    V=(score[1:]-score[:-1])/math.sqrt(2.0)
    sig=np.sqrt(np.mean(V*V,axis=0)); sig=np.maximum(sig,1e-10)
    Z=C/sig[None,:]
    zinf=np.max(np.abs(Z),axis=1)
    jj=int(np.argmax(zinf)); T=float(zinf[jj]); kh=int(ks[jj])
    if xi is None:
        rng=np.random.default_rng(9317)
        xi=rng.standard_normal((B,n-1))
    else:
        xi=np.asarray(xi,float); B=xi.shape[0]
    # Batch bootstrap to keep memory bounded.
    Ts=np.empty(B,float); kfrac=ks/n
    batch=64
    for a in range(0,B,batch):
        b=min(B,a+batch); z=xi[a:b,:,None]*V[None,:,:]
        csz=np.cumsum(z,axis=1); tot=csz[:,-1,:]
        # Rows V correspond to t=2,...,n; number with t<=k is k-1.
        P=csz[:,ks-2,:]-(kfrac[None,:,None])*tot[:,None,:]
        P=P/math.sqrt(n)/sig[None,None,:]
        Ts[a:b]=np.max(np.abs(P),axis=(1,2))
    crit=float(np.quantile(Ts,1-alpha,method='higher'))
    pv=float((1+np.sum(Ts>=T))/(B+1))
    return T,crit,pv,kh

# -----------------------------------------------------------------------------
# Frozen Phase-II DGP. These covariance paths are now explicit and self-contained.
# -----------------------------------------------------------------------------
def _toeplitz(p,rho):
    ii=np.arange(p); return rho**np.abs(ii[:,None]-ii[None,:])

def sigma_target(t,n,p,cov):
    u=t/max(n-1,1)
    if cov=='stable':
        rho=.30
    elif cov=='smooth':
        rho=.30+.15*np.sin(2*np.pi*u)  # range [0.15,0.45]
    elif cov=='jump':
        rho=.20 if u<.60 else .50
    else:
        raise ValueError(cov)
    return _toeplitz(p,float(rho))

class CachedMaskedTrend:
    """Masked trend solver exactly matching the normalized v103 objective."""
    def __init__(self, Pi, train_idx, rho=2.0):
        Pi=np.asarray(Pi); n,K=Pi.shape
        self.Pi=Pi; self.n=n; self.K=K; self.rho=rho
        rows=np.repeat(np.arange(n),K); cols=np.arange(n*K); data=Pi.reshape(-1)
        self.P=sparse.csr_matrix((data,(rows,cols)),shape=(n,n*K))
        D1n=sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format='csr')
        D2n=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csr')
        I=sparse.eye(K,format='csr'); self.D1=sparse.kron(D1n,I,format='csr'); self.D2=sparse.kron(D2n,I,format='csr')
        w=np.zeros(n); w[np.asarray(train_idx,int)]=1.0
        self.W=sparse.diags(w,format='csr')
        A=self.P.T@self.W@self.P+rho*(self.D1.T@self.D1+self.D2.T@self.D2)
        self.lu=splu(A.tocsc())
    def fit(self,Y,eta,maxit=160,tol=2e-4):
        Y=np.asarray(Y); one=(Y.ndim==1)
        if one:Y=Y[:,None]
        D1,D2=self.D1,self.D2; rho=self.rho
        m=Y.shape[1]; G=np.zeros((self.n*self.K,m)); z1=np.zeros((D1.shape[0],m));u1=z1.copy();z2=np.zeros((D2.shape[0],m));u2=z2.copy()
        PTY=self.P.T@(self.W@Y)
        lam1=float(eta); lam2=float(eta)*self.n
        for it in range(maxit):
            rhs=PTY+rho*(D1.T@(z1-u1)+D2.T@(z2-u2))
            G=self.lu.solve(np.asarray(rhs))
            q1=D1@G+u1; q2=D2@G+u2
            z1n=soft(q1,lam1/rho); z2n=soft(q2,lam2/rho)
            r=max(np.max(np.abs(D1@G-z1n)),np.max(np.abs(D2@G-z2n)))
            u1+=D1@G-z1n; u2+=D2@G-z2n; z1,z2=z1n,z2n
            if r<tol and it>25: break
        coef=G.reshape(self.n,self.K,m)
        pred=np.einsum('tk,tkm->tm',self.Pi,coef)
        if one:pred=pred[:,0]
        return pred,coef,it+1

def full_trend_fit(Pi,Y,eta):
    n=len(Pi); sol=CachedMaskedTrend(Pi,np.arange(n),rho=2.0)
    return sol.fit(Y,eta,maxit=180,tol=2e-4)

def complete_coeff(coeff, blocks, fold_r, R, train_idx):
    C=coeff.copy(); tr=np.sort(np.asarray(train_idx,int))
    for b in blocks:
        pieces=np.array_split(np.asarray(b,int),R); v=pieces[fold_r]
        if len(v)==0: continue
        lc=tr[tr<int(v[0])]; rc=tr[tr>int(v[-1])]
        left=int(lc[-1]) if len(lc) else None; right=int(rc[0]) if len(rc) else None
        for t in v:
            t=int(t)
            if left is not None and right is not None:
                a=(t-left)/(right-left); C[t]=(1-a)*coeff[left]+a*coeff[right]
            elif left is not None: C[t]=coeff[left]
            elif right is not None: C[t]=coeff[right]
    return C

def joint_mean_cv(Pi,X,Y,blocks,folds,R=5,eta_grid=ETA_GRID):
    W=np.column_stack([Y,X]); mean=W.mean(axis=0); scale=np.sqrt(np.mean((W-mean)**2,axis=0)); scale=np.maximum(scale,1e-6)
    Ws=(W-mean)/scale
    fold_solvers=[CachedMaskedTrend(Pi,tr,rho=2.0) for tr,va in folds]
    losses=np.zeros(len(eta_grid)); fold_cache={}
    for r,((tr,va),sol) in enumerate(zip(folds,fold_solvers)):
        preds=[]
        for j,eta in enumerate(eta_grid):
            _,coef,_=sol.fit(Ws,float(eta))
            cc=complete_coeff(coef,blocks,r,R,tr)
            pred=np.einsum('tk,tkm->tm',Pi,cc)
            err=(Ws[va]-pred[va])**2
            losses[j]+=float(np.max(np.mean(err,axis=0)))/R
            preds.append(pred)
        fold_cache[r]=preds
    j=int(np.argmin(losses)); eta=float(eta_grid[j])
    pred_full,coef_full,it=full_trend_fit(Pi,Ws,eta)
    mu_full=mean+scale*pred_full
    mu_folds=[mean+scale*fold_cache[r][j] for r in range(R)]
    return mu_full,mu_folds,eta,losses,it

def lasso_lambda_grid(n,p,cs=LASSO_CS):
    return np.asarray(cs,float)*np.sqrt(np.log(max(p,2))/max(n,1))

def fit_lasso(X,Y,lam):
    mod=Lasso(alpha=float(lam),fit_intercept=False,max_iter=5000,tol=1e-6).fit(X,Y)
    return mod.coef_

def lasso_cv_foldresid(X,Y,mu_folds,folds,mu_full,cs=LASSO_CS):
    n,p=X.shape; lam_grid=lasso_lambda_grid(n,p,cs); losses=[]
    for lam in lam_grid:
        ll=[]
        for r,(tr,va) in enumerate(folds):
            mu=mu_folds[r]; Yr=Y-mu[:,0]; Xr=X-mu[:,1:]
            bh=fit_lasso(Xr[tr],Yr[tr],float(lam)); ll.append(float(np.mean((Yr[va]-Xr[va]@bh)**2)))
        losses.append(np.mean(ll))
    j=int(np.argmin(losses)); lam=float(lam_grid[j]); Yr=Y-mu_full[:,0]; Xr=X-mu_full[:,1:]
    return fit_lasso(Xr,Yr,lam),lam,np.asarray(losses),Xr,Yr

def omega_fixed(X,blocks,m_n,c=1.0,inner_jobs=1):
    n,p=X.shape; G=len(blocks)
    scale=np.sqrt(np.mean(X*X,axis=0)); scale=np.maximum(scale,1e-6); Z=X/scale
    S=np.stack([Z[b].T@Z[b]/len(b) for b in blocks])
    l2=float(c)*np.sqrt(np.log(max(p,2))/m_n); l1=l2/np.sqrt(G)
    Og=joint_common_unique_safe(S,l1,l2,G**-.5,n_jobs=inner_jobs,time_limit=8.0)
    if Og is None:return None,None
    Dinv=np.diag(1.0/scale); OO=np.stack([Dinv@Og[g]@Dinv for g in range(G)])
    return path_from_blocks(OO,blocks,n),dict(lam1=l1,lam2=l2)

def block_rule(n,p):
    return min(int(np.ceil((n*n*np.log(max(p,2)))**(1/3))), int(np.floor(n/2)))
def make_blocks_exact(n,m_n):
    G=int(np.ceil(n/m_n)); return [np.asarray(b,dtype=int) for b in np.array_split(np.arange(n,dtype=int),G) if len(b)]
def folds_within_blocks_exact(blocks,R,buffer):
    n=int(max(int(b[-1]) for b in blocks)+1); all_idx=np.arange(n,dtype=int); out=[]
    split_blocks=[[np.asarray(v,dtype=int) for v in np.array_split(b,R)] for b in blocks]
    for r in range(R):
        pieces=[ss[r] for ss in split_blocks if len(ss[r])]; va=np.concatenate(pieces) if pieces else np.array([],dtype=int)
        excluded=np.zeros(n,dtype=bool)
        for v in pieces:
            lo=max(0,int(v[0])-int(buffer)); hi=min(n,int(v[-1])+int(buffer)+1); excluded[lo:hi]=True
        out.append((all_idx[~excluded],va))
    return out

def gen_plm(seed,n=200,p=40,s=5,tau=.5,delta=0.0,cov='smooth',rho_x=.45,heavy=True,nuis='mixed'):
    rng=np.random.default_rng(seed); k0=int(np.floor(n*tau)); u=np.arange(n)/n
    z=rng.uniform(-1,1,n); Pi=np.c_[np.ones(n),z,0.5*(3*z*z-1)]; K=Pi.shape[1]
    load=rng.normal(0,.28,(K,p)); load[0]*=.55
    A=np.empty((n,K,p)); phase=np.arange(K)[:,None]*.55+np.arange(p)[None,:]*.09
    for t in range(n):
        A[t]=load*(1+.28*np.sin(2*np.pi*u[t]+phase))
        if nuis in ('mixed','jump') and t>=int(.68*n): A[t,0,:max(2,p//3)]+=.18
    muX=np.einsum('tk,tkp->tp',Pi,A)
    XR=np.zeros((n,p)); Sig=[]; Om=[]
    Q0=sigma_target(0,n,p,cov); L=np.linalg.cholesky(Q0); XR[0]=L@rng.standard_normal(p); S=Q0.copy(); Sig.append(S); Om.append(np.linalg.inv(S))
    for t in range(1,n):
        Q=sigma_target(t,n,p,cov); L=np.linalg.cholesky(Q)
        XR[t]=rho_x*XR[t-1]+np.sqrt(1-rho_x**2)*(L@rng.standard_normal(p))
        S=rho_x**2*S+(1-rho_x**2)*Q; Sig.append(S.copy()); Om.append(np.linalg.inv(S))
    X=muX+XR; Sig=np.stack(Sig); Om=np.stack(Om)
    b1=np.zeros(p); base=np.array([.8,-.65,.55,-.45,.35]); b1[:s]=base[:s]
    b2=b1.copy(); signs=np.resize(np.array([1.,-1.,1.,-1.,1.]),s); b2[:s]+=delta*signs[:s]
    Bpath=np.tile(b1,(n,1)); Bpath[k0:]=b2
    gc=np.zeros((n,K)); gc[:,0]=.35*np.sin(2*np.pi*u);gc[:,1]=.48+.20*np.cos(2*np.pi*u);gc[:,2]=-.22
    if nuis in ('mixed','jump'): gc[int(.38*n):,0]+=.38
    g=np.einsum('tk,tk->t',Pi,gc)
    scale=.78+.25*(1+np.sin(2*np.pi*u))/2; scale*=.88+.12*np.minimum(3,np.abs(XR[:,0]))
    e=(rng.standard_t(5,n)/np.sqrt(5/3)) if heavy else rng.standard_normal(n); eps=scale*e
    Y=np.einsum('tp,tp->t',X,Bpath)+g+eps
    muY=np.einsum('tp,tp->t',muX,Bpath)+g
    bref=tau*b1+(1-tau)*b2
    return Pi,X,Y,muX,muY,Om,Sig,bref,k0

def scenarios():
    out=[
      dict(name='H0_stable_N',tau=.5,C=0,cov='stable',rho_x=.15,heavy=False,nuis='smooth'),
      dict(name='H0_smooth_t5',tau=.5,C=0,cov='smooth',rho_x=.45,heavy=True,nuis='mixed'),
      dict(name='H0_jump_t5',tau=.5,C=0,cov='jump',rho_x=.45,heavy=True,nuis='mixed')]
    for C in (2.5,3.5,4.5,5.5):
        tag=str(C).replace('.','')
        out += [
          dict(name=f'H1_smooth_C{tag}',tau=.5,C=C,cov='smooth',rho_x=.45,heavy=True,nuis='mixed'),
          dict(name=f'H1_jump_C{tag}',tau=.5,C=C,cov='jump',rho_x=.45,heavy=True,nuis='mixed')]
    return out

def run_one(seed,scenario,n=200,p=40,s=5,R=5,Bboot=500,inner_jobs=1):
    st=time.time(); C=scenario['C']; delta=C*np.sqrt(np.log(max(p,2))/n)
    Pi,X,Y,muX,muY,Om,Sig,bref,k0=gen_plm(seed,n,p,s,scenario['tau'],delta,scenario['cov'],scenario['rho_x'],scenario['heavy'],scenario['nuis'])
    m=block_rule(n,p); blocks=make_blocks_exact(n,m); G=len(blocks); buf=max(1,int(np.floor(n/(4*R*G)))); folds=folds_within_blocks_exact(blocks,R,buf)
    muW,muWfold,eta,eta_losses,it=joint_mean_cv(Pi,X,Y,blocks,folds,R,ETA_GRID)
    bh,blam,b_losses,Xr,Yr=lasso_cv_foldresid(X,Y,muWfold,folds,muW,LASSO_CS)
    Oh,odiag=omega_fixed(Xr,blocks,m,1.0,inner_jobs)
    if Oh is None:return dict(failed=1,seed=seed,scenario=scenario['name'])
    rng=np.random.default_rng(seed+101101); xi=rng.standard_normal((Bboot,n-1))
    score=np.einsum('tij,tj->ti',Oh,Xr)*(Yr-Xr@bh)[:,None]
    T,crit,pv,kh=calc_stat_boot(score,q0=Q0_DEFAULT,B=Bboot,xi=xi)
    return dict(failed=0,seed=seed,scenario=scenario['name'],method='v103',reject=int(pv<=.05),pvalue=pv,khat=kh,locerr=abs(kh-k0),T=T,crit=crit,n=n,p=p,s=s,R=R,Bboot=Bboot,C=C,delta=delta,tau=scenario['tau'],cov=scenario['cov'],rho_x=scenario['rho_x'],heavy=scenario['heavy'],nuis=scenario['nuis'],m=m,G=G,buffer=buf,eta=eta,beta_lambda=blam,eta_boundary=int(eta in (ETA_GRID[0],ETA_GRID[-1])),omega_mse=float(np.mean((Oh-Om)**2)),muX_mse=float(np.mean((muW[:,1:]-muX)**2)),muY_mse=float(np.mean((muW[:,0]-muY)**2)),beta_l2=float(np.linalg.norm(bh-bref)),runtime=time.time()-st)

def summarize(d):
    good=d[d.failed==0].copy(); rows=[]
    for (scenario,method),g in good.groupby(['scenario','method'],sort=False):
        q=float(g.reject.mean()); loc=g.loc[g.reject==1,'locerr']
        rows.append(dict(
            scenario=scenario,method=method,reps=g.seed.nunique(),rejection=q,
            mcse=float(np.sqrt(q*(1-q)/len(g))),mean_p=float(g.pvalue.mean()),
            median_abs_error_rejected=float(loc.median()) if len(loc) else np.nan,
            mean_abs_error_rejected=float(loc.mean()) if len(loc) else np.nan,
            q90_abs_error_rejected=float(loc.quantile(.9)) if len(loc) else np.nan,
            muX_mse=float(g.muX_mse.mean()),muY_mse=float(g.muY_mse.mean()),
            beta_l2=float(g.beta_l2.mean()),omega_mse=float(g.omega_mse.mean()),
            eta_median=float(g.eta.median()),eta_boundary_rate=float(g.eta_boundary.mean()),
            beta_lambda_median=float(g.beta_lambda.median()),runtime=float(g.runtime.mean())))
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Generic v103 pipeline for externally supplied data.
# Used only by the fair linear-special-case comparison panel.
# The statistical steps are identical to run_one().
# -----------------------------------------------------------------------------
def run_v103_arrays(Pi, X, Y, k0, beta_reference=None, true_muX=None, true_muY=None,
                    true_Omega=None, scenario_name='external', R=R_DEFAULT,
                    Bboot=500, inner_jobs=1, bootstrap_seed=9317):
    st=time.time()
    Pi=np.asarray(Pi,float); X=np.asarray(X,float); Y=np.asarray(Y,float)
    n,p=X.shape
    m=block_rule(n,p); blocks=make_blocks_exact(n,m); G=len(blocks)
    buf=max(1,int(np.floor(n/(4*R*G))))
    folds=folds_within_blocks_exact(blocks,R,buf)
    muW,muWfold,eta,eta_losses,it=joint_mean_cv(Pi,X,Y,blocks,folds,R,ETA_GRID)
    bh,blam,b_losses,Xr,Yr=lasso_cv_foldresid(X,Y,muWfold,folds,muW,LASSO_CS)
    Oh,odiag=omega_fixed(Xr,blocks,m,1.0,inner_jobs)
    if Oh is None:
        return dict(failed=1,scenario=scenario_name,method='v103')
    rng=np.random.default_rng(int(bootstrap_seed))
    xi=rng.standard_normal((Bboot,n-1))
    score=np.einsum('tij,tj->ti',Oh,Xr)*(Yr-Xr@bh)[:,None]
    T,crit,pv,kh=calc_stat_boot(score,q0=Q0_DEFAULT,B=Bboot,xi=xi)
    out=dict(
        failed=0,scenario=scenario_name,method='v103',reject=int(pv<=.05),pvalue=pv,
        khat=int(kh),locerr=abs(int(kh)-int(k0)),T=T,crit=crit,n=n,p=p,R=R,
        Bboot=Bboot,m=m,G=G,buffer=buf,eta=float(eta),beta_lambda=float(blam),
        eta_boundary=int(eta in (ETA_GRID[0],ETA_GRID[-1])),runtime=time.time()-st,
    )
    out['muX_mse']=float(np.mean((muW[:,1:]-true_muX)**2)) if true_muX is not None else np.nan
    out['muY_mse']=float(np.mean((muW[:,0]-true_muY)**2)) if true_muY is not None else np.nan
    out['beta_l2']=float(np.linalg.norm(bh-beta_reference)) if beta_reference is not None else np.nan
    out['omega_mse']=float(np.mean((Oh-true_Omega)**2)) if true_Omega is not None else np.nan
    return out
