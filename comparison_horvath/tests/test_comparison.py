from pathlib import Path
import sys
import types
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common_dgp import generate_family, family_seed
from jbes_test import BrownianBridgeCache, bartlett_hac, observed_statistic, jbes_test
from proposed_adapter import run_proposed_family
from summarize import summarize


def test_linear_dgp_pairing():
    d=generate_family(seed=1307,n=120,p=100,rho_x=.35,Cs=(0,5))
    assert d['X'].shape==(120,100)
    assert np.allclose(d['y'][0][:60],d['y'][5][:60])
    assert np.linalg.norm(d['y'][0][60:]-d['y'][5][60:])>0
    assert family_seed(10,200,.35,0)!=family_seed(10,200,0,0)
    assert d['k0']==60


def test_hac_bartlett_h1_only_contemporaneous():
    rng=np.random.default_rng(3);u=rng.normal(size=(70,3))
    expected=u.T@u/len(u)
    np.testing.assert_allclose(bartlett_hac(u,bandwidth=1),expected,rtol=1e-12,atol=1e-12)


def test_observed_score_stat_manual():
    n=40;k=np.arange(n)
    x=np.column_stack([np.ones(n),np.sin(.7*k)])
    r=np.random.default_rng(5).standard_normal(n)
    stat,idx,eig=observed_statistic(x,r,kappa=.35,h=1)
    assert 1<=idx<n and stat>0 and eig>0


def test_brownian_critical_cache(tmp_path):
    c=BrownianBridgeCache(tmp_path,reps=120,grid=100,seed=124)
    vals=c.maxima(120,2)
    assert vals.shape==(120,) and np.isfinite(vals).all()
    crit,p,reject=c.calibrate(120,2,float(np.median(vals)))
    assert crit>0 and .2<p<.8 and reject==0
    assert np.array_equal(vals,BrownianBridgeCache(tmp_path,reps=120,grid=100,seed=124).maxima(120,2))


def test_single_jbes_pilot(tmp_path):
    d=generate_family(seed=235,n=120,p=100,rho_x=0,Cs=(0,5))
    bb=BrownianBridgeCache(tmp_path,reps=90,grid=120,seed=456)
    null=jbes_test(d['X'],d['y'][0],seed=235,bb=bb)
    assert null.m>=1 and null.T>0 and null.critical>0
    assert 1<=null.khat<120 and null.reject in (0,1)
    assert null.lambda_used==2*null.lambda_cv


def test_proposed_uses_exact_same_inputs_without_core(monkeypatch):
    import proposed_adapter
    family=generate_family(seed=94,n=120,p=100,rho_x=.35,Cs=(0.,5.))
    class FakeRunner:
        pass
    runner=FakeRunner()
    runner.generate_semiparametric_dataset=lambda **kw:None
    def run_conditions(seed,scenario,conditions,n,p,tau0,**kwargs):
        out=[]
        for C,structure in conditions:
            d=runner.generate_semiparametric_dataset(seed=seed,scenario=scenario,C_delta=C,structure=structure,n=n,p=p,tau0=tau0)
            np.testing.assert_array_equal(d['X'],family['X'])
            np.testing.assert_array_equal(d['Y'],family['y'][C])
            out.append(dict(failed=0,reject=1,khat=d['k0']))
        return out
    runner.run_conditions=run_conditions
    monkeypatch.setattr(proposed_adapter,'load_core_and_runner',lambda x:runner)
    got=run_proposed_family(family,[0.,5.])
    assert set(got)=={0.,5.}


def test_summary_keeps_failures_separate():
    rows=[]
    for method in ('JBES2024','Proposed'):
        for C in (0.,5.):
            for rep in range(3):
                rows.append(dict(id=f'rep{rep}_C{C}',method=method,n=120,p=100,rho_x=.35,C_delta=C,
                                 status='error' if rep==0 and method=='Proposed' else 'ok',
                                 reject='' if rep==0 and method=='Proposed' else (int(C>0)),
                                 khat=60 if C>0 else 40,k0=60,runtime_s=1.))
    z=summarize(pd.DataFrame(rows))
    assert len(z)==4
    assert z[z.method=='JBES2024'].n_errors.eq(0).all()
    assert z[z.method=='Proposed'].n_errors.eq(1).all()
    assert z[z.C_delta.eq(5.)].empirical_power.eq(1).all()
