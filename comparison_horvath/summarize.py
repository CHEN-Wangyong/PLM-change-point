#!/usr/bin/env python3
"""Size, power and localization comparison on EXACT shared (id, method) pairs."""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def summarize(raw:pd.DataFrame):
    required={'id','method','n','p','rho_x','C_delta','status','reject','khat','k0','runtime_s'}
    if required-set(raw.columns):raise ValueError('Missing fields '+str(required-set(raw.columns)))
    if raw.duplicated(['id','method']).any():raise ValueError('Duplicate id/method')
    if not raw.empty and set(raw.p)!={100}:raise ValueError('Expected p=100')
    rows=[]
    for (method,n,rho,C),g in raw.groupby(['method','n','rho_x','C_delta'],sort=True):
        ok=g[g.status=='ok'].copy()
        n_ok=len(ok);n_err=len(g)-n_ok
        rej=pd.to_numeric(ok.reject,errors='coerce')
        if rej.isna().any() or not set(rej).issubset({0,1}):raise ValueError('Invalid reject')
        p_rej=float(rej.mean()) if n_ok else np.nan
        se=float(np.sqrt(p_rej*(1-p_rej)/n_ok)) if n_ok else np.nan
        loc=np.nan;n_loc=0
        if C>0:
            accepted=ok[rej==1]
            vals=pd.to_numeric(accepted.khat,errors='coerce')
            if vals.isna().any():raise ValueError('Rejected case has no localization estimate')
            n_loc=len(accepted)
            if n_loc:
                loc=float(np.median(np.abs(vals.to_numpy()-accepted.k0.to_numpy())/n))
        rows.append(dict(method=method,n=n,p=100,rho_x=rho,C_delta=C,
            n_attempted=len(g),n_success=n_ok,n_errors=n_err,
            empirical_size=p_rej if C==0 else np.nan,
            empirical_power=p_rej if C>0 else np.nan,
            rejection_probability=p_rej,mcse=se,
            n_rejected_for_localization=n_loc if C>0 else np.nan,
            median_localization_error_given_rejection=loc,
            mean_runtime_s=float(pd.to_numeric(ok.runtime_s).mean()) if n_ok else np.nan))
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default='outputs/n200/results.csv')
    ap.add_argument('--out',default=None)
    a=ap.parse_args();path=Path(a.input)
    if not path.is_file():ap.error('Missing file '+str(path))
    z=summarize(pd.read_csv(path,keep_default_na=False))
    dest=Path(a.out) if a.out else path.with_name('summary_size_power_localization.csv')
    z.to_csv(dest,index=False)
    print(z.to_string(index=False));print('Saved:',dest)
    if not z.empty and z.n_errors.sum():print('WARNING: Some method runs failed; never treat failures as non-rejections.')

if __name__=='__main__':main()
