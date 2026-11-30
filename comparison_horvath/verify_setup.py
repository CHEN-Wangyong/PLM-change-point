#!/usr/bin/env python3
"""Quick dependency and source-integrity check, without running Monte Carlo."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
ORIGINAL_SHA={
    'dgp_semiparametric.py':'493c7292cdcef16697dc79d0195813c353aef506cb7cd3fdc83d64752a50edf4',
    'semiparametric_runner.py':'7697cb8e9ac2bb52d2314b9a4201048af940404ebdc346fee43ac0279cb9d3b5',
    'v103_core.py':'3017ea8382900f6b8824d8bb2addb264f4663966f7e490357cf811843add2d5d'
}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--core-dir',default=None,help='Path to folder containing original v103_core.py')
    a=ap.parse_args()
    print('Python:',sys.version.split()[0]);print('Project:',ROOT)
    for pkg in ('numpy','pandas','scipy','sklearn','joblib'):
        spec=importlib.util.find_spec(pkg)
        print(pkg, 'OK' if spec is not None else 'MISSING')
        if spec is None:raise SystemExit('Install the missing Python packages before running')
    for name,sha in ORIGINAL_SHA.items():
        got=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        print(name,'UNCHANGED' if got==sha else 'DIFFERS FROM UPLOADED COPY')
        if got!=sha:raise SystemExit('Original Proposed source file was modified: '+name)
    core=ROOT/'v103_core.py'
    if a.core_dir:core=Path(a.core_dir).expanduser().resolve()/'v103_core.py'
    print('Proposed original v103_core.py:', str(core) if core.is_file() else 'NOT FOUND')
    if core.is_file():
        from proposed_adapter import load_core_and_runner
        load_core_and_runner(a.core_dir)
        print('Proposed dependency import PASSED')
    else:
        raise SystemExit('Bundled original Proposed core missing; package is incomplete')
    print('Environment and uploaded source check PASSED.')

if __name__=='__main__':main()
