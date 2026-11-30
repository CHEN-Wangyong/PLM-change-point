#!/usr/bin/env python3
"""Launch the original experiment drivers with the paper's formal settings.
Explicitly select a study; --dry-run only prints commands.
"""
from pathlib import Path
import argparse
import itertools
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
NS = (150,200,300,400)
PS = (50,100,200)
SC = ('S1','S2','S3')
STUDIES = ('main','location','error','dependence','runtime','horvath','liu')


def commands(study, output, jobs):
    semi=ROOT/'semiparametric'; target=output/'semiparametric'
    common=['--reps','500','--B','500','--R','5','--jobs',str(jobs),'--batch-size',str(max(1,jobs))]
    def sem(file, *args):
        return semi, [sys.executable, file, *map(str,args)]
    if study=='main':
        for n,p,s in itertools.product(NS,PS,SC):
            yield sem('run_np_grid_cell.py','--n',n,'--p',p,'--scenario',s,'--tau0',.5,*common,'--outdir',target/'np_grid')
    elif study=='location':
        for s,t in itertools.product(SC,(.25,.75)):
            yield sem('run_location_cell.py','--scenario',s,'--tau0',t,*common,'--outdir',target/'location_grid')
    elif study=='error':
        for e in ('normal','t3','contaminated_normal'):
            yield sem('run_error_cell_FIXED.py','--error',e,*common,'--outdir',target/'error_grid')
    elif study=='dependence':
        for r in (0.,.60):
            yield sem('run_dependence_cell.py','--rho',r,*common,'--outdir',target/'dependence_grid')
    elif study=='runtime':
        yield sem('run_runtime_study_FINAL.py','--all','--reps',30,'--R',5,'--B',500,'--outdir',target/'runtime_study')
    elif study=='horvath':
        for n in (200,300):
            yield ROOT/'comparison_horvath',[sys.executable,'run_compare.py','--methods','both','--n',str(n),'--reps','500','--Cs','0,2,3,4,5,6,7,8','--rhos','0,0.35,0.60','--seedbase','20261115','--bb-reps','10000','--bb-grid','1000','--Bboot','500','--jobs',str(jobs),'--blas-threads','1','--out',str(output/'horvath'/f'n{n}'),'--stop-on-error']
    elif study=='liu':
        for n in (200,300):
            yield ROOT/'comparison_liu',[sys.executable,'run_liu_compare.py','--n',str(n),'--reps','500','--Cs','0,2,3,4,5,6,7,8','--rhos','0,0.35,0.60','--seedbase','20261115','--B','100','--alpha','0.05','--trim','0.15','--scan-step','1','--c-node','1','--c-seg','1','--jobs',str(jobs),'--blas-threads','1','--out',str(output/'liu'/f'n{n}'),'--stop-on-error']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study',choices=(*STUDIES,'all'),required=True)
    ap.add_argument('--jobs',type=int,default=2)
    ap.add_argument('--out',type=Path,default=ROOT/'runs')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args(); output=args.out.resolve()
    if args.jobs<1: ap.error('--jobs must be positive')
    if output == ROOT or output.is_relative_to(ROOT/'archived_results') or output.is_relative_to(ROOT/'reported_results') or output.is_relative_to(ROOT/'reference_figures'):
        ap.error('Use a separate output directory, not the repository root or archived materials.')
    selected=STUDIES if args.study=='all' else (args.study,)
    for study in selected:
        for cwd,cmd in commands(study,output,args.jobs):
            print(f'[{study}] {shlex.join(cmd)} (cwd: {cwd.name})',flush=True)
            if not args.dry_run: subprocess.run(cmd,cwd=cwd,check=True)

if __name__=='__main__':main()
