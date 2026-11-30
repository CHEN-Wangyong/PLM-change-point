"""Pure protocol checks; the original Proposed core is tested separately."""
import csv
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_compare import FIELDS, iter_tasks, METHOD_JBES, METHOD_PROP, read_rows, save_rows, row_common
from jbes_test import BrownianBridgeCache


def test_resume_skips_all_finished_jobs(tmp_path):
    out=tmp_path/'results.csv'
    rows={}
    for rep in range(3):
        for C in (0.,5.):
            for method in (METHOD_JBES,METHOD_PROP):
                row=row_common(f'n200_rho0.350_rep{rep:05d}_C{C:.3f}',method,200,.35,C,123,100)
                row.update(status='ok',reject=int(C>0))
                rows[(row['id'],row['method'])]=row
    save_rows(out,rows)
    old=out.read_bytes()
    loaded=read_rows(out)
    jobs=list(iter_tasks(200,(.35,),(0.,5.),3,(METHOD_JBES,METHOD_PROP),loaded))
    assert jobs==[]
    save_rows(out,loaded)
    assert out.read_bytes()==old


def test_resume_recomputes_only_missing_method_condition(tmp_path):
    out=tmp_path/'results.csv'
    row=row_common('n200_rho0.000_rep00000_C0.000',METHOD_JBES,200,0,0,10,100)
    row.update(status='ok',reject=0)
    save_rows(out,{(row['id'],row['method']):row})
    jobs=list(iter_tasks(200,(0.,),(0.,5.),1,(METHOD_JBES,METHOD_PROP),read_rows(out)))
    assert len(jobs)==1
    assert jobs[0][3][0.]==[METHOD_PROP]
    assert jobs[0][3][5.]==[METHOD_JBES,METHOD_PROP]


def test_bridge_cache_file_is_valid_npy(tmp_path):
    bb=BrownianBridgeCache(tmp_path,reps=40,grid=80)
    val=bb.maxima(120,4)
    assert len(val)==40
    assert bb._file(120,4).is_file()
    assert bb._file(120,4).with_suffix('.lock').is_file()
    assert not list(tmp_path.glob('*.tmp'))
