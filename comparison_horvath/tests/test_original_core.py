from pathlib import Path
import hashlib
from proposed_adapter import load_core_and_runner

ROOT=Path(__file__).resolve().parents[1]

def test_original_core_is_bundled_and_identical():
    core=ROOT/'v103_core.py'
    assert core.is_file()
    assert hashlib.sha256(core.read_bytes()).hexdigest()=='3017ea8382900f6b8824d8bb2addb264f4663966f7e490357cf811843add2d5d'
    runner=load_core_and_runner()
    assert callable(runner.run_conditions)

def test_original_core_cusum_has_reasonable_shape():
    import numpy as np
    from v103_core import calc_stat_boot
    rng=np.random.default_rng(19)
    score=rng.normal(size=(50,7))
    T,crit,pv,kh=calc_stat_boot(score,B=30,xi=rng.normal(size=(30,49)))
    assert T>0 and crit>0 and 0<pv<=1 and 1<=kh<50
