import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('equal25_benchmark',ROOT/'scripts/run_equal25_a500_benchmark.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def market():
    dates=np.arange(np.datetime64('2024-01-01'),np.datetime64('2024-02-10'))
    return SimpleNamespace(dates=dates,codes=('A.SH','A.SZ','B.SH','C.SH'),
        issues=('A','A','B','C'),traded=np.full((40,4),100.),
        listed=np.full(4,np.datetime64('2023-01-01')),
        maturity=np.full(4,np.datetime64('2030-01-01')),
        delisted=np.full(4,np.datetime64('NaT')))


def test_cross_market_deduplication_and_trade_filter():
    m=market()
    m.traded[0:20,1]=np.nan
    m.traded[0:20,3]=np.nan
    m.traded[17:20,3]=100.
    assert module.candidates(m,19)==[0,2]


def test_future_quotes_do_not_change_current_universe():
    m=market();before=module.candidates(m,19)
    m.traded[20:]=np.nan
    assert module.candidates(m,19)==before


def test_not_yet_listed_and_matured_issues_excluded():
    m=market();m.listed[2]=np.datetime64('2024-01-25');m.maturity[3]=np.datetime64('2024-01-20')
    assert module.candidates(m,19)==[0]
