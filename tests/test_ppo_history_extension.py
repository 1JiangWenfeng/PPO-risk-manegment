import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_ppo_history_extension import market_features, early_versions, FIELDS
from cvar_portfolio.multiasset_ppo.data import original_modules


def sample():
    dates=pd.bdate_range('2016-01-04',periods=180).strftime('%Y%m%d').astype(int).to_numpy()
    rng=np.random.default_rng(7)
    close=100*np.cumprod(1+rng.normal(0,.01,(180,12)),axis=0)
    quotes={name:close.copy() for name in FIELDS}
    quotes['volume'][10:15,0]=0
    return dates,quotes


def test_extended_features_match_original_formulas():
    dates,q=sample()
    eligible=np.logical_and.reduce([np.isfinite(q[k])&(q[k]>0) for k in FIELDS])
    returns=np.full(q['close'].shape,np.nan)
    returns[:-1]=q['close'][1:]/q['close'][:-1]-1
    ref,_=original_modules()
    expected=ref.market_features(dates,eligible,returns)
    actual=market_features(dates,q)
    pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=0,atol=1e-12)


def test_future_quote_changes_do_not_modify_feature_prefix():
    dates,q=sample();first=market_features(dates,q)
    changed={k:v.copy() for k,v in q.items()}
    for v in changed.values():v[125:]*=3
    second=market_features(dates,changed)
    pd.testing.assert_frame_equal(first.loc[first.date<dates[125]],second.loc[second.date<dates[125]])


def test_early_model_versions_use_past_year_and_actual_calendar():
    dates=pd.bdate_range('2016-01-04','2020-12-31').strftime('%Y%m%d').astype(int).to_numpy()
    versions=early_versions(dates)
    assert [v['version_year'] for v in versions]==[2018,2019]
    for v in versions:
        assert v['earlystop_start']<v['cutoff']<v['score_start']<=v['score_end']
        assert v['score_start'].year==v['version_year']+1
