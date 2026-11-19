from datetime import date,timedelta
import json
from pathlib import Path
import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
import pytest
from cvar_portfolio.etf_rotation.multifactor import (FEATURES,factor_window,build_factors,
    samples_and_labels,training_rows,fit_predict)
from cvar_portfolio.etf_rotation.universe import SCHEMA

CONFIG=json.loads(Path('configs/etf-rotation-multifactor.json').read_text(encoding='utf-8'))

def test_factors_endpoints_and_missing_calendar_positions():
    r=np.array([.01,-.005]*30)
    f=factor_window(r)
    assert f['momentum60']==pytest.approx(np.prod(1+r)-1)
    assert f['volatility20']==pytest.approx(np.std(r[-20:],ddof=1))
    assert f['downside20']==pytest.approx(np.sqrt(np.mean(np.minimum(r[-20:],0)**2)))
    assert factor_window(list(r[:-1])) is None
    assert factor_window([None]+list(r[1:])) is None

def test_factor_prefix_and_future_perturbation():
    days=[date(2020,1,1)+timedelta(days=i) for i in range(90)]
    cal=pl.DataFrame({'trade_date':days})
    rows=pl.DataFrame([dict(date=d,group_id='g',daily_return=.01 if i%2 else -.004,valid=True) for i,d in enumerate(days)])
    full=build_factors(rows,cal)
    cut=days[75]
    altered=rows.with_columns(pl.when(pl.col('date')>cut).then(5.).otherwise(pl.col('daily_return')).alias('daily_return'))
    assert_frame_equal(full.filter(pl.col('date')<=cut),build_factors(altered,cal).filter(pl.col('date')<=cut))
    assert_frame_equal(full.filter(pl.col('date')<=cut),build_factors(rows.filter(pl.col('date')<=cut),cal.filter(pl.col('trade_date')<=cut)))

def test_label_freezes_signal_proxy_and_does_not_filter_unlabeled_prediction():
    d=date(2020,1,1); e=d+timedelta(days=1); s2=d+timedelta(days=7); x=s2+timedelta(days=1)
    factors=pl.DataFrame([dict(date=t,group_id='g',**{f:1. for f in FEATURES}) for t in (d,s2)])
    eligible=pl.DataFrame([dict(date=t,ts_code=c,group_id='g',asset_type='industry',history_count=300,
        amount20=20e6,vol60=.01,member_eligible=True,proxy_eligible=True,reason='eligible') for t,c in [(d,'A'),(s2,'B')]],schema=SCHEMA)
    scores=pl.DataFrame([dict(date=t,group_id='g',valid=True) for t in (d,s2)])
    schedule=pl.DataFrame({'signal_date':[d,s2],'execute_date':[e,x]})
    prices=pl.DataFrame([dict(trade_date=t,ts_code=c,unit_price=p,tradable=True) for t,c,p in [(e,'A',10.),(x,'A',11.),(x,'B',200.)]])
    table=samples_and_labels(factors,eligible,scores,schedule,prices)
    assert table.height==2
    assert table['label'][0]==pytest.approx(.1)
    assert table['label'][1] is None
    assert table['label_exit'][0]==x
    assert np.all(table.select(FEATURES).to_numpy()==0)

@pytest.mark.parametrize('kind',['ridge','lightgbm'])
def test_training_maturity_and_future_label_invariance(kind):
    start=date(2019,1,1); cut=start+timedelta(days=65)
    rows=[dict(signal_date=start+timedelta(days=i),execute_date=start+timedelta(days=i+1),
        label_exit=start+timedelta(days=i+6),group_id=str(g),label=float(np.sin(i+g)/100),
        **{f:float(np.cos(i+g+j)) for j,f in enumerate(FEATURES)}) for i in range(90) for g in range(3)]
    samples=pl.DataFrame(rows)
    train=training_rows(samples,cut,start)
    assert train['label_exit'].max()<cut
    assert train.filter(pl.col('signal_date')==cut-timedelta(days=6)).height==0
    future=samples.with_columns(pl.when(pl.col('label_exit')>=cut).then(999.).otherwise(pl.col('label')).alias('label'))
    changed=training_rows(future,cut,start)
    assert_frame_equal(train,changed)
    prediction=samples.filter(pl.col('signal_date')>=cut)
    _,a=fit_predict(train,prediction,kind,CONFIG)
    _,b=fit_predict(changed,prediction,kind,CONFIG)
    np.testing.assert_array_equal(a,b)


def test_first_prediction_year_includes_previous_december_signal(tmp_path):
    from cvar_portfolio.etf_rotation.multifactor_run import annual_predictions
    start=date(2019,1,1)
    dates=[start+timedelta(days=i*7) for i in range(40)]+[date(2020,12,28),date(2020,12,31),date(2021,1,8)]
    rows=[]
    for i,d in enumerate(dates):
        for g in range(3):
            rows.append(dict(signal_date=d,execute_date=(date(2021,1,4) if d==date(2020,12,31) else d+timedelta(days=1)),
                label_exit=d+timedelta(days=7),group_id=str(g),label=(i+g)%7/100,
                **{f:(i+g+j)%11/20-.25 for j,f in enumerate(FEATURES)}))
    table=pl.DataFrame(rows)
    config=dict(CONFIG,prediction_years=[2021])
    pred,fits=annual_predictions(table,config,tmp_path)
    assert len(fits)==2
    assert all(r['fit_as_of']==date(2020,12,31) and r['last_label_exit']<date(2020,12,31) for r in fits)
    assert pred['signal_date'].min()==date(2020,12,31)
    assert pred.height==18  # Two dates, three groups, three methods.


def test_model_scores_preserve_the_original_positive_momentum_filter():
    from cvar_portfolio.etf_rotation.multifactor_run import score_table
    from cvar_portfolio.etf_rotation.signals import SCORE_SCHEMA
    d=date(2021,1,8)
    base=pl.DataFrame([dict(date=d,group_id=g,return60=r,vol60=.01,score=0.,valid=True,reason='valid')
        for g,r in [('positive',.1),('negative',-.1)]],schema=SCORE_SCHEMA)
    prediction=pl.DataFrame([dict(signal_date=d,group_id=g,prediction=p,method='ridge')
        for g,p in [('positive',-100.),('negative',100.)]])
    actual=score_table(base,prediction,'ridge')
    assert actual['return60'].to_list()==base['return60'].to_list()
    assert actual['score'].to_list()==[-100.,100.]
