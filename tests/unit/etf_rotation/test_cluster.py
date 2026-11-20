from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
import json

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.etf_rotation.cluster import load_config, load_inputs, build_cluster_selection
from cvar_portfolio.etf_rotation.signals import SCORE_SCHEMA, RETURN_SCHEMA
from cvar_portfolio.etf_rotation.universe import SCHEMA

CFG = load_config(Path('configs/etf-rotation-cluster.json'))


def sample(n=4):
    days = [date(2021,1,1)+timedelta(days=i) for i in range(65)]
    # Orthogonal centered vectors give exact known correlations.
    x = np.arange(60, dtype=float)
    basis = np.linalg.qr(np.column_stack([np.sin(x),np.cos(x),np.sin(2*x),np.cos(2*x)]) - np.column_stack([np.sin(x),np.cos(x),np.sin(2*x),np.cos(2*x)]).mean(axis=0))[0]
    vectors = [basis[:,0], basis[:,0], basis[:,1], -basis[:,0]][:n]
    day = days[59]
    scores = pl.DataFrame([dict(date=day,group_id=g,return60=.1,vol60=.01,score=float(10-i),valid=True,reason='valid') for i,g in enumerate('abcd'[:n])],schema=SCORE_SCHEMA)
    eligible = pl.DataFrame([dict(date=day,ts_code=g,group_id=g,asset_type='industry',history_count=252,amount20=10.,vol60=.01,member_eligible=True,proxy_eligible=True,reason='eligible') for g in 'abcd'[:n]],schema=SCHEMA)
    returns = pl.DataFrame([dict(date=d,group_id=g,daily_return=float(v[i%60]*.01),valid=True,reason='valid') for g,v in zip('abcd',vectors) for i,d in enumerate(days)],schema=RETURN_SCHEMA)
    return dict(reference_scores=scores,base_scores=scores.clone(),eligible=eligible,returns=returns,calendar=pl.DataFrame({'trade_date':days}),schedule=pl.DataFrame({'signal_date':[day],'execute_date':[days[60]]}))


def run(data):
    return build_cluster_selection(data,CFG)


def test_fixed_config_and_original_loader_binding(tmp_path,monkeypatch):
    altered=deepcopy(CFG); altered['cluster_window']=59
    p=tmp_path/'bad.json'; p.write_text(json.dumps(altered))
    with pytest.raises(ValueError,match='fixed_cluster_config'): load_config(p)
    p.write_text('{"version":1,"version":2}')
    with pytest.raises(ValueError,match='duplicate'): load_config(p)
    from cvar_portfolio.etf_rotation import trend_contract
    monkeypatch.setattr(trend_contract,'load_inputs',lambda cfg,root: cfg)
    old=load_inputs(CFG,tmp_path)
    assert old['version']=='etf_rule_trend_pair_v1' and old['sources']==CFG['sources']


def test_replenishes_preserves_scores_negative_correlation_and_evidence():
    data=sample(); before=data['reference_scores'].clone()
    after,e=run(data); s=e['signals'][0]
    assert s['selected']==['a','c','d']
    assert s['reasons']['b']=='same_cluster' and s['original_top3']==['a','b','c']
    assert s['added']==['d'] and s['removed']==['b']
    assert after.filter(pl.col('valid')).height==3
    assert before.select('date','group_id','score').equals(after.select('date','group_id','score'))
    assert len(s['window_dates'])==60 and s['window_dates'][-1]==str(data['schedule']['signal_date'][0])
    assert s['clusters']==[{'cluster_id':'a','members':['a','b']},{'cluster_id':'c','members':['c']},{'cluster_id':'d','members':['d']}]
    json.dumps(e,allow_nan=False)


def test_future_prefix_and_input_order_invariance():
    data=sample(); expected=run(data)[1]
    changed=deepcopy(data)
    day=data['schedule']['signal_date'][0]
    changed['returns']=changed['returns'].with_columns(pl.when(pl.col('date')>day).then(.9).otherwise(pl.col('daily_return')).alias('daily_return'))
    assert run(changed)[1]==expected
    changed['returns']=changed['returns'].filter(pl.col('date')<=day)
    changed['calendar']=changed['calendar'].filter(pl.col('trade_date')<=day)
    for k in ['returns','calendar','reference_scores','base_scores','eligible','schedule']: changed[k]=changed[k].reverse()
    assert run(changed)[1]==expected


@pytest.mark.parametrize('kind',['missing','null','invalid','zero','minus_one','duplicate','short','candidate'])
def test_fails_closed(kind):
    d=sample(1); r=d['returns']
    if kind=='missing': d['returns']=r.slice(1)
    if kind=='null': d['returns']=r.with_columns(pl.lit(None,dtype=pl.Float64).alias('daily_return'))
    if kind=='invalid': d['returns']=r.with_columns(pl.lit(False).alias('valid'))
    if kind=='zero': d['returns']=r.with_columns(pl.lit(.01).alias('daily_return'))
    if kind=='minus_one': d['returns']=r.with_columns(pl.lit(-1.).alias('daily_return'))
    if kind=='duplicate': d['returns']=pl.concat([r,r.head(1)])
    if kind=='short': d['calendar']=d['calendar'].slice(1)
    if kind=='candidate': d['base_scores']=d['base_scores'].with_columns(pl.lit(False).alias('valid'))
    with pytest.raises(ValueError): run(d)


@pytest.mark.parametrize('n,positive,expected',[(0,True,[]),(1,True,['a']),(2,True,['a']),(3,True,['a','c']),(3,False,[])])
def test_zero_one_two_groups_and_positive_momentum(n,positive,expected):
    d=sample(n)
    if not positive:
        d['reference_scores']=d['reference_scores'].with_columns(pl.lit(0.).alias('return60'))
    assert run(d)[1]['signals'][0]['selected']==expected


def test_complete_link_chain_tie_does_not_merge_endpoints():
    d=sample(3)
    x=np.arange(60); a=np.sin(x); a-=a.mean(); a/=np.linalg.norm(a)
    c=np.cos(x); c-=c.mean(); c-=a*np.dot(a,c); c/=np.linalg.norm(c)
    # A-B and B-C=.9, A-C=.62; deterministic tie chooses (a,b).
    vectors={'a':a,'b':.9*a+np.sqrt(.19)*c,'c':.62*a+np.sqrt(1-.62**2)*c}
    days=d['calendar']['trade_date'].to_list()
    d['returns']=pl.DataFrame([dict(date=day,group_id=g,daily_return=float(v[i%60]*.01),valid=True,reason='valid') for g,v in vectors.items() for i,day in enumerate(days)],schema=RETURN_SCHEMA)
    s=run(d)[1]['signals'][0]
    assert len(s['clusters'])==2 and max(len(c['members']) for c in s['clusters'])==2

def test_exact_tie_and_threshold_tolerance():
    from cvar_portfolio.etf_rotation.cluster import _partition
    corr=np.array([[1.,.9,.7],[.9,1.,.9],[.7,.9,1.]])
    clusters,merges=_partition(['a','b','c'],corr,CFG)
    assert clusters==[('a','b'),('c',)]
    assert merges[0]['left']==['a'] and merges[0]['right']==['b']
    for value,merged in [(.8-5e-13,True),(.8-2e-12,False)]:
        clusters,_=_partition(['a','b'],np.array([[1.,value],[value,1.]]),CFG)
        assert (len(clusters)==1)==merged


def test_proxy_amount_then_code_and_unselected_rows_preserved():
    d=sample(3)
    extra=d['eligible'].head(1).with_columns(pl.lit('aa').alias('ts_code'),pl.lit(20.).alias('amount20'))
    d['eligible']=pl.concat([d['eligible'],extra])
    out,e=run(d)
    assert e['signals'][0]['candidates'][0]['ts_code']=='aa'
    assert out.height==d['reference_scores'].height
    d['eligible']=d['eligible'].with_columns(pl.when(pl.col('group_id')=='a').then(False).otherwise(pl.col('proxy_eligible')).alias('proxy_eligible'))
    assert run(d)[1]['signals'][0]['reasons']['a']=='no_eligible_proxy'


def test_duplicate_score_and_schedule_keys_fail():
    for name in ['reference_scores','base_scores','schedule','calendar','eligible']:
        d=sample(); d[name]=pl.concat([d[name],d[name].head(1)])
        with pytest.raises(ValueError,match='duplicate'): run(d)
