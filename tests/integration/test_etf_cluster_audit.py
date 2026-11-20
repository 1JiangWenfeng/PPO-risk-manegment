import copy
from pathlib import Path
import numpy as np
import polars as pl
import pytest
from test_etf_cluster_run import synthetic
from cvar_portfolio.etf_rotation import cluster,cluster_audit as a,cluster_run as m
from cvar_portfolio.etf.artifacts import read_json,atomic_json


@pytest.fixture
def bundle(synthetic):
    root,cfg,data=synthetic; parent=root/'artifacts/etf-industry-rotation'
    m.preflight(Path('cfg'),parent/'pre'); m.run(Path('cfg'),parent/'run',parent/'pre/freeze.json')
    return parent/'run',cfg,data


@pytest.mark.parametrize('kind',['correlation','members','selected','future_window','target','score','allocation','vol','missing'])
def test_independent_tamper_rejected(bundle,kind):
    out,cfg,_=bundle
    if kind in ['correlation','members','selected','future_window']:
        p=out/'cluster-evidence.json'; e=read_json(p); s=e['signals'][0]
        if kind=='correlation': s['correlations'][0]['correlation']-=.1
        elif kind=='members': s['clusters'][0]['members'].pop()
        elif kind=='selected': s['selected'].append('b')
        else: s['window_dates'][-1]='2024-01-01'
        atomic_json(p,e)
    elif kind=='target':
        p=out/'vol-targets.json'; e=read_json(p); e[0]['weights']['bond']='.99'; atomic_json(p,e)
    elif kind in ['score','allocation']:
        p=out/('scores-cluster.parquet' if kind=='score' else 'allocation.parquet'); t=pl.read_parquet(p)
        t.with_columns((pl.col('score' if kind=='score' else 'weight')+.01)).write_parquet(p)
    elif kind=='vol':
        p=out/'vol-decisions.json'; e=read_json(p); e[0]['scale']=.1; atomic_json(p,e)
    else: (out/'cluster-evidence.json').unlink()
    with pytest.raises((ValueError,FileNotFoundError)): a.audit_cluster_run(out,cfg,out)


def test_injected_production_cluster_bug_is_caught(synthetic,monkeypatch):
    root,cfg,_=synthetic; parent=root/'artifacts/etf-industry-rotation'; m.preflight(Path('cfg'),parent/'pre')
    monkeypatch.setattr(cluster,'_partition',lambda groups,corr,cfg:([(g,) for g in groups],[]))
    with pytest.raises(ValueError,match='cluster_audit'): m.run(Path('cfg'),parent/'wrong',parent/'pre/freeze.json')
    state=read_json(parent/'wrong/manifest.json')
    assert state['status']=='failed' and state['completed_accounts']==2


def test_audit_never_calls_production_cluster(bundle,monkeypatch):
    out,cfg,_=bundle
    monkeypatch.setattr(cluster,'_partition',lambda *a:pytest.fail('production partition called'))
    monkeypatch.setattr(cluster,'build_cluster_selection',lambda *a:pytest.fail('production selection called'))
    assert a.audit_cluster_run(out,cfg,out)['status']=='passed'


def test_future_returns_and_prices_do_not_change_earlier_target(synthetic):
    _,cfg,data=synthetic; cutoff=data['schedule']['signal_date'][0]
    changed=copy.deepcopy(data)
    changed['returns']=changed['returns'].with_columns(pl.when(pl.col('date')>cutoff).then(pl.col('daily_return')*17).otherwise(pl.col('daily_return')).alias('daily_return'))
    changed['prices']=changed['prices'].with_columns(pl.when(pl.col('trade_date')>cutoff).then(pl.col('unit_price')*3).otherwise(pl.col('unit_price')).alias('unit_price'))
    original=a.rebuild(data,cfg); altered=a.rebuild(changed,cfg)
    assert original[1]['signals'][0]==altered[1]['signals'][0]
    assert original[3][cutoff.isoformat()]==altered[3][cutoff.isoformat()]
    mask,evidence=cluster.build_cluster_selection(data,cfg); mask2,evidence2=cluster.build_cluster_selection(changed,cfg)
    assert evidence['signals'][0]==evidence2['signals'][0]


def test_distinct_clusters_preserve_original_allocation_and_sizing(synthetic):
    from cvar_portfolio.etf_rotation.trend_targets import build_reference_targets
    from cvar_portfolio.etf_rotation.risk_policy import PriceHistory
    _,cfg,data=synthetic
    data['returns']=data['returns'].with_columns(pl.when(pl.col('group_id')=='b').then(-pl.col('daily_return')).otherwise(pl.col('daily_return')).alias('daily_return'))
    masked,evidence=cluster.build_cluster_selection(data,cfg)
    assert all(s['selected']==s['original_top3'] and len(s['clusters'])==2 for s in evidence['signals'])
    history=PriceHistory(data['prices'],data['calendar']['trade_date'].to_list())
    args=(data['eligible'],data['schedule'],history,data['treasury'],cfg)
    before=build_reference_targets(data['reference_scores'],*args); after=build_reference_targets(masked,*args)
    assert before[0]==after[0] and before[1]==after[1] and before[2].equals(after[2]) and before[3]==after[3]


def test_actual_unknown_groups_are_separate():
    from cvar_portfolio.etf_rotation.cluster_report import actual_duplicates
    account=dict(positions=[dict(date='2021-01-01',ts_code=c,group_id=g,value='1',asset_type='equity') for c,g in [('x','a'),('y','b'),('z','unknown')]])
    rows=actual_duplicates(account,[dict(signal_date='2021-01-01',clusters=[dict(cluster_id='a',members=['a','b'])])])
    assert rows[0]['duplicate_clusters']=={'a':['x','y']} and rows[0]['unknown_codes']==['z']


def test_selected_scan_order_tamper_detected(synthetic):
    root,cfg,data=synthetic; parent=root/'artifacts/etf-industry-rotation'
    data['returns']=data['returns'].with_columns(pl.when(pl.col('group_id')=='b').then(-pl.col('daily_return')).otherwise(pl.col('daily_return')).alias('daily_return'))
    m.preflight(Path('cfg'),parent/'pre'); out=parent/'ordered'
    m.run(Path('cfg'),out,parent/'pre/freeze.json')
    e=read_json(out/'cluster-evidence.json'); assert len(e['signals'][0]['selected'])==2
    e['signals'][0]['selected'].reverse(); atomic_json(out/'cluster-evidence.json',e)
    with pytest.raises(ValueError,match='selected'): a.audit_cluster_run(out,cfg,out)


def test_postseal_identity_and_output_change_rejected(bundle,monkeypatch):
    out,_,_=bundle
    monkeypatch.setattr(m,'identity',lambda *a:dict(synthetic='changed'))
    with pytest.raises(ValueError,match='identity_changed'): m.audit_completed(out)
    (out/'report.md').unlink()
    with pytest.raises(ValueError,match='outputs_changed'): m.audit_completed(out)


def test_report_distinguishes_rejected_receipts_and_fees(bundle,monkeypatch):
    from cvar_portfolio.etf_rotation import cluster_report as report
    out,cfg,data=bundle; original=report._load
    def load(*args):
        account,frozen,metrics=original(*args)
        account['fills'].append(dict(status='rejected',fee='999999',date=frozen['days'][0]))
        return account,frozen,metrics
    monkeypatch.setattr(report,'_load',load); monkeypatch.setattr(report,'_plots',lambda *args:None)
    before=read_json(out/'summary.json')['execution']
    after=report.report(out,cfg,data['roots'])['execution']
    for name in before:
        assert after[name]['rejected']==before[name]['rejected']+1
        assert after[name]['filled']==before[name]['filled'] and after[name]['fees']==before[name]['fees']
