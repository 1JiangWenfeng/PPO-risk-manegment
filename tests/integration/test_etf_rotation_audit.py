from copy import deepcopy
from datetime import date
from decimal import Decimal as D
import json
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.account import simulate_rotation
from cvar_portfolio.etf_rotation.audit import replay_account, audit_run

S=date(2021,1,8); A=date(2021,1,11); B=date(2021,1,12); C=date(2021,1,13)
def fixture():
    market={d:{'a':dict(price=D(p),observed=True,valid=True,tradable=True,asset_type='equity',group_id='g')} for d,p in [(S,'10'),(A,'9'),(C,'12')]}
    schedule=pl.DataFrame({'signal_date':[S],'execute_date':[A]})
    nxt={S:A,A:B,B:C,C:date(2021,1,14)}
    r=simulate_rotation([A,B,C],schedule,market,{S:{'a':D(1)}},D(100),D('.0005'),D('1'),nxt)
    return r,market,schedule,nxt

def replay(r,m,s,n):
    return replay_account(*(pl.DataFrame(r[k]) for k in ['orders','fills','positions','ledger']),D(100),D('.0005'),m,s,diagnostics=pl.DataFrame(r['diagnostics']),next_date=n,unit_step=D(1))

def test_independent_replay():
    r,m,s,n=fixture(); assert r['failure'] is None
    assert replay(r,m,s,n)['status']=='passed'

@pytest.mark.parametrize('change',['fee','quantity','future','early','extra','deleted','nav','sellable','stale'])
def test_tampering_rejected(change):
    r,m,s,n=fixture()
    if change=='fee': r['fills'][0]['fee']='0'
    if change=='quantity': r['fills'][0]['quantity']='1'
    if change=='future': r['positions'][0]['price_as_of']=C
    if change=='early': r['fills'][0]['date']=S
    if change=='extra': r['fills'].append(dict(r['fills'][0],order_id='unknown'))
    if change=='deleted': r['fills']=[]
    if change=='nav': r['ledger'][1]['nav']='999'
    if change=='sellable': r['positions'][0]['sellable']='9'
    if change=='stale': r['positions'][1]['price']='10'
    with pytest.raises(ValueError): replay(r,m,s,n)

def test_audit_run_json_contract(tmp_path):
    r,m,s,n=fixture()
    def encode(v):
        if isinstance(v,(date,D)): return str(v)
        raise TypeError()
    (tmp_path/'account.json').write_text(json.dumps(r,default=encode))
    frozen=dict(days=[str(A),str(B),str(C)],initial_cash='100',cost='.0005',unit_step='1',market=[dict(date=d,quotes=q) for d,q in m.items()],schedule=s.to_dicts(),next_date=[dict(date=d,next_date=e) for d,e in n.items()])
    (tmp_path/'audit-inputs.json').write_text(json.dumps(frozen,default=encode))
    from cvar_portfolio.etf_rotation.evaluation import evaluate_account
    evaluate_account(pl.DataFrame(r['ledger']),100, fills=pl.DataFrame(r['fills']),
        positions=pl.DataFrame(r['positions']),diagnostics=pl.DataFrame(r['diagnostics'])).write_parquet(tmp_path/'metrics.parquet')
    result = audit_run(tmp_path)
    assert result['status']=='passed' and result['metrics_audit']=='passed'
    r['fills'][0]['fee']='0'
    (tmp_path/'account.json').write_text(json.dumps(r,default=encode))
    with pytest.raises(ValueError): audit_run(tmp_path)


def test_disk_audit_retains_groups_first_observed_after_row100(tmp_path):
    from datetime import timedelta
    from cvar_portfolio.etf.artifacts import atomic_json
    from cvar_portfolio.etf_rotation.evaluation import evaluate_account
    days=[A+timedelta(days=i) for i in range(130)]
    m={S:{'a':dict(price=D(10),observed=True,valid=True,tradable=True,asset_type='equity',group_id='old')}}
    for i,d in enumerate(days):
        m[d]={'a':dict(price=D(9),observed=True,valid=True,tradable=True,asset_type='equity',
                      group_id='old' if i<105 else 'late_group')}
    s=pl.DataFrame({'signal_date':[S],'execute_date':[A]})
    n={S:A,**{d:d+timedelta(days=1) for d in days}}
    r=simulate_rotation(days,s,m,{S:{'a':D(1)}},D(100),D('.0005'),D('1'),n)
    assert r['failure'] is None
    atomic_json(tmp_path/'account.json',r)
    atomic_json(tmp_path/'audit-inputs.json',dict(initial_cash='100',cost='.0005',unit_step='1',days=days,
        market=[dict(date=d,quotes=q) for d,q in m.items()],schedule=s.to_dicts(),
        next_date=[dict(date=d,next_date=e) for d,e in n.items()]))
    evaluate_account(pl.DataFrame(r['ledger'],infer_schema_length=None),100,
        fills=pl.DataFrame(r['fills']),positions=pl.DataFrame(r['positions']),
        diagnostics=pl.DataFrame(r['diagnostics'])).write_parquet(tmp_path/'metrics.parquet')
    assert audit_run(tmp_path)['metrics_audit']=='passed'
    # Complete schema inference must not weaken rejection of a real missing group.
    r['ledger'][110]['actual_groups']={}
    atomic_json(tmp_path/'account.json',r)
    with pytest.raises(ValueError,match='held groups'):
        audit_run(tmp_path)

def test_cash_shortage_priority_and_deleted_rejection():
    market={S:{c:dict(price=D(10),observed=True,valid=True,tradable=True,asset_type='equity',group_id=c) for c in ['a','b']},A:{c:dict(price=D(20),observed=True,valid=True,tradable=True,asset_type='equity',group_id=c) for c in ['a','b']}}
    s=pl.DataFrame({'signal_date':[S],'execute_date':[A]}); nxt={S:A,A:B}
    r=simulate_rotation([A],s,market,{S:{'a':D('.6'),'b':D('.4')}},D(100),D(0),D(1),nxt)
    def check(obj):
        return replay_account(*(pl.DataFrame(obj[k]) for k in ['orders','fills','positions','ledger']),D(100),D(0),market,s,next_date=nxt,unit_step=D(1))
    assert [f['status'] for f in r['fills']]==['rejected','filled']
    assert check(r)['status']=='passed'
    bad=deepcopy(r); bad['fills'].reverse()
    with pytest.raises(ValueError,match='priority'): check(bad)
    bad=deepcopy(r); bad['fills']=bad['fills'][1:]
    with pytest.raises(ValueError,match='receipt'): check(bad)
    bad=deepcopy(r); bad['fills'][0].update(status='filled',reason=None)
    with pytest.raises(ValueError,match='decision'): check(bad)


def test_holiday_lifecycle_and_cash_zero_volatility():
    s=pl.DataFrame({'signal_date':[A],'execute_date':[B]})
    m={A:{'a':dict(price=D(10),observed=True,valid=True,tradable=True)}}
    n={A:B,C:date(2021,1,14)}
    r=simulate_rotation([A,C],s,m,{A:{'a':D(1)}},D(100),D(0),D(1),n)
    def check(obj):
        return replay_account(*(pl.DataFrame(obj[k]) for k in ['orders','fills','positions','ledger']),D(100),D(0),m,s,diagnostics=pl.DataFrame(obj['diagnostics']),next_date=n,unit_step=D(1))
    assert r['orders'] and not r['fills'] and check(r)['status']=='passed'
    bad=deepcopy(r); bad['diagnostics']=[]
    with pytest.raises(ValueError,match='cancellation'): check(bad)
    bad=deepcopy(r); bad['fills']=[dict(r['orders'][0],date=C,status='rejected',reason='trading_disabled',fee='0',notional='0',price=None)]
    with pytest.raises(ValueError): check(bad)


def test_untradable_execution_rejection_is_reconstructed():
    r,m,s,n=fixture()
    m[A]['a']['tradable']=False
    r=simulate_rotation([A,B,C],s,m,{S:{'a':D(1)}},D(100),D('.0005'),D(1),n)
    assert replay(r,m,s,n)['status']=='passed'
    r['fills'][0]['reason']='insufficient_cash'
    with pytest.raises(ValueError,match='decision'): replay(r,m,s,n)


def test_continuous_sale_and_retained_classification():
    s=pl.DataFrame({'signal_date':[S,B],'execute_date':[A,C]})
    r,m,_,n=fixture()
    m[B]={'a':dict(m[A]['a'])}
    r=simulate_rotation([A,B,C],s,m,{S:{'a':D(1)},B:{}},D(100),D('.0005'),D(1),n)
    assert len(r['fills'])==2 and r['positions'][-1]['date']==B
    assert replay(r,m,s,n)['status']=='passed'


def test_retained_group_and_partial_account_guard(tmp_path):
    r,m,s,n=fixture()
    r['failure']={'status':'incomplete_account'}
    (tmp_path/'account.json').write_text(json.dumps(r,default=str))
    (tmp_path/'audit-inputs.json').write_text('{}')
    with pytest.raises(ValueError,match='incomplete'): audit_run(tmp_path)


def test_complete_day_sequence_cannot_be_truncated():
    r,m,s,n=fixture()
    r['ledger']=r['ledger'][:-1]
    with pytest.raises(ValueError,match='day sequence'):
        replay_account(*(pl.DataFrame(r[k]) for k in ['orders','fills','positions','ledger']),D(100),D('.0005'),m,s,next_date=n,unit_step=D(1),days=[A,B,C])


@pytest.mark.parametrize('values', [[100.,100.,100.], [100.,100.000000000001,100.000000000003], [100.,1e6,2e6]])
def test_independent_persisted_metrics_multiyear_and_extreme_growth(values, monkeypatch):
    from cvar_portfolio.etf_rotation import evaluation
    from cvar_portfolio.etf_rotation.audit import audit_metrics
    dates=[date(2020,12,31),date(2021,1,4),date(2021,1,5)]
    ledger=[dict(date=d,nav=str(v),actual_cash=1.,target_equity=0.,target_treasury=0.,
        target_unclassified=0.,actual_equity=0.,actual_treasury=0.,actual_unclassified=0.) for d,v in zip(dates,values)]
    table=evaluation.evaluate_account(pl.DataFrame(ledger),100.,fills=pl.DataFrame(),positions=pl.DataFrame(),diagnostics=pl.DataFrame())
    monkeypatch.setattr(evaluation,'evaluate_account',lambda *a,**k:pytest.fail('production oracle called'))
    result=audit_metrics(table,ledger,[],[],[],D(100))
    assert result['metrics_periods']==['all','2020','2021']
    assert result['metrics_audit']=='passed'
    if values[1]==1e6:
        assert table.filter(pl.col('period')=='2021')['geometric_status'][0]=='overflow'
        assert table.filter(pl.col('period')=='2021')['annualized_return'][0] is None
    if values==[100.,100.,100.]:
        assert table['sharpe'].null_count()==3


def test_low_level_replay_does_not_authorize_report_metrics():
    r,m,s,n=fixture()
    result=replay(r,m,s,n)
    assert result['audit_scope']=='ledger_only'
    assert result['metrics_audit']=='not_performed'


@pytest.mark.parametrize('field,value', [('geometric_status','ok'),('annualized_return',1.),('sharpe',0.)])
def test_extreme_growth_status_and_other_metrics_are_still_checked(field,value):
    from cvar_portfolio.etf_rotation.evaluation import evaluate_account
    from cvar_portfolio.etf_rotation.audit import audit_metrics
    ledger=[dict(date=A,nav='1000000'),dict(date=B,nav='2000000')]
    table=evaluate_account(pl.DataFrame(ledger),100.,fills=pl.DataFrame(),positions=pl.DataFrame(),diagnostics=pl.DataFrame())
    assert table['geometric_status'][0]=='overflow'
    table=table.with_columns(pl.lit(value).alias(field))
    with pytest.raises(ValueError,match='persisted metric mismatch: '+field):
        audit_metrics(table,ledger,[],[],[],D(100))
