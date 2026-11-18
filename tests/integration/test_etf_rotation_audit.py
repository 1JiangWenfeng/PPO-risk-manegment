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
    assert audit_run(tmp_path)['status']=='passed'
    r['fills'][0]['fee']='0'
    (tmp_path/'account.json').write_text(json.dumps(r,default=encode))
    with pytest.raises(ValueError): audit_run(tmp_path)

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
