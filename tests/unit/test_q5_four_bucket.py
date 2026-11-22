import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_four_bucket.allocation import allocate, freeze_request
from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import execute_order
from cvar_portfolio.q5_four_bucket.data import Inputs, bind, read, write
from cvar_portfolio.q5_four_bucket.engine import check_targets, run_accounts
from cvar_portfolio.q5_four_bucket.audit import audit_accounts, independently_target
from cvar_portfolio.q5_four_bucket.report import build_report
from cvar_portfolio.etf.artifacts import sha256


def test_radial_solution_and_stock_cap():
    r = np.tile([-0.08, -0.01, -0.02], (252, 1))
    # Nonconstant vol history, with a deliberately dominant stock inverse vol.
    r[-60:] += np.sin(np.arange(60))[:, None] * [0.0001, 0.001, 0.002]
    result = allocate(r, np.ones(252)/252, .2, .007, True)
    assert result['base'][0] == pytest.approx(.2)
    assert sum(result['weights']) + result['cash'] == pytest.approx(1)
    assert result['cvar'] == pytest.approx(.007)
    assert result['scale'] < 1
    assert allocate(r, np.ones(252)/252, .2, .007, False)['scale'] == 1
    with pytest.raises(ValueError):
        allocate(r, np.ones(252)/252, .2, 0, True)


def test_full_frozen_request_rejected_and_cash_scaled():
    cfg = {'cost_per_side': .0005, 'unit_step': 1e-8}
    state = AccountState(20240102, {'old': 2.}, 80., 100.)
    order = freeze_request(state, {'new': 1.}, {'old':10., 'new':10.}, 20240103, 0., cfg)
    assert order.delta == {'new': 10., 'old': -2.}
    fill = execute_order(state, order, {'old':10., 'new':20.},
                         {'old':True, 'new':True}, {'old':False, 'new':True}, 20240103, cfg)
    assert fill.state.units['old'] == 2
    assert 0 < fill.state.units['new'] < 4
    assert any('sell_proxy_blocked' in row['reasons'] for row in fill.orders)
    assert any('cash_shortfall' in row['reasons'] for row in fill.orders)


def synthetic():
    data = Inputs.__new__(Inputs)
    data.dates = np.asarray(pd.bdate_range('2022-01-03',periods=350).strftime('%Y%m%d'),dtype=np.int64)
    data.days = np.arange(300,320)
    data.codes = ['a','b','511010.SH','518880.SH']
    data.stocks = ['a','b']
    data.positions = {c:i for i,c in enumerate(data.codes)}
    t = np.arange(350)[:,None]
    ret = .001+np.sin(t/2+np.arange(4))*[.03,.02,.005,.01]
    data.prices = 10*np.cumprod(1+ret,axis=0)
    data.buy = np.ones((350,4),bool)
    data.sell = np.ones((350,4),bool)
    data.buy[301,0] = False
    data.sell[306:,0] = False
    data.q = np.tile([.6,.4],(350,1))
    data.q[305:] = [0.,1.]
    data.qrows = {int(d):i for i,d in enumerate(data.dates)}
    data.states = pd.DataFrame(dict(date=data.dates,p_low=.2,p_normal=.5,p_stress=.3,hybrid_stock=.4,single_cap=.04))
    data.state_index = data.states.set_index('date')
    data.reference = SimpleNamespace(regime=SimpleNamespace(scenario_weights=lambda p,*a:np.ones(252)/252))
    cfg = dict(initial_cash=1000000.,cost_per_side=.0005,unit_step=1e-8,budget=.007048885386829322,
               risk_tolerance=2e-6,arms=['N0','C1'],days=20)
    data.cfg = cfg
    return data,cfg


def test_complete_synthetic_account_audit_and_report(tmp_path):
    data,cfg = synthetic()
    assert check_targets(data,tmp_path,cfg)['targets']==40
    run_accounts(data,tmp_path,cfg)
    audit = audit_accounts(data,tmp_path,cfg)
    assert audit['passed']
    write(tmp_path/'audit.json',audit)
    assert build_report(tmp_path,cfg)['published']
    metrics = read(tmp_path/'metrics.json')
    assert metrics['accounts']['N0']['unfilled_requests']>0
    assert metrics['accounts']['C1']['days']==20
    assert (tmp_path/'nav-drawdown.png').is_file()


@pytest.mark.parametrize('change', ['cash','fill','request','date','risk','gate','missing'])
def test_independent_audit_rejects_tampering(tmp_path,change):
    data,cfg = synthetic()
    check_targets(data,tmp_path,cfg)
    run_accounts(data,tmp_path,cfg)
    path = tmp_path/('gate.jsonl' if change=='gate' else 'N0.jsonl')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if change=='cash': rows[1]['ledger']['cash'] += 1.
    if change=='fill': rows[1]['orders'][0]['filled_delta'] += .1
    if change=='request': rows[0]['new_order']['delta']['a'] += 1.
    if change=='date': rows[1]['date'] = rows[0]['date']
    if change=='risk': rows[1]['diagnostics']['frozen_cvar'] += .001
    if change=='gate': rows[0]['targets']['C1']['scale'] = .999
    if change=='missing': rows.pop()
    path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    with pytest.raises((ValueError,StopIteration)):
        audit_accounts(data,tmp_path,cfg)


def test_future_prices_flags_do_not_enter_target():
    data,cfg = synthetic()
    day = 300
    before = independently_target(data,day,cfg)
    original = data.snapshot(day)
    data.prices[day+1:] *= 9
    data.buy[day+1:] = False
    data.sell[day+1:] = False
    assert data.snapshot(day)==original
    assert independently_target(data,day,cfg)==before


def test_source_manifest_mismatch_rejected_before_loading(tmp_path):
    write(tmp_path/'manifest.json',{'files':{}})
    with pytest.raises(ValueError,match='old manifest SHA'):
        bind(tmp_path,'0'*64)


def test_consumed_source_mutation_rejected(tmp_path):
    (tmp_path/'inputs').mkdir()
    write(tmp_path/'inputs/schema.json',{'original':True})
    write(tmp_path/'manifest.json',{'files':{'inputs/schema.json':sha256(tmp_path/'inputs/schema.json')}})
    expected = sha256(tmp_path/'manifest.json')
    (tmp_path/'inputs/schema.json').write_text('{}')
    with pytest.raises(ValueError,match='input SHA mismatch'):
        bind(tmp_path,expected)


def test_phase_manifest_rejects_log_mutation(tmp_path):
    from cvar_portfolio.q5_four_bucket.cli import verify_inventory
    (tmp_path/'N0.jsonl').write_text('original')
    marker = {'files':{'N0.jsonl':sha256(tmp_path/'N0.jsonl')}}
    verify_inventory(tmp_path,marker)
    (tmp_path/'N0.jsonl').write_text('tampered')
    with pytest.raises(ValueError,match='phase output SHA mismatch'):
        verify_inventory(tmp_path,marker)


def test_report_refuses_partial_pair(tmp_path):
    write(tmp_path/'audit.json',{'passed':False})
    with pytest.raises(ValueError,match='complete paired audit'):
        build_report(tmp_path,{'arms':['N0','C1'],'days':666})


def test_frozen_config_mutation_rejected_before_any_output(tmp_path,monkeypatch):
    from cvar_portfolio.q5_four_bucket import cli
    from cvar_portfolio.q5_four_bucket.data import CONFIG
    cfg = read(CONFIG)
    cfg['budget'] *= 2
    path = tmp_path/'config.json'
    write(path,cfg)
    monkeypatch.setattr(cli,'CONFIG',path)
    with pytest.raises(ValueError,match='frozen four-bucket configuration changed'):
        cli.main(['check'])
