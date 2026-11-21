"""Small persisted engineering fixtures; no real inputs or account replay."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset.evaluation import evaluate, paired_intervals, summarize_returns
from cvar_portfolio.q5_multiasset.report import build_report


def ledger(returns, dates=None):
    r = np.asarray(returns, float)
    nav = 1_000_000 * np.cumprod(1 + r)
    return pd.DataFrame(dict(date=dates if dates is not None else pd.bdate_range('2024-01-02',periods=len(r)).strftime('%Y%m%d').astype(int),
        daily_return=r, nav=nav, previous_nav=np.r_[1_000_000, nav[:-1]],
        pretrade_nav=nav, cash=nav, fees=np.zeros(len(r))))


def paired(frame, **changes):
    result = frame.copy()
    result.attrs = dict(status='completed', execution_completed=True, risk_coverage_complete=True,
                        audit_passed=True, expected_dates=frame.date.tolist(),
                        evidence_kind='synthetic_engineering', **changes)
    return result


CFG = dict(start='2024-01-02', end='2024-12-31', annualization=252,
           bootstrap=dict(block=20, replicates=1000, seed=20261121))


def test_fractional_tail_and_evaluate_use_net_daily_returns():
    losses = np.r_[.10, .05, np.zeros(28)]
    expected = (.10 + .5 * .05) / 1.5
    assert summarize_returns(-losses)['realized_cvar95'] == pytest.approx(expected)
    actual = evaluate(ledger(-losses), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), CFG)
    assert actual['realized_cvar95'] == pytest.approx(expected)
    assert actual['days'] == 30


def test_zero_variance_sharpe_is_null_and_json_is_strict():
    result = summarize_returns(np.zeros(20))
    assert result['sharpe'] is None
    assert result['metric_reasons']['sharpe'] == 'zero_variance'
    json.dumps(result, allow_nan=False)
    assert summarize_returns(np.full(30,.01))['sharpe'] is None
    assert summarize_returns(np.full(2000,-.9))['max_drawdown'] == -1.


def test_geometric_annualization_and_arithmetic_sharpe_are_distinct():
    r = np.array([0., .1, -.05, .03])
    m = summarize_returns(r)
    assert m['annualized_return'] == pytest.approx(np.prod(1+r)**(252/4)-1)
    assert m['sharpe'] == pytest.approx(r.mean()/r.std(ddof=1)*np.sqrt(252))
    assert m['max_drawdown'] == pytest.approx(-.05)


@pytest.mark.parametrize('r', [[], [np.nan], [np.inf], [-1.], [[.01]]])
def test_invalid_returns_rejected(r):
    with pytest.raises(ValueError):
        summarize_returns(np.asarray(r))


def test_date_pairing_refuses_inner_join_missing_or_unsorted_days():
    a = paired(ledger([0., .01, -.01]))
    b = paired(ledger([0., .01, -.01], [20240102, 20240104, 20240105]))
    with pytest.raises(ValueError, match='date|calendar'):
        paired_intervals(a, b, CFG)
    b = paired(a.iloc[[0, 2]])
    b.attrs['expected_dates'] = a.date.tolist()
    with pytest.raises(ValueError, match='date|calendar'):
        paired_intervals(a, b, CFG)
    with pytest.raises(ValueError, match='date|calendar'):
        paired_intervals(a.iloc[::-1], a, CFG)


@pytest.mark.parametrize('field,value', [('status', 'failed'), ('execution_completed', False),
    ('risk_coverage_complete', False), ('audit_passed', False)])
def test_failed_or_unaudited_accounts_excluded(field, value):
    a = paired(ledger([0., .01, -.01]))
    b = a.copy()
    b.attrs[field] = value
    with pytest.raises(ValueError, match='complete|audit|coverage'):
        paired_intervals(a, b, CFG)


def test_pairing_requires_explicit_completion_and_calendar_evidence():
    a = ledger([0., .01, -.01])
    with pytest.raises(ValueError):
        paired_intervals(a, a, CFG)
    a = paired(a)
    del a.attrs['expected_dates']
    with pytest.raises(ValueError, match='calendar'):
        paired_intervals(a, a, CFG)


def test_bootstrap_shared_draws_deterministic_and_zero_variance_counted():
    a = paired(ledger(np.r_[0., np.sin(np.arange(59))*.01]))
    result = paired_intervals(a, a, CFG)
    assert result == paired_intervals(a, a, CFG)
    for key in ('sharpe', 'realized_cvar95'):
        assert result[key]['estimate'] == 0.
        assert result[key]['lower'] == result[key]['upper'] == 0.
    zero = paired(ledger(np.zeros(30)))
    result = paired_intervals(zero, zero, CFG)
    assert result['sharpe']['invalid_replicates'] == 1000
    assert result['sharpe']['valid_replicates'] == 0
    assert result['sharpe']['lower'] is None
    assert result['realized_cvar95']['valid_replicates'] == 1000
    assert result['conclusion'] == '证据不足'


def test_joint_interpretation_tradeoff_and_no_significance_when_interval_crosses_zero():
    from cvar_portfolio.q5_multiasset.evaluation import interpret_comparison
    risk = dict(estimate=.01, lower=-.01, upper=.02)
    sharpe = dict(estimate=.1, lower=-.2, upper=.3)
    assert interpret_comparison(sharpe, risk) == '收益风险权衡'
    risk['estimate'] = -.01
    assert interpret_comparison(sharpe, risk) == '点估计共同改善，区间未支持显著共同改善'
    sharpe['lower'] = .01
    risk['upper'] = -.001
    assert interpret_comparison(sharpe, risk) == '配对区间支持共同改善（非盲描述性证据）'


def test_daily_episode_rows_are_not_independent_events():
    events = pd.DataFrame(dict(date=[20240102,20240103,20240104], event_id=['e1']*3,
        triggered_today=[True,False,False], active=[True,True,False], duration_days=[1,2,2],
        order_excess=[0.,.01,0.], current_excess=[.01,.02,0.], resolved_date=[None,None,20240104],
        corrective_order_ids=['["order1"]']*3))
    result = evaluate(ledger([0.,.01,-.01]),pd.DataFrame(),pd.DataFrame(),events,CFG)
    assert result['events']['trigger_count'] == 1
    assert result['events']['active_days'] == 2
    assert result['events']['corrective_order_count'] == 1
    assert result['events']['maximum_duration_days'] == 2


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')


DERIVED = ['metrics.json','annual_metrics.csv','comparisons.json','report.md',
           *['figures/'+n+'.png' for n in ('nav','drawdown','weights','risk','corrections_costs')]]


def seal(root, scope='audit_pending'):
    files = {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
             for p in root.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    put_json(root/'manifest.json', dict(schema_version=1,scope=scope,
             pending_outputs=DERIVED if scope=='audit_pending' else [],files=files))


def persisted(root):
    dates = [20240102,20240103,20240104,20240105]
    cfg = {**CFG,'end':'2024-01-05','arms':['R0','R1','R2'],'initial_cash':1_000_000,
           'mode':'local_research_unverified','data_certified':False,'promotion_allowed':False,
           'live_execution':False}
    put_json(root/'config.json',cfg)
    put_json(root/'inputs/schema.json',dict(evidence_kind='synthetic_engineering',schema_version=1))
    pd.DataFrame(dict(date=[20231229,*dates])).to_csv(root/'inputs/calendar.csv',index=False)
    pd.DataFrame(dict(date=[20231229,*dates], code=['X']*5, **{'class':['stock']*5},
                     research_price=[10.,10.,10.,11.,9.])).to_parquet(root/'inputs/prices.parquet')
    put_json(root/'calibration/budget.json',dict(budget=.02))
    pd.DataFrame(dict(date=[20230106],cvar=[.02])).to_csv(root/'calibration/points.csv',index=False)
    put_json(root/'audits/inputs.json',dict(passed=True,engineering_integrity=True))
    for arm in cfg['arms']:
        folder=root/'accounts'/arm
        folder.mkdir(parents=True)
        l=ledger(np.zeros(4),dates)
        l.to_csv(folder/'ledger.csv',index=False)
        pd.DataFrame(columns=['date','code','class','units','price','value','weight']).to_parquet(folder/'positions.parquet')
        for table in ('fills','orders'):
            pd.DataFrame(columns=['date','code','filled_delta','notional','fee','order_id','origin','unfilled_delta','can_sell','units_before']).to_csv(folder/(table+'.csv'),index=False)
        pd.DataFrame(columns=['date','event_id','active','duration_days','corrective_order_ids']).to_csv(folder/'events.csv',index=False)
        pd.DataFrame(dict(date=dates,current_cvar=[0.]*4,current_excess=[-.02]*4,
            order_cvar=[np.nan]*4,order_excess=[np.nan]*4)).to_csv(folder/'monitor.csv',index=False)
        (folder/'targets.jsonl').write_text('',encoding='utf-8')
        put_json(folder/'initial_state.json',dict(date=20231229,units={},cash=1_000_000,previous_nav=1_000_000))
        put_json(folder/'status.json',dict(status='completed',arm=arm,last_ledger_date=dates[-1]))
        put_json(root/'audits/accounts'/f'{arm}.json',dict(passed=True,engineering_integrity=True,execution_completed=True))
        put_json(root/'audits/risk'/f'{arm}.json',dict(passed=True,engineering_integrity=True,
            execution_completed=True,risk_coverage_complete=True))
    seal(root)
    return root


def test_pending_report_exports_exact_inventory_and_chinese_limitations(tmp_path):
    run=persisted(tmp_path/'run')
    result=build_report(run,run)
    assert result['complete_accounts']==['R0','R1','R2']
    assert set(result['outputs']) == set(DERIVED)
    metrics=json.loads((run/'metrics.json').read_text(encoding='utf-8'))
    assert metrics['accounts']['R0']['days']==4
    text=(run/'report.md').read_text(encoding='utf-8')
    for term in ('非盲','未认证','指数代理','共同改善','全期','分年','预算','首日现金','期初数量'):
        assert term in text
    assert len(pd.read_csv(run/'annual_metrics.csv'))==3
    assert len(json.loads((run/'comparisons.json').read_text(encoding='utf-8'))['pairs'])==3
    for name in DERIVED:
        if name.endswith('.png'):
            assert (run/name).read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
            assert (run/name).stat().st_size>1000


def test_failed_execution_or_risk_audit_not_ranked(tmp_path):
    run=persisted(tmp_path/'run')
    status=json.loads((run/'accounts/R2/status.json').read_text())
    status.update(status='failed',reason='NUMERICAL_FAILURE')
    put_json(run/'accounts/R2/status.json',status)
    put_json(run/'audits/risk/R2.json',dict(passed=True,engineering_integrity=True,
        execution_completed=False,risk_coverage_complete=True))
    put_json(run/'audits/risk/R1.json',dict(passed=False,execution_completed=True,risk_coverage_complete=False))
    seal(run)
    result=build_report(run,tmp_path/'export')
    assert result['complete_accounts']==['R0']
    metrics=json.loads((tmp_path/'export/metrics.json').read_text(encoding='utf-8'))
    assert metrics['report_status']=='partial_diagnostic_incomplete'
    assert metrics['accounts']['R2']['comparison_eligible'] is False
    assert 'NUMERICAL_FAILURE' in (tmp_path/'export/report.md').read_text(encoding='utf-8')
    assert all(not x['available'] for x in json.loads((tmp_path/'export/comparisons.json').read_text())['pairs'].values())


def test_sealed_run_export_is_readonly_and_tampering_rejected(tmp_path):
    run=persisted(tmp_path/'run')
    seal(run,'sealed')
    before={p.relative_to(run):p.read_bytes() for p in run.rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='sealed'):
        build_report(run,run)
    build_report(run,tmp_path/'export')
    assert before=={p.relative_to(run):p.read_bytes() for p in run.rglob('*') if p.is_file()}
    with (run/'accounts/R0/ledger.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError,match='SHA'):
        build_report(run,tmp_path/'other')


def test_missing_middle_calendar_day_is_diagnostic_even_if_all_arms_agree(tmp_path):
    run=persisted(tmp_path/'run')
    for arm in ('R0','R1','R2'):
        file=run/'accounts'/arm/'ledger.csv'
        frame=pd.read_csv(file)
        frame.drop(index=1).to_csv(file,index=False)
    seal(run)
    result=build_report(run,tmp_path/'export')
    assert result['complete_accounts']==[]


def test_actual_prior_quantity_attribution_reconciles_fees(tmp_path):
    from cvar_portfolio.q5_multiasset.report import asset_contributions
    dates=[20240102,20240103,20240104]
    l=ledger([0.,-.001,.1/9.99],dates)
    l.loc[:,'previous_nav']=[1_000_000,1_000_000,999_000]
    l.loc[:,'nav']=[1_000_000,999_000,1_009_000]
    l.loc[:,'fees']=[0.,1000.,0.]
    p=pd.DataFrame(dict(date=[20240103,20240104],code=['X','X'],units=[10000.,10000.]))
    prices=pd.DataFrame(dict(date=[20240102,20240103,20240104],code=['X']*3,research_price=[10.,10.,11.]))
    result=asset_contributions(l,p,prices,dict(date=20231229,units={}))
    assert result['gross_by_asset']['X']==10000.
    assert result['fees']==1000.
    assert result['net_pnl']==9000.
    assert abs(result['reconciliation_error'])<1e-9
    prices=prices[prices.date!=20240103]
    with pytest.raises(ValueError,match='price|endpoint'):
        asset_contributions(l,p,prices,dict(date=20231229,units={}))


def test_report_prior_units_sold_position_locks_and_actual_correction_fees(tmp_path):
    run=persisted(tmp_path/'run')
    folder=run/'accounts/R0'
    dates=[20240102,20240103,20240104,20240105]
    nav=np.array([1_000_000,999950,1009950,989905.])
    previous=np.r_[1_000_000,nav[:-1]]
    l=ledger(nav/previous-1,dates)
    l['fees']=[0.,50.,0.,45.]
    l['cash']=[1_000_000,899950,899950,989905.]
    l['pretrade_nav']=nav+l.fees
    l.to_csv(folder/'ledger.csv',index=False)
    pd.DataFrame(dict(date=dates[1:3],code=['X']*2,**{'class':['stock']*2},units=[10000.]*2,
        price=[10.,11.],value=[100000.,110000.],weight=[100000/999950,110000/1009950])).to_parquet(folder/'positions.parquet')
    fills=pd.DataFrame(dict(date=[dates[1],dates[3]],code=['X']*2,filled_delta=[10000.,-10000.],
        notional=[100000.,90000.],fee=[50.,45.],order_id=['entry','correction'],origin=['weekly','risk'],
        unfilled_delta=[0.,0.],can_sell=[True,True],units_before=[0.,10000.]))
    for name in ('fills','orders'):
        fills.to_csv(folder/(name+'.csv'),index=False)
    (folder/'targets.jsonl').write_text(json.dumps(dict(reason='risk',outcome='scheduled',
        execution_date=dates[3],order_id='correction',signal_date=dates[2],
        signal_state=dict(date=dates[2],units={'X':10000.},cash=899950.,nav=1009950.),
        signal_prices={'X':11.},execution_asset_weights={'X':0.},semantic_active_cash=1.))+'\n',encoding='utf-8')
    pd.DataFrame(dict(date=dates,code=['X']*4,can_sell=[True,True,False,True])).to_parquet(run/'inputs/quote_status.parquet')
    seal(run)
    build_report(run,tmp_path/'export')
    m=json.loads((tmp_path/'export/metrics.json').read_text(encoding='utf-8'))['accounts']['R0']
    assert m['comparison_eligible']
    assert m['contributions']['gross_by_asset']['X']==-10000.
    assert m['contributions']['fees']==95.
    assert m['contributions']['net_pnl']==pytest.approx(-10095.,abs=1e-8)
    assert m['execution']['held_sell_locks']['position_days']==1
    assert m['execution']['corrective_fees']==45.
    assert m['execution']['filled_corrective_order_count']==1
    assert m['costs']['gross_turnover']==pytest.approx(100000/1_000_000+90000/989950)
    assert m['target_turnover']['half_l1_total']==pytest.approx(110000/1009950)
    assert m['worst_day_date']==20240105
    assert m['worst_day_return']==pytest.approx(989905/1009950-1)
    annual=pd.read_csv(tmp_path/'export/annual_metrics.csv').set_index('arm')
    assert annual.loc['R0','worst_day_date']==20240105


def test_bound_research_short_calendar_cannot_use_synthetic_exception(tmp_path):
    run=persisted(tmp_path/'run')
    cfg=json.loads((run/'config.json').read_text(encoding='utf-8'))
    cfg['end']='2026-09-30'
    put_json(run/'config.json',cfg)
    put_json(run/'inputs/schema.json',dict(schema_version=1,evidence_kind='bound_research'))
    seal(run)
    result=build_report(run,tmp_path/'export')
    assert not result['complete_accounts']


def test_nondivisible_circular_blocks_match_independent_sharpe_reference():
    r=np.sin(np.arange(43)*.7)*.012+.001
    s=np.cos(np.arange(43)*.4)*.01
    actual=paired_intervals(paired(ledger(r)),paired(ledger(s)),CFG)
    rng=np.random.default_rng(20261121)
    expected=[]
    for _ in range(1000):
        starts=rng.integers(0,43,size=3)
        indices=np.concatenate([[(int(start)+offset)%43 for offset in range(20)] for start in starts])[:43]
        ra,rb=r[indices],s[indices]
        expected.append((ra.mean()/ra.std(ddof=1)-rb.mean()/rb.std(ddof=1))*np.sqrt(252))
    low,high=np.quantile(expected,[.025,.975])
    assert actual['sharpe']['lower']==pytest.approx(low)
    assert actual['sharpe']['upper']==pytest.approx(high)


def test_summary_never_serializes_nonfinite_extreme_metrics():
    result=summarize_returns(np.array([1e308,0.]))
    assert result['annualized_return'] is None
    assert result['annualized_volatility'] is None
    assert result['metric_reasons']['annualized_return']=='overflow'
    json.dumps(result,allow_nan=False)


def test_fill_fee_mismatch_rejected():
    l=ledger([0.,0.])
    fills=pd.DataFrame(dict(date=[int(l.date.iloc[1])],notional=[100.],fee=[.05]))
    with pytest.raises(ValueError,match='fees'):
        evaluate(l,pd.DataFrame(),fills,pd.DataFrame(),CFG)


@pytest.mark.parametrize('returns,expected', [
    (np.full(40, 1e308), -1e308),
    (np.r_[1.3e308, 1.4e308, np.full(28, 1.7e308)], -(1.3e308/1.5 + 1.4e308/3)),
])
def test_extreme_fractional_tail_remains_finite(returns, expected):
    with np.errstate(over='raise', invalid='raise'):
        result = summarize_returns(returns)
    assert result['realized_cvar95'] == pytest.approx(expected)
    json.dumps(result, allow_nan=False)


def test_comparison_refuses_nonfinite_estimate():
    from cvar_portfolio.q5_multiasset.evaluation import interpret_comparison
    assert interpret_comparison({'estimate':float('inf')}, {'estimate':-.01}) == '证据不足'


def test_paired_point_estimate_does_not_accept_nonfinite_summary(monkeypatch):
    from cvar_portfolio.q5_multiasset import evaluation
    monkeypatch.setattr(evaluation,'summarize_returns',lambda *args:
                        {'sharpe':float('inf'),'realized_cvar95':float('inf')})
    frame=paired(ledger([0.,.01]))
    result=paired_intervals(frame,frame,CFG)
    assert result['conclusion']=='证据不足'
    for key in ('sharpe','realized_cvar95'):
        assert result[key]['estimate'] is None
        assert result[key]['estimate_reason']=='nonfinite_difference'
        assert result[key]['invalid_replicates']==1000
    json.dumps(result,allow_nan=False)


def test_target_turnover_uses_signal_cash_and_all_old_holdings():
    from cvar_portfolio.q5_multiasset.evaluation import target_turnover
    targets = [
        dict(signal_date=20241230, execution_date=20241231, outcome='scheduled',
             signal_state=dict(date=20241230, units={}, cash=100., nav=100.),
             signal_prices={'X':10.}, execution_asset_weights={'X':.8}, semantic_active_cash=.2),
        dict(signal_date=20241231, execution_date=20250102, outcome='scheduled',
             signal_state=dict(date=20241231, units={'OLD':2.}, cash=60., nav=100.),
             signal_prices={'OLD':20., 'X':10.}, execution_asset_weights={'X':.5}, semantic_active_cash=.5),
        dict(signal_date=20250102, execution_date=None, outcome='no_next_execution',
             signal_state=dict(date=20250102, units={'X':5.}, cash=50., nav=100.),
             signal_prices={'X':10.}, execution_asset_weights={'X':0.}, semantic_active_cash=1.),
    ]
    result = target_turnover(targets, [20241230,20241231,20250102], 252)
    # First entry .5*(.8+.8); rotate OLD .4 -> X .5 with cash .6 -> .5.
    assert result['half_l1_total'] == pytest.approx(1.3)
    assert result['annualized_half_l1'] == pytest.approx(109.2)
    assert [r['half_l1'] for r in result['signals']] == pytest.approx([.8,.5,.5])
    assert result['excluded_final_signal_count'] == 1
    assert result['signals'][-1]['included'] is False


def test_report_worst_day_dates_and_target_turnover_are_persisted(tmp_path):
    run = persisted(tmp_path/'run')
    folder = run/'accounts/R0'
    # Accepted target, fully rejected execution: target turnover .8, actual zero.
    target = dict(signal_date=20240102, execution_date=20240103, outcome='scheduled',
        signal_state=dict(date=20240102, units={}, cash=1_000_000., nav=1_000_000.),
        signal_prices={'X':10.}, execution_asset_weights={'X':.8}, semantic_active_cash=.2)
    (folder/'targets.jsonl').write_text(json.dumps(target)+'\n', encoding='utf-8')
    seal(run)
    build_report(run, tmp_path/'export')
    m = json.loads((tmp_path/'export/metrics.json').read_text(encoding='utf-8'))['accounts']['R0']
    assert m['target_turnover']['half_l1_total'] == pytest.approx(.8)
    assert m['costs']['gross_turnover'] == 0
    assert m['worst_day_return'] == 0 and m['worst_day_date'] == 20240102
    annual = pd.read_csv(tmp_path/'export/annual_metrics.csv')
    assert set(annual.worst_day_date) == {20240102}


def test_worst_day_year_attribution():
    frame = ledger([.02,-.03,-.01], [20241230,20241231,20250102])
    whole = evaluate(frame,pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),CFG)
    assert whole['worst_day_return'] == -.03 and whole['worst_day_date'] == 20241231
    for year, expected in ((2024,20241231),(2025,20250102)):
        part = frame.loc[frame.date//10000 == year]
        assert evaluate(part,pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),CFG)['worst_day_date'] == expected
