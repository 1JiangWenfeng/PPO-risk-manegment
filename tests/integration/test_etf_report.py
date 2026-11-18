"""Independent numeric and artifact tests; fixtures are wholly synthetic."""
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.etf.artifacts import atomic_json, read_json, sha256
from cvar_portfolio.etf.config import load_protocol
from cvar_portfolio.etf.contracts import FEATURE_NAMES, InvalidData
from cvar_portfolio.etf.pipeline import build_accounts
from cvar_portfolio.etf.report import build_report


def fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    dates = [date(2021, 12, 29) + timedelta(days=i) for i in range(8)]
    specs = [dict(a, period='development', account_id='development/'+a['account_id']) for a in build_accounts()]
    rows, positions, fills, panel, coverage, candidates = [], [], [], [], [], []
    prices = [100, 99, 97, 98, 96, 95, 96, 94]
    for day, price in zip(dates, prices):
        panel.append(dict(trade_date=day, ts_code='A', close=float(price)))
        coverage.append(dict(signal_date=day, ts_code='A', in_u=True, in_s=True,
                             in_c=True, finite_feature_count=24,**{name:1. for name in FEATURE_NAMES}))
        for strategy in sorted({s['strategy'] for s in specs}):
            candidates.append(dict(period='development', signal_date=str(day), strategy=strategy,
                                   valid=True, reason=None, rebalance=True))
    for spec in specs:
        previous = 1000000.
        for i, (day, price) in enumerate(zip(dates, prices)):
            fee = Decimal('100000')*Decimal(str(spec['cost'])) if i == 0 else Decimal('0')
            cash = Decimal('900000') - Decimal('100000')*Decimal(str(spec['cost']))
            nav = cash + Decimal(1000*price)
            rows.append(dict(account_id=spec['account_id'], period='development', strategy=spec['strategy'],
                cost=spec['cost'], date=str(day), cash=str(cash), receivables='0', nav=str(nav),
                fee=str(fee), notional='100000' if i==0 else '0', rejected=0,
                net_return=float(nav)/previous-1))
            positions.append(dict(account_id=spec['account_id'], period='development', date=str(day),
                                  ts_code='A', quantity='1000', sellable='1000', price=str(price)))
            previous = float(nav)
        fills.append(dict(account_id=spec['account_id'], period='development', date=str(dates[0]),
            ts_code='A', price='100', quantity='1000', notional='100000',
            fee=str(Decimal('100000')*Decimal(str(spec['cost']))), status='filled', side='buy'))
    pl.DataFrame(rows).write_parquet(root/'accounts.parquet')
    pl.DataFrame(panel).write_parquet(root/'panel.parquet')
    pl.DataFrame(coverage).write_parquet(root/'coverage.parquet')
    atomic_json(root/'events.json', dict(positions=positions, fills=fills, orders=[], diagnostics=[], failures=[]))
    atomic_json(root/'candidates.json', dict(rows=candidates))
    atomic_json(root/'metrics.json', dict(metrics=[dict(account_id=specs[0]['account_id'], sharpe=9999)]))
    atomic_json(root/'inputs.json', dict(schema_version=1, input_kind='synthetic', technical_smoke=True,
        nonblind=True, periods={'development':[str(d) for d in dates]}, market_calendar=[str(d) for d in dates],
        expected_accounts=specs, initial_nav=1000000, accounts='accounts.parquet', panel='panel.parquet',
        events='events.json', coverage='coverage.parquet', candidates='candidates.json', failed_branches=[],
        scope='independent synthetic test'))
    config = load_protocol('configs/etf-ranking.yaml', 'synthetic')
    manifest = dict(status='completed', stage='backtest', outputs={p.name:sha256(p) for p in root.iterdir() if p.is_file()},
                    runtime=dict(output_root=str((root/'report').resolve()), report_inputs='inputs.json', protocol=config))
    return manifest


@pytest.mark.parametrize('change',['operational','statistics'])
def test_report_protocol_projection_ignores_only_operational_changes(tmp_path,monkeypatch,change):
    from copy import deepcopy
    import cvar_portfolio.etf.report as report
    manifest=fixture(tmp_path)
    config=manifest['runtime']['protocol']
    manifest['business']={'config':deepcopy(config)}
    if change=='statistics':
        config['proposed']['statistics_rules']['values']['bootstrap_seed']+=1
    else:
        config['output_root']='artifacts/etf-ranking/relocated-report'
    def admitted(*args):
        raise RuntimeError('research protocol admitted')
    monkeypatch.setattr(report,'_validate_periods',admitted)
    expected=InvalidData if change=='statistics' else RuntimeError
    message='protocol differs' if change=='statistics' else 'research protocol admitted'
    with pytest.raises(expected,match=message): build_report(tmp_path,manifest)


@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    root = tmp_path_factory.mktemp('audit')
    manifest = fixture(root)
    result = build_report(root, manifest)
    return root, manifest, result


def test_independent_metrics_costs_year_boundary_and_hashes(generated):
    root, manifest, result = generated
    daily = pl.read_csv(result.parent/'daily.csv')
    summary = pl.read_csv(result.parent/'summary.csv')
    source = pl.read_parquet(root/'accounts.parquet').filter(pl.col('account_id')=='development/huber_raw_5bp')
    nav = source['nav'].cast(pl.Float64).to_numpy()
    returns = nav/np.r_[1000000., nav[:-1]]-1
    row = summary.filter((pl.col('segment')=='development') & (pl.col('account_id')=='development/huber_raw_5bp')).row(0,named=True)
    assert row['sharpe'] == pytest.approx(returns.mean()/returns.std(ddof=1)*np.sqrt(252))
    assert row['cvar_loss'] == pytest.approx(-returns.min())
    assert row['total_fee'] == 50.
    assert row['total_turnover'] == .1
    assert row['annualized_return'] < 0
    annual = summary.filter((pl.col('segment')=='development_2022') & (pl.col('account_id')=='development/huber_raw_5bp')).row(0,named=True)
    assert annual['cumulative_return'] == pytest.approx(nav[-1]/nav[2]-1)
    assert daily.height == 128
    assert pl.read_csv(result.parent/'factor_coverage.csv').height == 8*24
    assert 'mismatch' in pl.read_csv(result.parent/'cached_metrics_check.csv')['status'].to_list()
    assert set(summary.filter(pl.col('segment')=='final')['status']) == {'not_run'}
    intervals = pl.read_csv(result.parent/'intervals.csv')
    assert intervals.height == 3*30*6
    assert set(intervals['status']) == {'insufficient_sample'}
    assert intervals['candidate'].str.contains('huber_buffered').any()
    audit = read_json(result.parent/'report-manifest.json')
    assert audit['status'] == 'completed' and audit['financial_conclusion'] == 'none'
    assert len([p for p in audit['outputs'] if p.endswith('.png')]) == 6
    assert all(sha256(result.parent/path)==digest for path,digest in audit['outputs'].items())
    assert manifest['outputs'] == {name:sha256(root/name) for name in manifest['outputs']}
    prose = result.read_text(encoding='utf-8')
    assert '[candidate_coverage.csv](candidate_coverage.csv)' in prose
    assert '[factor_coverage.csv](factor_coverage.csv)' in prose


@pytest.mark.parametrize('fault', ['hash', 'missing_branch', 'missing_date', 'nav', 'fee', 'coverage', 'unbound', 'escape'])
def test_report_rejects_bad_evidence_and_does_not_complete(tmp_path, fault):
    root = tmp_path/'run'; manifest = fixture(root)
    if fault in ('hash','missing_branch','missing_date','nav','fee'):
        data = pl.read_parquet(root/'accounts.parquet')
        if fault=='missing_branch': data = data.filter(pl.col('account_id')!='development/huber_raw_5bp')
        elif fault=='missing_date': data = data.filter(pl.col('date')!='2021-12-30')
        else: data = data.with_columns(pl.lit('123').alias('nav' if fault in ('hash','nav') else 'fee'))
        data.write_parquet(root/'accounts.parquet')
        if fault!='hash': manifest['outputs']['accounts.parquet'] = sha256(root/'accounts.parquet')
    elif fault=='coverage':
        pl.read_parquet(root/'coverage.parquet').filter(pl.col('signal_date')!=date(2021,12,30)).write_parquet(root/'coverage.parquet')
        manifest['outputs']['coverage.parquet'] = sha256(root/'coverage.parquet')
    elif fault=='unbound': del manifest['outputs']['panel.parquet']
    else: manifest['runtime']['output_root'] = str(root.parent/'outside')
    with pytest.raises(InvalidData): build_report(root, manifest)
    audit_path = root/'report/report-manifest.json'
    if audit_path.exists(): assert read_json(audit_path)['status'] == 'failed'


def test_missing_expected_spec_is_rejected(tmp_path):
    manifest = fixture(tmp_path)
    inputs = read_json(tmp_path/'inputs.json'); inputs['expected_accounts'].pop()
    atomic_json(tmp_path/'inputs.json', inputs)
    manifest['outputs']['inputs.json'] = sha256(tmp_path/'inputs.json')
    with pytest.raises(InvalidData): build_report(tmp_path,manifest)


def test_final_is_an_independent_nonblind_lifecycle_and_all_costs_share_dates(tmp_path, monkeypatch):
    from cvar_portfolio.etf import report
    manifest = fixture(tmp_path)
    inputs = read_json(tmp_path/'inputs.json')
    old_dates = inputs['periods']['development']
    final_dates = [str(date(2024,1,2)+timedelta(days=i)) for i in range(8)]
    mapping = dict(zip(old_dates,final_dates))
    def remap(row):
        result = dict(row)
        if 'account_id' in result: result['account_id'] = result['account_id'].replace('development/','final/')
        if 'period' in result: result['period'] = 'final'
        for key in ('date','signal_date','trade_date'):
            if key in result:
                value = mapping[str(result[key])]
                result[key] = date.fromisoformat(value) if isinstance(result[key],date) else value
        return result
    for path in ('accounts.parquet','coverage.parquet','panel.parquet'):
        table = pl.read_parquet(tmp_path/path)
        pl.concat([table,pl.DataFrame([remap(r) for r in table.to_dicts()])]).write_parquet(tmp_path/path)
    for path in ('events.json','candidates.json'):
        value = read_json(tmp_path/path)
        atomic_json(tmp_path/path,{key:rows+[remap(r) for r in rows] for key,rows in value.items()})
    inputs['expected_accounts'] += [remap(r) for r in inputs['expected_accounts']]
    inputs['periods']['final'] = final_dates
    inputs['market_calendar'] += final_dates
    atomic_json(tmp_path/'inputs.json',inputs)
    manifest['outputs'] = {p:sha256(tmp_path/p) for p in manifest['outputs']}
    calls = []
    original = report.paired_intervals
    def checked(wide,pairs,config):
        assert wide.width == 17
        assert wide['date'].to_list() == config['expected_dates']
        calls.append((config['period'],wide['date'].to_list()))
        return original(wide,pairs,config)
    monkeypatch.setattr(report,'paired_intervals',checked)
    result = build_report(tmp_path,manifest)
    assert {name for name,_ in calls} == {'development','development_2021','development_2022','final','final_2024'}
    assert all(not (days[0]<'2024-01-01'<=days[-1]) for _,days in calls)
    summary = pl.read_csv(result.parent/'summary.csv')
    assert summary.filter(pl.col('segment')=='final').height == 16
    assert summary.filter(pl.col('segment').str.starts_with('final'))['nonblind'].all()
    daily = pl.read_csv(result.parent/'daily.csv')
    first = daily.filter((pl.col('period')=='final') & (pl.col('date')==final_dates[0]))
    assert first['previous_nav'].to_list() == [1000000.]*16


def test_report_preserves_failed_branches_and_previous_output(tmp_path, generated):
    manifest = fixture(tmp_path)
    events = read_json(tmp_path/'events.json')
    events['failures'] = [dict(account_id='development/huber_raw_5bp',error='missing_price')]
    atomic_json(tmp_path/'events.json',events)
    manifest['outputs']['events.json'] = sha256(tmp_path/'events.json')
    with pytest.raises(InvalidData,match='failed account'): build_report(tmp_path,manifest)
    assert 'missing_price' in (tmp_path/'report/失败报告.md').read_text(encoding='utf-8')
    root,existing,result = generated
    before = sha256(result)
    with pytest.raises(InvalidData,match='already contains'): build_report(root,existing)
    assert sha256(result)==before


@pytest.mark.parametrize('second_improves,synthetic,supported', [(True,False,True),(False,False,False),(True,True,False)])
def test_cross_cost_requires_both_and_synthetic_never_supports_claim(generated,monkeypatch,second_improves,synthetic,supported):
    from cvar_portfolio.etf import report
    root,manifest,result = generated
    daily=pl.read_csv(result.parent/'daily.csv')
    def controlled_stats(wide,pairs,config):
        rows=[]
        for candidate,benchmark in pairs:
            improved=second_improves or candidate.endswith('_5bp')
            for metric in ('sharpe','cvar_loss'):
                delta=(1 if metric=='sharpe' else -1)*(1 if improved else -1)
                rows.append(dict(candidate=candidate,benchmark=benchmark,metric=metric,observed=float(delta),
                    block_role='main',status='formal',period=config['period']))
        return pl.DataFrame(rows)
    monkeypatch.setattr(report,'paired_intervals',controlled_stats)
    inputs=read_json(root/'inputs.json')
    _,_,cross,_=report._tables(daily,inputs['periods'],manifest['runtime']['protocol'],synthetic)
    assert cross['supported_cross_cost_improvement'].to_list()==[supported]*cross.height
    assert cross['both_costs_point_improved'].to_list()==[second_improves]*cross.height
