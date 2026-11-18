from pathlib import Path
from datetime import date
import pytest
from cvar_portfolio.etf.config import load_protocol
from cvar_portfolio.etf.contracts import InvalidData, ProtocolPending
from cvar_portfolio.etf.pipeline import build_fit_tasks, build_accounts, run_stage


def test_finite_task_matrix():
    versions = [dict(version_year=y,kind='final_frozen' if y==2023 else 'development') for y in (2020,2021,2022,2023)]
    tasks = build_fit_tasks(versions,('huber','mse','lambdarank'))
    assert len(tasks) == 12
    assert sum(t['kind']=='development' for t in tasks) == 9
    accounts = build_accounts()
    assert len(accounts) == 16
    assert {a['cost'] for a in accounts} == {.0005,.001}


def test_direct_api_gates_before_any_read(tmp_path):
    config = load_protocol('configs/etf-ranking.yaml','synthetic')
    with pytest.raises(ProtocolPending):
        run_stage('train',config,{'features':Path('missing')},tmp_path,'real_train')
    with pytest.raises(InvalidData):
        run_stage('data',config,{'source':Path('real.csv')},tmp_path,'synthetic')


def test_final_score_cannot_request_training(tmp_path):
    config = load_protocol('configs/etf-ranking.yaml','synthetic')
    with pytest.raises((ProtocolPending,InvalidData)):
        run_stage('train',config,{},tmp_path,'final_score')


def test_final_score_rejects_undeclared_inputs_before_read(tmp_path,monkeypatch):
    import cvar_portfolio.etf.pipeline as module
    config=load_protocol('configs/etf-ranking.yaml','synthetic')
    config.update(input_kind='real',mode='final_score',final_evaluation_enabled=True)
    monkeypatch.setattr(module,'require_decisions',lambda *_:None)
    with pytest.raises(InvalidData,match='unknown runtime input'):
        run_stage('candidates',config,{'extra':Path('training-labels.parquet')},tmp_path,'final_score')


def test_audit_never_fits_or_reads_source(tmp_path,monkeypatch):
    import cvar_portfolio.etf.pipeline as module
    config=load_protocol('configs/etf-ranking.yaml','audit')
    monkeypatch.setattr(module,'fit_annual',lambda *a:pytest.fail('audit fit'))
    with pytest.raises(InvalidData,match='audit mode'):
        run_stage('train',config,{},tmp_path,'audit')
    with pytest.raises(InvalidData,match='inside artifacts'):
        run_stage('audit',config,{},tmp_path,'audit')


def test_candidate_aliases_and_fixed_portfolio_are_explicit(tmp_path):
    config=load_protocol('configs/etf-ranking.yaml','synthetic')
    config['portfolio']['candidate_rules']=['custom']
    with pytest.raises(InvalidData,match='fixed protocol'):
        run_stage('data',config,{},tmp_path,'synthetic')


def test_account_integration_records_after_fills_and_preserves_receivables(tmp_path):
    from datetime import datetime, timedelta, timezone
    from decimal import Decimal as D
    import polars as pl
    from cvar_portfolio.etf.account_runner import run_accounts
    tz=timezone(timedelta(hours=8)); days=[date(2021,1,4)+timedelta(days=i) for i in range(4)]
    panel=pl.DataFrame([dict(trade_date=day,ts_code='A',close=price,
        quote_available_at=datetime(day.year,day.month,day.day,15,tzinfo=tz))
        for day,price in zip(days,[5.,5.,4.,4.])])
    rules=[]
    for day in days:
        for phase,hour in [('execution',15),('signal',18)]:
            rules.append(dict(date=str(day),ts_code='A',phase=phase,can_buy=True,can_sell=True,
                buy_lot='1',odd_lot_rule='sell_all',settlement_date=str(day+timedelta(days=1)),
                known_at='2020-01-01T00:00:00+08:00',
                **{('execution_as_of' if phase=='execution' else 'signal_as_of'):datetime(day.year,day.month,day.day,hour,tzinfo=tz).isoformat()}))
    events=[]
    for i,kind,hour in [(1,'dividend_record',16),(2,'dividend_ex',14),(3,'dividend_pay',14)]:
        day=days[i]
        events.append(dict(event_id=kind,type=kind,ts_code='A',effective_date=str(day),
            known_at='2020-01-01T00:00:00+08:00',status='verified',distribution_id='distribution',
            application_as_of=datetime(day.year,day.month,day.day,hour,tzinfo=tz).isoformat(),
            **({'amount_per_share':'1'} if kind=='dividend_ex' else {})))
    candidates=[dict(period='development',signal_date=str(day),strategy='all_pool',selected=['A'],valid=True,rebalance=i==0)
                for i,day in enumerate(days)]
    state=run_accounts(panel,candidates,[dict(account_id='all_pool_5bp',strategy='all_pool',cost=.0005)],
        {'development':[str(d) for d in days]},rules,events,tmp_path,'synthetic:events')
    book=state['books']['development/all_pool_5bp']
    quantity=D(book['shares']['A'])
    assert quantity>0 and D(book['entitlements']['distribution'])==quantity
    assert book['receivables']=={}
    assert D(state['accounts'][2]['receivables'])==quantity
    assert D(state['accounts'][1]['nav'])==D(state['accounts'][2]['nav'])==D(state['accounts'][3]['nav'])
