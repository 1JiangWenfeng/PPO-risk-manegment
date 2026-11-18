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


@pytest.mark.parametrize('kind', ['split','dividend_pay','dividend_ex','dividend_record'])
def test_off_calendar_events_block_before_any_account_progress(kind,tmp_path):
    import polars as pl
    from cvar_portfolio.etf.account_runner import run_accounts, load_checkpoint
    from cvar_portfolio.etf.artifacts import read_json
    days=['2021-01-07','2021-01-08','2021-01-11','2021-01-12']
    event=dict(event_id='weekend-'+kind,type=kind,ts_code='A',effective_date='2021-01-09',
        known_at='2020-01-01T00:00:00+08:00',application_as_of='2021-01-09T12:00:00+08:00',
        status='verified',distribution_id='d',ratio='2',amount_per_share='1')
    with pytest.raises(InvalidData,match='off-calendar corporate event'):
        run_accounts(pl.DataFrame(),[],[],{'development':days},[],[event],tmp_path,'synthetic:weekend')
    state=load_checkpoint(tmp_path/'checkpoint.json')
    assert state['completed_days']==[] and state['books']=={} and state['orders']==[]
    failure=read_json(tmp_path/'event-preflight-failure.json')
    assert failure['status']=='failed'
    assert failure['events'][0]['event_id']==event['event_id']
    assert failure['events'][0]['effective_date']=='2021-01-09'


@pytest.mark.parametrize('other_code,other_ratio',[('A','2'),('B','3')])
def test_cross_date_duplicate_event_ids_are_rejected_globally(tmp_path,other_code,other_ratio):
    import polars as pl
    from cvar_portfolio.etf.account_runner import run_accounts, load_checkpoint
    from cvar_portfolio.etf.artifacts import read_json
    events=[dict(event_id='same-split-id',type='split',effective_date=day,ts_code='A',ratio='2',
                 known_at='2020-01-01T00:00:00+08:00',application_as_of=day+'T12:00:00+08:00',status='verified')
            for day in ('2021-01-08','2021-01-11')]
    events[1].update(ts_code=other_code,ratio=other_ratio)
    with pytest.raises(InvalidData,match='duplicate event_id'):
        run_accounts(pl.DataFrame(),[],[],{'development':['2021-01-07','2021-01-08','2021-01-11']},
                     [],events,tmp_path,'synthetic:duplicate-event')
    assert load_checkpoint(tmp_path/'checkpoint.json')['completed_days']==[]
    assert read_json(tmp_path/'event-preflight-failure.json')['code']=='duplicate_event_id'


def test_prestart_record_has_explicit_unsupported_boundary_diagnostic(tmp_path):
    import polars as pl
    from cvar_portfolio.etf.account_runner import run_accounts, load_checkpoint
    from cvar_portfolio.etf.artifacts import read_json
    events=[dict(event_id='record',type='dividend_record',effective_date='2020-12-31',ts_code='A',distribution_id='d'),
            dict(event_id='ex',type='dividend_ex',effective_date='2021-01-04',ts_code='A',distribution_id='d',amount_per_share='1')]
    for event in events:
        event.update(known_at='2020-01-01T00:00:00+08:00',
                     application_as_of=event['effective_date']+'T12:00:00+08:00',status='verified')
    with pytest.raises(InvalidData,match='unsupported_start_boundary'):
        run_accounts(pl.DataFrame(),[],[],{'development':['2021-01-04','2021-01-05']},
                     [],events,tmp_path,'synthetic:boundary')
    assert load_checkpoint(tmp_path/'checkpoint.json')['books']=={}
    failure=read_json(tmp_path/'event-preflight-failure.json')
    assert failure['code']=='unsupported_start_boundary'
    assert failure['events'][0]['event_id']=='ex'


def test_real_frozen_admission_rejects_synthetic_registry(tmp_path):
    import cvar_portfolio.etf.pipeline as module
    from cvar_portfolio.etf.artifacts import atomic_json
    from cvar_portfolio.etf.contracts import EvidenceMissing
    path=tmp_path/'registry.json'
    atomic_json(path,dict(version_year=2023,kind='final_frozen',
        evidence={'input_kind':'synthetic','provenance':{'kind':'generated_fixture'}}))
    with pytest.raises(EvidenceMissing,match='real model evidence'):
        module._external_files({'frozen_registry':path},'final_score')


@pytest.mark.parametrize('stage,mode',[('train','real_train'),('candidates','real_train'),('backtest','real_backtest')])
def test_real_stage_rejects_nested_synthetic_dependency_before_validation(tmp_path,monkeypatch,stage,mode):
    import cvar_portfolio.etf.pipeline as module
    from cvar_portfolio.etf.artifacts import atomic_json
    from cvar_portfolio.etf.contracts import EvidenceMissing
    config=load_protocol('configs/etf-ranking.yaml','synthetic')
    config.update(input_kind='real',mode=mode,real_training_enabled=True,real_backtest_enabled=True)
    monkeypatch.setattr(module,'require_decisions',lambda *_:None)
    monkeypatch.setattr(module,'_root',lambda _:tmp_path)
    monkeypatch.setattr(module,'validate_manifest',lambda *_:pytest.fail('read dependency artifacts before admission'))
    dependency=module._dependencies(stage,mode)[0]
    atomic_json(tmp_path/(dependency+'.manifest.json'),dict(stage=dependency,mode=mode,
        business={'config':{'input_kind':'real'}},dependencies={'synthetic.manifest.json':'unused'}))
    atomic_json(tmp_path/'synthetic.manifest.json',dict(stage='data',mode='synthetic',
        business={'config':{'input_kind':'synthetic'}},dependencies={}))
    with pytest.raises(EvidenceMissing,match='synthetic dependency'):
        run_stage(stage,config,{},tmp_path,mode)


def test_bound_real_registry_metadata_admission_never_opens_label_paths(monkeypatch):
    import cvar_portfolio.etf.pipeline as module
    from cvar_portfolio.etf.contracts import EvidenceMissing
    evidence=dict(input_kind='real',schema_version=1,stage='data_evidence',status='verified',
        source_hashes={'observations':'a'*64},manifest_path='training-labels/receipt.json',
        **{key:'b'*64 for key in ('feature_hash','label_hash','calendar_hash','entries_hash',
            'requirements_hash','manifest_sha256','required_coverage_hash')})
    identity=dict(evidence_hash=module._evidence_hash(evidence),
        **{key:evidence[key] for key in ('feature_hash','label_hash','calendar_hash')})
    registry=dict(evidence=evidence,identity=identity,source_hashes=evidence['source_hashes'])
    monkeypatch.setattr(Path,'open',lambda *a,**kw:pytest.fail('metadata admission opened a file'))
    module._require_real_registry(registry)
    evidence['manifest_sha256']='c'*64
    with pytest.raises(EvidenceMissing,match='registry identity'):
        module._require_real_registry(registry)
