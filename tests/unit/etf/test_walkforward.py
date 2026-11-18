from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import polars as pl
import pytest

from cvar_portfolio.etf.config import load_protocol
from cvar_portfolio.etf.contracts import FEATURE_NAMES, EvidenceMissing, InvalidData, ProtocolPending
from cvar_portfolio.etf.splits import annual_schedule
from cvar_portfolio.etf.walkforward import frame_hash, fit_annual, score_frozen, version_for_date


def fixture(year=2023):
    calendar = [date(2016, 1, 1) + timedelta(days=i) for i in range((date(2026, 9, 30)-date(2016, 1, 1)).days+1)]
    version = annual_schedule(calendar)[year-2020]
    days = [date(2019, 2, 1), date(year, 3, 1), date(year, 8, 1), date(year, 9, 1)]
    records, targets = [], []
    for day in days:
        for i in range(12):
            records.append(dict(signal_date=day, ts_code=f'{i:06}',
                                signal_as_of=datetime.combine(day, datetime.min.time(), timezone.utc)+timedelta(hours=12),
                                **{name: (i+1)*.01+j*.001 for j,name in enumerate(FEATURE_NAMES)}))
            targets.append(dict(signal_date=day, ts_code=f'{i:06}', entry_date=day+timedelta(days=1),
                                exit_date=day+timedelta(days=6), return_5d=(i-5)*.002,
                                available_at=datetime.combine(day+timedelta(days=6), datetime.min.time(), timezone.utc)+timedelta(hours=12), label_valid=True))
    config=load_protocol('configs/etf-ranking.yaml', 'synthetic')
    config['models'].update(max_rounds=5, earlystop_rounds=2, min_data_in_leaf=2)
    config['proposed']['split_edges']['values'].update(minimum_fit_days=2, minimum_fit_rows=20, minimum_earlystop_days=2, minimum_earlystop_rows=20)
    evidence=dict(input_kind='synthetic', provenance=dict(kind='generated_fixture', generator='test_walkforward.fixture/v1'),
                  market_calendar=calendar, calendar_hash=hashlib.sha256(json.dumps([d.isoformat() for d in calendar], separators=(',', ':')).encode()).hexdigest(),
                  source_hashes={'generated_fixture': hashlib.sha256(b'fixture-v1').hexdigest()})
    return version, pl.DataFrame(records), pl.DataFrame(targets), config, evidence


def test_final_years_share_frozen_model():
    versions=[dict(version_year=2023, kind='final_frozen', score_start=date(2024,1,1), score_end=date(2026,9,30))]
    for day in [date(2024,2,1),date(2025,7,1),date(2026,9,30)]:
        assert version_for_date(day,versions)['version_year']==2023
    for day in [date(2023,12,31),date(2026,10,1)]:
        with pytest.raises(InvalidData): version_for_date(day,versions)
    with pytest.raises(InvalidData): version_for_date(date(2024,2,1),versions*2)


def test_hash_includes_schema_values_and_is_row_order_stable():
    _, features, *_=fixture()
    assert frame_hash(features)==frame_hash(features.reverse())
    assert frame_hash(features)!=frame_hash(features.with_columns((pl.col('ret_1')+1).alias('ret_1')))
    assert frame_hash(features)!=frame_hash(features.with_columns(pl.col('ret_1').cast(pl.Float32)))


@pytest.mark.parametrize('mutation', ['cutoff','kind','boundary','year','calendar_hash','future_label','future_feature','duplicate','as_of','provenance','source_hash'])
def test_admission_fails_before_training(mutation,tmp_path):
    version, features, labels, config, evidence=fixture()
    if mutation=='cutoff': version['cutoff']=date(2023,12,30)
    if mutation=='kind': version['kind']='development'
    if mutation=='boundary': version['earlystop_start']=date(2023,8,1)
    if mutation=='year': version['version_year']=2024
    if mutation=='calendar_hash': evidence['calendar_hash']='0'*64
    if mutation=='future_label': labels=labels.with_columns(pl.lit(date(2024,1,1)).alias('exit_date'))
    if mutation=='future_feature': features=features.with_columns(pl.lit(date(2024,1,1)).alias('signal_date'))
    if mutation=='duplicate': features=pl.concat([features,features.head(1)])
    if mutation=='as_of': features=features.with_columns(pl.lit(datetime(2024,1,1,tzinfo=timezone.utc)).alias('signal_as_of'))
    if mutation=='provenance': evidence['provenance']={'verified': True}
    if mutation=='source_hash': evidence['source_hashes']={}
    with pytest.raises((InvalidData,EvidenceMissing)): fit_annual(version,features,labels,config,evidence,tmp_path)
    assert not list(tmp_path.glob('version-*'))


def test_real_mode_never_accepts_bare_verified(tmp_path):
    version, features, labels, config, evidence=fixture()
    config.update(mode='real_train',input_kind='real',real_training_enabled=True)
    evidence={'verified':True,'input_kind':'real'}
    with pytest.raises((ProtocolPending,EvidenceMissing)):
        fit_annual(version,features,labels,config,evidence,tmp_path)


def test_real_receipt_coverage_is_required_even_with_decisions(monkeypatch,tmp_path):
    import cvar_portfolio.etf.walkforward as module
    version,features,labels,config,evidence=fixture()
    config.update(mode='real_train',input_kind='real',real_training_enabled=True)
    evidence.update(input_kind='real',receipt={'status':'verified'})
    monkeypatch.setattr(module,'require_decisions',lambda *_:None)
    with pytest.raises(EvidenceMissing): fit_annual(version,features,labels,config,evidence,tmp_path)


def test_subprocess_timeout_is_recorded_and_never_published(tmp_path):
    version,features,labels,config,evidence=fixture()
    config['proposed']['resource_limits']['values']['fit_seconds']=.01
    with pytest.raises(InvalidData,match='resource limit'):
        fit_annual(version,features,labels,config,evidence,tmp_path)
    assert not (tmp_path/'version-2023').exists()
    failures=list(tmp_path.glob('.pending-*/failure.json'))
    assert len(failures)==1
    payload=json.loads(failures[0].read_text())
    assert payload['status']=='failed'
    resource=json.loads(next(tmp_path.glob('.pending-*/huber.resources.json')).read_text())
    assert resource['status']=='timeout' and resource['pid']>0


def test_child_failure_propagates_without_partial_registry(tmp_path):
    version,features,labels,config,evidence=fixture()
    config['models']['max_rounds']=0
    with pytest.raises(InvalidData,match='training subprocess failed'):
        fit_annual(version,features,labels,config,evidence,tmp_path)
    assert not (tmp_path/'version-2023').exists()
    assert list(tmp_path.glob('.pending-*/failure.json'))


def test_memory_limit_stops_child(tmp_path):
    version,features,labels,config,evidence=fixture()
    config['proposed']['resource_limits']['values']['memory_gib']=.00001
    with pytest.raises(InvalidData,match='resource limit'):
        fit_annual(version,features,labels,config,evidence,tmp_path)
    resource=json.loads(next(tmp_path.glob('.pending-*/huber.resources.json')).read_text())
    assert resource['status']=='memory_limit'


def real_receipt(tmp_path):
    """Generated evidence fixtures only; no local market observations are read."""
    import cvar_portfolio.etf.walkforward as module
    version,features,labels,config,evidence=fixture()
    config.update(mode='real_train',input_kind='real',real_training_enabled=True)
    required=module._required_coverage(features,labels,evidence['market_calendar'])
    entries=pl.DataFrame([dict(ts_code=code,requirement=kind,effective_from=date(2016,1,1),
                              effective_to=date(2027,1,1),known_at=datetime(2015,1,1,tzinfo=timezone.utc),
                              status='verified',source_ref='synthetic generated evidence only')
                         for code in features['ts_code'].unique() for kind in module.TRAINING_REQUIREMENTS])
    bound=dict(schema_version=1,stage='data_evidence',status='verified',source_hashes=evidence['source_hashes'],
               feature_hash=frame_hash(features),label_hash=frame_hash(labels),calendar_hash=evidence['calendar_hash'],
               entries_hash=frame_hash(entries),requirements_hash=frame_hash(required))
    manifest=tmp_path/'generated-evidence-manifest.json'
    manifest.write_text(json.dumps(bound),encoding='utf-8')
    evidence.update(input_kind='real',entries=entries,requirements=required,
                    receipt=dict(bound,manifest_path=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    return module,features,labels,config,evidence,required


def test_receipt_checks_complete_independent_coverage(monkeypatch,tmp_path):
    module,features,labels,config,evidence,required=real_receipt(tmp_path)
    monkeypatch.setattr(module,'require_decisions',lambda *_:None)
    admitted=module._admit_evidence(config,evidence,frame_hash(features),frame_hash(labels),evidence['calendar_hash'],required)
    assert admitted['required_coverage_hash']==frame_hash(required)
    assert admitted['input_kind']=='real'


def test_receipt_relocation_keeps_business_identity_but_checks_new_file(monkeypatch,tmp_path):
    module,features,labels,config,evidence,required=real_receipt(tmp_path)
    monkeypatch.setattr(module,'require_decisions',lambda *_:None)
    def admit():
        return module._admit_evidence(config,evidence,frame_hash(features),frame_hash(labels),evidence['calendar_hash'],required)
    first=admit()
    moved=tmp_path/'same-content-new-location.json'
    moved.write_bytes(Path(evidence['receipt']['manifest_path']).read_bytes())
    evidence['receipt']['manifest_path']=str(moved)
    second=admit()
    assert first['manifest_path']!=second['manifest_path']
    assert module._evidence_hash(first)==module._evidence_hash(second)
    moved.write_text('{}',encoding='utf-8')
    with pytest.raises(EvidenceMissing): admit()


@pytest.mark.parametrize('mutation',['empty','missing','duplicate','future_stamp','future_evidence','source','feature','label','manifest','calendar','entries'])
def test_receipt_tampering_or_incomplete_coverage_fails(mutation,monkeypatch,tmp_path):
    module,features,labels,config,evidence,required=real_receipt(tmp_path)
    monkeypatch.setattr(module,'require_decisions',lambda *_:None)
    if mutation=='empty': evidence['requirements']=required.head(0)
    if mutation=='missing': evidence['requirements']=required.slice(1)
    if mutation=='duplicate': evidence['requirements']=pl.concat([required,required.head(1)])
    if mutation=='future_stamp': evidence['requirements']=required.with_columns(pl.lit(datetime(2024,1,1,tzinfo=timezone.utc)).alias('signal_as_of'))
    if mutation=='future_evidence': evidence['entries']=evidence['entries'].with_columns(pl.lit(datetime(2024,1,1,tzinfo=timezone.utc)).alias('known_at'))
    if mutation=='source': evidence['source_hashes']={'different':'a'*64}
    if mutation=='feature': features=features.with_columns((pl.col('ret_1')+1).alias('ret_1'))
    if mutation=='label': labels=labels.with_columns((pl.col('return_5d')+1).alias('return_5d'))
    if mutation=='calendar': evidence['calendar_hash']='a'*64
    if mutation=='manifest': evidence['receipt']['manifest_sha256']='a'*64
    if mutation=='entries': evidence['entries']=evidence['entries'].slice(1)
    if mutation in ('missing','duplicate','future_stamp','future_evidence','entries'):
        # Even a newly hash-bound but incomplete upstream manifest must fail.
        receipt=evidence['receipt']
        receipt['requirements_hash']=frame_hash(evidence['requirements'])
        receipt['entries_hash']=frame_hash(evidence['entries'])
        bound={k:v for k,v in receipt.items() if k not in ('manifest_path','manifest_sha256')}
        path=tmp_path/'generated-evidence-manifest.json'
        path.write_text(json.dumps(bound),encoding='utf-8')
        receipt['manifest_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(EvidenceMissing):
        module._admit_evidence(config,evidence,frame_hash(features),frame_hash(labels),evidence['calendar_hash'],required)


def test_label_offsets_must_match_bound_market_calendar(tmp_path):
    version,features,labels,config,evidence=fixture()
    labels=labels.with_columns((pl.col('entry_date')+timedelta(days=1)).alias('entry_date'))
    with pytest.raises(InvalidData,match='label horizon'):
        fit_annual(version,features,labels,config,evidence,tmp_path)


def test_exhausted_total_budget_never_starts_child(tmp_path):
    version,features,labels,config,evidence=fixture()
    config['proposed']['resource_limits']['values']['total_seconds']=.00001
    with pytest.raises(InvalidData,match='total_seconds'):
        fit_annual(version,features,labels,config,evidence,tmp_path)
    assert not (tmp_path/'version-2023').exists()


@pytest.mark.parametrize('section,key,value', [
    ('features','winsor_quantiles',[.1,.9]),('features','minimum_valid',21),
    ('labels','entry_offset',2),('labels','exit_offset',5),
    ('calendar','refit_earlystop',True),('calendar','retrain_frequency','monthly'),
])
def test_fixed_stage_semantics_cannot_be_silently_overridden(section,key,value,tmp_path):
    version,features,labels,config,evidence=fixture()
    config[section][key]=value
    with pytest.raises(InvalidData,match='stage semantics'):
        fit_annual(version,features,labels,config,evidence,tmp_path)


def test_training_common_raw_pool_precedes_label_join_and_processing(monkeypatch,tmp_path):
    import cvar_portfolio.etf.walkforward as module
    from cvar_portfolio.etf.models import huber_delta
    version,features,labels,config,evidence=fixture()
    features=features.with_columns([
        pl.when(pl.col('ts_code')=='000000').then(None).otherwise(pl.col(n)).alias(n) for n in FEATURE_NAMES[:3]
    ]).with_columns(pl.when(pl.col('ts_code')=='000001').then(None).otherwise(pl.col('ret_20')).alias('ret_20'))
    # Large early-stop perturbations must not enter fit-only statistics or delta.
    features=features.with_columns(pl.when(pl.col('signal_date')>=version['earlystop_start']).then(pl.col('ret_1')*1000).otherwise(pl.col('ret_1')).alias('ret_1'))
    seen=[]
    def inspect(stage,objective,params,delta,limits,remaining):
        train,valid=pl.read_ipc(stage/'fit.ipc'),pl.read_ipc(stage/'earlystop.ipc')
        assert train.height==valid.height==20
        assert not {'000000','000001'} & set(train['ts_code'])
        assert train['signal_date'].max()<version['earlystop_start']
        assert valid['signal_date'].min()>=version['earlystop_start']
        processor=json.loads((stage/'processor.json').read_text())
        expected=features.filter((pl.col('signal_date')<version['earlystop_start']) & (~pl.col('ts_code').is_in(['000000','000001'])))
        assert processor['ret_1']['median']==pytest.approx(expected['ret_1'].median())
        assert delta==huber_delta(labels.filter(pl.col('ts_code').is_in(train['ts_code'].unique().to_list()))['return_5d'].to_numpy())
        assert train.columns[-48:]==list(module.INPUT_NAMES) or set(module.INPUT_NAMES)<=set(train.columns)
        seen.append(objective)
        raise RuntimeError('intentional inspection stop')
    monkeypatch.setattr(module,'_run_model',inspect)
    with pytest.raises(RuntimeError,match='intentional inspection stop'):
        fit_annual(version,features,labels,config,evidence,tmp_path)
    assert seen==['huber']


def test_later_arm_failure_preserves_completed_arm_without_publishing(monkeypatch,tmp_path):
    import cvar_portfolio.etf.walkforward as module
    values=fixture()
    original=module._run_model
    def fail_second(stage,objective,*args):
        if objective=='mse': raise InvalidData('second arm failed')
        return original(stage,objective,*args)
    monkeypatch.setattr(module,'_run_model',fail_second)
    with pytest.raises(InvalidData,match='second arm failed'): fit_annual(*values,tmp_path)
    assert not (tmp_path/'version-2023').exists()
    assert list(tmp_path.glob('.pending-*/huber.txt'))
    assert list(tmp_path.glob('.pending-*/failure.json'))
    assert not list(tmp_path.glob('.pending-*/registry.json'))


@pytest.mark.parametrize('budget',[0.,-1.,float('nan'),float('inf'),True])
def test_exhausted_or_invalid_runtime_budget_never_starts_child(budget,monkeypatch,tmp_path):
    import cvar_portfolio.etf.walkforward as module
    version,features,labels,config,evidence=fixture()
    evidence['remaining_total_seconds']=budget
    monkeypatch.setattr(module,'_run_model',lambda *_:(_ for _ in ()).throw(AssertionError('must not launch')))
    with pytest.raises(InvalidData,match='remaining_total_seconds'):
        fit_annual(version,features,labels,config,evidence,tmp_path)
    assert not (tmp_path/'version-2023').exists()


@pytest.mark.parametrize('budget,expected',[(60.,60.),(999999.,28800)])
def test_runtime_budget_only_tightens_approved_limit(budget,expected,monkeypatch,tmp_path):
    import cvar_portfolio.etf.walkforward as module
    version,features,labels,config,evidence=fixture()
    evidence['remaining_total_seconds']=budget
    original=json.dumps(config,sort_keys=True)
    def inspect(stage,objective,params,delta,limits,remaining):
        assert limits['total_seconds']==expected
        assert 0<remaining<=expected
        raise RuntimeError('intentional budget inspection')
    monkeypatch.setattr(module,'_run_model',inspect)
    with pytest.raises(RuntimeError,match='budget inspection'): fit_annual(version,features,labels,config,evidence,tmp_path)
    failure=json.loads(next(tmp_path.glob('.pending-*/failure.json')).read_text())
    assert failure['runtime']['effective_limits']['total_seconds']==expected
    assert failure['runtime']['wall_seconds']>0
    assert json.dumps(config,sort_keys=True)==original
