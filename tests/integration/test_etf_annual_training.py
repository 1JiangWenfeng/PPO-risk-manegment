from datetime import date, datetime, timedelta, timezone
import hashlib
import json

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.etf.config import load_protocol
from cvar_portfolio.etf.contracts import FEATURE_NAMES, InvalidData
from cvar_portfolio.etf.splits import annual_schedule
from cvar_portfolio.etf.walkforward import fit_annual, score_frozen


def inputs(year=2023):
    first=date(2016,1,1)
    calendar=[first+timedelta(days=i) for i in range((date(2026,9,30)-first).days+1)]
    version=annual_schedule(calendar)[year-2020]
    records=[]; targets=[]
    for day in [date(2019,1,1),date(year,3,1),date(year,8,1),date(year,9,1)]:
        for i in range(12):
            records.append(dict(signal_date=day,ts_code=f'{i:06}',signal_as_of=datetime.combine(day,datetime.min.time(),timezone.utc)+timedelta(hours=12),
                                **{n: (i+1)*.01+j*.001 for j,n in enumerate(FEATURE_NAMES)}))
            targets.append(dict(signal_date=day,ts_code=f'{i:06}',entry_date=day+timedelta(days=1),exit_date=day+timedelta(days=6),return_5d=(i-5)*.002,
                                available_at=datetime.combine(day+timedelta(days=6),datetime.min.time(),timezone.utc)+timedelta(hours=12),label_valid=True))
    config=load_protocol('configs/etf-ranking.yaml','synthetic')
    config['models'].update(max_rounds=5,earlystop_rounds=2,min_data_in_leaf=2)
    config['proposed']['split_edges']['values'].update(minimum_fit_days=2,minimum_fit_rows=20,minimum_earlystop_days=2,minimum_earlystop_rows=20)
    evidence=dict(input_kind='synthetic',provenance={'kind':'generated_fixture','generator':'annual_integration/v1'},market_calendar=calendar,
                  calendar_hash=hashlib.sha256(json.dumps([str(d) for d in calendar],separators=(',',':')).encode()).hexdigest(),source_hashes={'fixture':hashlib.sha256(b'synthetic').hexdigest()})
    return version,pl.DataFrame(records),pl.DataFrame(targets),config,evidence


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    out=tmp_path_factory.mktemp('年度冻结')
    values=inputs()
    return values,fit_annual(*values,out),out


def test_three_arms_share_inputs_processor_and_frozen_versions(trained,monkeypatch):
    import cvar_portfolio.etf.walkforward as module
    values,registry,out=trained
    def forbidden(*args,**kwargs): raise AssertionError('scoring called fit')
    monkeypatch.setattr(module,'fit_model',forbidden)
    features=values[1].filter(pl.col('signal_date')==date(2023,9,1))
    features=pl.concat([features.with_columns(pl.lit(d).alias('signal_date'),pl.lit(datetime.combine(d,datetime.min.time(),timezone.utc)+timedelta(hours=12)).alias('signal_as_of')) for d in [date(2024,2,1),date(2025,7,1),date(2026,9,30)]])
    features=features.with_columns(pl.lit(999.).alias('return_5d'),pl.lit('do not export').alias('future_label'))
    scores=score_frozen(registry,features,out/'scores')
    assert scores.height==108
    assert not {'return_5d','future_label','entry_date','exit_date'} & set(scores.columns)
    assert set(scores['model_id'])=={'huber','mse','lambdarank'}
    assert scores['model_version'].unique().to_list()==[2023]
    assert scores['rank_percentile'].min()>=0 and scores['rank_percentile'].max()<=1
    for arm,meta in registry['models'].items():
        assert meta['processor_hash']==registry['processor_hash']
        assert meta['fit_key_hash']==registry['fit_key_hash']
        assert meta['earlystop_key_hash']==registry['earlystop_key_hash']
        assert meta['best_iteration']>=1
        assert scores.filter(pl.col('model_id')==arm)['model_hash'].n_unique()==1
    assert len(registry['feature_names'])==48
    assert registry['max_label_exit']<'2023-12-31'
    assert registry['runtime']['wall_seconds']>0


def test_recovery_checks_all_hashes_and_does_not_fit(trained,monkeypatch):
    import cvar_portfolio.etf.walkforward as module
    values,registry,out=trained
    monkeypatch.setattr(module,'_run_model',lambda *_:(_ for _ in ()).throw(AssertionError('cache refit')))
    assert fit_annual(*values,out)==registry
    depleted=list(values)
    depleted[-1]=dict(depleted[-1],remaining_total_seconds=0.)
    assert fit_annual(*depleted,out)==registry
    changed=list(values)
    changed[1]=changed[1].with_columns((pl.col('ret_1')+1).alias('ret_1'))
    with pytest.raises(InvalidData,match='cache identity'): fit_annual(*changed,out)


def test_recovery_verifies_requested_directory_even_if_registry_points_elsewhere(trained,tmp_path,monkeypatch):
    import shutil
    import cvar_portfolio.etf.walkforward as module
    values,registry,out=trained
    shutil.copytree(out/'version-2023',tmp_path/'version-2023')
    with (tmp_path/'version-2023'/'processor.json').open('ab') as handle: handle.write(b' ')
    monkeypatch.setattr(module,'_run_model',lambda *_:(_ for _ in ()).throw(AssertionError('must not refit')))
    with pytest.raises(InvalidData,match='artifact hash'): fit_annual(*values,tmp_path)


def test_scoring_filters_invalid_s_rows_before_transform_and_rejects_bad_dates(trained):
    values,registry,out=trained
    features=values[1].filter(pl.col('signal_date')==date(2023,9,1)).with_columns(pl.lit(date(2024,2,1)).alias('signal_date'),pl.lit(datetime(2024,2,1,12,tzinfo=timezone.utc)).alias('signal_as_of'))
    changed=features.with_columns([pl.when(pl.col('ts_code')=='000000').then(None).otherwise(pl.col(n)).alias(n) for n in FEATURE_NAMES[:3]])
    assert score_frozen(registry,changed,out/'filtered').height==33
    for day in [date(2023,1,1),date(2026,10,1)]:
        with pytest.raises(InvalidData): score_frozen(registry,features.with_columns(pl.lit(day).alias('signal_date')),out/'bad')


@pytest.mark.parametrize('missing_ret20',[None,float('nan')])
def test_scoring_preserves_23_valid_features_when_only_ret20_missing(trained,missing_ret20):
    from scipy.stats import rankdata
    values,registry,out=trained
    frame=values[1].head(12).with_columns(
        pl.lit(date(2024,2,1)).alias('signal_date'),
        pl.lit(datetime(2024,2,1,12,tzinfo=timezone.utc)).alias('signal_as_of'),
        pl.when(pl.col('ts_code')=='000000').then(missing_ret20).otherwise(pl.col('ret_20')).alias('ret_20'))
    scores=score_frozen(registry,frame,out/'all-scoreable-s')
    assert scores.height==36
    assert scores.filter(pl.col('ts_code')=='000000').height==3
    assert scores.filter(pl.col('ts_code')=='000000')['quality_flags'].to_list()==['missing_features=1']*3
    for arm in ['huber','mse','lambdarank']:
        arm_scores=scores.filter(pl.col('model_id')==arm)
        assert arm_scores.height==12
        assert arm_scores['rank_percentile'].to_numpy()==pytest.approx((rankdata(arm_scores['raw_score'].to_numpy(),method='average')-1)/11)


def test_scoring_preserves_nine_scoreable_etfs_without_candidate_minimum(trained):
    from scipy.stats import rankdata
    values,registry,out=trained
    frame=values[1].head(9).with_columns(
        pl.lit(date(2024,2,1)).alias('signal_date'),
        pl.lit(datetime(2024,2,1,12,tzinfo=timezone.utc)).alias('signal_as_of'))
    scores=score_frozen(registry,frame,out/'nine-scoreable-s')
    assert scores.height==27
    for arm in ['huber','mse','lambdarank']:
        arm_scores=scores.filter(pl.col('model_id')==arm)
        assert arm_scores.height==9
        assert arm_scores['rank_percentile'].to_numpy()==pytest.approx((rankdata(arm_scores['raw_score'].to_numpy(),method='average')-1)/8)


def test_scoring_never_reads_persisted_training_or_label_tables(trained,monkeypatch):
    import cvar_portfolio.etf.walkforward as module
    values,registry,out=trained
    original=module._sha
    def inference_only(path):
        if path.name in {'fit.ipc','earlystop.ipc','split-diagnostics.json'}:
            raise AssertionError('frozen scoring accessed training/label artifact')
        return original(path)
    monkeypatch.setattr(module,'_sha',inference_only)
    frame=values[1].head(12).with_columns(pl.lit(date(2024,2,1)).alias('signal_date'),pl.lit(datetime(2024,2,1,12,tzinfo=timezone.utc)).alias('signal_as_of'))
    assert score_frozen(registry,frame,out/'inference-only').height==36


@pytest.mark.parametrize('artifact',['processor','huber','huber_sidecar','registry'])
def test_tampered_artifacts_fail_before_scoring(trained,tmp_path,artifact):
    import shutil
    values,registry,out=trained
    copied=tmp_path/'version-2023'
    shutil.copytree(out/'version-2023',copied)
    cloned=json.loads(json.dumps(registry))
    cloned['artifact_root']=str(copied.resolve())
    if artifact=='registry': cloned['delta']+=1
    else:
        name={'processor':'processor.json','huber':'huber.txt','huber_sidecar':'huber.txt.metadata.json'}[artifact]
        with (copied/name).open('ab') as file: file.write(b' ')
    frame=values[1].head(12).with_columns(pl.lit(date(2024,2,1)).alias('signal_date'),pl.lit(datetime(2024,2,1,12,tzinfo=timezone.utc)).alias('signal_as_of'))
    with pytest.raises(InvalidData): score_frozen(cloned,frame,tmp_path/'scored')


def test_all_approved_versions_produce_exactly_twelve_tasks(tmp_path):
    count=0
    for year in range(2020,2024):
        values=inputs(year)
        registry=fit_annual(*values,tmp_path)
        assert registry['version_year']==year
        count+=len(registry['models'])
        assert registry['kind']==('final_frozen' if year==2023 else 'development')
    assert count==12
