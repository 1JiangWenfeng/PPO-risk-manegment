from datetime import date, datetime, timezone
import pytest
from cvar_portfolio.etf.contracts import InvalidData
import polars as pl
from cvar_portfolio.etf.evidence import validate_evidence, TRAINING_REQUIREMENTS, ACCOUNT_REQUIREMENTS


def requirement(kind='classification'):
    return pl.DataFrame([dict(ts_code='510300.SH', date=date(2020,1,2),requirement=kind,signal_as_of=datetime(2020,1,2,18,tzinfo=timezone.utc))])


def entry(**kw):
    row=dict(ts_code='510300.SH', requirement='classification', effective_from=date(2019,1,1),effective_to=date(2021,1,1),known_at=datetime(2019,1,1,tzinfo=timezone.utc),status='verified',source_ref='synthetic-fixture',value='domestic_a_share_equity_etf')
    row.update(kw); return row


def test_missing_empty_evidence_has_reason():
    out=validate_evidence(pl.DataFrame(),requirement()).row(0,named=True)
    assert out['status']=='missing' and out['reason']


def test_future_and_interval_evidence():
    for change in ({'known_at':datetime(2021,1,1,tzinfo=timezone.utc)}, {'effective_to':date(2020,1,2)}, {'status':'pending'}):
        assert validate_evidence(pl.DataFrame([entry(**change)]), requirement())['status'][0]!='verified'


def test_overlap_identity_fails():
    entries=pl.DataFrame([entry(),entry(value='other')])
    assert validate_evidence(entries,requirement())['status'][0]=='failed'


def test_training_does_not_require_trading_status():
    assert 'trading_status' not in TRAINING_REQUIREMENTS
    assert 'trading_status' in ACCOUNT_REQUIREMENTS
    entries=pl.DataFrame([entry(requirement=r) for r in TRAINING_REQUIREMENTS])
    req=pl.concat([requirement(r) for r in TRAINING_REQUIREMENTS])
    assert set(validate_evidence(entries,req)['status'])=={'verified'}
    assert validate_evidence(entries,requirement('trading_status'))['status'][0]=='missing'


def test_future_overlap_does_not_change_historical_result():
    entries=pl.DataFrame([entry(),entry(value='future correction',known_at=datetime(2021,1,1,tzinfo=timezone.utc))])
    out=validate_evidence(entries,requirement()).row(0,named=True)
    assert out['status']=='verified' and out['value']=='domestic_a_share_equity_etf'


def test_only_future_evidence_explains_missing():
    out=validate_evidence(pl.DataFrame([entry(known_at=datetime(2021,1,1,tzinfo=timezone.utc))]),requirement()).row(0,named=True)
    assert out['status']=='missing' and 'published after' in out['reason']


def test_naive_evidence_and_cutoff_rejected():
    req=requirement().with_columns(pl.col('signal_as_of').dt.replace_time_zone(None))
    entries=pl.DataFrame([entry(known_at=datetime(2019,1,1))])
    with pytest.raises(InvalidData): validate_evidence(entries,req)
