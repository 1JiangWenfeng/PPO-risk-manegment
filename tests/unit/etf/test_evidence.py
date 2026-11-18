from datetime import date, datetime
import polars as pl
from cvar_portfolio.etf.evidence import validate_evidence, TRAINING_REQUIREMENTS, ACCOUNT_REQUIREMENTS


def requirement(kind='classification'):
    return pl.DataFrame([dict(ts_code='510300.SH', date=date(2020,1,2),requirement=kind,signal_as_of=datetime(2020,1,2,18))])


def entry(**kw):
    row=dict(ts_code='510300.SH', requirement='classification', effective_from=date(2019,1,1),effective_to=date(2021,1,1),known_at=datetime(2019,1,1),status='verified',source_ref='synthetic-fixture',value='domestic_a_share_equity_etf')
    row.update(kw); return row


def test_missing_empty_evidence_has_reason():
    out=validate_evidence(pl.DataFrame(),requirement()).row(0,named=True)
    assert out['status']=='missing' and out['reason']


def test_future_and_interval_evidence():
    for change in ({'known_at':datetime(2021,1,1)}, {'effective_to':date(2020,1,2)}, {'status':'pending'}):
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
