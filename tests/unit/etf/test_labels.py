from datetime import date, datetime, timezone, timedelta
import polars as pl
import pytest
from cvar_portfolio.etf.labels import forward_label, build_labels
from cvar_portfolio.etf.splits import annual_schedule
from cvar_portfolio.etf.contracts import InvalidData


def test_forward_and_truncation():
    cal=[date(2023,1,2)+timedelta(days=i) for i in range(7)]
    y=forward_label(cal,dict(zip(cal,[10,20,21,22,23,24,30])),cal[0])
    assert y['return_5d']==pytest.approx(.5)
    assert y['entry_date']==cal[1] and y['exit_date']==cal[6]
    assert forward_label(cal,{},cal[1])['reason']=='horizon_truncated'


def test_missing_interim_event_evidence_blocks_valid_endpoints():
    cal=[date(2023,1,2)+timedelta(days=i) for i in range(7)]
    t=datetime(2023,1,10,tzinfo=timezone.utc)
    panel=pl.DataFrame([dict(ts_code='A',trade_date=d,total_return_close=float(i+1),price_available_at=t,return_valid=True) for i,d in enumerate(cal) if i != 3])
    ev=pl.DataFrame([dict(ts_code='A',requirement=r,effective_from=cal[0],effective_to=cal[3],known_at=t,status='verified',source_ref='synthetic') for r in ('adjustment','corporate_actions')])
    result=build_labels(panel,cal,ev).filter(pl.col('signal_date')==cal[0]).row(0,named=True)
    assert not result['label_valid']


def test_certified_events_set_actual_latest_availability():
    cal=[date(2023,1,2)+timedelta(days=i) for i in range(7)]
    t=datetime(2023,1,10,tzinfo=timezone.utc)
    later=t+timedelta(days=1)
    panel=pl.DataFrame([dict(ts_code='A',trade_date=d,total_return_close=float(i+1),price_available_at=t,return_valid=True) for i,d in enumerate(cal)])
    ev=pl.DataFrame([dict(ts_code='A',requirement=r,effective_from=cal[0],effective_to=date(2023,2,1),known_at=later,status='verified',source_ref='synthetic') for r in ('adjustment','corporate_actions')])
    result=build_labels(panel,cal,ev).filter(pl.col('signal_date')==cal[0]).row(0,named=True)
    assert result['label_valid'] and result['available_at']==later


def test_extended_calendar_is_shared_but_october_quotes_are_rejected():
    import pandas as pd
    cal = pd.bdate_range('2016-01-01', '2026-10-05').date.tolist()
    assert len(annual_schedule(cal)) == 4
    t = datetime(2026, 9, 30, tzinfo=timezone.utc)
    row = dict(ts_code='A', trade_date=date(2026,9,30), total_return_close=1.0, price_available_at=t, return_valid=True)
    out = build_labels(pl.DataFrame([row]), cal, pl.DataFrame())
    assert out['reason'][0] == 'horizon_truncated'
    row['trade_date'] = date(2026,10,1)
    with pytest.raises(InvalidData):
        build_labels(pl.DataFrame([row]), cal, pl.DataFrame())


def test_later_overlapping_evidence_does_not_invalidate_mature_label():
    cal=[date(2023,1,2)+timedelta(days=i) for i in range(7)]
    t=datetime(2023,1,10,tzinfo=timezone.utc)
    panel=pl.DataFrame([dict(ts_code='A',trade_date=d,total_return_close=float(i+1),price_available_at=t,return_valid=True) for i,d in enumerate(cal)])
    entries=[dict(ts_code='A',requirement=r,effective_from=cal[0],effective_to=date(2023,2,1),known_at=t,status='verified',source_ref='synthetic') for r in ('adjustment','corporate_actions')]
    later=dict(entries[0], known_at=t+timedelta(days=2), source_ref='later')
    before=build_labels(panel,cal,pl.DataFrame(entries)).row(0,named=True)
    after=build_labels(panel,cal,pl.DataFrame(entries+[later])).row(0,named=True)
    assert before['label_valid'] and after == before


def test_late_missing_event_coverage_delays_availability():
    cal=[date(2023,1,2)+timedelta(days=i) for i in range(7)]
    t=datetime(2023,1,10,tzinfo=timezone.utc); later=t+timedelta(days=2)
    panel=pl.DataFrame([dict(ts_code='A',trade_date=d,total_return_close=float(i+1),price_available_at=t,return_valid=True) for i,d in enumerate(cal)])
    entries=[dict(ts_code='A',requirement=r,effective_from=cal[0],effective_to=date(2023,2,1),known_at=(later if r=='corporate_actions' else t),status='verified',source_ref='synthetic') for r in ('adjustment','corporate_actions')]
    out=build_labels(panel,cal,pl.DataFrame(entries)).row(0,named=True)
    assert out['label_valid'] and out['available_at']==later
