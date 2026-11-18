from datetime import date, datetime, timezone, timedelta
import polars as pl
import pytest
from cvar_portfolio.etf.labels import forward_label, build_labels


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
