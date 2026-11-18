from datetime import datetime, timezone
import pytest
from cvar_portfolio.etf_rotation.evidence import evidence_at

def record(**kw):
    return dict(ts_code='510001.SH',kind='industry',status='verified',effective_from='2021-01-01',effective_to='2021-12-31',published_at='2021-06-01T12:00:00+08:00',payload={'group_id':'G1'},**kw)

def test_late_publication_cannot_reclassify_past():
    assert evidence_at([record()], '510001.SH','industry',datetime.fromisoformat('2021-03-01T18:00:00+08:00')) is None

def test_global_security_conflict():
    a=record(); b=dict(a,ts_code='*')
    with pytest.raises(ValueError,match='conflicting'):
        evidence_at([a,b],a['ts_code'],'industry',datetime.fromisoformat('2021-07-01T18:00:00+08:00'))

def test_naive_time_rejected():
    with pytest.raises(ValueError): evidence_at([], 'x','industry',datetime(2021,1,1))

def test_future_record_does_not_change_past_evidence():
    now=datetime.fromisoformat('2021-07-01T18:00:00+08:00')
    current=record()
    future=dict(current,published_at='2022-01-01T12:00:00+08:00',payload={'group_id':'G2'})
    assert evidence_at([current,future],current['ts_code'],'industry',now)==current
