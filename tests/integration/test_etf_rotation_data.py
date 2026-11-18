from datetime import date, datetime
import json
from pathlib import Path
import polars as pl
import pytest
from cvar_portfolio.etf_rotation import data
from cvar_portfolio.etf_rotation.protocol import TABLE_SCHEMAS
from cvar_portfolio.etf_rotation.evidence import check_admission

@pytest.fixture
def config(): return json.loads(Path('configs/etf-industry-rotation.json').read_text(encoding='utf-8-sig'))

def fixtures():
    ds=[date(2021,1,d) for d in (4,5,6)]
    calendar=pl.DataFrame([dict(trade_date=d,known_at=datetime.fromisoformat('2020-12-01T12:00:00+08:00'),source_sha256='calendar') for d in ds],schema=data.CALENDAR_SCHEMA)
    values={'identity':{'asset_type':'industry'},'industry':{'group_id':'G1'},'listing':{'listed':True},'termination':{'terminated':False},'amount_unit':{'unit':'CNY'},'total_return':{'algorithm':'close_factor_ratio'},'availability':{'quote_known_at':{str(d):f'{d}T17:00:00+08:00' for d in ds}},'delisted_coverage':{},'calendar':{}}
    evidence=[dict(kind=k,ts_code='*',status='verified',effective_from='2020-01-01',effective_to='2023-12-31',published_at='2020-01-01T12:00:00+08:00',payload=json.dumps(v),sha256=k) for k,v in values.items()]
    quotes=pl.DataFrame([dict(trade_date=d,ts_code='510001.SH',close=float(i+10),adj_factor=2.,amount_cny=2e7,volume_lots=100.,source_path='synthetic',source_sha256='synthetic') for i,d in enumerate(ds)],schema=TABLE_SCHEMAS['quotes'])
    return quotes,evidence,calendar

def test_unit_anchor_and_ratio(config):
    q,e,c=fixtures(); p,x=data.admit_panel(q,e,c,config)
    assert x.is_empty(); assert p['unit_price'].to_list()==pytest.approx([1,1.1,1.2])

def test_gap_never_zero_filled(config):
    q,e,c=fixtures(); p,_=data.admit_panel(q.filter(pl.col('trade_date')!=date(2021,1,5)),e,c,config)
    assert p['unit_price'].to_list()==[1,None]
    assert p['invalid_reason'][-1]=='unverified_gap_return'

def test_invalid_observation_retained_blocks_later(config):
    q,e,c=fixtures(); q=q.with_columns(pl.when(pl.col('trade_date')==date(2021,1,5)).then(0.).otherwise(pl.col('close')).alias('close'))
    p,_=data.admit_panel(q,e,c,config)
    assert p['unit_price'].to_list()==[1,None,None]
    assert not p['tradable'][1]

def test_missing_identity_no_name_proxy(config):
    q,e,c=fixtures(); p,x=data.admit_panel(q,[r for r in e if r['kind']!='identity'],c,config)
    assert p.is_empty() and x.height==3
    assert check_admission(p,x,e,'development')['blocked']

def test_calendar_publication(config):
    q,e,c=fixtures(); c=c.with_columns(pl.lit(datetime.fromisoformat('2022-01-01T00:00:00+08:00')).cast(data.CALENDAR_SCHEMA['known_at']).alias('known_at'))
    p,x=data.admit_panel(q,e,c,config); assert p.is_empty() and x.height==3

@pytest.mark.parametrize('freeze',[None,{}, {'status':'frozen'}, {'manifest_path':'missing','sha256':'fake'}])
def test_evaluation_guard_before_read(config,monkeypatch,freeze):
    calls=[]; monkeypatch.setattr(data,'read_quotes',lambda *a: calls.append(a))
    with pytest.raises((ValueError,FileNotFoundError)):
        data.load_panel(config,Path('missing-evidence'),'evaluation',freeze)
    assert not calls

def test_development_scope(config,monkeypatch,tmp_path):
    q,e,c=fixtures(); index=tmp_path/'e.json'; index.write_text(json.dumps({'records':e,'calendar':[dict(trade_date=str(r['trade_date']),known_at=r['known_at'].isoformat(),source_sha256=r['source_sha256']) for r in c.to_dicts()]}))
    calls=[]
    def read(*args): calls.append(args); return q
    monkeypatch.setattr(data,'read_quotes',read)
    p,_=data.load_panel(config,index,'development')
    assert p.height==3 and calls[0][3]==date(2023,12,31)

def test_empty_evidence_no_raw_read(config,monkeypatch):
    monkeypatch.setattr(data,'read_quotes',lambda *a: pytest.fail('raw read'))
    p,c=data.load_panel(config,Path('configs/etf-industry-rotation.evidence.json'),'development')
    assert p.is_empty() and c.is_empty()

def test_tampered_freeze_artifact_blocks_before_read(config,monkeypatch,tmp_path):
    import hashlib
    artifact=tmp_path/'development.json'; artifact.write_text('original')
    index=tmp_path/'evidence.json'; index.write_text('{}')
    manifest={'status':'frozen','development_completed':True,
        'protocol_sha256':hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        'evidence_sha256':hashlib.sha256(index.read_bytes()).hexdigest(),
        'files':{'development.json':hashlib.sha256(artifact.read_bytes()).hexdigest()}}
    frozen=tmp_path/'freeze.json'; frozen.write_text(json.dumps(manifest))
    freeze={'manifest_path':str(frozen),'sha256':hashlib.sha256(frozen.read_bytes()).hexdigest()}
    artifact.write_text('tampered')
    monkeypatch.setattr(data,'read_quotes',lambda *a: pytest.fail('evaluation raw read'))
    with pytest.raises(ValueError,match='artifact'): data.load_panel(config,index,'evaluation',freeze)

def test_partial_missing_evidence_never_silent_pool(config,monkeypatch,tmp_path):
    q,e,c=fixtures(); e=[r for r in e if r['kind']!='availability']
    index=tmp_path/'e.json'; index.write_text(json.dumps({'records':e,'calendar':[dict(trade_date=str(r['trade_date']),known_at=r['known_at'].isoformat(),source_sha256=r['source_sha256']) for r in c.to_dicts()]}))
    monkeypatch.setattr(data,'read_quotes',lambda *args:q)
    with pytest.raises(data.EvidenceBlocked) as caught: data.load_panel(config,index,'development')
    assert caught.value.exclusions.height==3
