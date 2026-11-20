import json
from pathlib import Path
import pytest
from cvar_portfolio.etf_rotation.trend_contract import load_config, verify_bound_manifest
from cvar_portfolio.etf.artifacts import atomic_json, sha256

CONFIG = Path("configs/etf-rotation-rule-trend.json")

def test_cost_change_rejected(tmp_path):
    cfg=json.loads(CONFIG.read_text());cfg["costs"]=["0.001"]
    p=tmp_path/"bad.json";p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match="fixed_config"):load_config(p)

def test_changed_output_rejected(tmp_path):
    r=tmp_path/"source";r.mkdir();(r/"value.txt").write_text("old")
    atomic_json(r/"manifest.json",dict(status="completed",outputs={"value.txt":sha256(r/"value.txt")},identity={"implementation":{}}))
    digest=sha256(r/"manifest.json");(r/"value.txt").write_text("new")
    with pytest.raises(ValueError,match="output_changed"):verify_bound_manifest(r,digest,tmp_path)

@pytest.mark.parametrize("field,value", [("alpha", True), ("expected_days",727.0), ("extra",1), ("ma_periods",[5,10,20,61]), ("search",1)])
def test_strict_configuration_types_and_fields(tmp_path,field,value):
    cfg=json.loads(CONFIG.read_text());cfg[field]=value
    p=tmp_path/"bad.json";p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match="fixed_config"):load_config(p)

@pytest.mark.parametrize("text", ['{"alpha":0.95,"alpha":0.95}', '{"alpha":NaN}', '{"alpha":Infinity}'])
def test_duplicate_and_nonfinite_json(tmp_path,text):
    p=tmp_path/"bad.json";p.write_text(text)
    with pytest.raises(ValueError,match="fixed_config"):load_config(p)

def test_exact_config_accepted():
    assert load_config(CONFIG)['arms']==['T0','T1']

@pytest.mark.parametrize("change,error", [('status','source_incomplete'), ('output','escapes'), ('implementation','implementation_changed')])
def test_manifest_boundaries(tmp_path,change,error):
    r=tmp_path/'source';r.mkdir();(r/'x').write_text('x')
    m=dict(status='completed',outputs={'x':sha256(r/'x')},identity={'implementation':{}})
    if change=='status':m['status']='running'
    if change=='output':m['outputs']={'../outside':'0'*64}
    if change=='implementation':m['identity']['implementation']={'missing.py':'0'*64}
    atomic_json(r/'manifest.json',m)
    with pytest.raises(ValueError,match=error):verify_bound_manifest(r,sha256(r/'manifest.json'),tmp_path)

def test_manifest_digest_rejected_before_parse(tmp_path):
    (tmp_path/'manifest.json').write_text('invalid')
    with pytest.raises(ValueError,match='manifest_changed'):verify_bound_manifest(tmp_path,'0'*64,tmp_path)

def test_budget_calibration_leakage(tmp_path):
    from cvar_portfolio.etf_rotation.trend_contract import _budgets
    atomic_json(tmp_path/'budgets.json',dict(budgets={'2021':.1,'2022':.1,'2023':.1},calibration=[dict(signal_date='2020-12-31',fit_as_of='2020-12-31')]))
    with pytest.raises(ValueError,match='budget_calibration_leakage'):_budgets(tmp_path)

def fixture_tables():
    import polars as pl
    from datetime import date
    calendar=pl.DataFrame({'trade_date':[date(2020,12,31),date(2021,1,4),date(2024,1,2)]})
    schedule=pl.DataFrame({'signal_date':[date(2020,12,31)],'execute_date':[date(2021,1,4)]})
    cfg=dict(start='2021-01-04',end='2023-12-29',expected_days=1,expected_signals=1,mode='local_research_unverified')
    frozen=dict(cost='0.0005',initial_cash='1000000',mode=cfg['mode'],data_certified=False,days=['2021-01-04'],schedule=[dict(signal_date='2020-12-31',execute_date='2021-01-04')],next_date=[dict(date='2020-12-31',next_date='2021-01-04'),dict(date='2021-01-04',next_date='2024-01-02')],market=[dict(date='2020-12-31',quotes={}),dict(date='2021-01-04',quotes={})])
    return frozen,calendar,schedule,cfg

def test_future_calendar_metadata_accepted_but_quotes_rejected():
    from cvar_portfolio.etf_rotation.trend_contract import _verify_frozen
    f,c,s,cfg=fixture_tables();_verify_frozen(f,c,s,cfg)
    f['market'].append(dict(date='2024-01-02',quotes={}))
    with pytest.raises(ValueError,match='future_or_duplicate_market'):_verify_frozen(f,c,s,cfg)

def test_wrong_schedule_rejected():
    from cvar_portfolio.etf_rotation.trend_contract import _verify_frozen
    f,c,s,cfg=fixture_tables();f['schedule'][0]['signal_date']='2021-01-04'
    with pytest.raises(ValueError,match='frozen_schedule_or_dates'):_verify_frozen(f,c,s,cfg)

def test_future_price_row_not_hidden():
    import polars as pl
    from datetime import date
    from cvar_portfolio.etf_rotation.trend_contract import _date_ceiling
    with pytest.raises(ValueError,match='future_or_missing_date'):
        _date_ceiling(pl.DataFrame({'trade_date':[date(2021,1,4),date(2024,1,2)]}),'prices')

def test_source_chain_break_rejected(monkeypatch,tmp_path):
    import cvar_portfolio.etf_rotation.trend_contract as contract
    cfg=load_config(CONFIG)
    monkeypatch.setattr(contract,'verify_bound_manifest',lambda *a: {'identity':{'source_manifest_sha256':'wrong'}})
    with pytest.raises(ValueError,match='source_chain_broken'):contract.verify_sources(cfg,tmp_path)
