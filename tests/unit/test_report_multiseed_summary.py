import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('report_multiseed',Path(__file__).resolve().parents[2]/'scripts/run_report_ppo_multiseed.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def test_summary_preserves_failures_and_counts_only_completed(tmp_path):
    outcomes={}
    for seed,value in [(42,1.),(7,3.)]:
        folder=tmp_path/str(seed);folder.mkdir()
        metrics={k:value for k in module.METRICS}
        module.save(folder/'result.json',dict(full=metrics,annual={str(y):metrics for y in [2024,2025,2026]}))
        outcomes[str(seed)]=dict(status='completed',output=str(folder))
    outcomes['11']=dict(status='failed',output=str(tmp_path/'11'),exit_code=1)
    module.aggregate(tmp_path,outcomes)
    summary=module.read(tmp_path/'summary.json')
    assert summary['full']['sharpe']['n']==2
    assert summary['full']['sharpe']['mean']==2
    assert summary['full']['sharpe']['std']==pytest.approx(2**.5)
    assert module.read(tmp_path/'outcomes.json')['11']['status']=='failed'
    assert len((tmp_path/'metrics-by-seed.csv').read_text(encoding='utf-8-sig').splitlines())==9

def test_empty_summary_is_valid_and_seed_list_is_fixed(tmp_path):
    module.aggregate(tmp_path,{})
    assert module.read(tmp_path/'summary.json')=={}
    assert len(module.SEEDS)==len(set(module.SEEDS))==10
    assert module.SEEDS[0]==42
