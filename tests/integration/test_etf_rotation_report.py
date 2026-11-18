import json
from pathlib import Path

import pytest

from cvar_portfolio.etf_rotation import pipeline as p
from cvar_portfolio.etf_rotation.report import build_report
from cvar_portfolio.etf.artifacts import atomic_json, sha256, validate_manifest

CONFIG = Path('configs/etf-industry-rotation.json')


@pytest.fixture
def audited(tmp_path):
    root = tmp_path/'run'
    result = p.run_stage('audit', CONFIG, {}, root, 'synthetic')
    audits = json.loads((Path(result['manifest_path']).parent/'audits.json').read_text())
    return root, audits


def test_no_audit_and_tampered_account_rejected(audited):
    root, audits = audited
    with pytest.raises(ValueError, match='audit'):
        build_report(root, {})
    account = next((root/'backtest').rglob('account.json'))
    account.write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        build_report(root, audits)


def test_report_bound_six_accounts_eight_tables_five_charts_and_resume(audited):
    root, _ = audited
    result = p.run_stage('report', CONFIG, {}, root, 'synthetic')
    validate_manifest(root, result)
    dest = Path(result['manifest_path']).parent
    assert len(list((dest/'tables').glob('*.csv'))) == 8
    assert len(list((dest/'plots').glob('*.svg'))) == 5
    assert len(list((dest/'plots').glob('*.png'))) == 5
    info = json.loads((dest/'report-summary.json').read_text(encoding='utf-8'))
    assert info['synthetic_accounts'] == 6 and info['real_accounts'] == 0
    assert '合成' in (dest/'report.md').read_text(encoding='utf-8')
    for chart in (dest/'plots').glob('*.svg'):
        assert 'synthetic' in chart.read_text(encoding='utf-8')
        assert '5/10bp' in chart.read_text(encoding='utf-8')
    industry_chart = (dest/'plots/05-industry-weights.svg').read_text(encoding='utf-8')
    assert industry_chart.count('无股票行业持仓') == 2
    again = p.run_stage('report', CONFIG, {}, root, 'synthetic')
    assert again['resumed'] and again['outputs'] == result['outputs']
    (dest/'plots/01-nav.svg').write_text('tampered')
    with pytest.raises(ValueError, match='changed'):
        p.run_stage('report', CONFIG, {}, root, 'synthetic')


def test_supplied_audit_must_match_bound_audit(audited):
    root, audits = audited
    audits[next(iter(audits))]['status'] = 'failed'
    with pytest.raises(ValueError, match='audit'):
        build_report(root, audits)


def test_blocked_report_has_gaps_no_performance_and_zero_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'ROOT', tmp_path)
    monkeypatch.setattr(p, 'implementation_hashes', lambda: {'test': 'hash'})
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/etf-industry-rotation.evidence.json').write_text(
        json.dumps(dict(records=[], calendar=[], gaps=['historical identity unavailable'])))
    monkeypatch.setattr(p.data, 'read_quotes', lambda *a: pytest.fail('raw reader called'))
    root = tmp_path/'artifacts/etf-industry-rotation/blocked'
    result = p.run_stage('report', CONFIG.resolve(), {}, root, 'development')
    assert result['stage'] == 'report' and result['status'] == 'blocked_evidence'
    dest = Path(result['manifest_path']).parent
    assert not list(root.rglob('account.json'))
    assert not (dest/'plots').exists() and not (dest/'tables').exists()
    text = (dest/'report.md').read_text(encoding='utf-8')
    assert 'historical identity unavailable' in text
    assert json.loads((dest/'report-summary.json').read_text(encoding='utf-8'))['real_accounts'] == 0


def test_failed_account_generates_only_diagnostic_report(tmp_path, monkeypatch):
    original = p.simulate_rotation
    def failed(*args, **kwargs):
        result = original(*args, **kwargs)
        result['failure'] = {'reason': 'injected program failure'}
        return result
    monkeypatch.setattr(p, 'simulate_rotation', failed)
    root = tmp_path/'failed'
    result = p.run_stage('report', CONFIG, {}, root, 'synthetic')
    assert result['stage'] == 'report' and result['status'] == 'failed'
    dest = Path(result['manifest_path']).parent
    summary = json.loads((dest/'report-summary.json').read_text(encoding='utf-8'))
    assert summary['synthetic_accounts'] == summary['real_accounts'] == 0
    assert 'injected program failure' in summary['error']
    assert not (dest/'plots').exists()


def test_real_failed_diagnostic_is_not_mislabeled_evidence_blocked(tmp_path):
    # Minimal failure metadata only: no real prices, evidence or accounts invented.
    root = tmp_path/'failure_metadata'
    atomic_json(root/'run.json', dict(mode='development'))
    upstream = root/'backtest/attempt-0001/manifest.json'
    atomic_json(upstream, dict(stage='backtest', status='failed', outputs={}, error='program failure'))
    pending = root/'report/attempt-0001/manifest.json'
    atomic_json(pending, dict(status='running', dependencies={str(upstream.relative_to(root)): sha256(upstream)}))
    result = build_report(root, {})
    text = result.read_text(encoding='utf-8')
    assert '账户不完整，仅故障诊断' in text
    assert '数据证据未闭合' not in text
    assert not (result.parent/'plots').exists()



def test_matching_bound_ledger_only_audits_cannot_authorize_report(audited):
    root,audits=audited
    path=next((root/'audit').rglob('audits.json'))
    for audit in audits.values():
        audit.update(audit_scope='ledger_only',metrics_audit='not_performed')
    atomic_json(path,audits)
    mp=path.parent/'manifest.json'
    manifest=json.loads(mp.read_text(encoding='utf-8'))
    manifest['outputs'][str(path.relative_to(root))]=sha256(path)
    atomic_json(mp,manifest)
    validate_manifest(root,manifest)
    with pytest.raises(ValueError,match='passed bound audits'):
        build_report(root,audits)
