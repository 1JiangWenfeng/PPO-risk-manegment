"""Tiny ETF parent/child identities: no market data or real preflight."""
import copy
import json
from pathlib import Path

import pytest

from cvar_portfolio.q5_multiasset import audit_inputs as audit
from cvar_portfolio.q5_multiasset import pipeline, sources
from cvar_portfolio.etf.artifacts import fingerprint, sha256


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def dependency(tmp_path, monkeypatch):
    parent = tmp_path/'external/manifest.json'
    parent.parent.mkdir()
    child = parent.parent/'unified_panel.parquet'
    child.write_bytes(b'small synthetic child')
    write(parent, {'outputs':{'unified_panel.parquet':sha256(child)}})
    entry = sources._verify_file(parent, sha256(parent))
    cfg = {'sources':{'etf_manifest':{'path':str(parent), 'sha256':sha256(parent)}}}
    current = dict(config_sha256=fingerprint(cfg), sources={'etf_manifest':entry},
        bundle={'path':str(parent.parent), 'files':{'manifest.json':sha256(parent)}},
        code={'files':{str(parent):sha256(parent)}}, environment={})
    current['derived_dependencies'] = sources.bind_derived_dependencies(current['sources'])
    root = tmp_path/'run'
    write(root/'source_manifest.json', current)
    write(root/'environment.json', {})
    write(root/'inputs/schema.json', {'evidence_kind':'synthetic_engineering'})
    write(root/'status.json', {'status':'completed'})
    monkeypatch.setattr(audit, '_code_inventory', lambda value:None)
    monkeypatch.setattr(pipeline, 'validate_config', lambda value:value)
    def fresh(config, repo):
        value = copy.deepcopy(current)
        value['derived_dependencies'] = sources.bind_derived_dependencies(value['sources'])
        return value
    monkeypatch.setattr(pipeline, 'bind_sources', fresh)
    return root, cfg, current, parent, child


def test_dependency_binding_normal_and_completed_readonly_audit(dependency):
    root, cfg, bound, parent, child = dependency
    assert set(bound['derived_dependencies']) == {'etf_manifest/unified_panel.parquet'}
    assert bound['derived_dependencies']['etf_manifest/unified_panel.parquet']['sha256'] == sha256(child)
    pipeline._verify_identity(root, cfg)
    audit.sources(root, cfg)


@pytest.mark.parametrize('damage', ['changed', 'deleted', 'omitted', 'digest', 'escape'])
def test_child_mutation_or_forged_inventory_is_rejected_readonly(dependency, damage):
    root, cfg, bound, parent, child = dependency
    parent_before = parent.read_bytes()
    if damage == 'changed':
        child.write_bytes(b'mutated child only')
    elif damage == 'deleted':
        child.unlink()
    elif damage == 'omitted':
        bound['derived_dependencies'] = {}
    elif damage == 'digest':
        bound['derived_dependencies']['etf_manifest/unified_panel.parquet']['sha256'] = '0'*64
    else:
        bound['derived_dependencies']['etf_manifest/unified_panel.parquet']['path'] = str(root/'../outside')
    write(root/'source_manifest.json', bound)
    before = {p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
    with pytest.raises((ValueError,OSError)):
        pipeline._verify_identity(root, cfg)
    with pytest.raises((ValueError,OSError)):
        audit.sources(root, cfg)
    assert before == {p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert parent.read_bytes() == parent_before


def test_parent_cannot_substitute_escape_for_required_child(tmp_path):
    parent = tmp_path/'manifest.json'
    write(parent, {'outputs':{'../unified_panel.parquet':'0'*64}})
    with pytest.raises(ValueError, match='unified_panel|dependency'):
        sources.bind_derived_dependencies({'etf_manifest':sources._verify_file(parent,sha256(parent))})
