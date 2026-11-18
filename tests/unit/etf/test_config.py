from pathlib import Path
import pytest
from cvar_portfolio.etf.config import load_protocol
from cvar_portfolio.etf.contracts import ProtocolPending

def test_proposed_protocol_cannot_train():
    with pytest.raises(ProtocolPending):
        load_protocol(Path('configs/etf-ranking.yaml'), mode='real_train')

import json
import yaml
from cvar_portfolio.etf.config import DECISION_GROUPS, protocol_fingerprint, require_decisions
from cvar_portfolio.etf.contracts import InvalidData

@pytest.fixture
def protocol():
    return yaml.safe_load(Path('configs/etf-ranking.yaml').read_text(encoding='utf-8'))

def save(tmp_path, config):
    path = tmp_path / 'protocol.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    return path

def approve(config, groups=DECISION_GROUPS):
    fingerprint = protocol_fingerprint(config)
    for group in groups:
        config['decisions'][group] = {
            'status': 'approved', 'source': 'user decision ledger: synthetic test fixture',
            'decided_at': '2026-11-18T12:00:00+08:00',
            'config_fingerprint': fingerprint,
        }
    config['pending_decisions'] = [g for g in DECISION_GROUPS if g not in groups]

@pytest.mark.parametrize('mode', ['synthetic', 'audit'])
def test_nonexecuting_modes_load_pending_protocol(mode):
    c = load_protocol(Path('configs/etf-ranking.yaml'), mode)
    assert c['models']['fit_tasks'] == 12
    assert len(c['pending_decisions']) == 8
    assert not c['real_training_enabled']

@pytest.mark.parametrize('mode', ['real_train', 'real_backtest', 'final_score'])
def test_all_real_modes_reject_pending(mode):
    with pytest.raises(ProtocolPending):
        load_protocol(Path('configs/etf-ranking.yaml'), mode)

@pytest.mark.parametrize('section,key,value', [
    (None, 'unknown', 1), ('calendar', 'unknown', 1),
    ('portfolio', 'costs', [0.0005, -0.001]),
    ('calendar', 'cutoff_years', [2020, 2021, 2022, 2024]),
    ('calendar', 'final_start', __import__('datetime').date(2024, 1, 1)),
    ('calendar', 'final_end', '2026-10-01'),
    ('features', 'dimension', True),
])
def test_invalid_schema_and_confirmed_values(tmp_path, protocol, section, key, value):
    target = protocol if section is None else protocol[section]
    target[key] = value
    with pytest.raises(InvalidData):
        load_protocol(save(tmp_path, protocol), 'synthetic')

@pytest.mark.parametrize('output', ['../outside', 'artifacts/etf-ranking/../../outside',
                                   'E:/outside', '/outside', 'artifacts/etf-ranking-escape',
                                   'artifacts\\etf-ranking\\..\\outside'])
def test_output_cannot_escape(tmp_path, protocol, output):
    protocol['output_root'] = output
    with pytest.raises(InvalidData):
        load_protocol(save(tmp_path, protocol), 'synthetic')

def test_output_subdirectory_allowed(tmp_path, protocol):
    protocol['output_root'] = 'artifacts/etf-ranking/test'
    load_protocol(save(tmp_path, protocol), 'synthetic')

def test_status_alone_is_not_approval(tmp_path, protocol):
    protocol['decisions']['pool_rules']['status'] = 'approved'
    with pytest.raises(ProtocolPending):
        load_protocol(save(tmp_path, protocol), 'audit')

def test_approval_requires_current_fingerprint(protocol):
    approve(protocol)
    require_decisions(protocol, DECISION_GROUPS)
    protocol['proposed']['pool_rules']['values']['minimum_pool'] = 11
    with pytest.raises(ProtocolPending):
        require_decisions(protocol, ('pool_rules',))

@pytest.mark.parametrize('field,value', [('source', ''), ('decided_at', '2026-11-18'),
                                       ('config_fingerprint', 'invented')])
def test_approval_requires_provenance(protocol, field, value):
    approve(protocol)
    protocol['decisions']['pool_rules'][field] = value
    with pytest.raises(ProtocolPending):
        require_decisions(protocol, ('pool_rules',))

def test_approved_protocol_still_has_real_switch(tmp_path, protocol):
    approve(protocol)
    with pytest.raises(ProtocolPending, match='real_training_enabled'):
        load_protocol(save(tmp_path, protocol), 'real_train')

def test_synthetic_mode_cannot_admit_real_input(tmp_path, protocol):
    protocol['input_kind'] = 'real'
    with pytest.raises(InvalidData, match='synthetic input'):
        load_protocol(save(tmp_path, protocol), 'synthetic')

def test_real_mode_requires_real_identity(tmp_path, protocol):
    protocol['real_training_enabled'] = True
    approve(protocol)
    with pytest.raises(InvalidData, match='real input'):
        load_protocol(save(tmp_path, protocol), 'real_train')

def test_protocol_approval_is_separate_from_evidence(tmp_path, protocol):
    protocol['real_training_enabled'] = True
    protocol['input_kind'] = 'real'
    approve(protocol)
    assert load_protocol(save(tmp_path, protocol), 'real_train')['input_kind'] == 'real'

def test_unknown_mode_rejected():
    with pytest.raises(InvalidData):
        load_protocol(Path('configs/etf-ranking.yaml'), 'train')

def test_evidence_is_empty_unverified_template():
    c = json.loads(Path('configs/etf-ranking.evidence.json').read_text(encoding='utf-8'))
    assert set(c) == {'schema_version', 'source_root', 'entries'}
    assert c['entries'] == []

def test_unknown_decision_group_rejected(protocol):
    with pytest.raises(ProtocolPending):
        require_decisions(protocol, ('typo',))

TRAIN_GROUPS = ('pool_rules', 'feature_edges', 'split_edges', 'model_details', 'resource_limits')

@pytest.mark.parametrize('mode,switch,groups', [
    ('real_train', 'real_training_enabled', TRAIN_GROUPS),
    ('final_score', 'final_evaluation_enabled', TRAIN_GROUPS + ('output_contract',)),
])
def test_stage_approval_does_not_require_execution_or_statistics(tmp_path, protocol, mode, switch, groups):
    protocol['input_kind'] = 'real'
    protocol[switch] = True
    approve(protocol, groups)
    loaded = load_protocol(save(tmp_path, protocol), mode)
    assert loaded['decisions']['execution_rules']['status'] == 'pending'
    assert loaded['decisions']['statistics_rules']['status'] == 'pending'

@pytest.mark.parametrize('mode,switch,groups', [
    ('real_train', 'real_training_enabled', TRAIN_GROUPS),
    ('final_score', 'final_evaluation_enabled', TRAIN_GROUPS + ('output_contract',)),
])
def test_stage_approval_keeps_independent_false_switch(tmp_path, protocol, mode, switch, groups):
    protocol['input_kind'] = 'real'
    approve(protocol, groups)
    with pytest.raises(ProtocolPending, match=switch):
        load_protocol(save(tmp_path, protocol), mode)

def test_final_score_requires_output_contract(tmp_path, protocol):
    protocol['input_kind'] = 'real'
    protocol['final_evaluation_enabled'] = True
    approve(protocol, TRAIN_GROUPS)
    with pytest.raises(ProtocolPending, match='output_contract'):
        load_protocol(save(tmp_path, protocol), 'final_score')

def test_real_backtest_still_requires_execution_and_statistics(tmp_path, protocol):
    protocol['input_kind'] = 'real'
    protocol['real_backtest_enabled'] = True
    approve(protocol, TRAIN_GROUPS + ('output_contract',))
    with pytest.raises(ProtocolPending, match='execution_rules,statistics_rules'):
        load_protocol(save(tmp_path, protocol), 'real_backtest')
