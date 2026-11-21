"""Frozen protocol, immutable public axes and read-only source binding."""
import copy
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from cvar_portfolio.q5_multiasset import sources
from cvar_portfolio.q5_multiasset.contracts import (
    AccountState, AllocationProblem, AllocationResult, FillResult, FrozenOrder,
    MarketPanel, ResearchError, RiskWindow, SignalPanel, validate_config,
)
from cvar_portfolio.etf.artifacts import sha256


REPO = Path(__file__).resolve().parents[2]


def config():
    return json.loads((REPO / 'configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize(('field', 'value'), [
    ('cost_per_side', .001), ('risk_window', 251), ('vol_window', 59),
    ('arms', ['R0', 'R1', 'R2']), ('mode', 'certified'), ('turnover_cap', .5),
    ('data_certified', True), ('live_execution', True), ('promotion_allowed', True),
    ('alpha', .9), ('ema_span', True), ('unknown', 1),
])
def test_reject_changed_protocol(field, value):
    cfg = config()
    cfg[field] = value
    with pytest.raises(ResearchError, match=field):
        validate_config(cfg)


def test_config_copy_and_nested_protocol():
    cfg = config()
    result = validate_config(cfg)
    result['bootstrap']['block'] = 1
    assert cfg['bootstrap']['block'] == 20
    cfg['bootstrap']['block'] = 21
    with pytest.raises(ResearchError, match='bootstrap.block'):
        validate_config(cfg)
    cfg = config()
    cfg['sources']['q5_manifest']['path'] = '../escape'
    with pytest.raises(ResearchError, match='sources.q5_manifest.path'):
        validate_config(cfg)


def test_missing_protocol_rejected():
    cfg = config()
    del cfg['turnover_cap']
    with pytest.raises(ResearchError, match='turnover_cap'):
        validate_config(cfg)


def test_verify_file_rejects_hash_mismatch(tmp_path):
    path = tmp_path / 'source'
    path.write_text('changed', encoding='utf-8')
    with pytest.raises(ResearchError, match='source') as error:
        sources._verify_file(path, '0' * 64)
    assert error.value.code == 'SOURCE_HASH'


def bundle_fixture(tmp_path, entries=None):
    bundle = tmp_path / 'bundle'
    (bundle / 'configs').mkdir(parents=True)
    (bundle / 'q5risk').mkdir()
    (bundle / 'q5risk/model.py').write_text('VALUE = 1', encoding='utf-8')
    entries = entries or {'q5risk/model.py': sha256(bundle / 'q5risk/model.py')}
    manifest = bundle / 'configs/files.sha256.json'
    manifest.write_text(json.dumps(entries), encoding='utf-8')
    return bundle, sha256(manifest)


@pytest.mark.parametrize('escape', ['../outside', 'C:/outside', '..\\outside'])
def test_bundle_rejects_manifest_path_escape(tmp_path, escape):
    bundle, digest = bundle_fixture(tmp_path, {escape: '0' * 64})
    with pytest.raises(ResearchError, match='escape'):
        sources._verify_bundle(bundle, digest)


def test_bundle_checks_every_declared_file(tmp_path):
    bundle, digest = bundle_fixture(tmp_path)
    assert sources._verify_bundle(bundle, digest)['q5risk/model.py'] == sha256(bundle / 'q5risk/model.py')
    (bundle / 'q5risk/model.py').write_text('VALUE = 2', encoding='utf-8')
    with pytest.raises(ResearchError, match='model.py'):
        sources._verify_bundle(bundle, digest)


def test_reference_rejects_conflicting_loaded_package(tmp_path, monkeypatch):
    conflicting = ModuleType('q5risk')
    conflicting.__file__ = str(tmp_path / 'other/q5risk/__init__.py')
    monkeypatch.setitem(sys.modules, 'q5risk', conflicting)
    bundle = REPO / config()['sources']['q5_manifest']['path']
    with pytest.raises(ResearchError, match='q5risk') as error:
        sources.load_reference(bundle.parents[1])
    assert error.value.code == 'REFERENCE_CONFLICT'


def test_reference_import_verified_and_sys_path_restored(tmp_path, monkeypatch):
    bundle, _ = bundle_fixture(tmp_path)
    (bundle / 'q5risk/__init__.py').write_text('', encoding='utf-8')
    for name in ('predict', 'model', 'regime', 'allocator'):
        (bundle / f'q5risk/{name}.py').write_text('MIN_TRAIN = 504\nMAX_TRAIN = 756\n', encoding='utf-8')
    strategy = dict(weights={'LightGBM': .375, 'XGBoost': .375, 'MLP': .25},
                    ema=15, membership_buffer=2.25, red_confirm=3, red_equity_cap=.75,
                    cv=dict(alpha=.95, lookback=252, uniform_fraction=.5, max_weight_multiple=4.),
                    lightgbm_columns=list(range(42)))
    (bundle / 'configs/strategy.json').write_text(json.dumps(strategy), encoding='utf-8')
    entries = {p.relative_to(bundle).as_posix(): sha256(p) for p in bundle.rglob('*')
               if p.is_file() and p.name != 'files.sha256.json'}
    manifest = bundle / 'configs/files.sha256.json'
    manifest.write_text(json.dumps(entries), encoding='utf-8')
    monkeypatch.setattr(sources, '_MANIFEST_SHA', sha256(manifest))
    for name in tuple(sys.modules):
        if name == 'q5risk' or name.startswith('q5risk.'):
            monkeypatch.delitem(sys.modules, name)
    before = sys.path.copy()
    try:
        reference = sources.load_reference(bundle)
        assert sys.path == before
        for name in ('predict', 'model', 'regime', 'allocator'):
            assert Path(getattr(reference, name).__file__).resolve().is_relative_to(bundle.resolve())
        assert reference.regime.MIN_TRAIN == 504
        assert not list(bundle.rglob('__pycache__'))
    finally:
        for name in tuple(sys.modules):
            if name == 'q5risk' or name.startswith('q5risk.'):
                sys.modules.pop(name)


def test_bind_sources_records_verified_identities_and_environment(tmp_path, monkeypatch):
    bundle, digest = bundle_fixture(tmp_path)
    strategy = dict(weights={'LightGBM': .375, 'XGBoost': .375, 'MLP': .25},
                    ema=15, membership_buffer=2.25, red_confirm=3, red_equity_cap=.75,
                    cv=dict(alpha=.95, lookback=252, uniform_fraction=.5, max_weight_multiple=4.),
                    lightgbm_columns=list(range(42)))
    strategy_path = bundle / 'configs/strategy.json'
    strategy_path.write_text(json.dumps(strategy), encoding='utf-8')
    child = tmp_path/'unified_panel.parquet'
    child.write_bytes(b'synthetic ETF child')
    parent = tmp_path/'etf-manifest.json'
    parent.write_text(json.dumps({'outputs':{'unified_panel.parquet':sha256(child)}}),encoding='utf-8')
    # Inject only synthetic source locations at the already-tested config seam.
    cfg = config()
    cfg['sources'] = {name: {'path': path.relative_to(tmp_path).as_posix(), 'sha256': sha256(path)}
                      for name, path in [('q5_manifest', bundle / 'configs/files.sha256.json'),
                                         ('q5_strategy', strategy_path),('etf_manifest',parent)]}
    monkeypatch.setattr(sources, 'validate_config', copy.deepcopy)
    monkeypatch.setattr(sources, '_REPO', tmp_path)
    monkeypatch.setattr(sources, '_code_identity', lambda repo: {'git_head': 'synthetic'})
    result = sources.bind_sources(cfg, tmp_path)
    assert result['sources']['q5_manifest']['sha256'] == digest
    assert result['sources']['q5_strategy']['matches_prior_registration'] is True
    assert result['derived_dependencies']['etf_manifest/unified_panel.parquet']['sha256'] == sha256(child)
    assert result['bundle']['files']['q5risk/model.py'] == sha256(bundle / 'q5risk/model.py')
    assert result['environment']['packages']['numpy']
    assert result['config_sha256'] and result['code']['git_head'] == 'synthetic'
    assert result['data_certified'] is result['promotion_allowed'] is result['live_execution'] is False
    strategy_path.write_text('{}', encoding='utf-8')
    with pytest.raises(ResearchError, match='strategy.json'):
        sources.bind_sources(cfg, tmp_path)


@pytest.mark.parametrize('run_id', ['', '.', '..', '../escape', 'a/b', 'a\\b', 'C:evil', 'CON'])
def test_reserve_rejects_unsafe_names(run_id):
    with pytest.raises(ResearchError):
        sources.reserve_run(REPO / 'artifacts/q5-stock-bond-gold', run_id)


def test_reserve_exclusive_fixed_root(tmp_path, monkeypatch):
    # Use an isolated synthetic repository; the permitted suffix remains fixed.
    monkeypatch.setattr(sources, '_REPO', tmp_path)
    root = tmp_path / 'artifacts/q5-stock-bond-gold'
    run = sources.reserve_run(root, 't01-test')
    assert run.is_dir()
    with pytest.raises(ResearchError, match='exists'):
        sources.reserve_run(root, 't01-test')
    with pytest.raises(ResearchError, match='root'):
        sources.reserve_run(tmp_path / 'elsewhere', 'test')


def test_market_copies_readonly_axes_and_rejects_misalignment():
    prices = np.array([[1., np.nan], [2., 3.]])
    panel = MarketPanel(np.array([20240102, 20240103]), ('a', 'b'),
                        ('stock', 'gold'), prices, np.ones((2, 2), bool),
                        np.ones((2, 2), bool), {'verified': False})
    prices[0, 0] = 9
    assert panel.prices[0, 0] == 1
    with pytest.raises(ValueError):
        panel.prices[0, 0] = 2
    with pytest.raises(ResearchError):
        MarketPanel(panel.dates, panel.codes, panel.classes, np.ones((1, 2)),
                    panel.can_buy, panel.can_sell, {})
    with pytest.raises(ResearchError):
        MarketPanel(panel.dates[::-1], panel.codes, panel.classes, prices,
                    panel.can_buy, panel.can_sell, {})


def test_signal_shapes_and_duplicate_codes():
    dates, x = np.array([20240102]), np.ones((1, 2))
    panel = SignalPanel(dates, ('a', 'b'), x, x, x.astype(bool), x, x / 2)
    assert not panel.ema_scores.flags.writeable
    with pytest.raises(ResearchError):
        SignalPanel(dates, ('a', 'a'), x, x, x.astype(bool), x, x)


def test_risk_window_complete_252_endpoints_and_probabilities():
    import pandas as pd
    dates = pd.bdate_range('2022-01-03', periods=253).strftime('%Y%m%d').astype(int).to_numpy()
    risk = RiskWindow(dates[:-1], dates[1:], ('a', 'b'), np.zeros((252, 2)), np.ones(252) / 252)
    assert not risk.returns.flags.writeable
    for returns, probabilities in [(np.full((252, 2), np.nan), risk.probabilities),
                                    (risk.returns, np.ones(252)),
                                    (risk.returns, np.r_[1., np.zeros(251)])]:
        with pytest.raises(ResearchError):
            RiskWindow(dates[:-1], dates[1:], risk.codes, returns, probabilities)


def test_allocation_preserves_semantic_order_and_excludes_calibration():
    kwargs = dict(codes=('stock', 'bond', 'gold'), classes=('stock', 'treasury', 'gold'),
                  base=np.ones(3) / 3, mapping=np.eye(3), fixed=np.zeros(3),
                  lower=np.zeros(3), upper=np.ones(3), scenarios=np.zeros((252, 3)),
                  probabilities=np.ones(252) / 252, equity_cap=1., single_cap=.05,
                  budget=.02, active_categories=(True, True, True))
    problem = AllocationProblem(**kwargs)
    assert problem.codes == ('stock', 'bond', 'gold')
    assert not problem.mapping.flags.writeable
    kwargs['classes'] = ('calibration', 'treasury', 'gold')
    with pytest.raises(ResearchError, match='calibration'):
        AllocationProblem(**kwargs)
    result = AllocationResult(problem.codes, np.ones(3) / 3, np.ones(3) / 3, 0., {})
    assert result.codes == problem.codes
    assert not result.weights.flags.writeable


def test_account_order_fill_defensive_copies_and_dates():
    units = {'old': 1.}
    state = AccountState(20240102, units, 10., 11.)
    units.clear()
    assert state.units == {'old': 1.}
    order = FrozenOrder(20240102, 20240103, {'old': -.5}, 'weekly', 'risk/20240102.npz', 0.)
    assert order.delta['old'] == -.5
    assert FillResult(state, (), (), {'nav': 11.}).state == state
    with pytest.raises(ResearchError):
        FrozenOrder(20240102, 20240102, {}, 'weekly', 'risk/x.npz', 0.)
    with pytest.raises(ResearchError):
        AccountState(20240102, {'old': -1.}, 10., 11.)
    with pytest.raises(ResearchError):
        AccountState(20240230, {}, 10., 10.)
