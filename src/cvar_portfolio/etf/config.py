"""Strict ETF protocol loading and content-bound decision records.

Loading synthetic/audit protocols grants no permission to read real observations.
Readers must validate input provenance; real business evidence is checked by T02.
"""
from __future__ import annotations

from datetime import date, datetime
import hashlib
import json
from pathlib import Path, PureWindowsPath

import yaml

from .contracts import InvalidData, ProtocolPending

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
MODES = frozenset({'synthetic', 'audit', 'real_train', 'real_backtest', 'final_score'})
DECISION_GROUPS = ('pool_rules', 'feature_edges', 'split_edges', 'model_details',
                   'execution_rules', 'statistics_rules', 'resource_limits', 'output_contract')
TRAIN_DECISION_GROUPS = ('pool_rules', 'feature_edges', 'split_edges',
                         'model_details', 'resource_limits')
MODE_DECISION_GROUPS = {
    'real_train': TRAIN_DECISION_GROUPS,
    'final_score': TRAIN_DECISION_GROUPS + ('output_contract',),
    'real_backtest': DECISION_GROUPS,
}

_SCHEMA = {'schema_version': 'int',
 'mode': 'str',
 'input_kind': 'str',
 'real_training_enabled': 'bool',
 'real_backtest_enabled': 'bool',
 'final_evaluation_enabled': 'bool',
 'source_root': 'str',
 'evidence_path': 'str',
 'output_root': 'str',
 'calendar': {'warmup_year': 'int',
              'train_start': 'str',
              'cutoff_years': ['int'],
              'development_years': ['int'],
              'final_start': 'str',
              'final_end': 'str',
              'earlystop_months': 'int',
              'retrain_frequency': 'str',
              'final_nonblind': 'bool',
              'refit_earlystop': 'bool'},
 'features': {'numeric_count': 'int',
              'missing_count': 'int',
              'dimension': 'int',
              'minimum_valid': 'int',
              'fit_only_preprocessing': 'bool',
              'winsor_quantiles': ['float']},
 'labels': {'entry_offset': 'int', 'exit_offset': 'int', 'price': 'str', 'strict_exit_before_cutoff': 'bool'},
 'models': {'model_ids': ['str'],
            'num_leaves': 'int',
            'max_depth': 'int',
            'learning_rate': 'float',
            'max_rounds': 'int',
            'min_data_in_leaf': 'int',
            'feature_fraction': 'float',
            'bagging_fraction': 'float',
            'lambda_l1': 'float',
            'lambda_l2': 'float',
            'earlystop_rounds': 'int',
            'earlystop_metric': 'str',
            'huber_floor': 'float',
            'huber_multiplier': 'float',
            'mad_multiplier': 'float',
            'rank_levels': 'int',
            'label_gain': ['int'],
            'fit_tasks': 'int'},
 'portfolio': {'costs': ['float'],
               'initial_cash': 'int',
               'cash_return': 'float',
               'q5_fraction': 'float',
               'buffer_fraction': 'float',
               'rebalance_days': 'int',
               'execution': 'str',
               'candidate_rules': ['str'],
               'benchmarks': ['str'],
               'branches': 'int',
               'candidate_weighting': 'str',
               'fixed_cash_fraction': 'NoneType'},
 'metrics': {'annualization': 'int',
             'risk_free': 'float',
             'std_ddof': 'int',
             'cvar_level': 'float',
             'cvar_fractional_tail': 'bool',
             'cvar_clip_negative': 'bool',
             'cross_cost_requires_both': 'bool'},
 'proposed': {'pool_rules': {'decision_group': 'str',
                             'status': 'str',
                             'source': 'str',
                             'values': {'minimum_pool': 'int',
                                        'q5_rounding': 'str',
                                        'tie_break': 'str',
                                        'common_pool': 'str'}},
              'feature_edges': {'decision_group': 'str',
                                'status': 'str',
                                'source': 'str',
                                'values': {'minimum_observations': {'5': 'int',
                                                                    '10': 'int',
                                                                    '20': 'int',
                                                                    '60': 'int'},
                                           'std_ddof': 'int',
                                           'quantile_method': 'str',
                                           'scale_fallback': ['str'],
                                           'drawdown_complete': 'bool'}},
              'split_edges': {'decision_group': 'str',
                              'status': 'str',
                              'source': 'str',
                              'values': {'earlystop_start_month': 'int',
                                         'minimum_fit_days': 'int',
                                         'minimum_fit_rows': 'int',
                                         'minimum_earlystop_days': 'int',
                                         'minimum_earlystop_rows': 'int',
                                         'assumed_available_time': 'str',
                                         'timezone': 'str'}},
              'model_details': {'decision_group': 'str',
                                'status': 'str',
                                'source': 'str',
                                'values': {'seed': 'int',
                                           'threads': 'int',
                                           'deterministic': 'bool',
                                           'force_col_wise': 'bool',
                                           'daily_equal_weight': 'bool',
                                           'lambdarank_truncation_level': 'int',
                                           'sigmoid': 'float',
                                           'lambdarank_norm': 'bool',
                                           'constant_prediction_ic': 'float'}},
              'execution_rules': {'decision_group': 'str',
                                  'status': 'str',
                                  'source': 'str',
                                  'values': {'reset_at_evaluation_boundary': 'bool',
                                             'fixed_requested_units': 'bool',
                                             'sell_before_buy': 'bool',
                                             'buy_order': 'str',
                                             'insufficient_cash': 'str',
                                             'missing_valuation': 'str'}},
              'statistics_rules': {'decision_group': 'str',
                                   'status': 'str',
                                   'source': 'str',
                                   'values': {'minimum_days': 'int',
                                              'bootstrap_block': 'int',
                                              'bootstrap_repetitions': 'int',
                                              'bootstrap_seed': 'int',
                                              'confidence': 'float',
                                              'sensitivity_blocks': ['int'],
                                              'minimum_valid_repetitions': 'int',
                                              'sharpe_tolerance': 'float',
                                              'cvar_tolerance': 'float',
                                              'cash_absolute_tolerance': 'float',
                                              'cash_relative_tolerance': 'float'}},
              'resource_limits': {'decision_group': 'str',
                                  'status': 'str',
                                  'source': 'str',
                                  'values': {'fit_seconds': 'int',
                                             'total_seconds': 'int',
                                             'memory_gib': 'int',
                                             'serial_models': 'bool'}},
              'output_contract': {'decision_group': 'str',
                                  'status': 'str',
                                  'source': 'str',
                                  'values': {'schema_version': 'int',
                                             'labels_separate': 'bool',
                                             'forward_versions_only': 'bool',
                                             'source': 'str'}}},
 'decisions': {'pool_rules': {'status': 'str',
                              'source': 'NoneType',
                              'decided_at': 'NoneType',
                              'config_fingerprint': 'NoneType'},
               'feature_edges': {'status': 'str',
                                 'source': 'NoneType',
                                 'decided_at': 'NoneType',
                                 'config_fingerprint': 'NoneType'},
               'split_edges': {'status': 'str',
                               'source': 'NoneType',
                               'decided_at': 'NoneType',
                               'config_fingerprint': 'NoneType'},
               'model_details': {'status': 'str',
                                 'source': 'NoneType',
                                 'decided_at': 'NoneType',
                                 'config_fingerprint': 'NoneType'},
               'execution_rules': {'status': 'str',
                                   'source': 'NoneType',
                                   'decided_at': 'NoneType',
                                   'config_fingerprint': 'NoneType'},
               'statistics_rules': {'status': 'str',
                                    'source': 'NoneType',
                                    'decided_at': 'NoneType',
                                    'config_fingerprint': 'NoneType'},
               'resource_limits': {'status': 'str',
                                   'source': 'NoneType',
                                   'decided_at': 'NoneType',
                                   'config_fingerprint': 'NoneType'},
               'output_contract': {'status': 'str',
                                   'source': 'NoneType',
                                   'decided_at': 'NoneType',
                                   'config_fingerprint': 'NoneType'}},
 'pending_decisions': ['str']}


def _shape(value, template, location):
    if location == 'protocol.pending_decisions':
        if (not isinstance(value, list) or any(type(g) is not str for g in value)
                or len(value) != len(set(value)) or any(g not in DECISION_GROUPS for g in value)):
            raise InvalidData('invalid pending_decisions')
        return
    if isinstance(template, dict):
        if not isinstance(value, dict) or set(value) != set(template):
            raise InvalidData(f'{location}: missing or unknown keys')
        for key, expected in template.items():
            _shape(value[key], expected, f'{location}.{key}')
    elif template == 'NoneType':
        if value is not None and not isinstance(value, str):
            raise InvalidData(f'{location}: expected string or null')
    elif isinstance(template, list):
        if not isinstance(value, list):
            raise InvalidData(f'{location}: invalid list')
        for index, item in enumerate(value):
            _shape(item, template[0], f'{location}[{index}]')
    elif type(value).__name__ != template:
        # In particular bool is not an integer and YAML auto-dates are not strings.
        raise InvalidData(f'{location}: expected {template}')


def protocol_fingerprint(config: dict) -> str:
    """Hash all executable content, excluding approval metadata and its derived list."""
    payload = {key: value for key, value in config.items()
               if key not in {'decisions', 'pending_decisions'}}
    try:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise InvalidData('protocol is not finite JSON content') from exc
    return hashlib.sha256(raw).hexdigest()


def require_decisions(config: dict, groups: tuple[str, ...]) -> None:
    """Require an attributable approval bound to the current executable content."""
    fingerprint = protocol_fingerprint(config)
    missing = []
    for group in groups:
        record = config.get('decisions', {}).get(group, {})
        if group not in DECISION_GROUPS or record.get('status') != 'approved':
            missing.append(group)
            continue
        source = record.get('source')
        try:
            stamp = datetime.fromisoformat(record.get('decided_at') or '')
        except (TypeError, ValueError):
            stamp = None
        if (not isinstance(source, str) or not source.strip() or stamp is None
                or stamp.tzinfo is None or record.get('config_fingerprint') != fingerprint):
            missing.append(group)
    if missing:
        raise ProtocolPending(','.join(sorted(set(missing))))


FIXED_METRICS = dict(annualization=252,risk_free=0.,std_ddof=1,cvar_level=.95,
                    cvar_fractional_tail=True,cvar_clip_negative=False,cross_cost_requires_both=True)
FIXED_FEATURE_EDGES = dict(std_ddof=1,quantile_method='linear',scale_fallback=['range','one'],drawdown_complete=True)


def validate_metric_semantics(metrics):
    """Partial low-level options may omit defaults, but never override them."""
    for key,value in FIXED_METRICS.items():
        if key in metrics and metrics[key]!=value:
            raise InvalidData(f'metrics.{key}: unsupported implemented semantics')


def validate_feature_semantics(policy):
    for key,value in FIXED_FEATURE_EDGES.items():
        if key in policy and policy[key]!=value:
            raise InvalidData(f'feature_edges.{key}: unsupported implemented semantics')
    windows=policy.get('minimum_observations',{})
    if ('10' in windows and windows['10']!=8) or (10 in windows and windows[10]!=8):
        raise InvalidData('minimum_observations.10: unsupported unused threshold')


def validate_implemented_semantics(config):
    """Reject advertised options whose alternative algorithms are not implemented.

    Actual tuning inputs (window coverage, sample/resource limits and learner
    parameters) remain configurable. This guard also serves direct stage APIs.
    """
    fixed = {
        'metrics': FIXED_METRICS,
        'features': dict(winsor_quantiles=[.01,.99]),
        'portfolio': dict(candidate_weighting='equal',fixed_cash_fraction=None),
        'models': dict(huber_floor=.0001,huber_multiplier=1.345,mad_multiplier=1.4826,
                       rank_levels=5,label_gain=[0,1,2,3,4],earlystop_metric='daily_mean_rank_ic'),
    }
    proposals = {
        'pool_rules': dict(q5_rounding='ceil',tie_break='code_ascending',common_pool='scoreable_with_raw_ret_20'),
        'feature_edges': FIXED_FEATURE_EDGES,
        'execution_rules': dict(reset_at_evaluation_boundary=True,fixed_requested_units=True,sell_before_buy=True,
                                buy_order='code_ascending',insufficient_cash='reject_entire_order',missing_valuation='stop_account'),
        'split_edges': dict(earlystop_start_month=7,assumed_available_time='18:00:00',timezone='Asia/Shanghai'),
        'model_details': dict(daily_equal_weight=True,constant_prediction_ic=0.,
                              lambdarank_truncation_level=10,sigmoid=1.,lambdarank_norm=True),
        'statistics_rules': dict(cash_absolute_tolerance=1e-6,cash_relative_tolerance=1e-10),
        'resource_limits': dict(serial_models=True),
        'output_contract': dict(schema_version=1,labels_separate=True,forward_versions_only=True),
    }
    for section,fields in fixed.items():
        for key,value in fields.items():
            if config.get(section,{}).get(key) != value:
                raise InvalidData(f'{section}.{key}: unsupported implemented semantics')
    for group,fields in proposals.items():
        for key,value in fields.items():
            if config.get('proposed',{}).get(group,{}).get('values',{}).get(key) != value:
                raise InvalidData(f'proposed.{group}.{key}: unsupported implemented semantics')
    windows=config['proposed']['feature_edges']['values']['minimum_observations']
    # ret_10 uses endpoints, not a rolling-mean coverage threshold.
    if windows.get('10') != 8:
        raise InvalidData('minimum_observations.10: unsupported unused threshold')
    if any(type(windows.get(str(n))) is not int or not 1 <= windows[str(n)] <= n for n in (5,20,60)):
        raise InvalidData('invalid feature minimum_observations')


def research_semantics(config, stage):
    """Stable, cumulative research definitions needed by a dependency stage.

    Mode, switches, approvals, paths and resource limits are operational. Source
    bytes and provenance are checked independently. Never compare full config
    fingerprints across training, frozen inference and account evaluation.
    """
    stages=('data','features','train','candidates','backtest','report')
    if stage not in stages: raise InvalidData('unknown research semantics stage')
    sections=['calendar']; groups=[]
    index=stages.index(stage)
    if index>=1:
        sections+=['features','labels']; groups+=['feature_edges','pool_rules']
    if index>=2:
        sections+=['models']; groups+=['split_edges','model_details']
    if index>=3: sections+=['portfolio']; groups+=['output_contract']
    if index>=4: sections+=['metrics']; groups+=['execution_rules']
    if index>=5: groups+=['statistics_rules']
    try:
        payload=dict(schema_version=config['schema_version'],
                     sections={name:config[name] for name in sections},
                     proposed={name:config['proposed'][name]['values'] for name in groups})
        payload=json.loads(json.dumps(payload,sort_keys=True,allow_nan=False))
        if 'model_details' in payload['proposed']:
            payload['proposed']['model_details'].pop('threads',None)
        if 'output_contract' in payload['proposed']:
            payload['proposed']['output_contract'].pop('source',None)
        return payload
    except (KeyError,TypeError,ValueError) as exc:
        raise InvalidData('missing or invalid research semantics') from exc


def _validate(config):
    _shape(config, _SCHEMA, 'protocol')
    # Core scope and currently fixed algorithms must match executable semantics.
    validate_implemented_semantics(config)
    invariants = {
        'calendar': {'warmup_year': 2016, 'train_start': '2017-01-01',
                     'cutoff_years': [2020, 2021, 2022, 2023],
                     'development_years': [2021, 2022, 2023],
                     'final_start': '2024-01-01', 'final_end': '2026-09-30',
                     'earlystop_months': 6, 'retrain_frequency': 'annual',
                     'final_nonblind': True, 'refit_earlystop': False},
        'features': {'numeric_count': 24, 'missing_count': 24, 'dimension': 48,
                     'minimum_valid': 22, 'fit_only_preprocessing': True},
        'labels': {'entry_offset': 1, 'exit_offset': 6, 'price': 'total_return_close',
                   'strict_exit_before_cutoff': True},
        'models': {'model_ids': ['huber', 'mse', 'lambdarank'], 'fit_tasks': 12,
                   'earlystop_metric': 'daily_mean_rank_ic'},
        'portfolio': {'costs': [0.0005, 0.001], 'branches': 16,
                      'rebalance_days': 5, 'execution': 'next_close'},
    }
    if config['schema_version'] != 1:
        raise InvalidData('unsupported schema_version')
    for section, fields in invariants.items():
        for key, expected in fields.items():
            if config[section][key] != expected:
                raise InvalidData(f'{section}.{key}: violates ETF scope invariant')
    for section in ('models', 'portfolio', 'metrics'):
        for key, value in config[section].items():
            if type(value) in (int, float) and value < 0:
                raise InvalidData(f'{section}.{key}: negative value')
    for key in ('learning_rate', 'feature_fraction', 'bagging_fraction'):
        if not 0 < config['models'][key] <= 1:
            raise InvalidData(f'models.{key}: expected (0, 1]')
    if not 0 < config['metrics']['cvar_level'] < 1:
        raise InvalidData('metrics.cvar_level: expected (0, 1)')
    if config['mode'] not in MODES or config['input_kind'] not in {'synthetic', 'real'}:
        raise InvalidData('invalid declared mode or input_kind')
    for key in ('train_start', 'final_start', 'final_end'):
        try:
            parsed = date.fromisoformat(config['calendar'][key])
        except ValueError as exc:
            raise InvalidData(f'invalid date: {key}') from exc
        if parsed.isoformat() != config['calendar'][key]:
            raise InvalidData(f'noncanonical date: {key}')
    for group in DECISION_GROUPS:
        proposal = config['proposed'][group]
        if (proposal['decision_group'] != group or proposal['status'] != 'pending'
                or not proposal['source'].strip()):
            raise InvalidData(f'{group}: proposed values must retain pending provenance')
        if config['decisions'][group]['status'] not in {'pending', 'approved'}:
            raise InvalidData(f'{group}: invalid decision status')
    for group in DECISION_GROUPS:
        if config['decisions'][group]['status'] == 'approved':
            require_decisions(config, (group,))
    pending = [g for g in DECISION_GROUPS if config['decisions'][g]['status'] != 'approved']
    if config['pending_decisions'] != pending:
        raise InvalidData('pending_decisions does not match decision records')
    raw = config['output_root']
    windows = PureWindowsPath(raw)
    if windows.is_absolute() or windows.drive or '\\' in raw:
        raise InvalidData('output_root must be repository-relative with forward slashes')
    output = (REPOSITORY_ROOT / raw).resolve()
    allowed = (REPOSITORY_ROOT / 'artifacts' / 'etf-ranking').resolve()
    if output != allowed and allowed not in output.parents:
        raise InvalidData('output_root outside artifacts/etf-ranking')
    if not config['source_root'].strip() or not config['evidence_path'].strip():
        raise InvalidData('empty source_root or evidence_path')
    protocol_fingerprint(config)  # Reject nonfinite proposal numbers before any stage.


def load_protocol(path: Path, mode: str) -> dict:
    """Load without creating outputs or reading market data.

    Synthetic callers must only pass synthetic observations to stage functions;
    audit callers may emit diagnostics only. Neither mode is a real-run permit.
    """
    if mode not in MODES:
        raise InvalidData(f'unsupported mode: {mode}')
    try:
        config = yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, yaml.YAMLError) as exc:
        raise InvalidData(f'cannot read protocol: {path}') from exc
    _validate(config)
    if mode == 'synthetic' and config['input_kind'] != 'synthetic':
        raise InvalidData('synthetic mode requires synthetic input identity')
    if mode in {'real_train', 'real_backtest', 'final_score'}:
        require_decisions(config, MODE_DECISION_GROUPS[mode])
        switch = {'real_train': 'real_training_enabled',
                  'real_backtest': 'real_backtest_enabled',
                  'final_score': 'final_evaluation_enabled'}[mode]
        if not config[switch]:
            raise ProtocolPending(switch)
        if config['input_kind'] != 'real':
            raise InvalidData('real stages require real input identity')
        # This only admits protocol settings. T02 must independently admit evidence
        # before a reader/trainer/account can consume real observations.
    return config
