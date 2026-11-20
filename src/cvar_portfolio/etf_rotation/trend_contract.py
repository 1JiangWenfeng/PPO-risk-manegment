"""Immutable, read-only input contract for the finite T0/T1 research experiment."""
from datetime import date
import json
from pathlib import Path
import polars as pl
from ..etf.artifacts import contained, sha256

_FIXED_JSON = r'''{
  "version": "etf_rule_trend_pair_v1",
  "mode": "local_research_unverified",
  "arms": ["T0", "T1"],
  "costs": ["0.0005"],
  "ma_periods": [5, 10, 20, 60],
  "ma_kind": "sma",
  "direction_lag": 1,
  "rank_method": "average",
  "component_weights": [1, 1, 1],
  "start": "2021-01-04",
  "end": "2023-12-29",
  "expected_days": 727,
  "expected_signals": 152,
  "vol_window": 60,
  "annual_vol_target": 0.10,
  "risk_window": 252,
  "min_joint_scenarios": 180,
  "alpha": 0.95,
  "group_cap": 0.5,
  "tolerance": 0.000001,
  "turnover_penalty": 0.0,
  "bootstrap": {"replicates": 1000, "block": 20, "seed": 20261119},
  "search": false,
  "retrain": false,
  "buffer": false,
  "data_certified": false,
  "promotion_allowed": false,
  "sources": {
    "source": {"path": "artifacts/etf-industry-rotation/local-research-20261119-r2", "manifest_sha256": "7900b4af3b59225ae93746d13735428a216fb2ff30b522064645bb3432f7c1d6"},
    "scores": {"path": "artifacts/etf-industry-rotation/multifactor-20261119-r1", "manifest_sha256": "a40046ff1b3bd93538862e3bf2d797f50c341f2c42851f74f3f08e9457a2ed4c"},
    "risk": {"path": "artifacts/etf-industry-rotation/risk-ablation-20261119-r1", "manifest_sha256": "3f0ec51b8111c96881475252b70296b98f2cebffd407d93ed50e56d76f05e44e"},
    "b4": {"path": "artifacts/etf-industry-rotation/vol-only-20261119-r1", "manifest_sha256": "70ec2bab366ef3201c25f345c0bc61472545a2093d6fef88108b5ab054285014"},
    "b6": {"path": "artifacts/etf-industry-rotation/radial-cvar-20261120-r1", "manifest_sha256": "0b49ec28c9dee946e978e685cc569b45f317ad73e4a4c968a15e39d7173cfd71"}
  }
}
'''

def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('fixed_config: duplicate key ' + key)
        result[key] = value
    return result


def _read(path):
    def bad(value):
        raise ValueError('fixed_config: nonfinite ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=_pairs,
                      parse_constant=bad)


def _same(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _validate(cfg):
    if not _same(cfg, json.loads(_FIXED_JSON)):
        raise ValueError('fixed_config: experiment parameters or sources differ')


def load_config(path: Path) -> dict:
    cfg = _read(path)
    _validate(cfg)
    return cfg


def verify_bound_manifest(run_root: Path, digest: str, repo_root: Path) -> dict:
    run_root = Path(run_root).resolve()
    if not run_root.is_relative_to(Path(repo_root).resolve()):
        raise ValueError('source path escapes repository')
    if sha256(run_root/'manifest.json') != digest:
        raise ValueError('manifest_changed')
    manifest = _read(run_root/'manifest.json')
    if manifest['status'] != 'completed':
        raise ValueError('source_incomplete')
    for rel, expected in manifest['outputs'].items():
        path = contained(run_root, rel)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('output_changed:' + rel)
    for rel, expected in manifest['identity']['implementation'].items():
        path = contained(repo_root, rel)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('implementation_changed:' + rel)
    return manifest


def _budgets(root):
    payload = _read(root/'budgets.json')
    if any(date.fromisoformat(r['signal_date']) >= date.fromisoformat(r['fit_as_of'])
           for r in payload['calibration']):
        raise ValueError('budget_calibration_leakage')
    values = payload['budgets']
    if set(values) != {'2021', '2022', '2023'} or any(
            type(v) is not float or not 0 < v < 1 for v in values.values()):
        raise ValueError('invalid_budgets')
    return {int(y): v for y, v in values.items()}


def verify_sources(cfg: dict, repo_root: Path) -> dict[str, dict]:
    _validate(cfg)
    roots = {k: contained(repo_root, v['path']) for k, v in cfg['sources'].items()}
    manifests = {k: verify_bound_manifest(roots[k], v['manifest_sha256'], repo_root)
                 for k, v in cfg['sources'].items()}
    digests = {k: v['manifest_sha256'] for k, v in cfg['sources'].items()}
    links = {'scores': {'source_manifest_sha256': 'source'},
             'risk': {'source_sha256': 'source', 'scores_sha256': 'scores'},
             'b4': {'source_sha256': 'source', 'scores_sha256': 'scores', 'comparison_sha256': 'risk'},
             'b6': {'source_sha256': 'source', 'scores_sha256': 'scores', 'comparison_sha256': 'risk', 'base_sha256': 'b4'}}
    for name, chain in links.items():
        if any(manifests[name]['identity'].get(key) != digests[target] for key, target in chain.items()):
            raise ValueError('source_chain_broken:' + name)
    for name, fields in [('risk', ['risk_window', 'min_joint_scenarios', 'alpha', 'group_cap', 'tolerance', 'vol_window', 'annual_vol_target', 'bootstrap']),
                         ('b4', ['vol_window', 'annual_vol_target', 'bootstrap']),
                         ('b6', ['risk_window', 'min_joint_scenarios', 'alpha', 'group_cap', 'tolerance', 'vol_window', 'annual_vol_target', 'bootstrap', 'turnover_penalty'])]:
        old = _read(roots[name]/'config.json')
        if any(not _same(old.get(k), cfg[k]) for k in fields):
            raise ValueError('historical_settings_drift:' + name)
        if name in ('b4', 'b6') and old.get('arm') != name.upper():
            raise ValueError('source_arm_identity:' + name)
    _budgets(roots['risk'])
    return manifests


def _date_ceiling(table, name):
    for column, dtype in table.schema.items():
        if dtype == pl.Date:
            if table[column].null_count() or (table.height and table[column].max() > date(2023, 12, 31)):
                raise ValueError('future_or_missing_date:' + name + ':' + column)


def _verify_frozen(frozen, calendar, schedule, cfg):
    if frozen['cost'] != '0.0005' or frozen['initial_cash'] != '1000000':
        raise ValueError('frozen_cost_or_initial_cash')
    if frozen.get('mode') != cfg['mode'] or frozen.get('data_certified') is not False:
        raise ValueError('frozen_research_identity')
    days = [d.isoformat() for d in calendar['trade_date'].sort().to_list()
            if date.fromisoformat(cfg['start']) <= d <= date.fromisoformat(cfg['end'])]
    expected = [{k: v.isoformat() for k, v in row.items()}
                for row in schedule.sort('signal_date').to_dicts()]
    if (frozen['days'] != days or len(days) != cfg['expected_days']
        or frozen['schedule'] != expected or len(expected) != cfg['expected_signals']):
        raise ValueError('frozen_schedule_or_dates')
    dates = calendar['trade_date'].sort().to_list()
    if frozen['next_date'] != [dict(date=a.isoformat(), next_date=b.isoformat()) for a,b in zip(dates, dates[1:])]:
        raise ValueError('frozen_next_date')
    market_days = [r['date'] for r in frozen['market']]
    if len(market_days) != len(set(market_days)) or any(d > '2023-12-31' for d in market_days):
        raise ValueError('future_or_duplicate_market')
    if not set(days + [r['signal_date'] for r in expected]) <= set(market_days):
        raise ValueError('frozen_market_dates')


def load_inputs(cfg: dict, repo_root: Path) -> dict:
    verify_sources(cfg, repo_root)
    roots = {k: contained(repo_root, v['path']) for k, v in cfg['sources'].items()}
    data = {key: pl.read_parquet(roots['source']/(file + '.parquet')) for key, file in
            [('returns','returns'), ('calendar','calendar'), ('eligible','eligible'),
             ('base_scores','scores'), ('schedule','schedule'), ('prices','prices')]}
    data['reference_scores'] = pl.read_parquet(roots['scores']/'scores-lightgbm.parquet')
    for key, table in data.items():
        if key != 'calendar':
            _date_ceiling(table, key)
    frozen = _read(roots['b4']/'B4__cost_0.0005/audit-inputs.json')
    _verify_frozen(frozen, data['calendar'], data['schedule'], cfg)
    source_frozen = _read(roots['source']/'rotation__cost_0.0005/audit-inputs.json')
    for key in ['cost', 'initial_cash', 'days', 'schedule', 'next_date']:
        if frozen[key] != source_frozen[key]:
            raise ValueError('frozen_source_differs:' + key)
    # Calendar metadata contains future dates, but no future market observations.
    data['calendar'] = data['calendar'].filter(pl.col('trade_date') <= date(2023, 12, 31))
    treasury = _read(roots['source']/'treasury.json')['code']
    if treasury != '511010.SH':
        raise ValueError('treasury_identity')
    data.update(treasury=treasury, budgets=_budgets(roots['risk']), frozen=frozen, roots=roots)
    return data
