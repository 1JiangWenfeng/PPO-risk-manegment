"""Annual ETF lifecycle, isolated training and immutable forward scoring.

Only generated fixtures bypass business evidence. Real admission requires a
hash-bound upstream manifest AND independently complete point-in-time evidence.
Hashes identify observations; they do not establish their economic semantics.
See ``_admit_evidence`` for the public receipt schema used by the pipeline.
"""
from __future__ import annotations

from datetime import date, datetime, time as daytime, timezone
from bisect import bisect_right
import hashlib
from importlib.metadata import version as library_version
from io import BytesIO
import json
import math
import multiprocessing
from pathlib import Path
import re
import sys
import time
import traceback
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import psutil
from scipy.stats import rankdata

from .config import (MODE_DECISION_GROUPS, protocol_fingerprint, require_decisions,
                     research_semantics, validate_implemented_semantics)
from .contracts import EvidenceMissing, FEATURE_NAMES, InvalidData, ProtocolPending
from .evidence import TRAINING_REQUIREMENTS, _date, _time, validate_evidence
from .models import fit_model, huber_delta, load_model, predict_model, save_model
from .preprocessing import fit_processor, transform
from .splits import annual_schedule, split_samples

KEYS = ['signal_date', 'ts_code']
ARMS = ('huber', 'mse', 'lambdarank')
VERSION_FIELDS = ('version_year', 'cutoff', 'earlystop_start', 'score_start', 'score_end', 'kind')
INPUT_NAMES = tuple(FEATURE_NAMES) + tuple('missing_' + name for name in FEATURE_NAMES)
BOUNDED = ('close_position', 'ret_rank_20', 'ret_rank_60')
_SHA = re.compile(r'^[0-9a-f]{64}$')


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False, default=lambda v: v.isoformat() if isinstance(v, (date, datetime)) else str(v))


def _digest(value):
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def _evidence_hash(admitted):
    """Receipt location is audit metadata; its verified bytes define identity."""
    return _digest({key:value for key,value in admitted.items() if key != 'manifest_path'})


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def frame_hash(frame: pl.DataFrame) -> str:
    """Stable hash of column names, dtypes and values, independent of row order.

    Column order is canonicalized; model input order is recorded separately.
    Null, NaN and infinities stay distinct. Used by upstream receipt producers.
    """
    columns = sorted(frame.columns)
    canonical = frame.select(columns)
    if columns:
        canonical = canonical.sort(columns, nulls_last=True)
    buffer = BytesIO()
    canonical.write_ipc(buffer, compression='uncompressed')
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _keys(frame):
    return frame_hash(frame.select(KEYS))


def _version(version):
    try:
        result = {name: version[name] for name in VERSION_FIELDS}
        for name in ('cutoff', 'earlystop_start', 'score_start', 'score_end'):
            result[name] = _date(result[name])
    except (KeyError, ValueError, TypeError) as exc:
        raise InvalidData('invalid annual model version') from exc
    year = result['version_year']
    if (type(year) is not int or year not in range(2020, 2024)
            or result['cutoff'].year != year or result['cutoff'].month != 12
            or result['earlystop_start'].year != year or result['earlystop_start'].month != 7
            or result['score_start'].year != year+1 or result['score_start'].month != 1
            or result['kind'] != ('final_frozen' if year == 2023 else 'development')
            or result['score_end'] < result['score_start']
            or (year == 2023 and result['score_end'] != date(2026, 9, 30))
            or (year != 2023 and (result['score_end'].year != year+1 or result['score_end'].month != 12))):
        raise InvalidData('version is outside the four approved annual versions')
    return result


def version_for_date(day: date, versions: list[dict]) -> dict:
    """Select exactly one effective version; missing/overlapping windows fail."""
    try:
        day = _date(day)
        matches = [v for v in versions if _date(v['score_start']) <= day <= _date(v['score_end'])]
    except (KeyError, ValueError, TypeError) as exc:
        raise InvalidData('invalid version routing dates') from exc
    if len(matches) != 1:
        raise InvalidData('no unique effective model version')
    result = matches[0]
    year = result.get('version_year')
    if (type(year) is not int or year not in range(2020, 2024)
            or result.get('kind') != ('final_frozen' if year == 2023 else 'development')
            or (day.year >= 2024 and year != 2023)
            or (day.year < 2024 and day.year != year+1)
            or day > date(2026, 9, 30)):
        raise InvalidData('effective version violates annual forward routing')
    return result


def _check_keys(frame, name):
    if not set(KEYS) <= set(frame.columns) or frame.is_empty():
        raise InvalidData(f'{name}: missing or empty observation keys')
    if frame.schema['signal_date'] != pl.Date or frame.schema['ts_code'] != pl.String:
        raise InvalidData(f'{name}: keys require Date and String dtypes')
    keys = frame.select(KEYS)
    if any(keys.null_count().row(0)) or keys.n_unique() != frame.height:
        raise InvalidData(f'{name}: null or duplicate keys')


def _feature_rows(features):
    """Scoreable S_t: at least 22 original finite values, including missing ret_20."""
    _check_keys(features, 'features')
    if not {*FEATURE_NAMES, 'signal_as_of'} <= set(features.columns):
        raise InvalidData('raw24 features and actual signal_as_of are required')
    for row in features.select('signal_date', 'signal_as_of').iter_rows(named=True):
        try:
            stamp = _time(row['signal_as_of'])
        except (ValueError, TypeError) as exc:
            raise InvalidData('signal_as_of requires an explicit timezone') from exc
        if stamp.astimezone(ZoneInfo('Asia/Shanghai')).date() != row['signal_date']:
            raise InvalidData('signal_as_of is outside its signal day')
    try:
        values = features.select(FEATURE_NAMES).to_numpy().astype(float)
    except (ValueError, TypeError, pl.exceptions.PolarsError) as exc:
        raise InvalidData('features must be numeric') from exc
    count = np.isfinite(values).sum(axis=1)
    keep = count >= 22
    # Metadata is deliberately whitelisted; caller-supplied labels never survive.
    return features.select(KEYS + ['signal_as_of'] + list(FEATURE_NAMES)).filter(pl.Series(keep)).sort(KEYS)


def _training_feature_rows(features):
    """Historical C_t for fitting/early stopping also requires original ret_20."""
    scoreable = _feature_rows(features)
    return scoreable.filter(pl.col('ret_20').cast(pl.Float64).is_finite().fill_null(False))


def _calendar(evidence, version):
    try:
        calendar = [_date(day) for day in evidence['market_calendar']]
        digest = hashlib.sha256(json.dumps([d.isoformat() for d in calendar], separators=(',', ':')).encode()).hexdigest()
        if evidence.get('calendar_hash') != digest:
            raise InvalidData('market calendar hash mismatch')
        approved = annual_schedule(calendar)
        if version != approved[version['version_year']-2020]:
            raise InvalidData('version does not match the approved market calendar')
    except (KeyError, ValueError, TypeError) as exc:
        if isinstance(exc, InvalidData):
            raise
        raise InvalidData('missing or invalid complete market calendar') from exc
    return calendar, digest


def _source_hashes(evidence):
    hashes = evidence.get('source_hashes')
    if (not isinstance(hashes, dict) or not hashes
            or any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not _SHA.fullmatch(v) for k,v in hashes.items())):
        raise EvidenceMissing('nonempty source_hashes with SHA256 values required')
    return hashes


def _required_coverage(features, labels, calendar):
    """Exact signal evidence plus every label-period market date, not endpoints only."""
    requests = {}
    for row in features.select(KEYS+['signal_as_of']).iter_rows(named=True):
        for requirement in TRAINING_REQUIREMENTS:
            requests[(row['ts_code'], row['signal_date'], requirement)] = _time(row['signal_as_of'])
    for row in labels.iter_rows(named=True):
        # Missing/invalid labels never entered either split.
        stamp = _time(row['available_at'])
        for day in calendar[bisect_right(calendar,row['signal_date']):bisect_right(calendar,row['exit_date'])]:
            for requirement in TRAINING_REQUIREMENTS:
                key = (row['ts_code'], day, requirement)
                requests[key] = min(stamp, requests.get(key, stamp))
    if not requests:
        raise EvidenceMissing('empty required training evidence coverage')
    return pl.DataFrame([dict(ts_code=code, date=day, requirement=requirement, signal_as_of=stamp)
                         for (code,day,requirement),stamp in requests.items()],
                        schema={'ts_code':pl.String, 'date':pl.Date, 'requirement':pl.String, 'signal_as_of':pl.Datetime('us','UTC')})


def _admit_evidence(config, evidence, feature_hash, label_hash, calendar_hash, required):
    """Validate provenance and (real only) independent point-in-time coverage.

    Shared: input_kind, source_hashes, market_calendar and calendar_hash.
    Synthetic: provenance={kind:'generated_fixture',generator:<nonempty id>}.
    Real: entries/requirements are T02 DataFrames; receipt is a dict with
    schema_version=1, stage='data_evidence', status='verified', source_hashes,
    feature_hash,label_hash,calendar_hash,entries_hash,requirements_hash,
    manifest_path,manifest_sha256. The UTF-8 JSON manifest contains those same
    fields excluding the two manifest locator fields. Its complete requirements
    hash is checked before comparing against independently generated requirements.
    This does not turn a hash or a caller's 'verified' flag into certification.
    """
    hashes = _source_hashes(evidence)
    if config.get('input_kind') != evidence.get('input_kind'):
        raise EvidenceMissing('input provenance does not match protocol')
    if evidence.get('input_kind') == 'synthetic':
        provenance = evidence.get('provenance', {})
        if (config.get('mode') != 'synthetic' or provenance.get('kind') != 'generated_fixture'
                or not isinstance(provenance.get('generator'), str) or not provenance['generator'].strip()):
            raise EvidenceMissing('explicit generated fixture provenance required')
        return {'input_kind':'synthetic', 'source_hashes':hashes, 'provenance':provenance}
    if config.get('input_kind') != 'real' or config.get('mode') != 'real_train':
        raise ProtocolPending('real fitting requires real_train mode')
    if not config.get('real_training_enabled'):
        raise ProtocolPending('real_training_enabled')
    require_decisions(config, MODE_DECISION_GROUPS['real_train'])
    receipt = evidence.get('receipt', {})
    entries, requirements = evidence.get('entries'), evidence.get('requirements')
    expected = dict(schema_version=1, stage='data_evidence', status='verified', source_hashes=hashes,
                    feature_hash=feature_hash, label_hash=label_hash, calendar_hash=calendar_hash)
    if (not isinstance(entries, pl.DataFrame) or not isinstance(requirements, pl.DataFrame)
            or entries.is_empty() or requirements.is_empty()):
        raise EvidenceMissing('nonempty bound evidence entries and requirements required')
    expected.update(entries_hash=frame_hash(entries), requirements_hash=frame_hash(requirements))
    if any(receipt.get(k) != v for k,v in expected.items()):
        raise EvidenceMissing('receipt is not bound to exact inputs and complete evidence')
    try:
        manifest_path = Path(receipt['manifest_path'])
        if not _SHA.fullmatch(receipt['manifest_sha256']) or _sha(manifest_path) != receipt['manifest_sha256']:
            raise EvidenceMissing('upstream evidence manifest hash mismatch')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if any(manifest.get(k) != v for k,v in expected.items()):
            raise EvidenceMissing('upstream data/evidence manifest is not bound to receipt')
        coverage_keys = ['ts_code','date','requirement']
        if (not {*coverage_keys,'signal_as_of'} <= set(requirements.columns)
                or requirements.select(coverage_keys).n_unique() != requirements.height
                or any(requirements.select(coverage_keys).null_count().row(0))):
            raise EvidenceMissing('duplicate or malformed evidence requirements')
        supplied = {tuple(r[k] for k in coverage_keys):_time(r['signal_as_of']) for r in requirements.to_dicts()}
        for row in required.to_dicts():
            key = tuple(row[k] for k in coverage_keys)
            if key not in supplied or supplied[key] > _time(row['signal_as_of']):
                raise EvidenceMissing('evidence requirements omit required point-in-time coverage')
        checked = validate_evidence(entries, requirements)
        if checked.height != requirements.height or checked.filter(pl.col('status') != 'verified').height:
            raise EvidenceMissing('historical business evidence coverage is incomplete')
        # Check independently constructed stricter timestamps too, not just the manifest.
        checked_required = validate_evidence(entries, required)
        if checked_required.filter(pl.col('status') != 'verified').height:
            raise EvidenceMissing('actual training point-in-time evidence is incomplete')
    except (KeyError, OSError, ValueError, TypeError, pl.exceptions.PolarsError) as exc:
        if isinstance(exc, EvidenceMissing):
            raise
        raise EvidenceMissing('invalid upstream evidence manifest or coverage') from exc
    return dict(expected, input_kind='real', manifest_path=str(manifest_path.resolve()),
                manifest_sha256=receipt['manifest_sha256'], required_coverage_hash=frame_hash(required))


def _model_params(config, synthetic):
    tree_keys = ('num_leaves','max_depth','learning_rate','max_rounds','min_data_in_leaf',
                 'feature_fraction','bagging_fraction','lambda_l1','lambda_l2','earlystop_rounds')
    params = {key:config['models'][key] for key in tree_keys}
    detail = config['proposed']['model_details']['values']
    params.update(seed=detail['seed'],num_threads=detail['threads'],deterministic=detail['deterministic'],
                  force_col_wise=detail['force_col_wise'], synthetic=synthetic)
    # These values are fixed by T07; do not silently drop an altered protocol.
    fixed = {'huber_floor':.0001,'huber_multiplier':1.345,'mad_multiplier':1.4826,
             'rank_levels':5,'label_gain':[0,1,2,3,4],'earlystop_metric':'daily_mean_rank_ic'}
    if (any(config['models'].get(k) != v for k,v in fixed.items())
            or detail['daily_equal_weight'] is not True or detail['constant_prediction_ic'] != 0.
            or detail['lambdarank_truncation_level'] != 10 or detail['sigmoid'] != 1.
            or detail['lambdarank_norm'] is not True):
        raise InvalidData('protocol model details do not match verified learner semantics')
    return params


def _check_protocol_semantics(config):
    """T05/T06 constants must agree with config, never silently ignore changes."""
    expected = {
        'features':dict(numeric_count=24,missing_count=24,dimension=48,minimum_valid=22,
                        fit_only_preprocessing=True,winsor_quantiles=[.01,.99]),
        'labels':dict(entry_offset=1,exit_offset=6,price='total_return_close',strict_exit_before_cutoff=True),
        'calendar':dict(train_start='2017-01-01',cutoff_years=[2020,2021,2022,2023],
                        earlystop_months=6,retrain_frequency='annual',refit_earlystop=False,
                        final_start='2024-01-01',final_end='2026-09-30',final_nonblind=True),
    }
    if (any(config.get(section,{}).get(key) != value for section,fields in expected.items() for key,value in fields.items())
            or config.get('proposed',{}).get('split_edges',{}).get('values',{}).get('earlystop_start_month') != 7
            or config.get('models',{}).get('fit_tasks') != 12):
        raise InvalidData('protocol does not match fixed annual stage semantics')


def _check_label_horizon(labels, calendar):
    if not {'entry_date','exit_date','label_valid','return_5d'} <= set(labels.columns):
        raise InvalidData('missing label horizon fields')
    positions = {day:i for i,day in enumerate(calendar)}
    for row in labels.iter_rows(named=True):
        if not row['label_valid'] or row['return_5d'] is None or not math.isfinite(row['return_5d']):
            continue
        index = positions.get(row['signal_date'])
        if (index is None or index+6 >= len(calendar) or row['entry_date'] != calendar[index+1]
                or row['exit_date'] != calendar[index+6]):
            raise InvalidData('label horizon does not match t+1/t+6 market calendar')


def _implementation_hash():
    # Recovery must not silently reuse models created by a different stage implementation.
    package = Path(__file__).parent
    names = ('walkforward.py','config.py','contracts.py','evidence.py','models.py',
             'preprocessing.py','splits.py','ranking.py')
    return _digest({'sources':{name:_sha(package/name) for name in names},
                    'libraries':{'python':sys.version,'numpy':np.__version__,'polars':pl.__version__,
                                 'lightgbm':library_version('lightgbm')}})


def _fit_worker(stage_path, objective, params, delta):
    """Spawn-safe worker: exceptions exit nonzero and leave a failure trace."""
    stage = Path(stage_path)
    try:
        train, valid = pl.read_ipc(stage/'fit.ipc'), pl.read_ipc(stage/'earlystop.ipc')
        booster = fit_model(train, valid, INPUT_NAMES, objective, params, delta if objective == 'huber' else None)
        save_model(booster, stage/(objective+'.txt'))
        (stage/(objective+'.worker.json')).write_text(_json({'status':'completed','metadata':booster.etf_metadata}),encoding='utf-8')
    except Exception:
        (stage/(objective+'.worker.json')).write_text(_json({'status':'failed','traceback':traceback.format_exc()}),encoding='utf-8')
        raise


def _terminate_tree(process):
    try:
        descendants = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        descendants = []
    for child in reversed(descendants):
        try: child.kill()
        except psutil.Error: pass
    if process.is_alive():
        process.terminate()
    process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join(timeout=5)


def _run_model(stage, objective, params, delta, limits, remaining):
    """Serial child with parent-measured process-tree RSS and wall time."""
    process = multiprocessing.get_context('spawn').Process(target=_fit_worker, args=(str(stage),objective,params,delta))
    started = datetime.now(timezone.utc)
    clock = time.monotonic()
    peak = 0
    status = 'running'
    process.start()
    try:
        while process.is_alive():
            elapsed = time.monotonic()-clock
            try:
                parent = psutil.Process(process.pid)
                processes = [parent]+parent.children(recursive=True)
                rss = 0
                for child in processes:
                    try: rss += child.memory_info().rss
                    except psutil.Error: pass
                peak = max(peak, rss)
            except psutil.Error:
                pass
            if peak > limits['memory_gib']*1024**3:
                status = 'memory_limit'
            elif elapsed > min(limits['fit_seconds'], remaining):
                status = 'timeout'
            if status != 'running':
                _terminate_tree(process)
                break
            process.join(timeout=.05)
        process.join(timeout=1)
        if status == 'running':
            status = 'completed' if process.exitcode == 0 else 'failed'
    finally:
        if process.is_alive():
            status = 'interrupted'
            _terminate_tree(process)
        resource = dict(status=status, pid=process.pid, exitcode=process.exitcode,
                        actual_started_at=started.isoformat(), actual_finished_at=datetime.now(timezone.utc).isoformat(),
                        wall_seconds=time.monotonic()-clock, peak_process_tree_rss_bytes=peak,
                        effective_fit_seconds=min(limits['fit_seconds'],remaining),
                        memory_limit_bytes=limits['memory_gib']*1024**3,
                        remaining_total_seconds_at_start=remaining)
        (stage/(objective+'.resources.json')).write_text(_json(resource),encoding='utf-8')
        process.close()
    if status in ('timeout','memory_limit'):
        raise InvalidData(f'training resource limit exceeded: {objective}: {status}')
    if status != 'completed':
        raise InvalidData(f'training subprocess failed: {objective}')
    result = json.loads((stage/(objective+'.worker.json')).read_text(encoding='utf-8'))
    if result.get('status') != 'completed':
        raise InvalidData(f'training subprocess failed: {objective}: missing completion')
    return resource


def _registry_hash(registry):
    return _digest({key:value for key,value in registry.items() if key not in ('registry_hash','artifact_root')})


def require_registry_semantics(registry, config=None):
    """Verify bound training definitions using metadata only, before inference.

    No training receipt, fit/earlystop rows or label files are reopened here.
    Legacy registries without this binding require explicit regeneration.
    """
    semantics=registry.get('research_semantics')
    if (not isinstance(semantics,dict)
            or registry.get('identity',{}).get('research_semantics_hash')!=_digest(semantics)
            or registry.get('registry_hash')!=_registry_hash(registry)):
        raise InvalidData('registry research semantics binding missing or changed')
    if config is not None and semantics!=research_semantics(config,'train'):
        raise InvalidData('frozen registry: incompatible research semantics')


def _validate_registry(registry, *, all_artifacts=True):
    require_registry_semantics(registry)
    try:
        root = Path(registry['artifact_root']).resolve()
        stored = json.loads((root/'registry.json').read_text(encoding='utf-8'))
        if (registry.get('status') != 'completed' or registry.get('registry_hash') != _registry_hash(registry)
                or stored.get('registry_hash') != _registry_hash(stored)
                or _registry_hash(stored) != _registry_hash(registry)):
            raise InvalidData('registry content hash mismatch')
        _version(registry)
        if tuple(registry['feature_names']) != INPUT_NAMES or set(registry['models']) != set(ARMS):
            raise InvalidData('registry input order or model arms mismatch')
        inference_files = {registry['processor_path']}
        for meta in registry['models'].values():
            inference_files.update((meta['path'],meta['path']+'.metadata.json'))
        if not inference_files <= set(registry['files']):
            raise InvalidData('registry omits required inference artifacts')
        names = registry['files'] if all_artifacts else inference_files
        for name in names:
            digest = registry['files'][name]
            path = (root/name).resolve()
            if root not in path.parents or not _SHA.fullmatch(digest) or _sha(path) != digest:
                raise InvalidData('registry artifact hash mismatch')
        if registry['processor_hash'] != _sha(root/registry['processor_path']):
            raise InvalidData('processor hash mismatch')
        processor = json.loads((root/registry['processor_path']).read_text(encoding='utf-8'))
        if tuple(processor['__meta__']['feature_names']) != FEATURE_NAMES:
            raise InvalidData('processor raw feature order mismatch')
        for arm in ARMS:
            meta = registry['models'][arm]
            booster = load_model(root/meta['path'])
            if (booster.etf_metadata['objective'] != arm or booster.etf_metadata['feature_names'] != list(INPUT_NAMES)
                    or meta['best_iteration'] != booster.best_iteration or meta['hash'] != _sha(root/meta['path'])
                    or meta['processor_hash'] != registry['processor_hash']
                    or meta['fit_key_hash'] != registry['fit_key_hash'] or meta['earlystop_key_hash'] != registry['earlystop_key_hash']):
                raise InvalidData('frozen model metadata mismatch')
            if arm == 'huber' and booster.etf_metadata['delta'] != registry['delta']:
                raise InvalidData('Huber threshold mismatch')
    except (KeyError,OSError,ValueError,TypeError) as exc:
        if isinstance(exc, InvalidData):
            raise
        raise InvalidData('invalid or incomplete frozen registry') from exc
    return root, processor


def fit_annual(version: dict, features: pl.DataFrame, labels: pl.DataFrame,
               config: dict, evidence: dict, out: Path) -> dict:
    """Fit exactly three independent arms, then atomically publish one version.

    Input tables must already be restricted to this version's historical cutoff;
    even unused final labels are rejected. Cache reuse rechecks input identity,
    approval/evidence admission and every persisted artifact before returning.
    """
    started = datetime.now(timezone.utc)
    clock = time.monotonic()
    _check_protocol_semantics(config)
    validate_implemented_semantics(config)
    # Protocol approval is checked before processing any real observations.
    if config.get('input_kind') == 'real':
        if config.get('mode') != 'real_train' or not config.get('real_training_enabled'):
            raise ProtocolPending('real_train mode and real_training_enabled required')
        require_decisions(config, MODE_DECISION_GROUPS['real_train'])
    version = _version(version)
    calendar, calendar_hash = _calendar(evidence, version)
    _check_keys(features, 'features')
    _check_keys(labels, 'labels')
    if (features['signal_date'].max() >= version['cutoff'] or labels['signal_date'].max() >= version['cutoff']
            or 'exit_date' not in labels.columns
            or labels.filter(pl.col('exit_date') >= version['cutoff']).height):
        raise InvalidData('training inputs include cutoff/final or immature label dates')
    _check_label_horizon(labels,calendar)
    if list(config.get('models',{}).get('model_ids',[])) != list(ARMS):
        raise InvalidData('all three independent model arms are required')
    fingerprint = protocol_fingerprint(config)
    feature_hash, label_hash = frame_hash(features), frame_hash(labels)
    raw = _training_feature_rows(features)
    if raw.is_empty():
        raise InvalidData('no common scoreable raw feature rows')
    # Label selection is independent of future scoreability; only mature exact keys join.
    joined_labels = labels.join(raw.select(KEYS),on=KEYS,how='semi')
    edge = config['proposed']['split_edges']['values']
    policy = {f'min_{name}':edge[f'minimum_{name}'] for name in ('fit_days','fit_rows','earlystop_days','earlystop_rows')}
    policy['min_group_size'] = config['proposed']['pool_rules']['values']['minimum_pool']
    as_of = datetime.combine(version['cutoff'],daytime.max,ZoneInfo('Asia/Shanghai'))
    splits = split_samples(joined_labels,version,as_of,policy)
    selected = pl.concat([splits['fit'],splits['earlystop']])
    selected_raw = raw.join(selected.select(KEYS),on=KEYS,how='semi')
    required = _required_coverage(selected_raw,selected,calendar)
    admitted = _admit_evidence(config,evidence,feature_hash,label_hash,calendar_hash,required)
    synthetic = admitted['input_kind'] == 'synthetic'
    params = _model_params(config,synthetic)
    limits = dict(config['proposed']['resource_limits']['values'])
    if (limits.get('serial_models') is not True
            or any(not isinstance(limits.get(k),(int,float)) or isinstance(limits[k],bool)
                   or not math.isfinite(limits[k]) or limits[k] <= 0 for k in ('fit_seconds','total_seconds','memory_gib'))):
        raise InvalidData('invalid serial training resource limits')
    requested_remaining = evidence.get('remaining_total_seconds')
    if requested_remaining is not None:
        if (not isinstance(requested_remaining,(int,float)) or isinstance(requested_remaining,bool)
                or not math.isfinite(requested_remaining) or requested_remaining < 0):
            raise InvalidData('remaining_total_seconds must be finite and nonnegative (zero allows verified cache only)')
        limits['total_seconds'] = min(limits['total_seconds'],requested_remaining)
    identity = dict(version={k:str(v) if isinstance(v,date) else v for k,v in version.items()},
                    feature_hash=feature_hash,label_hash=label_hash,calendar_hash=calendar_hash,
                    config_hash=fingerprint,evidence_hash=_evidence_hash(admitted),source_hashes=admitted['source_hashes'],
                    implementation_hash=_implementation_hash(),
                    research_semantics_hash=_digest(research_semantics(config,'train')))
    out = Path(out).resolve()
    destination = out/f"version-{version['version_year']}"
    if destination.exists():
        try:
            cached = json.loads((destination/'registry.json').read_text(encoding='utf-8'))
        except (OSError,ValueError) as exc:
            raise InvalidData('incomplete existing annual cache') from exc
        if cached.get('identity') != identity:
            raise InvalidData('annual cache identity differs from requested inputs')
        cached['artifact_root'] = str(destination)
        _validate_registry(cached)
        return cached
    out.mkdir(parents=True,exist_ok=True)
    stage = out/f".pending-{version['version_year']}-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        if limits['total_seconds'] <= 0:
            raise InvalidData('remaining_total_seconds exhausted; no new annual fitting allowed')
        fit_raw = raw.join(splits['fit'].select(KEYS),on=KEYS,how='semi').sort(KEYS)
        processor = fit_processor(fit_raw,FEATURE_NAMES,BOUNDED)
        (stage/'processor.json').write_text(_json(processor),encoding='utf-8')
        processor_hash = _sha(stage/'processor.json')
        train = transform(fit_raw,processor).join(splits['fit'].select(KEYS+['return_5d']),on=KEYS,how='inner').sort(KEYS)
        valid_raw = raw.join(splits['earlystop'].select(KEYS),on=KEYS,how='semi').sort(KEYS)
        valid = transform(valid_raw,processor).join(splits['earlystop'].select(KEYS+['return_5d']),on=KEYS,how='inner').sort(KEYS)
        train.write_ipc(stage/'fit.ipc')
        valid.write_ipc(stage/'earlystop.ipc')
        splits['diagnostics'].write_json(stage/'split-diagnostics.json')
        delta = huber_delta(train['return_5d'].to_numpy())
        fit_hash, early_hash = _keys(train), _keys(valid)
        arm_metadata = {}
        for objective in ARMS:
            remaining = limits['total_seconds']-(time.monotonic()-clock)
            if remaining <= 0:
                raise InvalidData('training resource limit exceeded: total_seconds')
            resource = _run_model(stage,objective,params,delta,limits,remaining)
            booster = load_model(stage/(objective+'.txt'))
            arm_metadata[objective] = dict(path=objective+'.txt',hash=_sha(stage/(objective+'.txt')),
                best_iteration=booster.best_iteration,processor_hash=processor_hash,
                fit_key_hash=fit_hash,earlystop_key_hash=early_hash,runtime=resource,
                library_versions={'lightgbm':booster.etf_metadata['lightgbm_version']},
                learner_metadata=booster.etf_metadata)
        registry = dict(schema_version=1,status='completed',**identity['version'],identity=identity,
                        research_semantics=research_semantics(config,'train'),
                        artifact_root=str(destination),models=arm_metadata,processor_path='processor.json',
                        processor_hash=processor_hash,processor_fit_key_hash=processor['__meta__']['fit_key_hash'],
                        delta=delta,feature_names=list(INPUT_NAMES),fit_key_hash=fit_hash,earlystop_key_hash=early_hash,
                        max_label_exit=selected['exit_date'].max().isoformat(),source_hashes=admitted['source_hashes'],
                        calendar_hash=calendar_hash,evidence=admitted,minimum_pool=policy['min_group_size'],
                        assumptions={'research_timezone':'Asia/Shanghai','assumed_available_time':edge['assumed_available_time'],
                                     'assumptions_are_actual_publication_evidence':False,'final_nonblind':True},
                        runtime={'actual_started_at':started.isoformat(),'actual_finished_at':datetime.now(timezone.utc).isoformat(),
                                 'wall_seconds':time.monotonic()-clock,'effective_limits':limits,
                                 'remaining_total_seconds_requested':requested_remaining},
                        files={p.name:_sha(p) for p in sorted(stage.iterdir()) if p.is_file()})
        registry['registry_hash'] = _registry_hash(registry)
        (stage/'registry.json').write_text(_json(registry),encoding='utf-8')
        # Validate everything under the temporary root before publishing it.
        _validate_registry(dict(registry,artifact_root=str(stage)))
        elapsed = time.monotonic()-clock
        if elapsed > limits['total_seconds']:
            raise InvalidData('training resource limit exceeded: total_seconds')
        registry['runtime'].update(actual_finished_at=datetime.now(timezone.utc).isoformat(),wall_seconds=elapsed)
        registry['registry_hash'] = _registry_hash(registry)
        (stage/'registry.json').write_text(_json(registry),encoding='utf-8')
        stage.rename(destination)
        return registry
    except BaseException as exc:
        (stage/'failure.json').write_text(_json({'status':'failed','reason':str(exc),
            'runtime':{'actual_started_at':started,'actual_finished_at':datetime.now(timezone.utc),
                       'wall_seconds':time.monotonic()-clock,'effective_limits':limits,
                       'remaining_total_seconds_requested':requested_remaining},
            'traceback':traceback.format_exc()}),encoding='utf-8')
        raise


def score_frozen(registry: dict, features: pl.DataFrame, out: Path) -> pl.DataFrame:
    """Load a completed frozen version and predict only; no labels or fit API.

    All caller dates must route to this version, including rejected raw rows.
    Preserve all S_t, even when original ret_20 is missing or S_t has fewer than
    ten rows. Historical C_t and executable candidate gates do not limit scores.
    Returns a strict whitelist; unknown extra columns, including future labels,
    never reach a model or exported scores. Candidate/account state is external.
    """
    root,processor = _validate_registry(registry,all_artifacts=False)
    _check_keys(features,'features')
    for day in features['signal_date'].unique().to_list():
        version_for_date(day,[registry])
    raw = _feature_rows(features)
    if raw.is_empty():
        raise InvalidData('no scoreable raw feature rows')
    transformed = transform(raw,processor)
    x = transformed.select(INPUT_NAMES).to_numpy()
    output = []
    for arm in ARMS:
        meta = registry['models'][arm]
        scores = predict_model(load_model(root/meta['path']),x)
        ranks = np.zeros(raw.height,dtype=float)
        dates = raw['signal_date'].to_numpy()
        for day in np.unique(dates):
            mask = dates == day
            # Average ties; ascending percentile and descending candidate ranking agree.
            ranks[mask] = (rankdata(scores[mask],method='average')-1)/max(mask.sum()-1,1)
        flags = ['missing_features='+str(int(sum(not math.isfinite(float(row[n])) if row[n] is not None else True for n in FEATURE_NAMES))) for row in raw.to_dicts()]
        output.append(raw.select(KEYS+['signal_as_of']).with_columns(
            pl.Series('raw_score',scores),pl.Series('rank_percentile',ranks),pl.Series('quality_flags',flags),
            pl.lit(arm).alias('model_id'),pl.lit(registry['version_year']).alias('model_version'),
            pl.lit(meta['hash']).alias('model_hash'),pl.lit(_date(registry['cutoff'])).alias('training_cutoff'),
            pl.lit('ranking_score' if arm == 'lambdarank' else 'return_decimal').alias('score_unit')))
    result = pl.concat(output).sort(['signal_date','model_id','ts_code'])
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    result.write_parquet(out/'scores.parquet')
    return result
