"""Finite, exclusively owned research runs with disk-verifiable completion.

Public entrypoints only accept the registered research protocol. Test fixtures
may call the persistence helpers explicitly; no CLI flag grants synthetic data
research provenance. A failed or interrupted stage is never resumed.
"""
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import numpy as np
import pandas as pd

from cvar_portfolio.etf.artifacts import contained, fingerprint, sha256
from .contracts import MarketPanel, SignalPanel, MembershipPanel, ResearchError, validate_config
from .sources import bind_sources, load_reference, load_regime_reference, reserve_run
from .market import load_market
from .signals import infer_scores, build_signals
from .regime import build_states
from .calibration import calibrate
from .accounts import run_account
from .audit_inputs import ARMS, PENDING, manifest, read_json, audit_inputs
from .audit_accounts import audit_account
from .audit_risk import audit_risk
from .report import build_report

REPO = Path(__file__).resolve().parents[3]
ALLOWED = {'preflight_passed': {'prepared', 'failed'},
           'prepared': {'running', 'failed'}, 'running': {'audited', 'failed'},
           'audited': {'completed', 'failed'}, 'completed': set(), 'failed': set()}
_WORKER_LEASE = None

REPORT_FILES = {'metrics.json', 'annual_metrics.csv', 'comparisons.json', 'report.md',
                *('figures/'+n+'.png' for n in ('nav','drawdown','weights','risk','corrections_costs'))}


def transition_allowed(before: str, after: str) -> bool:
    return after in ALLOWED.get(before, set())


def _require(ok, message, code='PIPELINE'):
    if not ok:
        raise ResearchError(code, message)


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _plain(value):
    """Lossless float conversion, with explicit nullable warmup records."""
    if isinstance(value, dict):
        return {k:_plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):
        return [_plain(v) for v in value]
    if value is pd.NA or value is None:
        return None
    if isinstance(value,np.generic):
        value=value.item()
    if isinstance(value,float) and np.isnan(value):
        return None
    return value


def _atomic_bytes(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    with temp.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def _atomic_json(path, value):
    _atomic_bytes(path, _bytes(value))


@contextmanager
def _atomic_file(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    yield temp
    with temp.open('rb+') as stream:
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _run_path(out):
    supplied = Path(out).absolute()
    root = (REPO/'artifacts/q5-stock-bond-gold').resolve()
    out = supplied.resolve()
    _require(out.parent == root and out.name != '.locks' and supplied == out,
             'output must be a direct, nonlinked run under artifacts/q5-stock-bond-gold', 'OUTPUT_PATH')
    return out


@contextmanager
def _exclusive(out):
    """Fail closed on stale locks too; never remove another process's lock."""
    if _WORKER_LEASE is not None and out == _WORKER_LEASE[0]:
        from .supervisor import read
        _require(read(out.parent/'.locks'/(out.name+'.lock')) == _WORKER_LEASE[1], 'worker lease lost')
        yield
        return
    folder = out.parent/'.locks'; folder.mkdir(parents=True, exist_ok=True)
    lock = folder/(out.name+'.lock')
    _require(folder.resolve() == folder.absolute(), 'lock directory must not be linked')
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ResearchError('RUN_LOCKED', f'run locked: {out}') from error
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(_bytes({'pid': os.getpid(), 'run': str(out)})); stream.flush(); os.fsync(stream.fileno())
        yield
    finally:
        lock.unlink()


def _inventory(root):
    result = {}
    for file in sorted(root.rglob('*')):
        _require(file.resolve().is_relative_to(root.resolve()) and not file.is_symlink(),
                 'linked or escaping output evidence')
        if file.is_file() and file != root/'manifest.json':
            result[file.relative_to(root).as_posix()] = sha256(file)
    return result


def _snapshot(root, pending=False, final_status=None):
    excluded = sorted(PENDING) if pending else []
    files = {k: v for k, v in _inventory(root).items() if k not in excluded}
    if final_status is not None:
        files['status.json'] = hashlib.sha256(final_status).hexdigest()
    _atomic_json(root/'manifest.json', dict(schema_version=1,
        scope='audit_pending' if pending else 'sealed', pending_outputs=excluded, files=files))


def _status(root, state, **detail):
    before = read_json(root/'status.json') if (root/'status.json').exists() else {}
    if before:
        _require(transition_allowed(before['status'], state), f"invalid transition {before['status']} -> {state}")
    result = {**before, 'schema_version': 1, 'run_id': root.name, 'status': state,
              'mode': 'local_research_unverified', 'data_certified': False,
              'promotion_allowed': False, 'live_execution': False, **detail}
    _atomic_json(root/'status.json', result)
    return result


def _fail(root, error, phase):
    # Failure survives KeyboardInterrupt/SystemExit as well as ordinary errors.
    value = _status(root, 'failed', failed_phase=phase, error_code=getattr(error, 'code', type(error).__name__),
                    reason=str(error) or type(error).__name__)
    _snapshot(root)
    return value


def _protected():
    # All existing configurations are protected, including user-owned dirty
    # configurations. Their bytes are captured, never rewritten or staged.
    return {p.relative_to(REPO).as_posix(): sha256(p) for p in sorted((REPO/'configs').rglob('*')) if p.is_file()}


def _verify_identity(root, cfg):
    validate_config(cfg)
    before = read_json(root/'source_manifest.json'); current = bind_sources(cfg, REPO)
    _require(before['config_sha256'] == current['config_sha256'] == fingerprint(cfg), 'configuration SHA changed')
    for key in ('sources', 'bundle', 'derived_dependencies'):
        _require(before[key] == current[key], f'{key} identity changed')
    _require(before['code']['files'] == current['code']['files'], 'runtime code identity changed')
    _require(before['environment'] == current['environment'], 'runtime dependency environment changed')
    return current


def _protect_stage(root, phase):
    result = _protected()
    _atomic_json(root/f'protected-{phase}.json', result)
    return result


def _check_protected(before):
    _require(before == _protected(), 'protected config/input changed during this stage')


def _checkpoint(root, expected):
    # These checks precede any mutation: a forged/failed/completed directory is
    # not "repaired" by rewriting its status or inventory.
    manifest(root)
    status = read_json(root/'status.json')
    _require(status['status'] in expected, 'run is failed, partial, or in the wrong stage')
    _require(status['status'] != 'preflight_passed' or not (root/'phase-checkpoint.json').exists(),
             'partial preparation cannot be restarted')
    stage = read_json(root/'checkpoint.json')
    _require(stage['stage'] == status['status'], 'forged stage checkpoint')
    cfg = validate_config(read_json(root/'config.json'))
    _require(stage['config_sha256'] == fingerprint(cfg), 'checkpoint configuration SHA changed')
    _verify_identity(root, cfg)
    if status['status'] == 'prepared':
        _require(stage['budget_sha256'] == sha256(root/'calibration/budget.json'), 'budget SHA changed')
        _require(read_json(root/'inputs/schema.json')['evidence_kind'] == 'bound_research', 'research evidence required')
    return cfg, status


def _save_checkpoint(root, state):
    record = dict(stage=state, config_sha256=fingerprint(read_json(root/'config.json')))
    if state == 'prepared':
        record['budget_sha256'] = sha256(root/'calibration/budget.json')
    _atomic_json(root/'checkpoint.json', record)
    _snapshot(root)


def _capacity(path):
    """Physical memory only: never treat pagefile or disk as available RAM."""
    if sys.platform == 'win32':
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        *[(name, ctypes.c_ulonglong) for name in
                          ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]]
        info = Memory(); info.length = ctypes.sizeof(info)
        _require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)), 'cannot read physical memory')
        total, available = int(info.total), int(info.available)
    else:
        import psutil
        info = psutil.virtual_memory(); total, available = int(info.total), int(info.available)
    # Record resident private pages for diagnosis only. No stage subtracts
    # them from a fresh worker bound or treats commit as available RAM.
    resident = 0
    try:
        import psutil
        info = psutil.Process().memory_full_info()
        resident = max(0, min(int(getattr(info, 'uss', 0)), int(info.rss)))
    except ImportError:
        pass
    except (OSError, NotImplementedError, psutil.Error):
        pass
    return dict(physical_total_bytes=total, physical_available_bytes=available,
                current_private_resident_bytes=resident,
                disk_free_bytes=shutil.disk_usage(path).free)


def _resource_estimate(cfg, bound, out, phase='preflight'):
    import polars as pl
    import pyarrow.parquet as pq
    from .resource_model import stage_bounds, account_storage, GiB, PROFILE
    capacity = _capacity(out)
    _require(capacity['physical_available_bytes'] >= 256*1024**2,
             'resource precheck: less than 256 MiB physical RAM for bounded index scan', 'RESOURCE_BLOCKED')
    path = Path(bound['sources']['stocks']['path'])
    metadata = pq.read_metadata(path)
    scan = pl.scan_parquet(path).filter(pl.col('trade_date').cast(pl.Int64) <= int(cfg['end'].replace('-', '')))
    axes = scan.select(pl.col('trade_date').n_unique().alias('days'),
                       pl.col('ts_code').n_unique().alias('stocks'), pl.len().alias('rows')).collect(engine='streaming').row(0)
    days, stocks, rows = map(int, axes)
    _require(days > 252 and stocks > 0, 'resource estimate lacks full market axes')
    estimates = stage_bounds(days, stocks,
        measured_peak=max(PROFILE['core_peak_rss_bytes'], PROFILE['core_peak_private_bytes']),
        measured_cells=PROFILE['days']*PROFILE['stocks'])
    account = {}
    if phase == 'run':
        dates = pd.read_csv(Path(out)/'inputs/calendar.csv').date.to_numpy(np.int64)
        account = account_storage(out, cfg, dates, stocks)
        peak = int(max(estimates['independent_audit_peak_bytes'], estimates['account_peak_bytes'],
                       account['report_peak_bytes'])*1.25)
        disk = int((account['scenario_disk_bytes']+account['journal_disk_bytes'])*1.25+GiB)
    else:
        peak = int(max(estimates[k] for k in ('market_peak_bytes','inference_peak_bytes',
                                             'prepare_audit_peak_bytes','account_peak_bytes'))*1.25)
        disk = int(estimates['shared_disk_bytes']*1.25+GiB)
    # Controller stays resident; no shared-page, USS, commit or pagefile credit.
    parent_resident = 0
    if _WORKER_LEASE is not None:
        import psutil
        parent_resident = psutil.Process(_WORKER_LEASE[1]['pid']).memory_info().rss
    peak += int(parent_resident*1.25)
    additional_peak = peak
    return dict(**capacity, **estimates, **account, source_metadata_rows=metadata.num_rows,
                scanned_rows=rows, days=days, stocks=stocks, rectangular_cells=days*(stocks+4),
                phase=phase, measurement_profile=PROFILE,
                index_read_columns=['trade_date','ts_code'], cutoff=cfg['end'],
                estimated_peak_bytes=peak, estimated_disk_bytes=disk,
                estimated_additional_peak_bytes=additional_peak,
                controller_resident_bytes=parent_resident,
                method='full-history measured sequential worker bounds plus controller resident RSS, each with 25% reserve; physical RAM only, no resident/shared/pagefile credit; run disk rechecked against full Q5 union',
                disk_scope='remaining account/audit/report outputs' if phase=='run' else 'shared preparation; account gate repeated before execution',
                passed=bool(additional_peak <= capacity['physical_available_bytes'] and disk <= capacity['disk_free_bytes']))


def _resource_gate(root, cfg, bound, phase):
    estimate = _resource_estimate(cfg, bound, root, phase)
    _atomic_json(root/f'resources-{phase}.json', estimate)
    _require(estimate['passed'], f"resource blocked: peak={estimate['estimated_peak_bytes']} bytes, "
             f"additional_peak={estimate.get('estimated_additional_peak_bytes', estimate['estimated_peak_bytes'])} bytes, "
             f"physical_available={estimate['physical_available_bytes']} bytes, "
             f"disk_required={estimate['estimated_disk_bytes']} bytes, disk_free={estimate['disk_free_bytes']} bytes", 'RESOURCE_BLOCKED')


def _worker_memory_gate(root, operation, phase):
    """Recheck physical capacity at each new worker boundary, without credit."""
    estimate = read_json(root/f'resources-{phase}.json')
    keys = {'prepare_audit':('independent_audit_peak_bytes',),
            'run_generate':('account_peak_bytes',),
            'run_audit':('independent_audit_peak_bytes','report_peak_bytes')}
    import psutil
    parent = psutil.Process(_WORKER_LEASE[1]['pid']).memory_info().rss
    peak = int((max(estimate[k] for k in keys[operation])+parent)*1.25)
    capacity = _capacity(root)
    record = dict(**capacity, operation=operation, controller_resident_bytes=parent,
                  estimated_peak_bytes=peak, safety_factor=1.25,
                  passed=peak <= capacity['physical_available_bytes'])
    _atomic_json(root/f'resources-{operation}.json',record)
    _require(record['passed'], f'{operation} memory blocked: required={peak}, available={capacity["physical_available_bytes"]}', 'RESOURCE_BLOCKED')
    _snapshot(root,pending=True)


def _preflight(config: Path, out: Path, *, previous_run: Path | None = None, reason: str | None = None) -> dict:
    out = _run_path(out)
    _require((previous_run is None) == (reason is None), 'previous run and reason must be supplied together')
    lineage = None
    if previous_run is not None:
        previous = _run_path(previous_run)
        _require(previous != out and isinstance(reason,str) and bool(reason.strip()), 'new run and nonempty technical-fix reason required')
        with _exclusive(previous):
            manifest(previous)
            _require(read_json(previous/'status.json')['status']=='failed', 'previous run must be sealed failed evidence')
            lineage = dict(previous_run=str(previous), manifest_sha256=sha256(previous/'manifest.json'), reason=reason.strip())
    with _exclusive(out):
        reserve_run(out.parent, out.name)
        _activate('preflight')
        try:
            if lineage is not None:
                _atomic_json(out/'technical_fix.json', lineage)
            cfg = validate_config(read_json(config))
            _atomic_json(out/'config.json', cfg)
            bound = bind_sources(cfg, REPO)
            _atomic_json(out/'source_manifest.json', bound)
            _atomic_json(out/'environment.json', bound['environment'])
            protected = _protect_stage(out,'preflight')
            _require(all(v is not None for v in bound['environment']['packages'].values()), 'required dependency missing')
            _resource_gate(out, cfg, bound, 'preflight')
            _check_protected(protected)
            result = _status(out, 'preflight_passed')
            _save_checkpoint(out, 'preflight_passed')
            return result
        except BaseException as error:
            _fail(out, error, 'preflight')
            raise


def _csv(path, frame):
    with _atomic_file(path) as temp:
        frame.to_csv(temp, index=False)


def _parquet_chunks(path, frames):
    import pyarrow as pa
    import pyarrow.parquet as pq
    with _atomic_file(path) as temp:
        writer = None
        try:
            for frame in frames:
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema)
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        _require(writer is not None, 'cannot persist an empty evidence axis')


def _market_aggregates(dates, original):
    # Original START i returns use END i+1 eligibility. Preserve pre-2017
    # warmup NaNs/zero counts, just as the original market_features does.
    returns = original['returns'][:-1]
    valid = original['eligible'][1:] & np.isfinite(returns)
    count = valid.sum(axis=1); denominator = np.where(count,count,np.nan)
    return pd.DataFrame(dict(date=dates[1:],
        market_return=np.where(valid,returns,0.).sum(axis=1)/denominator,
        breadth=(valid & (returns < 0)).sum(axis=1)/denominator, valid_stocks=count))


def _persist_shared(root, cfg, panel, original, signals, rows, states, fits, points, *, evidence_kind='bound_research'):
    """Exact T08 disk contract. Explicit synthetic metadata is a test API only."""
    inp = root/'inputs'; inp.mkdir(exist_ok=False)
    ds, codes = panel.dates, panel.codes
    stock = panel.metadata['stock_quote_status']; etf = panel.metadata['etf_quote_status']
    n = len(codes); stock_columns = {c: i for i,c in enumerate(stock['codes'])}
    etf_columns = {c: i for i,c in enumerate(etf['codes'])}; etf_rows = {int(d): i for i,d in enumerate(etf['dates'])}
    descriptors = panel.metadata['instruments']
    destinations = {code: i for i, code in enumerate(codes)}
    stock_dest = [destinations[c] for c in stock['codes']]
    def prices():
        for i,d in enumerate(ds):
            yield pd.DataFrame({'date': np.repeat(d,n), 'code': codes, 'class': panel.classes,
                'research_price': panel.prices[i], 'available_at': str(d)[:4]+'-'+str(d)[4:6]+'-'+str(d)[6:]+'T'+cfg['available_time'],
                'price_basis': [descriptors[c]['price_basis'] for c in codes],
                'source_sha256': [descriptors[c]['source_sha256'] for c in codes]})
    def quotes():
        for i,d in enumerate(ds):
            frame = pd.DataFrame({'date': np.repeat(d,n), 'code': codes, 'can_buy': panel.can_buy[i],
                'can_sell': panel.can_sell[i], 'verified': False, 'reason': 'research_proxy_unverified'})
            for name in ('open','high','low','close','volume','amt','pct_chg','direction','reason_bits','volume_lots','amount_cny'):
                frame[name] = np.nan
            frame['tradable'] = pd.array([None]*n, dtype='boolean')
            for name in ('open','high','low','close','volume','amt','pct_chg','direction'):
                frame.loc[stock_dest,name] = stock[name][i]
            frame.loc[stock_dest,'reason_bits'] = stock['reason'][i]
            if int(d) in etf_rows:
                r=etf_rows[int(d)]
                for c,k in etf_columns.items():
                    j=destinations[c]
                    for name in ('tradable','volume_lots','amount_cny'):
                        frame.loc[j,name]=etf[name][r,k]
            yield frame
    cache = root/'alpha/frozen_alpha'
    models = {name: np.load(cache/(name+'.npy'), mmap_mode='r', allow_pickle=False) for name in ('LightGBM','XGBoost','MLP')}
    ready = signals.q5.sum(axis=1) > 0
    cols = [codes.index(c) for c in signals.codes]
    def scores():
        for i,d in enumerate(signals.dates):
            row = int(rows[i])
            reasons = panel.metadata['exclusion_reason'][row,cols]
            yield pd.DataFrame({'date': np.repeat(d,len(cols)), 'code': signals.codes, 'observation_row': row,
                **{name: values[i] for name,values in models.items()}, 'raw_score': signals.raw_scores[i],
                'ema_score': signals.ema_scores[i], 'original_eligible': original['eligible'][row],
                'risk_eligible': signals.risk_eligible[i],
                'exclusion_reason': [panel.metadata['exclusion_reason_labels'][int(v)] for v in reasons],
                'rank': signals.ranks[i], 'q5_weight': signals.q5[i], 'warmup_only': not bool(ready[i])})
    _parquet_chunks(inp/'prices.parquet', prices())
    _parquet_chunks(inp/'quote_status.parquet', quotes())
    _parquet_chunks(inp/'scores.parquet', scores())
    _parquet_chunks(inp/'states.parquet', [states])
    weeks = pd.to_datetime(ds.astype(str)).isocalendar(); ids = list(zip(weeks.year,weeks.week))
    _csv(inp/'calendar.csv', pd.DataFrame(dict(date=ds,
        is_weekly_signal=[i==len(ds)-1 or ids[i]!=ids[i+1] for i in range(len(ds))],
        execution_date=[*map(int,ds[1:]),None], information_time=cfg['available_time'],
        calendar_basis=panel.metadata['calendar_audit']['calendar_basis'])))
    _csv(inp/'market_features.csv', _market_aggregates(ds,original))
    _atomic_json(inp/'calendar_audit.json', panel.metadata['calendar_audit'])
    _atomic_json(inp/'schema.json', dict(schema_version=1, evidence_kind=evidence_kind, dates=ds.tolist(),
        codes=list(codes), stock_codes=list(signals.codes), model_order=read_json(cache/'manifest.json')['model_order'],
        sort_keys={name: ['date','code'] if name in ('prices.parquet','quote_status.parquet','scores.parquet') else ['date']
                   for name in ('prices.parquet','quote_status.parquet','scores.parquet','states.parquet','calendar.csv','market_features.csv')}))
    _atomic_json(inp/'metadata.json', dict(instruments=descriptors, availability_verified=False,
        stock_reason_bits=stock['reason_bits'], exclusion_reason_labels=panel.metadata['exclusion_reason_labels'],
        etf_source_sha256=etf['source_sha256'], etf_available_at=list(etf['available_at']),
        etf_price_basis=list(etf['price_basis'])))
    _atomic_json(root/'hmm_fits.json', _plain(fits.to_dict('records')))
    _csv(root/'calibration/points.csv', points)
    _atomic_json(root/'calibration/budget.json', points.attrs['budget_evidence'])
    for relative,data in points.attrs['scenarios'].items():
        path = contained(root, relative)
        _require(path.parent == root/'calibration/scenarios', 'calibration scenario path escape')
        with _atomic_file(path) as temp:
            with temp.open('wb') as stream:
                np.savez_compressed(stream, **data)


def _infer_atomic(reference, original, rows, root):
    """Publish the complete T03 cache together; failed cache evidence remains."""
    target = root/'alpha'
    _require(not target.exists(), 'alpha cache already exists')
    stage = root/('alpha-stage-'+uuid4().hex)
    raw = infer_scores(reference,original,rows,stage)
    if isinstance(raw,np.memmap):
        raw._mmap.close()
    del raw
    _require((stage/'frozen_alpha/raw_score.npy').is_file(), 'inference did not persist its frozen score cache')
    for path in stage.rglob('*'):
        _require(path.resolve().is_relative_to(stage.resolve()) and not path.is_symlink(), 'alpha cache path escape')
        if path.is_file():
            with path.open('rb+') as stream:
                os.fsync(stream.fileno())
    os.replace(stage,target)
    return np.load(target/'frozen_alpha/raw_score.npy',mmap_mode='r',allow_pickle=False)


def _generate_shared(out, cfg):
    bound = read_json(out/'source_manifest.json')
    reference = load_reference(Path(bound['bundle']['path']))
    panel, original = load_market(cfg, bound, scratch=out/'market-cache')
    rows = np.arange(original['first'], len(panel.dates), dtype=np.int64)
    raw = _infer_atomic(reference, original, rows, out)
    stock_cols = [panel.codes.index(c) for c in original['codes']]
    risk = panel.metadata['risk_eligible'][np.ix_(rows,stock_cols)]
    etf_cols = [panel.codes.index(c) for c in ('511010.SH','518880.SH')]
    ready = risk.any(axis=1) & panel.metadata['risk_eligible'][np.ix_(rows,etf_cols)].all(axis=1)
    signals = build_signals(reference, raw, rows, panel.dates, original['codes'], risk,
                            membership_ready=ready, scratch=out/'signals-cache')
    states, fits = build_states(reference, original)
    _, points = calibrate(panel, states, cfg, reference)
    _persist_shared(out,cfg,panel,original,signals,rows,states,fits,points)
    from .window_storage import prepare_window_store
    prepare_window_store(out, panel)

def _load_prepared(root):
    """One shared market copy; original factors are never rerun by run phase."""
    inp = root/'inputs'; schema = read_json(inp/'schema.json')
    ds = np.asarray(schema['dates'], dtype=np.int64); codes = tuple(schema['codes']); shape = (len(ds),len(codes))
    from .audit_stream import rectangular_days
    store=inp/'risk-window-store/prices.npy'
    if store.exists():
        from .window_storage import WindowStoreWriter
        WindowStoreWriter(root)  # Verify source and numeric cache binding.
        price_values=np.load(store,mmap_mode='r',allow_pickle=False)
        _require(price_values.shape==shape,'prepared numeric price shape')
    else:
        price_values=np.empty(shape)  # Historical persisted fixtures remain readable.
    buy=np.empty(shape,bool); sell=np.empty(shape,bool)
    classes=None
    for i,(_,frame) in enumerate(rectangular_days(inp/'prices.parquet',codes,ds,
            ['date','code','class','research_price'])):
        if store.exists():
            _require(np.array_equal(price_values[i],frame.research_price.to_numpy(),equal_nan=True), 'prepared numeric price differs')
        else:
            price_values[i]=frame.research_price
        if classes is None:classes=tuple(frame['class'])
        _require(tuple(frame['class'])==classes,'prepared asset class drift')
    for i,(_,frame) in enumerate(rectangular_days(inp/'quote_status.parquet',codes,ds,
            ['date','code','can_buy','can_sell'])):
        buy[i]=frame.can_buy;sell[i]=frame.can_sell
    panel=MarketPanel(ds,codes,classes,price_values,buy,sell,{})
    del price_values,buy,sell
    import pyarrow.parquet as pq
    stock=tuple(schema['stock_codes']);n=len(stock)
    total=pq.ParquetFile(inp/'scores.parquet').metadata.num_rows
    _require(total%n==0,'prepared score rectangle')
    fields=('q5_weight',)
    arrays={k:np.empty((total//n,n),float) for k in fields}
    signal_ds=[]
    for i,(day,frame) in enumerate(rectangular_days(inp/'scores.parquet',stock,columns=['date','code',*fields])):
        signal_ds.append(day)
        for k in fields:arrays[k][i]=frame[k]
    sig=MembershipPanel(np.asarray(signal_ds,dtype=np.int64),stock,arrays['q5_weight'])
    return panel,sig,pd.read_parquet(inp/'states.parquet'),float(read_json(root/'calibration/budget.json')['budget'])



def _audit_all(root, cfg, *, persist):
    result = dict(inputs=audit_inputs(root), accounts={}, risk={})
    if persist:
        _atomic_json(root/'audits/inputs.json', result['inputs'])
    for arm in ARMS:
        result['accounts'][arm] = audit_account(root/'accounts'/arm,root/'inputs',cfg)
        result['risk'][arm] = audit_risk(root/'accounts'/arm,root/'inputs',cfg)
        if persist:
            for kind in ('accounts','risk'):
                _atomic_json(root/f'audits/{kind}/{arm}.json',result[kind][arm])
    return result


def _diagnostic_checks(root, checks):
    """Only independently reconstructible eight-arm evidence can be reported.

    This gate never grants completion and does not cover shared input failures
    or preflight-only runs. Failed prefixes remain ineligible for comparisons.
    """
    _require(checks['inputs'].get('passed') is True and
             checks['inputs'].get('engineering_integrity') is True and
             checks['inputs'].get('evidence_kind') == 'bound_research',
             'diagnostic report requires independently audited research inputs')
    for arm in ARMS:
        status = read_json(root/'accounts'/arm/'status.json')
        complete = status.get('status') == 'completed'
        _require(status.get('arm') == arm and (complete or
            (status.get('status') == 'failed' and status.get('error_code') in
             ('NUMERICAL_FAILURE','CASH_INFEASIBLE'))), 'diagnostic account evidence incomplete: '+arm)
        for kind in ('accounts','risk'):
            check = checks[kind][arm]
            _require(check.get('passed') is True and check.get('engineering_integrity') is True and
                check.get('evidence_kind') == 'bound_research' and
                check.get('execution_completed') is complete, 'diagnostic independent audit incomplete: '+arm)
        _require(checks['risk'][arm].get('risk_coverage_complete') is True,
                 'diagnostic booked-period risk coverage incomplete: '+arm)


def _completion_checks(root, cfg, checks):
    _require(checks['inputs']['passed'] and checks['inputs'].get('evidence_kind') == 'bound_research', 'bound research input audit required')
    calendar = pd.read_csv(root/'inputs/calendar.csv').date.astype(int).to_numpy()
    start, end = (int(cfg[k].replace('-','')) for k in ('start','end'))
    expected = calendar[(calendar>=start)&(calendar<=end)]
    _require(len(expected)>0 and expected[0]==start and expected[-1]==end, 'full frozen evaluation calendar required')
    for arm in ARMS:
        status = read_json(root/'accounts'/arm/'status.json')
        _require(status['status']=='completed' and status['arm']==arm, f'{arm}: execution incomplete')
        dates = pd.read_csv(root/'accounts'/arm/'ledger.csv').date.astype(int).to_numpy()
        _require(np.array_equal(dates,expected), f'{arm}: incomplete intended calendar')
        for kind in ('accounts','risk'):
            audit = checks[kind][arm]
            _require(audit.get('passed') is True and audit.get('engineering_integrity') is True
                and audit.get('execution_completed') is True and audit.get('evidence_kind')=='bound_research', f'{arm}: {kind} audit incomplete')
        _require(checks['risk'][arm].get('risk_coverage_complete') is True, f'{arm}: missing risk coverage')


def _seal_completed(root, result):
    # Final status is the commit marker. The manifest hashes these prospective
    # bytes before they exist; an interrupt between the two cannot pass audit.
    current = read_json(root/'status.json')
    _require(transition_allowed(current['status'], 'completed'), 'cannot complete current state')
    final = {**current, 'status':'completed', 'complete_accounts':list(ARMS), 'report_outputs':sorted(result['outputs'])}
    payload = _bytes(final)
    _snapshot(root, final_status=payload)
    _atomic_bytes(root/'status.json', payload)
    return final


def _atomic_report(run, out):
    """T09 writes externally; T10 publishes only its exact nine outputs.

    A failed renderer's already-written files remain in the failed run. Unknown
    staging files are never deleted. No recursive removal is used.
    """
    inventory = manifest(run)
    if run == out:
        _require(inventory['scope']=='audit_pending' and REPORT_FILES <= set(inventory['pending_outputs']),
                 'report publication requires explicit pending outputs')
    _require(not any(contained(out,name).exists() for name in REPORT_FILES), 'report outputs already exist')
    locks = run.parent/'.locks'
    _require(locks.resolve()==locks.absolute(), 'report staging lock directory is linked')
    stage = locks/(run.name+'-report-'+uuid4().hex)
    stage.mkdir(parents=True,exist_ok=False)
    expected_stage = stage.resolve()

    def publish():
        _require(stage.resolve()==expected_stage and expected_stage.parent==locks.resolve(), 'report staging path changed')
        for name in sorted(REPORT_FILES):
            source = contained(stage,name)
            if source.exists():
                _require(source.is_file() and not source.is_symlink(), 'invalid report staging file')
                target = contained(out,name)
                with _atomic_file(target) as temporary:
                    shutil.copyfile(source,temporary)
                source.unlink()
        # Remove only these verified empty directories; retain unknown files.
        for folder in (stage/'figures',stage):
            if folder.exists() and not any(folder.iterdir()):
                _require(folder.resolve().is_relative_to(expected_stage), 'report cleanup path escape')
                folder.rmdir()

    try:
        result = build_report(run,stage)
        actual = {file.relative_to(stage).as_posix() for file in stage.rglob('*') if file.is_file()}
        _require(actual==REPORT_FILES and set(result['outputs'])==REPORT_FILES,
                 f'incomplete or unexpected staged report; preserved at {stage}')
    except BaseException:
        publish()
        raise
    publish()
    return result


def _generate_accounts(out, cfg):
    panel, signals, states, budget = _load_prepared(out)
    reference = load_regime_reference(Path(read_json(out/'source_manifest.json')['bundle']['path']))
    (out/'accounts').mkdir(exist_ok=False)
    failures = []
    for arm in ARMS:
        result = run_account(arm,panel,signals,states,budget,cfg,out/'accounts'/arm,reference=reference)
        if result.get('status') != 'completed':
            failures.append(arm)
            # Only a numerical economic projection failure is isolated.
            # Shared schema/source/contract errors stop all dependents.
            if result.get('error_code') not in ('NUMERICAL_FAILURE','CASH_INFEASIBLE'):
                break
    _atomic_json(out/'account-failures.json', failures)


def audit_run(out: Path) -> dict:
    """Read-only re-audit; never overwrite any manifest-covered audit output."""
    out = _run_path(out)
    with _exclusive(out):
        manifest(out)
        cfg = validate_config(read_json(out/'config.json'))
        _verify_identity(out,cfg)
        checks = _audit_all(out,cfg,persist=False)
        complete = read_json(out/'status.json')['status']=='completed'
        if complete:
            _completion_checks(out,cfg,checks)
        checks['completed'] = complete
        checks['passed'] = checks['inputs']['passed'] and all(v['passed'] for k in ('accounts','risk') for v in checks[k].values())
        return checks


def export_report(run: Path, out: Path) -> dict:
    run = _run_path(run); out = Path(out).resolve()
    with _exclusive(run):
        manifest(run)
        _require(read_json(run/'status.json')['status']=='completed', 'only completed runs can be reexported')
        _verify_identity(run,validate_config(read_json(run/'config.json')))
        _require(not out.exists() and not out.is_relative_to(run) and not run.is_relative_to(out), 'report output must be a new separate directory')
        # The source lock cannot serialize exports from different source runs.
        # Atomic mkdir claims the normalized destination before rendering. Keep
        # the claim even on failure (including zero outputs); never reuse it.
        out.mkdir(parents=True, exist_ok=False)
        return _atomic_report(run,out)


def _activate(phase):
    if _WORKER_LEASE is not None:
        from .supervisor import write
        write(_WORKER_LEASE[2]/'active.json', dict(phase=phase))


def _worker_stage(operation, out, arguments):
    """One leased worker operation. All source identity checks remain mandatory."""
    _require(_WORKER_LEASE is not None and out == _WORKER_LEASE[0], 'private stage requires controller lease')
    if operation == 'preflight':
        return _preflight(Path(arguments['config']), out,
            previous_run=Path(arguments['previous_run']) if arguments.get('previous_run') else None,
            reason=arguments.get('reason'))
    if operation == 'abort':
        _require((_WORKER_LEASE[2]/'active.json').is_file(), 'inactive run cannot be failed')
        if (out/'status.json').exists() and read_json(out/'status.json')['status'] in ('failed','completed'):
            return read_json(out/'status.json')
        return _fail(out, ResearchError(arguments['code'], arguments['error']), arguments['phase'])
    first = operation in ('prepare_generate','run_check')
    phase = 'prepare' if operation.startswith('prepare_') else 'run'
    if first:
        cfg, status = _checkpoint(out, {'preflight_passed','prepared'} if phase=='prepare' else {'prepared'})
        if phase == 'prepare' and status['status']=='prepared':
            return dict(reuse=True,status=status)
        _activate(phase)
    else:
        manifest(out)
        previous = {'prepare_audit':'prepare_generate','run_generate':'run_check','run_audit':'run_generate'}[operation]
        _require(read_json(out/'phase-checkpoint.json')['operation']==previous, 'invalid private phase sequence')
        status = read_json(out/'status.json')
        _require(status['status'] == ('preflight_passed' if phase=='prepare' else 'running'), 'invalid phase state')
        cfg = validate_config(read_json(out/'config.json'))
    try:
        _verify_identity(out,cfg)
        if first:
            protected = _protect_stage(out,phase)
            _resource_gate(out,cfg,read_json(out/'source_manifest.json'),phase)
        else:
            protected = read_json(out/f'protected-{phase}.json')
            _check_protected(protected)
            _worker_memory_gate(out,operation,phase)
        if operation=='prepare_generate':
            _generate_shared(out,cfg)
        elif operation in ('prepare_audit','run_check'):
            # The run gate has just added protected-run/resources-run. Bind
            # those control records before the strict independent manifest
            # check, exactly as at every other worker/audit boundary.
            if operation=='run_check':
                _snapshot(out,pending=True)
            checked = audit_inputs(out)
            _require(checked['passed'] and checked.get('evidence_kind')=='bound_research', f'input audit failed: {checked}')
            if operation=='prepare_audit':
                _atomic_json(out/'audits/inputs.json',checked)
                _verify_identity(out,cfg); _check_protected(protected)
                result = _status(out,'prepared'); _save_checkpoint(out,'prepared')
                return result
            _status(out,'running')
        elif operation=='run_generate':
            _generate_accounts(out,cfg)
        elif operation=='run_audit':
            checks = _audit_all(out,cfg,persist=True)
            failures = read_json(out/'account-failures.json')
            if failures:
                _diagnostic_checks(out,checks)
                report = _atomic_report(out,out)
                _require(set(report['outputs'])==REPORT_FILES and not set(failures)&set(report['complete_accounts']), 'failed accounts cannot be report-complete')
                _verify_identity(out,cfg); _check_protected(protected)
            _require(not failures, f'account execution failed: {failures}')
            _completion_checks(out,cfg,checks)
            _status(out,'audited')
            report = _atomic_report(out,out)
            _require(set(report['outputs'])==REPORT_FILES and set(report['complete_accounts'])==set(ARMS), 'report incomplete')
            _verify_identity(out,cfg); _check_protected(protected)
            return _seal_completed(out,report)
        _verify_identity(out,cfg); _check_protected(protected)
        _atomic_json(out/'phase-checkpoint.json',dict(operation=operation))
        _snapshot(out,pending=True)
        return dict(operation=operation,status='worker_completed')
    except BaseException as error:
        _fail(out,error,phase)
        raise


def preflight(config, out, *, previous_run=None, reason=None):
    from .supervisor import preflight as launch
    return launch(config,out,previous_run=previous_run,reason=reason)


def prepare(out):
    from .supervisor import prepare as launch
    return launch(out)


def run_matrix(out):
    from .supervisor import run_matrix as launch
    return launch(out)
