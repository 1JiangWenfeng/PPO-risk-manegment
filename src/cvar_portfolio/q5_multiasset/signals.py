"""Frozen Q5 alpha and EMA, with risk eligibility applied only afterwards.

The verified reference is supplied by ``sources.load_reference``. No model is
trained here. Inference uses original eligibility and quotes, never risk masks.
"""
import json
from pathlib import Path

import numpy as np

from cvar_portfolio.etf.artifacts import sha256
from .contracts import ResearchError, SignalPanel


def _rows(rows, length):
    rows = np.asarray(rows)
    if (rows.ndim != 1 or not len(rows) or not np.issubdtype(rows.dtype, np.integer)
            or rows[0] < 0 or np.any(rows[1:] <= rows[:-1])
            or (length is not None and rows[-1] >= length)):
        raise ResearchError('SCORE_ROWS', 'nonempty increasing integer observation rows required')
    return rows


def _scores(scores, rows):
    values = np.asarray(scores, dtype=float)
    if (values.ndim != 2 or values.shape[0] != len(rows) or not values.shape[1]
            or np.isinf(values).any()):
        raise ResearchError('MODEL_SCORES', 'scores must be row by stock; infinity is invalid')
    return values


def _dates(dates):
    dates = np.asarray(dates)
    if (dates.ndim != 1 or not len(dates) or not np.issubdtype(dates.dtype, np.integer)
            or np.any(dates[1:] <= dates[:-1])):
        raise ResearchError('SCORE_DATES', 'full increasing integer observation date axis required')
    # SignalPanel validates actual YYYYMMDD values too; inference must reject
    # malformed bindings before invoking an expensive external model.
    from datetime import datetime
    try:
        for day in dates:
            datetime.strptime(str(int(day)), '%Y%m%d')
    except ValueError as error:
        raise ResearchError('SCORE_DATES', 'invalid YYYYMMDD observation date') from error
    return dates


def ema_panel(scores: np.ndarray, session_rows: np.ndarray, span: int = 15) -> np.ndarray:
    """Match original Q5 EMA, including invalid-score and observation-gap resets."""
    rows = _rows(session_rows, None)
    values = _scores(scores, rows)
    if type(span) is not int or span < 1:
        raise ResearchError('SCORE_SPAN', 'span must be a positive integer')
    state = np.full(values.shape[1], np.nan)
    out = np.full(values.shape, np.nan)
    alpha = 2. / (span + 1)
    for i, row in enumerate(values):
        if i == 0 or rows[i] != rows[i-1] + 1:
            state.fill(np.nan)
        valid = np.isfinite(row)
        old = state[valid]
        state[valid] = np.where(np.isfinite(old), alpha*row[valid] + (1.-alpha)*old, row[valid])
        state[~valid] = np.nan
        out[i] = state
    out.setflags(write=False)
    return out


def infer_scores(reference, inputs: dict, rows: np.ndarray, scratch: Path) -> np.ndarray:
    """Infer requested *actual signal rows* and retain all original model outputs.

    ``inputs`` is T02's original-alpha input dict. Bundle root is derived from
    the verified reference.predict.__file__, not a second unverified path.
    ``scratch/frozen_alpha`` is exclusive and external to the bundle; no cache
    is silently reused. Model arrays remain float32. The blend follows original
    __main__.py: promote each output to float64, multiply then sum in strategy
    JSON insertion order. The returned persisted blend is a read-only memmap.
    """
    dates = _dates(inputs['dates'])
    rows = _rows(rows, len(dates))
    root = Path(reference.predict.__file__).resolve().parent.parent
    scratch = Path(scratch).resolve()
    if scratch.is_relative_to(root) or root.is_relative_to(scratch):
        raise ResearchError('SCORE_CACHE_PATH', 'score scratch must be separate from the external bundle')
    selection = json.loads((root / 'configs/strategy.json').read_text(encoding='utf-8'))
    if selection.get('weights') != {'LightGBM': .375, 'XGBoost': .375, 'MLP': .25}:
        raise ResearchError('REFERENCE_PROTOCOL', 'frozen model weights changed')
    original_eligible = np.asarray(inputs['eligible'])
    codes = tuple(inputs['codes'])
    if (original_eligible.dtype != np.bool_ or original_eligible.shape != (len(dates), len(codes))
            or not codes or any(not isinstance(c, str) or not c for c in codes)
            or tuple(sorted(set(codes))) != codes
            or np.asarray(inputs['benchmark']).shape != (len(dates),)):
        raise ResearchError('MODEL_INPUTS', 'original model axes are inconsistent')
    if not np.isfinite(np.asarray(inputs['benchmark'])[rows]).all():
        raise ResearchError('MODEL_INPUTS', 'benchmark missing on actual signal dates')
    if (not isinstance(inputs['first'], (int, np.integer)) or inputs['first'] < 0
            or rows[0] < inputs['first']):
        raise ResearchError('MODEL_INPUTS', 'requested score rows precede original model warmup')
    cache = scratch / 'frozen_alpha'
    try:
        cache.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ResearchError('SCORE_CACHE_EXISTS', f'score cache already exists: {cache}') from error
    # Synthetic references keep the compact original API as a numerical
    # oracle; verified real bundles expose the frozen factor engine.
    if hasattr(reference.predict, 'Factor91Extra') and hasattr(reference.predict, 'f45'):
        from .streaming_inference import stream_model_scores
        raw = stream_model_scores(reference, root, selection, inputs['quote'], inputs['eligible'],
                                  inputs['benchmark'], dates, rows, inputs['first'], cache)
    else:
        raw = reference.predict.model_scores(root, selection, inputs['quote'], inputs['eligible'],
                                             inputs['benchmark'], dates, rows, inputs['first'], cache)
    if not isinstance(raw, dict) or set(raw) != set(selection['weights']):
        raise ResearchError('MODEL_SCORES', 'three original model outputs required')
    for name in selection['weights']:
        values = np.asarray(raw[name])
        if (values.dtype != np.float32 or values.shape != (len(rows), len(codes)) or np.isinf(values).any()
                or not np.array_equal(np.isfinite(values), original_eligible[rows])):
            raise ResearchError('MODEL_SCORES', f'{name}: output dtype, shape or finite mask changed')
        target = cache/f'{name}.npy'
        if not target.exists():
            np.save(target, values, allow_pickle=False)
    fused = np.lib.format.open_memmap(cache/'raw_score.npy', mode='w+', dtype=np.float64,
                                     shape=(len(rows), len(codes)))
    for start in range(0, len(rows), 32):
        fused[start:start+32] = sum(weight * raw[name][start:start+32].astype(np.float64)
                                   for name, weight in selection['weights'].items())
    fused.flush(); fused._mmap.close()
    np.save(cache / 'rows.npy', rows, allow_pickle=False)
    np.save(cache / 'dates.npy', dates[rows], allow_pickle=False)
    np.save(cache / 'codes.npy', np.asarray(codes, dtype=str), allow_pickle=False)
    manifest = {'schema_version': '1.0', 'date_binding': 'dates[rows]; no days-1 shift',
                'model_order': list(selection['weights']), 'weights': selection['weights'],
                'strategy_sha256': sha256(root / 'configs/strategy.json'),
                'blend': 'sum(weight * raw[name].astype(np.float64) in strategy order)',
                'files': {p.relative_to(cache).as_posix(): sha256(p) for p in sorted(cache.rglob('*')) if p.is_file()}}
    (cache / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return np.load(cache / 'raw_score.npy', mmap_mode='r', allow_pickle=False)


def build_signals(reference, scores: np.ndarray, rows: np.ndarray, dates: np.ndarray,
                  codes: tuple[str, ...], eligible: np.ndarray, *,
                  membership_ready: np.ndarray | None = None,
                  scratch: Path | None = None) -> SignalPanel:
    """EMA over all score rows, then original Q5 with a risk-masked EMA/span=1.

    dates is the full T02 observation axis; scores/eligible/readiness are aligned
    to rows, and output dates are dates[rows]. Production callers MUST pass
    membership_ready: a contiguous warmup prefix followed by stock pool and
    both traded ETFs' complete-252-return readiness. Omission infers readiness
    from the first nonempty stock mask for synthetic equivalence only; it is
    not evidence of ETF readiness. Warmup rows retain scores/EMA but have NaN
    ranks and zero q5 (warmup_only = q5.sum(axis=1)==0), never portfolio targets.
    After member state starts, unavailable readiness or an empty pool fails.
    """
    dates = _dates(dates)
    rows = _rows(rows, len(dates))
    values = _scores(scores, rows)
    risk = np.asarray(eligible)
    if risk.dtype != np.bool_ or risk.shape != values.shape:
        raise ResearchError('SCORE_MASK', 'risk eligibility must be boolean with score shape')
    if len(codes) != values.shape[1]:
        raise ResearchError('SCORE_CODES', 'code axis differs from scores')
    folder = None
    if scratch is not None:
        from .streaming_storage import readonly_mapping, save_array
        folder = Path(scratch)
        folder.mkdir(parents=True, exist_ok=False)
    ema = ema_panel(values, rows, span=15)
    if folder is not None:
        ema = save_array(folder/'ema.npy', ema)
    valid = risk & np.isfinite(ema)
    ready = risk.any(axis=1) if membership_ready is None else np.asarray(membership_ready)
    if ready.dtype != np.bool_ or ready.shape != (len(rows),):
        raise ResearchError('SCORE_READY', 'membership readiness must be row boolean vector')
    ranks, q5 = ((np.full(values.shape, np.nan), np.zeros(values.shape))
                 if folder is None else (None, None))
    starts = np.flatnonzero(ready)
    if len(starts):
        start = starts[0]
        if not ready[start:].all() or not valid[start:].any(axis=1).all():
            raise ResearchError('EMPTY_POOL', 'member date has no finite risk-eligible pool or ETF readiness')
        masked = np.where(valid[start:], ema[start:], np.nan)
        if folder is None:
            ranks[start:], q5[start:] = reference.model.q5_panel(masked, rows[start:], span=1, buffer=2.25)
        else:
            active_ranks, active_q5 = reference.model.q5_panel(masked, rows[start:], span=1, buffer=2.25)
            del masked
            ranks = _signal_output(folder/'ranks.npy', values.shape, start, np.nan, active_ranks)
            del active_ranks
            q5 = _signal_output(folder/'q5.npy', values.shape, start, 0., active_q5)
            del active_q5
        if (not np.allclose(q5[start:].sum(axis=1), 1., rtol=0., atol=1e-10)
                or np.any((q5 > 0) & ~valid)):
            raise ResearchError('Q5_WEIGHTS', 'Q5 must sum to one and own only risk-eligible stocks')
    elif folder is not None:
        ranks = _signal_output(folder/'ranks.npy', values.shape, len(rows), np.nan, None)
        q5 = _signal_output(folder/'q5.npy', values.shape, len(rows), 0., None)
    if folder is not None:
        if not readonly_mapping(values):
            values = save_array(folder/'raw_scores.npy', values)
        risk = save_array(folder/'risk.npy', risk)
    return SignalPanel(dates[rows], codes, values, ema, risk, ranks, q5)


def _signal_output(path, shape, start, fill, active):
    """Copy original Q5 results without a second full in-memory destination."""
    mapped=np.lib.format.open_memmap(path,mode='w+',dtype=float,shape=shape)
    for row in range(0,start,32):
        mapped[row:min(row+32,start)]=fill
    if active is not None:
        for row in range(0,len(active),32):
            mapped[start+row:start+row+32]=active[row:row+32]
    mapped.flush();mapped._mmap.close()
    return np.load(path,mmap_mode='r',allow_pickle=False)
