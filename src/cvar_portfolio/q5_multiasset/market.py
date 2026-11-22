"""Read-only Q5 market adaptation and independent endpoint risk histories.

No models are fitted or scored here. ``metadata['calendar_audit']`` is the
payload T10 persists as inputs/calendar_audit.json. Metadata also carries
columnar quote evidence, missing-reason codes and source/price descriptors for
T10's prices and quote_status tables; no implicit output directory is used.
"""
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import polars as pl

from .contracts import MarketPanel, ResearchError, RiskWindow, validate_config
from .sources import _verify_file, bind_derived_dependencies, load_reference
from .streaming_storage import readonly_mapping, save_array


_FIELDS = ('open', 'high', 'low', 'close', 'volume', 'amt', 'vwap', 'turn', 'pct_chg')
_ETFS = ('510300.SH', '511010.SH', '518880.SH')
_INDEX = 'CBA00621'


def end_returns(prices: np.ndarray) -> np.ndarray:
    """Return t-1 -> t on row t; missing/invalid endpoints remain NaN."""
    p = np.asarray(prices, dtype=float)
    if p.ndim != 2:
        raise ValueError('prices must be date by asset')
    out = np.full(p.shape, np.nan)
    good = np.isfinite(p[1:]) & np.isfinite(p[:-1]) & (p[1:] > 0) & (p[:-1] > 0)
    with np.errstate(over='ignore', invalid='ignore'):
        np.divide(p[1:], p[:-1], out=out[1:], where=good)
        out[1:][good] -= 1.
    out[~np.isfinite(out)] = np.nan
    return out


def history_mask(returns: np.ndarray, window: int = 252) -> np.ndarray:
    """Require every observation in the contiguous window, including zeros."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or type(window) is not int or window < 1:
        raise ValueError('returns must be date by asset; window must be positive integer')
    valid = np.isfinite(r)
    cs = np.vstack([np.zeros((1, valid.shape[1]), dtype=np.int64),
                    np.cumsum(valid, axis=0, dtype=np.int64)])
    out = np.zeros_like(valid)
    if len(valid) >= window:
        out[window-1:] = cs[window:] - cs[:-window] == window
    return out


def window_at(panel: MarketPanel, day: int, codes: tuple[str, ...],
              probabilities: np.ndarray) -> RiskWindow:
    """Request all assets, including old holdings; missing history fails closed."""
    if not isinstance(day, (int, np.integer)) or day < 252 or day >= len(panel.dates):
        raise ResearchError('RISK_HISTORY', '252 returns require 253 consecutive observed prices')
    codes = tuple(codes)
    if not codes or len(set(codes)) != len(codes):
        raise ResearchError('RISK_CODES', 'requested codes must be unique and nonempty')
    unknown = set(codes) - set(panel.codes)
    if unknown:
        raise ResearchError('RISK_CODES', f'unknown requested assets: {sorted(unknown)}')
    columns = [panel.codes.index(c) for c in codes]
    r = end_returns(panel.prices[day-252:day+1, columns])[1:]
    missing = [c for c, valid in zip(codes, np.isfinite(r).all(axis=0)) if not valid]
    if missing:
        raise ResearchError('RISK_HISTORY', f'incomplete risk history (including requested holdings): {missing}')
    return RiskWindow(panel.dates[day-252:day], panel.dates[day-251:day+1], codes, r, probabilities)


def _dates(values, name):
    """Strict table axis: never silently sort, deduplicate or inner join."""
    try:
        strings = pd.Series(values).astype(str).str.replace('-', '', regex=False)
        parsed = pd.to_datetime(strings, format='%Y%m%d', errors='raise')
        dates = parsed.dt.strftime('%Y%m%d').astype(np.int64).to_numpy()
    except (ValueError, TypeError) as error:
        raise ResearchError('MARKET_DATES', f'{name}: invalid dates') from error
    if not len(dates) or not np.all(np.diff(dates) > 0):
        raise ResearchError('MARKET_DATES', f'{name}: dates must increase strictly without duplicates')
    return dates


def _readonly(a):
    if readonly_mapping(a):
        return a
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _bound(cfg, bindings, name):
    try:
        entry = bindings['sources'][name]
        expected = cfg['sources'][name]['sha256']
        if entry['sha256'] != expected:
            raise ResearchError('SOURCE_HASH', f'{name}: binding hash differs from approved config')
        return Path(_verify_file(Path(entry['path']), expected)['path'])
    except KeyError as error:
        raise ResearchError('SOURCE_BINDING', f'missing bound source: {name}') from error


def _stock_scan(path, end):
    # Do not call predict.market: it derives axes before the configured cap.
    if path.suffix.lower() == '.parquet':
        scan = pl.scan_parquet(path)
    elif path.suffix.lower() == '.csv':
        schema = {'ts_code': pl.String, 'trade_date': pl.String,
                  **dict.fromkeys(_FIELDS, pl.Float64)}
        scan = pl.scan_csv(path, schema_overrides=schema)
    else:
        raise ResearchError('MARKET_SOURCE', 'stock source must be CSV or Parquet')
    return (scan.with_columns(pl.col('trade_date').cast(pl.Int64), pl.col('ts_code').cast(pl.String))
            .filter(pl.col('trade_date') <= end))


def _stock_flags(quote):
    close, high, low, volume, amount, change = (quote[k] for k in
                                              ('close', 'high', 'low', 'volume', 'amt', 'pct_chg'))
    valid = np.ones(close.shape, dtype=bool)
    for field in ('open', 'high', 'low', 'close', 'volume', 'amt'):
        valid &= np.isfinite(quote[field]) & (quote[field] > 0)
    valid &= (close >= low * (1. - 1e-4)) & (close <= high * (1. + 1e-4)) & (low <= high)
    previous = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    direction = np.where(np.isfinite(change), change, close - previous)
    one_price = np.isclose(low, high, rtol=1e-8, atol=1e-8)
    up = one_price & ((direction > 0) | ~np.isfinite(direction))
    down = one_price & ((direction < 0) | ~np.isfinite(direction))
    # Reason bits preserve simultaneous restrictions; these are unverified
    # research proxies, never certified exchange suspension/limit states.
    reason = (~valid).astype(np.uint8) | (up.astype(np.uint8) * 2) | (down.astype(np.uint8) * 4)
    return valid & ~up, valid & ~down, reason, direction


def _etf_inputs(paths, dates, cfg, bindings):
    expected = bind_derived_dependencies(bindings['sources'])
    if bindings.get('derived_dependencies') != expected:
        raise ResearchError('SOURCE_BINDING', 'ETF derived dependency binding changed or missing')
    entry = expected['etf_manifest/unified_panel.parquet']
    child, digest = Path(entry['path']), entry['sha256']
    end = int(cfg['end'].replace('-', ''))
    start = int(cfg['etf_history_start'].replace('-', ''))
    calendar = pd.read_csv(paths['etf_calendar'])
    calendar_dates = _dates(calendar['date'], 'ETF calendar')
    calendar_dates = calendar_dates[(calendar_dates >= start) & (calendar_dates <= end)]
    expected = dates[dates >= start]
    if not len(calendar_dates) or not np.array_equal(calendar_dates, expected):
        raise ResearchError('CALENDAR_MISMATCH', 'ETF and stock observations differ; no calendar inner join permitted')
    price_table = pd.read_csv(paths['etf_prices'], float_precision='round_trip')
    price_dates = _dates(price_table['date'], 'ETF unit prices')
    keep = (price_dates >= start) & (price_dates <= end)
    if not np.array_equal(price_dates[keep], calendar_dates):
        raise ResearchError('CALENDAR_MISMATCH', 'ETF unit price dates differ from bound calendar')
    levels = price_table.loc[keep, list(_ETFS)].to_numpy(dtype=float)
    if not np.isfinite(levels).all() or not (levels > 0).all():
        raise ResearchError('ETF_HISTORY', 'fixed ETFs require complete positive prices')
    evidence = pd.read_parquet(child)
    required = {'date', 'code', 'unit_price', 'volume_lots', 'amount_cny', 'tradable', 'available_at', 'price_basis'}
    if not required <= set(evidence.columns):
        raise ResearchError('ETF_STATUS', 'bound ETF evidence lacks required proxy fields')
    evidence = evidence.copy()
    evidence['date'] = pd.to_datetime(evidence['date'].astype(str), errors='raise').dt.strftime('%Y%m%d').astype(int)
    evidence = evidence[evidence.date.between(start, end) & evidence.code.isin(_ETFS)]
    if evidence.duplicated(['date', 'code']).any():
        raise ResearchError('ETF_STATUS', 'duplicate ETF date/code')
    index = pd.MultiIndex.from_product([calendar_dates, _ETFS], names=['date', 'code'])
    aligned = evidence.set_index(['date', 'code']).reindex(index)
    if aligned[list(required - {'date', 'code'})].isna().any().any():
        raise ResearchError('ETF_STATUS', 'fixed ETF evidence missing on calendar')
    if not np.array_equal(aligned.unit_price.to_numpy().reshape(levels.shape), levels):
        raise ResearchError('ETF_STATUS', 'ETF evidence unit prices differ from bound research prices')
    if not aligned.tradable.isin([True, False]).all():
        raise ResearchError('ETF_STATUS', 'invalid ETF tradable values')
    volume = aligned.volume_lots.to_numpy(dtype=float).reshape(levels.shape)
    amount = aligned.amount_cny.to_numpy(dtype=float).reshape(levels.shape)
    tradable = aligned.tradable.to_numpy(dtype=bool).reshape(levels.shape)
    flags = tradable & np.isfinite(volume) & (volume > 0) & np.isfinite(amount) & (amount > 0)
    return calendar_dates, levels, flags, {'source_sha256': digest,
        'volume_lots': _readonly(volume), 'amount_cny': _readonly(amount),
        'tradable': _readonly(tradable), 'available_at': tuple(aligned.available_at),
        'price_basis': tuple(aligned.price_basis)}


def _arrow_slabs(path, fields, end):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65536,
            columns=['trade_date', 'ts_code', *fields], use_threads=False):
        slab = pl.from_arrow(batch).with_columns(pl.col('trade_date').cast(pl.Int64),
                                                pl.col('ts_code').cast(pl.String))
        yield slab.filter(pl.col('trade_date') <= end)


def _mapped_quotes(scan, dates, codes, fields, folder, *, source_path=None):
    """Bounded source slabs; every original row and all stock columns retained."""
    folder.mkdir(parents=True, exist_ok=False)
    shape = len(dates), len(codes)
    for field in fields:
        a = np.lib.format.open_memmap(folder/(field+'.npy'), mode='w+', dtype=float, shape=shape)
        a[:] = np.nan
        a.flush(); a._mmap.close()
    seen = np.zeros(shape, dtype=bool)
    batches = (_arrow_slabs(source_path, fields, int(dates[-1])) if source_path is not None
               else scan.select('trade_date', 'ts_code', *fields).collect_batches(chunk_size=65536, engine='streaming'))
    for slab in batches:
        row = np.searchsorted(dates, slab['trade_date'].to_numpy())
        col = np.searchsorted(codes, slab['ts_code'].to_numpy())
        if np.unique(row*len(codes)+col).size != len(row) or seen[row,col].any():
            raise ResearchError('MARKET_DUPLICATE', 'duplicate stock date/code')
        seen[row,col] = True
        for field in fields:
            a = np.load(folder/(field+'.npy'), mmap_mode='r+')
            a[row, col] = slab[field].to_numpy()
            a._mmap.close()
    for field in fields:
        a = np.load(folder/(field+'.npy'), mmap_mode='r+')
        a.flush(); a._mmap.close()
    return {field: np.load(folder/(field+'.npy'), mmap_mode='r') for field in fields}


def _remap_quotes(quote):
    """Release resident file pages between stages; no ndarray view may escape."""
    for key, value in quote.items():
        path = value.filename
        value._mmap.close()
        quote[key] = np.load(path, mmap_mode='r', allow_pickle=False)


def _mapped_prepared(quote, dates, folder):
    """Original prepared_market arithmetic in date slabs, preserving raw quotes."""
    folder.mkdir(parents=True, exist_ok=False)
    first = max(0, int(np.searchsorted(dates, 20170101))-20)
    shape = quote['close'].shape
    eligible = np.lib.format.open_memmap(folder/'eligible.npy', mode='w+', dtype=bool, shape=shape)
    eligible[:] = True
    prepared = dict(quote)
    for field in ('open','high','low','close','volume','amt'):
        target = np.lib.format.open_memmap(folder/(field+'.npy'), mode='w+', dtype=float, shape=shape)
        for start in range(0, len(dates), 32):
            part = np.array(quote[field][start:start+32], copy=True)
            finite = np.isfinite(part)
            eligible[start:start+32] &= finite & (part > 0.)
            invalid = part <= 0. if field in ('open','high','low','close') else part < 0.
            part[invalid | ~finite] = np.nan
            target[start:start+32] = part
        target.flush(); target._mmap.close()
        path = quote[field].filename
        quote[field]._mmap.close()
        quote[field] = np.load(path, mmap_mode='r')
        prepared[field] = np.load(folder/(field+'.npy'), mmap_mode='r')
    eligible[:first] = False
    eligible.flush(); eligible._mmap.close()
    forward = np.lib.format.open_memmap(folder/'returns.npy', mode='w+', dtype=float, shape=shape)
    forward[:] = np.nan
    for start in range(first, len(dates)-1, 32):
        stop = min(start+32, len(dates)-1)
        forward[start:stop] = prepared['close'][start+1:stop+1]/prepared['close'][start:stop]-1.
    forward.flush(); forward._mmap.close()
    return prepared, np.load(folder/'eligible.npy', mmap_mode='r'), np.load(folder/'returns.npy', mmap_mode='r'), first


def load_market(cfg: dict, bindings: dict, *, scratch: Path | None = None) -> tuple[MarketPanel, dict]:
    """Load only bound sources, cap before axes, retain original HMM history.

    The second return contains original *start-aligned* HMM returns and Q5
    quotes, not the new risk returns. Arrays are read-only independent copies.
    CBA00621's buy/sell flags mean B0 research proxy availability only; its
    instrument descriptor forbids other arms and all real execution.
    """
    cfg = validate_config(cfg)
    paths = {name: _bound(cfg, bindings, name) for name in
             ('stocks', 'benchmark', 'etf_manifest', 'etf_prices', 'etf_calendar', 'treasury_levels')}
    predict = load_reference(Path(bindings['bundle']['path'])).predict
    scan = _stock_scan(paths['stocks'], int(cfg['end'].replace('-', '')))
    if scratch is not None and paths['stocks'].suffix.lower()=='.parquet':
        day_set, code_set = set(), set()
        for slab in _arrow_slabs(paths['stocks'], (), int(cfg['end'].replace('-', ''))):
            day_set.update(slab['trade_date'].to_list())
            code_set.update(slab['ts_code'].to_list())
        dates, codes = _dates(sorted(day_set), 'stock observations'), tuple(sorted(code_set))
    else:
        dates = scan.select(pl.col('trade_date').unique().sort()).collect(engine='streaming')['trade_date'].to_numpy()
        dates = _dates(dates, 'stock observations')
        codes = tuple(scan.select(pl.col('ts_code').unique().sort()).collect(engine='streaming')['ts_code'].to_list())
    if not codes or any(not isinstance(c, str) or not c for c in codes) or set(codes) & {*_ETFS, _INDEX}:
        raise ResearchError('MARKET_CODES', 'empty/invalid stock axis or collision with fixed instruments')
    if scratch is None:
        if scan.group_by('trade_date', 'ts_code').len().filter(pl.col('len') > 1).limit(1).collect().height:
            raise ResearchError('MARKET_DUPLICATE', 'duplicate stock date/code')
        quote = predict.load_quotes(scan, dates, np.asarray(codes), _FIELDS)
    else:
        scratch = Path(scratch).resolve()
        bundle = Path(bindings['bundle']['path']).resolve()
        if scratch.is_relative_to(bundle) or bundle.is_relative_to(scratch):
            raise ResearchError('MARKET_CACHE_PATH', 'market scratch must be separate from original bundle')
        if any(scratch.is_relative_to(p.parent.resolve()) for p in paths.values()):
            raise ResearchError('MARKET_CACHE_PATH', 'market scratch must not write into any source directory')
        scratch.mkdir(parents=True, exist_ok=False)
        quote = _mapped_quotes(scan, dates, np.asarray(codes), _FIELDS, scratch/'raw',
            source_path=paths['stocks'] if paths['stocks'].suffix.lower()=='.parquet' else None)
    stock_prices = quote['close'].copy()
    stock_prices[~np.isfinite(stock_prices) | (stock_prices <= 0)] = np.nan
    if scratch is None:
        buy, sell, reasons, direction = _stock_flags(quote)
    else:
        buy, sell = np.zeros(stock_prices.shape,bool), np.zeros(stock_prices.shape,bool)
        reasons, direction = np.zeros(stock_prices.shape,np.uint8), np.full(stock_prices.shape,np.nan)
        for start in range(0,len(dates),32):
            history = max(0,start-1)
            parts = _stock_flags({k:v[history:start+32] for k,v in quote.items()})
            for output,part in zip((buy,sell,reasons,direction),parts):
                output[start:start+32] = part[start-history:]
            del parts, part
            _remap_quotes(quote)
    if scratch is None:
        quote_evidence = {k: _readonly(quote[k]) for k in ('open', 'high', 'low', 'close', 'volume', 'amt', 'pct_chg')}
        eligible, forward, first = predict.prepared_market(quote, dates)
    else:
        _remap_quotes(quote)
        raw_quote = quote
        quote, eligible, forward, first = _mapped_prepared(raw_quote, dates, scratch/'prepared')
        quote_evidence = {k: raw_quote[k] for k in ('open', 'high', 'low', 'close', 'volume', 'amt', 'pct_chg')}
    benchmark = predict.benchmark_close(paths['benchmark'], dates)
    etf_dates, levels, etf_flags, etf_evidence = _etf_inputs(paths, dates, cfg, bindings)
    treasury = pd.read_csv(paths['treasury_levels'], float_precision='round_trip')
    treasury_dates = _dates(treasury.date, 'treasury proxy')
    original = pd.read_csv(Path(bindings['bundle']['path']) / 'treasury_levels.csv', float_precision='round_trip')
    original_dates = _dates(original.date, 'original treasury proxy')
    # Integrity of this original file was checked by load_reference's complete
    # bundle verification. Compare endpoints; never splice different bases.
    overlap = np.intersect1d(treasury_dates, original_dates)
    if not len(overlap) or not np.allclose(
            treasury.set_axis(treasury_dates).loc[overlap, 'close'],
            original.set_axis(original_dates).loc[overlap, 'close'], rtol=0., atol=1e-10):
        raise ResearchError('INDEX_HISTORY', 'CBA00621 original/extended close endpoints disagree')
    treasury = treasury.set_axis(treasury_dates).reindex(dates)
    index_levels = treasury.close.to_numpy(dtype=float)
    if not np.isfinite(index_levels).all() or not (index_levels > 0).all():
        raise ResearchError('INDEX_HISTORY', 'fixed CBA00621 proxy history missing/invalid')
    index_returns = end_returns(index_levels[:, None])[:, 0]
    reported = treasury['return'].to_numpy(dtype=float)
    if not np.isfinite(reported[1:]).all() or not np.allclose(index_returns[1:], reported[1:], rtol=1e-8, atol=1e-10):
        raise ResearchError('INDEX_HISTORY', 'CBA00621 supplied returns disagree with adjacent close endpoints')
    all_codes = tuple(sorted((*codes, *_ETFS, _INDEX)))
    shape = (len(dates), len(all_codes))
    prices, can_buy, can_sell = np.full(shape, np.nan), np.zeros(shape, bool), np.zeros(shape, bool)
    classes = tuple('calibration' if c == _ETFS[0] else 'gold' if c == _ETFS[2] else
                    'treasury' if c in (_ETFS[1], _INDEX) else 'stock' for c in all_codes)
    stock_cols = [all_codes.index(c) for c in codes]
    prices[:, stock_cols], can_buy[:, stock_cols], can_sell[:, stock_cols] = stock_prices, buy, sell
    rows = np.searchsorted(dates, etf_dates)
    for j, c in enumerate(_ETFS):
        col = all_codes.index(c)
        prices[rows, col], can_buy[rows, col], can_sell[rows, col] = levels[:, j], etf_flags[:, j], etf_flags[:, j]
    col = all_codes.index(_INDEX)
    prices[:, col], can_buy[:, col], can_sell[:, col] = index_levels, True, True
    risk_eligible = history_mask(end_returns(prices), cfg['risk_window'])
    reason_codes = np.where(~np.isfinite(prices), 1, np.where(risk_eligible, 0, 2)).astype(np.uint8)
    descriptors = {c: {'source_sha256': cfg['sources']['stocks']['sha256'],
                       'price_basis': 'original_close_unverified', 'unit': 'research_price_unit_unverified',
                       'instrument_kind': 'stock', 'real_tradeable': False} for c in codes}
    for c in _ETFS:
        descriptors[c] = {'source_sha256': cfg['sources']['etf_prices']['sha256'],
                          'price_basis': 'bound_unit_price_unverified', 'unit': 'normalized_research_unit',
                          'instrument_kind': 'etf', 'real_tradeable': False,
                          'permitted_arms': [] if c == _ETFS[0] else ['T', 'G', 'B1', 'R0', 'R1', 'R2']}
    descriptors[_INDEX] = {'source_sha256': cfg['sources']['treasury_levels']['sha256'],
                           'price_basis': 'CBA00621_index_close', 'unit': 'index_points',
                           'instrument_kind': 'index_proxy', 'permitted_arms': ['B0'], 'real_tradeable': False}
    audit = {'schema_version': '1.0', 'matched': True, 'calendar_basis': 'bound_etf_observed_calendar_unverified',
             'stock_history_start': int(dates[0]), 'end': int(dates[-1]),
             'etf_start': int(etf_dates[0]), 'etf_observations': len(etf_dates),
             'stock_observations': len(dates), 'deleted_observations': 0,
             'treasury_original_overlap_points': len(overlap)}
    metadata = {'schema_version': '1.0', 'calendar_audit': audit, 'instruments': descriptors,
                'available_time': cfg['available_time'], 'availability_verified': False,
                'live_execution': False, 'risk_eligible': risk_eligible,
                'exclusion_reason': reason_codes,
                'exclusion_reason_labels': {0: 'complete_history', 1: 'missing_current_price', 2: 'incomplete_contiguous_history'},
                'stock_quote_status': {'codes': codes, 'reason': reasons, 'direction': direction,
                    'reason_bits': {1: 'invalid_ohlc_or_volume_amount', 2: 'one_price_up_or_unknown', 4: 'one_price_down_or_unknown'},
                    'verified': False, **quote_evidence},
                'etf_quote_status': {'codes': _ETFS, 'dates': etf_dates, 'verified': False, **etf_evidence}}
    if scratch is not None:
        # Map each independent output before contract construction; metadata
        # dictionaries still copy defensively, while immutable files are shared.
        prices = save_array(scratch/'prices.npy', prices)
        can_buy = save_array(scratch/'can_buy.npy', can_buy)
        can_sell = save_array(scratch/'can_sell.npy', can_sell)
        for name in ('risk_eligible', 'exclusion_reason'):
            metadata[name] = save_array(scratch/(name+'.npy'), metadata[name])
        for name in ('reason', 'direction'):
            metadata['stock_quote_status'][name] = save_array(scratch/(name+'.npy'), metadata['stock_quote_status'][name])
    panel = MarketPanel(dates, all_codes, classes, prices, can_buy, can_sell, metadata)
    # T01 deep-copies metadata; mark its evidence arrays read-only afterwards.
    def freeze_arrays(value):
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
        elif isinstance(value, dict):
            for item in value.values():
                freeze_arrays(item)
    freeze_arrays(panel.metadata)
    inputs = {'quote': MappingProxyType({k: _readonly(v) for k, v in quote.items()}),
              'eligible': _readonly(eligible), 'returns': _readonly(forward),
              'dates': _readonly(dates), 'codes': codes, 'benchmark': _readonly(benchmark),
              'first': int(first), 'returns_alignment': 'start', 'calendar_audit': audit}
    return panel, inputs
