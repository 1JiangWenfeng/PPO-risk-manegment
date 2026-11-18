"""Fit-only ETF feature preprocessing, frozen for subsequent scoring."""
import hashlib
import json

import numpy as np
import polars as pl

from .contracts import InvalidData


def _values(frame, names):
    try:
        return np.column_stack([frame[n].cast(pl.Float64).to_numpy() for n in names])
    except (KeyError, TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        raise InvalidData('missing or nonnumeric features') from exc


def _check_rows(values, names):
    if len(names) == 24 and np.any(np.isfinite(values).sum(axis=1) < 22):
        raise InvalidData('fewer than 22 valid features before imputation')


def fit_processor(frame: pl.DataFrame, feature_names: tuple[str, ...], bounded: tuple[str, ...]) -> dict:
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names) or '__meta__' in names or not set(bounded) <= set(names):
        raise InvalidData('invalid feature names or bounded features')
    values = _values(frame, names)
    _check_rows(values, names)
    keys = [n for n in ('signal_date', 'ts_code') if n in frame.columns]
    if len(keys) == 1:
        raise InvalidData('fit keys must include both signal_date and ts_code')
    rows = sorted((tuple(str(v) for v in row) for row in frame.select(keys).iter_rows())) if keys else []
    digest = hashlib.sha256(json.dumps({'keys': keys, 'rows': rows, 'count': frame.height}, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    result = {'__meta__': {'feature_names': names, 'bounded': tuple(bounded), 'fit_key_hash': digest}}
    for i, name in enumerate(names):
        valid = values[:, i][np.isfinite(values[:, i])]
        if not len(valid):
            raise InvalidData(f'no valid training values for {name}')
        q01, q25, median, q75, q99 = (float(x) for x in np.quantile(valid, [.01, .25, .5, .75, .99], method='linear'))
        scale = q75 - q25
        reason = 'iqr'
        if scale == 0:
            scale = float(np.max(valid) - np.min(valid))
            reason = 'range'
        if scale == 0:
            scale, reason = 1.0, 'constant'
        result[name] = {'lower': q01, 'q25': q25, 'median': median, 'q75': q75, 'upper': q99, 'scale': scale, 'scale_reason': reason}
    return result


def transform(frame: pl.DataFrame, processor: dict) -> pl.DataFrame:
    names = tuple(processor['__meta__']['feature_names'])
    bounded = set(processor['__meta__']['bounded'])
    values = _values(frame, names)
    _check_rows(values, names)
    masks = ~np.isfinite(values)
    cols = []
    for i, name in enumerate(names):
        params = processor[name]
        x = np.where(masks[:, i], params['median'], values[:, i])
        if name not in bounded:
            x = (np.clip(x, params['lower'], params['upper']) - params['median']) / params['scale']
        cols.append(pl.Series(name, x))
    cols.extend(pl.Series('missing_' + name, masks[:, i].astype(np.uint8)) for i, name in enumerate(names))
    reserved = set(names) | {'missing_' + n for n in names}
    extra = [c for c in frame.columns if c not in reserved]
    return frame.select(extra).hstack(cols) if extra else pl.DataFrame(cols)

