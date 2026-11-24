"""Isolated ETF learners. Callers own evidence admission and resource monitoring.

`synthetic` only permits tiny test sizes; it does not certify data provenance.
Inputs must already be transformed by a fit-only frozen processor.
"""
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from .ranking import day_weights, mean_rank_ic, relevance5


def _finite(y):
    values = np.asarray(y, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('expected nonempty finite returns')
    return values


def huber_delta(y: np.ndarray) -> float:
    values = _finite(y)
    return max(.0001, float(1.345 * 1.4826 * np.median(np.abs(values - np.median(values)))))


def huber_loss(residual: np.ndarray, delta: float) -> np.ndarray:
    values = _finite(residual)
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError('Huber delta must be finite and positive')
    absolute = np.abs(values)
    return np.where(absolute <= delta, .5 * values ** 2, delta * (absolute - .5 * delta))


def _prepare(frame, names):
    needed = {'signal_date', 'ts_code', 'return_5d', *names}
    if not needed <= set(frame.columns) or frame.is_empty():
        raise ValueError('missing model inputs or empty frame')
    keys = frame.select('signal_date', 'ts_code')
    if any(keys.null_count().row(0)) or keys.n_unique() != frame.height:
        raise ValueError('null or duplicated date/code keys')
    if not keys.equals(keys.sort(['signal_date', 'ts_code'])):
        raise ValueError('model inputs must be sorted by date/code')
    if frame.select('return_5d').null_count().item():
        raise ValueError('null labels')
    y = _finite(frame['return_5d'].to_numpy())
    x = frame.select(names).to_numpy().astype(float)
    if not np.isfinite(x).all():
        raise ValueError('features must be transformed and finite')
    dates = frame['signal_date'].to_numpy()
    keep = np.ones(len(y), dtype=bool)
    excluded = []
    for day in np.unique(dates):
        mask = dates == day
        if mask.sum() < 2 or np.ptp(y[mask]) == 0:
            keep[mask] = False
            excluded.append(str(day))
    if not keep.any():
        raise ValueError('no nonconstant-label dates')
    return x[keep], y[keep], dates[keep], excluded, int((~keep).sum())


def _parameters(params, objective, delta):
    supplied = dict(params)
    synthetic = supplied.pop('synthetic', False)
    if not isinstance(synthetic, bool):
        raise ValueError('synthetic must be an explicit boolean test-size marker')
    rounds = supplied.pop('max_rounds', 500)
    patience = supplied.pop('earlystop_rounds', 50)
    if not isinstance(rounds, int) or not isinstance(patience, int) or min(rounds, patience) < 1:
        raise ValueError('invalid training rounds')
    if not synthetic and (rounds != 500 or patience != 50):
        raise ValueError('production rounds are fixed at 500/50')
    fixed = dict(seed=7, data_random_seed=7, feature_fraction_seed=7, bagging_seed=7,
                 drop_seed=7, extra_seed=7, objective_seed=7, num_threads=4,
                 deterministic=True, force_col_wise=True, device_type='cpu', metric='None',
                 objective={'huber':'huber', 'mse':'regression', 'lambdarank':'lambdarank'}[objective])
    if objective == 'huber':
        fixed['alpha'] = delta
    if objective == 'lambdarank':
        fixed.update(label_gain=[0, 1, 2, 3, 4], lambdarank_truncation_level=10,
                     sigmoid=1., lambdarank_norm=True)
    defaults = dict(num_leaves=15, max_depth=4, learning_rate=.03, min_data_in_leaf=100,
                    feature_fraction=1., bagging_fraction=1., lambda_l1=0., lambda_l2=1., verbosity=-1)
    for key, value in supplied.items():
        if key in fixed:
            if value != fixed[key]:
                raise ValueError(f'cannot override {key}')
        elif key in defaults:
            if not synthetic and key != 'verbosity' and value != defaults[key]:
                raise ValueError(f'production tree parameter is fixed: {key}')
            defaults[key] = value
        else:
            raise ValueError(f'unsupported or aliased parameter: {key}')
    return dict(defaults, **fixed), rounds, patience, synthetic


def fit_model(train: pl.DataFrame, valid: pl.DataFrame, feature_names: tuple[str, ...],
              objective: str, params: dict, delta: float | None = None) -> lgb.Booster:
    """Fit the locked ETF learner with its original production input width."""
    return fit_ranker(train, valid, feature_names, objective, params, delta,
                      required_dimensions=48)


def fit_ranker(train: pl.DataFrame, valid: pl.DataFrame, feature_names: tuple[str, ...],
               objective: str, params: dict, delta: float | None = None,
               *, required_dimensions: int) -> lgb.Booster:
    """Fit a specified factor schema using the common supervised ranker."""
    if objective not in ('huber', 'mse', 'lambdarank'):
        raise ValueError('objective must be huber/mse/lambdarank')
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names) or set(names) & {'signal_date','ts_code','return_5d','y_ret_1d','entry_date','exit_date'}:
        raise ValueError('invalid or leaking input columns')
    x_train, y_train, dates_train, excluded_train, removed_train = _prepare(train, names)
    x_valid, y_valid, dates_valid, excluded_valid, removed_valid = _prepare(valid, names)
    if set(train.select('signal_date','ts_code').iter_rows()) & set(valid.select('signal_date','ts_code').iter_rows()):
        raise ValueError('train/validation keys overlap')
    expected_delta = huber_delta(y_train) if objective == 'huber' else None
    if delta is not None and (objective != 'huber' or not np.isfinite(delta) or delta != expected_delta):
        raise ValueError('delta must be derived solely from retained training labels')
    native, rounds, patience, synthetic = _parameters(params, objective, expected_delta)
    if not synthetic and len(names) != required_dimensions:
        raise ValueError(f'production learner requires {required_dimensions} transformed input columns')
    if objective == 'huber' and lgb.__version__ != '4.7.0':
        raise ValueError('native absolute HubER alpha behavior verified only for LightGBM 4.7.0')
    train_group = valid_group = None
    train_target, valid_target = y_train, y_valid
    if objective == 'lambdarank':
        _, train_group = np.unique(dates_train, return_counts=True)
        _, valid_group = np.unique(dates_valid, return_counts=True)
        train_target = np.concatenate([relevance5(y_train[dates_train == day]) for day in np.unique(dates_train)])
        valid_target = np.concatenate([relevance5(y_valid[dates_valid == day]) for day in np.unique(dates_valid)])
        if sum(train_group) != len(y_train) or sum(valid_group) != len(y_valid):
            raise ValueError('query sizes do not match rows')
    weights = day_weights(dates_train)
    train_set = lgb.Dataset(x_train, label=train_target, weight=weights,
                           group=train_group, feature_name=list(names))
    valid_set = lgb.Dataset(x_valid, label=valid_target, group=valid_group,
                           feature_name=list(names), reference=train_set)

    def feval(pred, dataset):
        value, _ = mean_rank_ic(pred, y_valid, dates_valid)
        return 'day_rank_ic', value, True

    booster = lgb.train(native, train_set, num_boost_round=rounds, valid_sets=[valid_set],
                        feval=feval, callbacks=[lgb.early_stopping(patience, first_metric_only=True,
                                                                min_delta=0., verbose=False)])
    best = booster.best_iteration
    fallback = False
    if not best:
        best = booster.current_iteration()
        if best < 1:
            raise ValueError('no successfully fitted iteration')
        fallback = True
        booster.best_iteration = best
    _, diag = mean_rank_ic(booster.predict(x_valid, num_iteration=best), y_valid, dates_valid)
    booster.etf_metadata = dict(schema_version=1, objective=objective, params=native,
                                best_iteration=best, best_iteration_fallback=fallback,
                                feature_names=list(names), lightgbm_version=lgb.__version__,
                                delta=expected_delta, max_rounds=rounds, earlystop_rounds=patience,
                                synthetic_size_marker=synthetic, train_rows=len(y_train), valid_rows=len(y_valid),
                                filtered_train_days=excluded_train, filtered_valid_days=excluded_valid,
                                filtered_train_rows=removed_train, filtered_valid_rows=removed_valid,
                                train_group=train_group.tolist() if train_group is not None else None,
                                valid_group=valid_group.tolist() if valid_group is not None else None,
                                train_weight_mean=float(weights.mean()),
                                weighting='M/(D*N_d); LambdaRank also uses internal query normalization' if objective == 'lambdarank' else 'M/(D*N_d)',
                                stopping_metric='day_rank_ic', validation_rank_ic=diag)
    return booster


def predict_model(booster: lgb.Booster, X: np.ndarray) -> np.ndarray:
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or values.shape[1] != booster.num_feature() or not np.isfinite(values).all():
        raise ValueError('invalid prediction features')
    best = booster.best_iteration
    if not best:
        best = booster.current_iteration()
    if not best or best < 1:
        raise ValueError('cannot predict with an unfitted model')
    return booster.predict(values, num_iteration=best)


def save_model(booster: lgb.Booster, path) -> None:
    """Persist the selected trees and a hash-bound metadata sidecar."""
    path = Path(path)
    metadata = dict(booster.etf_metadata)
    # Native Windows file I/O does not reliably support this workspace's CJK path.
    path.write_text(booster.model_to_string(num_iteration=metadata['best_iteration']), encoding='utf-8')
    payload = {'metadata': metadata, 'model_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(path.suffix + '.metadata.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def load_model(path) -> lgb.Booster:
    path = Path(path)
    payload = json.loads(path.with_suffix(path.suffix + '.metadata.json').read_text(encoding='utf-8'))
    if payload['model_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('model hash does not match metadata')
    metadata = payload['metadata']
    booster = lgb.Booster(model_str=path.read_text(encoding='utf-8'))
    best = metadata['best_iteration']
    if metadata['feature_names'] != booster.feature_name() or not isinstance(best, int) or best != booster.current_iteration():
        raise ValueError('metadata feature order or iteration does not match model')
    booster.best_iteration = best
    booster.etf_metadata = metadata
    return booster
