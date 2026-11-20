"""Frozen twelve-feature candidate; old samples and bound implementations stay read-only."""
from datetime import date
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import rankdata
from . import trend_contract
from .multifactor import FEATURES as BASE_FEATURES, training_rows
from ..etf.artifacts import sha256

FEATURES = (*BASE_FEATURES, 'order_rank', 'gap_rank', 'direction_rank')
RAW_FEATURES = ('order_raw', 'gap_raw', 'direction_raw')
KEYS = ['signal_date', 'group_id']
# Immutable independent snapshot: do not adapt by mutating the legacy contract.
_FIXED_JSON = '{"version": "etf_trend_ml_pair_v1", "mode": "local_research_unverified", "arms": ["M0", "M1"], "costs": ["0.0005"], "ma_periods": [5, 10, 20, 60], "ma_kind": "sma", "direction_lag": 1, "rank_method": "average", "component_weights": [1, 1, 1], "start": "2021-01-04", "end": "2023-12-29", "expected_days": 727, "expected_signals": 152, "vol_window": 60, "annual_vol_target": 0.1, "risk_window": 252, "min_joint_scenarios": 180, "alpha": 0.95, "group_cap": 0.5, "tolerance": 1e-06, "turnover_penalty": 0.0, "bootstrap": {"replicates": 1000, "block": 20, "seed": 20261119}, "search": false, "retrain": true, "buffer": false, "data_certified": false, "promotion_allowed": false, "sources": {"source": {"path": "artifacts/etf-industry-rotation/local-research-20261119-r2", "manifest_sha256": "7900b4af3b59225ae93746d13735428a216fb2ff30b522064645bb3432f7c1d6"}, "scores": {"path": "artifacts/etf-industry-rotation/multifactor-20261119-r1", "manifest_sha256": "a40046ff1b3bd93538862e3bf2d797f50c341f2c42851f74f3f08e9457a2ed4c"}, "risk": {"path": "artifacts/etf-industry-rotation/risk-ablation-20261119-r1", "manifest_sha256": "3f0ec51b8111c96881475252b70296b98f2cebffd407d93ed50e56d76f05e44e"}, "b4": {"path": "artifacts/etf-industry-rotation/vol-only-20261119-r1", "manifest_sha256": "70ec2bab366ef3201c25f345c0bc61472545a2093d6fef88108b5ab054285014"}, "b6": {"path": "artifacts/etf-industry-rotation/radial-cvar-20261120-r1", "manifest_sha256": "0b49ec28c9dee946e978e685cc569b45f317ad73e4a4c968a15e39d7173cfd71"}}, "execution_slots": {"T0": "M0", "T1": "M1"}, "training_start": "2017-01-01", "prediction_years": [2021, 2022, 2023], "expected_samples": 3485, "expected_training_rows": [846, 1399, 2278], "expected_prediction_rows": [555, 889, 1184], "expected_first_signals": ["2020-12-31", "2021-12-31", "2022-12-30"], "features": ["momentum5", "momentum20", "momentum60", "volatility20", "volatility60", "downside20", "drawdown60", "trend20", "trend60", "order_rank", "gap_rank", "direction_rank"], "lightgbm": {"objective": "regression", "n_estimators": 200, "learning_rate": 0.03, "num_leaves": 7, "max_depth": 3, "min_child_samples": 40, "reg_lambda": 5.0, "random_state": 7, "n_jobs": 2, "verbosity": -1, "deterministic": true, "force_col_wise": true}}'


def _validate(cfg):
    if not trend_contract._same(cfg, json.loads(_FIXED_JSON)):
        raise ValueError('fixed_config: experiment parameters or sources differ')


def load_config(path):
    cfg = trend_contract._read(path)
    _validate(cfg)
    return cfg


def _unique(table, keys):
    if any(table[k].null_count() for k in keys) or table.select(keys).is_duplicated().any():
        raise ValueError('missing_or_duplicate_keys')


def _finite(table, columns):
    if any(c not in table.columns for c in columns):
        raise ValueError('missing_features')
    if table.select(columns).null_count().to_numpy().any() or not np.isfinite(table.select(columns).to_numpy()).all():
        raise ValueError('nonfinite_features')


def augment_samples(samples, raw_features):
    """Rank raw A-formula trends on each original sample cross-section only."""
    _unique(samples, KEYS)
    _finite(samples, BASE_FEATURES)
    if any(c in samples.columns for c in FEATURES[-3:]):
        raise ValueError('already_augmented')
    raw = raw_features.rename({'date': 'signal_date'}) if 'date' in raw_features.columns else raw_features
    _unique(raw, KEYS)
    if any(c not in raw.columns for c in RAW_FEATURES):
        raise ValueError('missing_features')
    joined = samples.select(KEYS).join(raw.select([*KEYS, *RAW_FEATURES]), on=KEYS, how='left', maintain_order='left')
    _finite(joined, RAW_FEATURES)
    # The complete raw table includes warm-up/daily rows; only bound sample keys rank.
    ranks = np.zeros((samples.height, 3))
    for (day,), part in joined.with_row_index('_row').partition_by('signal_date', as_dict=True).items():
        indices = part['_row'].to_numpy()
        x = part.select(RAW_FEATURES).to_numpy()
        if len(indices) > 1:
            ranks[indices] = np.column_stack([(rankdata(x[:, i], method='average')-1)/(len(indices)-1)-.5 for i in range(3)])
    enriched = samples.with_columns([pl.Series(name, ranks[:, i]) for i, name in enumerate(FEATURES[-3:])])
    if not enriched.select(samples.columns).equals(samples):
        raise ValueError('original_samples_changed')
    return enriched


def _slices(samples, cfg):
    for year in cfg['prediction_years']:
        live = samples.filter(pl.col('execute_date').dt.year() == year)
        if not live.height:
            raise ValueError('missing_prediction_year')
        as_of = live['signal_date'].min()
        train = training_rows(samples, as_of, date.fromisoformat(cfg['training_start']))
        yield year, as_of, train, live


def load_data(cfg, root):
    """Verify five historical manifests, then read their already-bound sample evidence."""
    _validate(cfg)
    root = Path(root)
    # load_inputs validates its original fixed dictionary, never the ML dictionary.
    original_cfg = trend_contract.load_config(root/'configs/etf-rotation-rule-trend.json')
    if cfg['sources'] != original_cfg['sources']:
        raise ValueError('source_bindings_differ')
    data = trend_contract.load_inputs(original_cfg, root)
    old_root = data['roots']['scores']
    samples = pl.read_parquet(old_root/'samples-with-labels.parquet')
    if samples.height != cfg['expected_samples']:
        raise ValueError('sample_count_changed')
    _unique(samples, KEYS)
    _finite(samples, BASE_FEATURES)
    for c in ('signal_date', 'execute_date', 'label_exit'):
        if samples[c].max() > date(2023, 12, 31):
            raise ValueError('future_sample_date')
    old_fits = trend_contract._read(old_root/'fits.json')
    old_forward = pl.read_parquet(old_root/'forward-predictions.parquet')
    old_train = {}
    for i, (year, as_of, train, live) in enumerate(_slices(samples, cfg)):
        frozen = pl.read_parquet(old_root/f'train-{year}.parquet')
        if not train.equals(frozen):
            raise ValueError('historical_training_slice_changed')
        if (train.height != cfg['expected_training_rows'][i] or live.height != cfg['expected_prediction_rows'][i]
                or as_of.isoformat() != cfg['expected_first_signals'][i]):
            raise ValueError('historical_fold_count_or_boundary_changed')
        matches = [r for r in old_fits if r['method'] == 'lightgbm' and r['prediction_year'] == year]
        if len(matches) != 1 or matches[0]['training_rows'] != train.height or matches[0]['fit_as_of'] != as_of.isoformat():
            raise ValueError('historical_fit_evidence_changed')
        forward = old_forward.filter((pl.col('method') == 'lightgbm') & (pl.col('execute_date').dt.year() == year))
        if not forward.select(samples.columns).equals(live):
            raise ValueError('historical_prediction_candidates_changed')
        old_train[year] = frozen
    data.update(samples=samples, old_training=old_train, old_fits=old_fits, old_predictions=old_forward)
    return data


def fit_annual(samples, cfg, out):
    """Three fixed annual fits. Synthetic tests may supply smaller sample tables."""
    from lightgbm import LGBMRegressor
    _validate(cfg)
    _unique(samples, KEYS)
    _finite(samples, FEATURES)
    if any(samples[c].null_count() for c in ('signal_date', 'execute_date')):
        raise ValueError('missing_dates')
    if any(samples[c].max() > date(2023, 12, 31) for c in ('signal_date', 'execute_date', 'label_exit')):
        raise ValueError('future_sample_date')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fits, predictions = [], []
    for year, as_of, train, live in _slices(samples, cfg):
        if train.height < 50 or train['signal_date'].n_unique() < 12:
            raise ValueError('insufficient_matured_training')
        if not np.isfinite(train['label'].to_numpy()).all() or train['label_exit'].max() >= as_of:
            raise ValueError('invalid_or_immature_training_labels')
        counts = train.group_by('signal_date').len()
        sizes = train.select('signal_date').join(counts, on='signal_date', how='left', maintain_order='left')['len'].to_numpy()
        weights = 1/sizes
        weights /= weights.mean()
        x = pd.DataFrame(train.select(FEATURES).to_numpy(), columns=FEATURES)
        xp = pd.DataFrame(live.select(FEATURES).to_numpy(), columns=FEATURES)
        model = LGBMRegressor(**cfg['lightgbm'])
        model.fit(x, train['label'].to_numpy(), sample_weight=weights)
        values = model.predict(xp)
        if not np.isfinite(values).all():
            raise ValueError('nonfinite_prediction')
        checkpoint = out/f'lightgbm-{year}.joblib'
        joblib.dump(model, checkpoint)
        restored = joblib.load(checkpoint).predict(xp)
        if not np.array_equal(values, restored):
            raise ValueError('restored_predictions_differ')
        train_path = out/f'train-{year}.parquet'
        train.write_parquet(train_path)
        pl.DataFrame({'sample_weight': weights}).write_parquet(out/f'weights-{year}.parquet')
        live.write_parquet(out/f'predict-{year}.parquet')
        fits.append(dict(method='lightgbm', prediction_year=year, features=list(FEATURES),
            fit_as_of=as_of.isoformat(), training_rows=train.height, training_dates=train['signal_date'].n_unique(),
            training_start=train['signal_date'].min().isoformat(), training_last_signal=train['signal_date'].max().isoformat(),
            last_label_exit=train['label_exit'].max().isoformat(), prediction_rows=live.height,
            first_prediction_signal=live['signal_date'].min().isoformat(), last_prediction_signal=live['signal_date'].max().isoformat(),
            checkpoint=checkpoint.name, checkpoint_sha256=sha256(checkpoint), training_sha256=sha256(train_path),
            weight_mean=float(weights.mean()), restored_predictions_equal=True,
            feature_importance=model.feature_importances_.astype(float).tolist()))
        predictions.append(live.with_columns(pl.Series('prediction', values), pl.lit('lightgbm').alias('method'),
                           pl.lit(as_of).alias('fit_as_of'), pl.lit(year).alias('prediction_year')))
    result = pl.concat(predictions)
    result.write_parquet(out/'forward-predictions.parquet')
    (out/'fits.json').write_text(json.dumps(fits, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return result, fits
