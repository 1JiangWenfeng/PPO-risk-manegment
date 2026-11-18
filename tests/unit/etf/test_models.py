import json

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from cvar_portfolio.etf.models import (
    fit_model, huber_delta, huber_loss, load_model, predict_model, save_model,
)


def frame(days=5, offset=0):
    x = np.tile(np.linspace(-1, 1, 12), days)
    return pl.DataFrame({'signal_date': np.repeat([f'2020-01-{i+1+offset:02}' for i in range(days)], 12),
                         'ts_code': np.tile([f'{i:03}' for i in range(12)], days),
                         'x': x, 'return_5d': x * .02})


def small(**extra):
    return dict(synthetic=True, max_rounds=12, earlystop_rounds=3,
                num_leaves=4, min_data_in_leaf=2, lambda_l2=0., learning_rate=.2, **extra)


def test_huber_absolute_return_scale():
    assert huber_delta(np.zeros(20)) == .0001
    assert huber_loss(np.array([.005, .02, -.02]), .01) == pytest.approx([.0000125, .00015, .00015])


def test_native_huber_leaf_updates_prove_absolute_alpha(tmp_path):
    # Native gradients must clip at an absolute .01 return, for both signs.
    x = np.repeat([0., 1.], 4).reshape(-1, 1)
    y = np.array([.005, .02, .03, .04, -.005, -.02, -.03, -.04])
    params = dict(objective='huber', alpha=.01, metric='None', num_leaves=2,
                  learning_rate=1., min_data_in_leaf=1, min_data_in_bin=1,
                  boost_from_average=False, lambda_l1=0., lambda_l2=0.,
                  num_threads=4, verbosity=-1, deterministic=True, force_col_wise=True)
    model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=1)
    tree = model.dump_model()['tree_info'][0]['tree_structure']
    expected = [float(np.clip(y[:4], -.01, .01).mean()), float(np.clip(y[4:], -.01, .01).mean())]
    observed = [tree['left_child']['leaf_value'], tree['right_child']['leaf_value']]
    np.savez(tmp_path/'controlled-input.npz', x=x, y=y)
    (tmp_path/'native-leaf-evidence.json').write_text(json.dumps({'version': lgb.__version__, 'params':params, 'tree':tree, 'expected':expected, 'observed':observed}), encoding='utf-8')
    assert observed == pytest.approx(expected, abs=1e-9)
    assert predict_model(model, x) == pytest.approx(np.repeat(expected, 4))


@pytest.mark.parametrize('objective', ['huber', 'mse', 'lambdarank'])
def test_three_arms_only_rank_ic_and_model_roundtrip(objective, tmp_path):
    train, valid = frame(), frame(2, 10)
    booster = fit_model(train, valid, ('x',), objective, small(), None)
    meta = booster.etf_metadata
    assert set(booster.best_score['valid_0']) == {'day_rank_ic'}
    assert 1 <= booster.best_iteration <= 12
    assert meta['best_iteration'] == booster.best_iteration
    assert meta['feature_names'] == ['x']
    assert meta['params']['num_threads'] == 4
    assert meta['params']['seed'] == 7
    assert meta['params']['metric'] == 'None'
    assert meta['lightgbm_version'] == lgb.__version__
    assert booster.best_score['valid_0']['day_rank_ic'] > .8
    if objective == 'huber':
        assert meta['delta'] == huber_delta(train['return_5d'].to_numpy())
    if objective == 'lambdarank':
        assert meta['train_group'] == [12] * 5
        assert meta['params']['label_gain'] == [0,1,2,3,4]
        assert meta['params']['lambdarank_norm'] is True
    path = tmp_path / 'model.txt'
    save_model(booster, path)
    loaded = load_model(path)
    x = valid.select('x').to_numpy()
    assert np.array_equal(predict_model(booster, x), predict_model(loaded, x))
    assert loaded.etf_metadata == meta


@pytest.mark.parametrize('objective', ['huber', 'mse', 'lambdarank'])
def test_identical_rank_ic_selects_earliest_iteration(objective):
    # Only two feature values: all rounds keep identical tied ranks.
    train = frame().with_columns((pl.col('x') > 0).cast(pl.Float64).alias('x'))
    valid = frame(2, 10).with_columns((pl.col('x') > 0).cast(pl.Float64).alias('x'))
    booster = fit_model(train, valid, ('x',), objective, small(), None)
    assert booster.best_iteration == 1


@pytest.mark.parametrize('tampering', ['model', 'features', 'iteration'])
def test_model_sidecar_mismatch_fails(tampering, tmp_path):
    booster = fit_model(frame(), frame(2, 10), ('x',), 'mse', small(), None)
    path = tmp_path / 'model.txt'
    save_model(booster, path)
    if tampering == 'model':
        path.write_bytes(path.read_bytes() + b'\n')
    else:
        sidecar = path.with_suffix('.txt.metadata.json')
        payload = json.loads(sidecar.read_text(encoding='utf-8'))
        if tampering == 'features': payload['metadata']['feature_names'] = ['wrong']
        else: payload['metadata']['best_iteration'] += 1
        sidecar.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError): load_model(path)


def test_query_targets_weights_and_continuous_validation_labels(monkeypatch):
    import cvar_portfolio.etf.models as module
    from cvar_portfolio.etf.ranking import day_weights
    original_train, original_ic = lgb.train, module.mean_rank_ic
    train = frame(2).filter(~((pl.col('signal_date') == '2020-01-02') & (pl.col('ts_code') >= '006')))
    valid = frame(2, 10)
    seen = []

    def check_train(params, dataset, **kwargs):
        booster = original_train(params, dataset, **kwargs)
        assert dataset.get_group().tolist() == [12, 6]
        assert dataset.get_weight() == pytest.approx(day_weights(train['signal_date'].to_numpy()))
        assert set(dataset.get_label()) <= {0, 1, 2, 3, 4}
        return booster

    def check_ic(pred, y, dates):
        seen.append(np.array(y))
        return original_ic(pred, y, dates)

    monkeypatch.setattr(lgb, 'train', check_train)
    monkeypatch.setattr(module, 'mean_rank_ic', check_ic)
    fit_model(train, valid, ('x',), 'lambdarank', small(), None)
    assert seen
    assert all(np.array_equal(y, valid['return_5d'].to_numpy()) for y in seen)


def test_production_defaults_and_rejected_scale_overrides():
    from cvar_portfolio.etf.models import _parameters
    params, rounds, patience, synthetic = _parameters({}, 'mse', None)
    assert (rounds, patience, synthetic) == (500, 50, False)
    assert params['num_threads'] == 4
    assert params['seed'] == 7
    assert params['deterministic'] and params['force_col_wise']
    assert params['device_type'] == 'cpu'
    for override in [{'max_rounds': 20}, {'earlystop_rounds': 2}, {'min_data_in_leaf': 2}, {'nthread': 8}, {'device': 'gpu'}]:
        with pytest.raises(ValueError): _parameters(override, 'mse', None)


def test_training_delta_and_processor_do_not_use_validation_statistics():
    from cvar_portfolio.etf.preprocessing import fit_processor, transform
    train, valid = frame(), frame(2, 10)
    processor = fit_processor(train, ('x',), ())
    frozen = json.dumps(processor)
    out = []
    for scale in [1., 100.]:
        changed = valid.with_columns((pl.col('x')*scale).alias('x'), (pl.col('return_5d')*scale).alias('return_5d'))
        booster = fit_model(transform(train, processor), transform(changed, processor), ('x', 'missing_x'), 'huber', small(), None)
        out.append(booster.etf_metadata['delta'])
    assert out[0] == out[1] == huber_delta(train['return_5d'].to_numpy())
    assert json.dumps(processor) == frozen


@pytest.mark.parametrize('objective', ['huber', 'mse', 'lambdarank'])
def test_constant_label_dates_filtered_before_targets_and_weights(objective):
    train = frame().with_columns(pl.when(pl.col('signal_date') == '2020-01-01').then(1.).otherwise(pl.col('return_5d')).alias('return_5d'))
    booster = fit_model(train, frame(2, 10), ('x',), objective, small(), None)
    assert booster.etf_metadata['filtered_train_days'] == ['2020-01-01']
    assert booster.etf_metadata['train_rows'] == 48


@pytest.mark.parametrize('mutation', ['unsorted', 'duplicate', 'nonfinite', 'objective', 'seed', 'threads', 'metric', 'delta', 'dimension', 'rounds'])
def test_fail_closed_contract(mutation):
    train, valid, params, objective, delta = frame(), frame(2,10), small(), 'huber', None
    if mutation == 'unsorted': train = train.reverse()
    if mutation == 'duplicate': train = pl.concat([train, train.head(1)])
    if mutation == 'nonfinite': train = train.with_columns(pl.lit(float('nan')).alias('x'))
    if mutation == 'objective': params['objective'] = 'regression'
    if mutation == 'seed': params['seed'] = 3
    if mutation == 'threads': params['num_threads'] = 8
    if mutation == 'metric': params['metric'] = 'l2'
    if mutation == 'delta': delta = 1.
    if mutation == 'dimension': params.pop('synthetic')
    if mutation == 'rounds': params['max_rounds'] = 0
    with pytest.raises(ValueError): fit_model(train, valid, ('x',), objective, params, delta)
