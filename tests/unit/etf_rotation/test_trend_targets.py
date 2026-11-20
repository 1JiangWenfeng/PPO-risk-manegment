from datetime import date, timedelta
from decimal import Decimal as D

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.etf_rotation.risk_policy import PriceHistory
from cvar_portfolio.etf_rotation.signals import SCORE_SCHEMA
from cvar_portfolio.etf_rotation.universe import SCHEMA
from cvar_portfolio.etf_rotation.trend_targets import build_reference_targets, make_t1_targets

CFG = dict(buffer=False, turnover_penalty=0, alpha=.95, group_cap=.5,
           risk_window=252, min_joint_scenarios=180, tolerance=1e-6,
           vol_window=60, annual_vol_target=.10)


@pytest.fixture
def inputs():
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(270)]
    rows = []
    for code in ['a', 'b', 'bond', 'old']:
        price = 1.
        for i, day in enumerate(days):
            price *= 1 + ((-.06 if i % 20 == 0 else .002) if code != 'bond' else .0001)
            rows.append(dict(trade_date=day, ts_code=code, unit_price=price))
    signal = days[260]
    history = PriceHistory(pl.DataFrame(rows), days)
    schedule = pl.DataFrame(dict(signal_date=[signal], execute_date=[days[261]]))
    quotes = {c: dict(observed=True, valid=True, tradable=True, group_id=c)
              for c in ['a', 'b', 'bond', 'old']}
    base = {signal: {'a': D('.400000000000001'), 'b': D('.199999999999999'), 'bond': D('.4')}}
    return signal, history, schedule, quotes, base


def policy(inputs, budget=.1, account_id='T1__cost_0.0005'):
    day, history, schedule, quotes, base = inputs
    return make_t1_targets(base, CFG, history, 'bond', {2020: budget}, [], schedule,
                           {day: quotes}, D(1000000), D('.0005'), D('1e-8'), {}, account_id)


def test_own_identity_decimal_identity_and_independent_state(inputs):
    first, second = policy(inputs), policy(inputs, account_id='independent')
    day = inputs[0]
    assert first.arm == 'T1' and first.account_id == 'T1__cost_0.0005'
    assert first.cfg['arm'] == 'B6' and 'arm' not in CFG
    assert first[day] == inputs[4][day]
    assert first.decisions and second.decisions == []
    assert second.account_id == 'independent'


def test_adapter_scales_equities_and_transfers_budget_to_treasury(inputs):
    target = policy(inputs, .01)
    day = inputs[0]
    weights = target[day]
    scale = float(weights['a'] / inputs[4][day]['a'])
    assert 0 < scale < 1
    assert float(weights['b'] / inputs[4][day]['b']) == pytest.approx(scale, abs=1e-13)
    assert float(weights['bond']) == pytest.approx(.4 + .6 * (1-scale), abs=1e-13)
    assert abs(sum(weights.values()) - D(1)) < D('1e-13')


def test_adapter_failure_and_all_bond_contracts(inputs):
    target = policy(inputs)
    day = inputs[0]
    positions = [dict(ts_code='old', group_id='old', asset_type='equity',
                      units='100', sellable='0', price='1')]
    with pytest.raises(ValueError, match='radial_projection_infeasible'):
        target.decide(day, {'old': .1, '__cash__': .9}, positions, 1000.)
    target.base[day] = {'bond': D(1)}
    assert target[day] == {'bond': D(1)}
    target = policy(inputs)
    target.history.returns[-260:] = np.nan
    with pytest.raises(ValueError, match='insufficient_joint_scenarios'):
        target[day]


def test_reference_rebuilds_new_basket_and_retains_diagnostics(inputs):
    day, history, schedule, _, _ = inputs
    eligible = pl.DataFrame([dict(date=day, ts_code=c, group_id=c, asset_type='industry',
        history_count=252, amount20=20., vol60=v, member_eligible=True,
        proxy_eligible=True, reason='eligible') for c, v in [('a', .01), ('b', .04)]], schema=SCHEMA)
    scores = pl.DataFrame([dict(date=day, group_id=c, return60=.1, vol60=.2,
        score=s, valid=True, reason='valid') for c, s in [('a', 2.), ('b', 1.)]], schema=SCORE_SCHEMA)
    raw, sized, allocation, details = build_reference_targets(scores, eligible, schedule, history, 'bond', CFG)
    assert raw[day]['a'] == D('.5')
    assert float(raw[day]['b']) == pytest.approx(1/6)
    assert float(sized[day]['a']/sized[day]['b']) == pytest.approx(3.)
    assert sized[day]['bond'] > raw[day]['bond']
    assert set(allocation['reason']) == {'selected'}
    assert details[0]['base_equity'] == pytest.approx(2/3)
    changed = scores.with_columns(pl.when(pl.col('group_id') == 'a').then(-.1)
                                  .otherwise(pl.col('return60')).alias('return60'))
    new_raw, new_sized, _, _ = build_reference_targets(changed, eligible, schedule, history, 'bond', CFG)
    assert 'a' not in new_raw[day] and 'a' not in new_sized[day]
    assert float(new_raw[day]['b']) == pytest.approx(1/3)

