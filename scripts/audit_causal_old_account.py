"""Independent ledger audit for causal original-budget experiments."""
import json
import math
import numpy as np
from run_report_capital_comparison import YEARS, performance, extra_metrics


def trade_cost(signed_value, fee_rate):
    if not math.isfinite(signed_value) or not math.isfinite(fee_rate) or not 0 <= fee_rate < 1:
        raise ValueError("invalid trade value or fee rate")
    return abs(signed_value) * fee_rate


def account_audit(folder, initial_capital, expected, *, fee_rate, expected_days=666, expected_decisions=142):
    """Independent cash/quantity/return reconciliation from saved trade records."""
    cash, nav, units = initial_capital, initial_capital, {}
    rows, max_error = [], 0.
    tolerance = max(1e-6, initial_capital*1e-12)
    for line in (folder/'ledger.jsonl').open(encoding='utf-8'):
        d = json.loads(line)
        for e in d['cashflows']:
            assert abs(units[e['code']]-e['units']) < 1e-7
            assert abs(e['credit']-e['units']*e['amount']) < tolerance
            cash += e['credit']
            if e['kind'] == 'principal': del units[e['code']]
        fee, gross = 0., 0.
        for t in d['trades']:
            value = t['filled_delta']*t['price']
            cost = trade_cost(value, fee_rate)
            assert abs(cost-t['fee']) < 1e-8
            cash -= value+cost
            if t['filled_delta']:
                units[t['code']] = units.get(t['code'], 0.)+t['filled_delta']
            fee += cost
            gross += abs(value)
        units = {c: u for c, u in units.items() if u > 0}
        assert set(units) == set(d['units'])
        assert max((abs(u-d['units'][c]) for c,u in units.items()), default=0.) < 1e-7
        value = math.fsum([cash, *(u*d['markets'][c] for c,u in units.items())])
        error = max(abs(value-d['nav']), abs(cash-d['cash']))
        assert error < tolerance, (d['date'], error, tolerance)
        assert abs(fee-d['fee']) < tolerance
        net = value/nav-1
        assert abs(net-d['return_net']) < 1e-11
        rows.append(dict(date=d['date'], fee=fee, return_net=net, categories=d['categories'],
            excess=d['excess'], budget=d['budget'], gross_turnover=gross/nav,
            requests=sum(abs(t['requested_delta'])>1e-7 for t in d['trades']),
            unfilled=sum(abs(t['unfilled_delta'])>1e-7 for t in d['trades'])))
        max_error = max(max_error, error)
        nav = value
    assert len(rows) == expected_days
    result = dict(full=performance(rows), annual={str(y):performance([d for d in rows if d['date']//10000==y]) for y in YEARS})
    for section, orig in [(result['full'], expected['full']), *((result['annual'][y],v) for y,v in expected['annual'].items())]:
        for key, val in orig.items():
            np.testing.assert_allclose(section[key], val, rtol=1e-9, atol=1e-8, err_msg=key)
    result['monthly_returns'] = extra_metrics(rows, result['full'])
    for y, values in result['annual'].items():
        extra_metrics([r for r in rows if r['date']//10000==int(y)], values)
    steps = [json.loads(s) for s in (folder/'decisions.jsonl').open(encoding='utf-8')]
    assert len(steps) == expected_decisions
    for s in steps:
        c = s['target']['certificate']
        assert s['cutoff'] < s['signal_date'] < s['order']['execution_date']
        assert not c['turnover_relaxed'], 'original strict turnover changed'
        if c['turnover_relaxed']:
            assert c['controlled'] and c['minimum_turnover'] > .5
            assert abs(c['turnover_cap']-c['minimum_turnover']-1e-9) < 1e-10
            assert c['feasibility_status'] == 'HiGHS infeasible'
        else:
            assert c['turnover_cap'] == .5
        assert c['target_turnover'] <= c['turnover_cap']+2e-6
        assert abs(sum(s['target']['weights'])-1) < 2e-6
        if c['controlled']: assert c['target_cvar'] <= c['budget']+2e-6
        weights = dict(zip(s['target_codes'],s['target']['weights']))
        basket = s['bond_basket']
        selected = c.get('selected_bond_weight', c['category_weights'][1])
        if basket:
            np.testing.assert_allclose([weights[x] for x in basket], selected/len(basket), rtol=0, atol=1e-9)
        if c.get('bond_transition') == 'old_holdings_reduce_only':
            raw = np.asarray(s['target']['weights'])
            assert np.max(raw[c['old_bond_indices']]-c['old_bond_previous_weights'], initial=0.) <= 2e-6
    result.update(initial_capital=initial_capital, final_nav=nav, profit=nav-initial_capital,
        max_ledger_residual=max_error, ledger_absolute_tolerance=tolerance, decisions=expected_decisions,
        target_breaches=sum(s['target']['certificate']['target_cvar']>s['target']['certificate']['budget']+2e-6 for s in steps),
        execution_breaches=sum(s['execution_excess']>2e-6 for s in steps),
        emergency_turnover_events=sum(s['target']['certificate']['turnover_relaxed'] for s in steps),
        maximum_target_turnover=max(s['target']['certificate']['target_turnover'] for s in steps))
    return result, rows, steps



def benchmark_audit(path, expected_days):
    """Independent ledger reconstruction, including contract cashflows and fees."""
    units, cash, previous, rows, max_error = {}, 100_000_000., 100_000_000., [], 0.
    for line in path.open(encoding='utf-8'):
        d = json.loads(line)
        for e in d['cashflows']:
            assert abs(units[e['code']]-e['units']) < 1e-7
            assert abs(e['credit']-e['units']*e['amount']) < 1e-6
            cash += e['credit']
            if e['kind'] == 'principal': del units[e['code']]
        fee, gross = 0., 0.
        for t in d['trades']:
            value = t['filled_delta']*t['price']
            cost = abs(value)*.001
            assert abs(cost-t['fee']) < 1e-8
            cash -= value+cost
            if t['filled_delta']: units[t['code']] = units.get(t['code'],0.)+t['filled_delta']
            fee += cost
            gross += abs(value)
        units = {c:u for c,u in units.items() if u > 0}
        assert units.keys() == d['units'].keys()
        assert max((abs(u-d['units'][c]) for c,u in units.items()), default=0.) < 1e-7
        nav = math.fsum([cash, *(u*d['markets'][c] for c,u in units.items())])
        error = max(abs(nav-d['nav']),abs(cash-d['cash']),abs(fee-d['fee']))
        assert error < 1e-4, (d['date'],error)
        r = nav/previous-1
        assert abs(r-d['return_net']) < 1e-11
        values = [units.get('000510.CSI',0.)*d['markets'].get('000510.CSI',0.),
                  math.fsum(u*d['markets'][c] for c,u in units.items() if c not in ('000510.CSI','Au99.99')),
                  units.get('Au99.99',0.)*d['markets'].get('Au99.99',0.), cash]
        np.testing.assert_allclose(np.asarray(values)/nav,d['categories'],rtol=0,atol=1e-12)
        rows.append(dict(date=d['date'],nav=nav,return_net=r,fee=fee,excess=0.,
                         categories=d['categories'],gross_turnover=gross/previous,
                         requests=len([t for t in d['trades'] if abs(t['requested_delta'])>1e-7]),
                         unfilled=sum(abs(t['unfilled_delta'])>1e-7 for t in d['trades'])))
        previous = nav
        max_error = max(error,max_error)
    assert len(rows)==expected_days
    return rows,max_error

