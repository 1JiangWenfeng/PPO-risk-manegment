from datetime import date, timedelta
from decimal import Decimal as D
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.risk_policy import PriceHistory
from cvar_portfolio.etf.artifacts import read_json


def make_case():
    dates = [date(2020, 1, 1)+timedelta(days=i) for i in range(300)]
    rates = {'a': .001, 'b': .0005, 'bond': .0001}
    rows = [dict(trade_date=d, ts_code=c, unit_price=float(np.exp(rate*i)))
            for c, rate in rates.items() for i, d in enumerate(dates)]
    history = PriceHistory(pl.DataFrame(rows), dates)
    cfg = dict(buffer=False, turnover_penalty=0, alpha=.95, group_cap=.5,
               risk_window=252, min_joint_scenarios=180, tolerance=1e-6,
               arms=['T0', 'T1'], costs=['0.0005'])
    base = {dates[i]: {'a': D('.4'), 'b': D('.2'), 'bond': D('.4')} for i in [290, 295]}
    market = [dict(date=d.isoformat(), quotes={c: dict(price=str(np.exp(rate*i)),
              observed=True, valid=True, tradable=True, group_id=c,
              asset_type='treasury' if c == 'bond' else 'equity') for c, rate in rates.items()})
              for i, d in enumerate(dates) if i >= 290]
    frozen = dict(days=[d.isoformat() for d in dates[291:]], market=market,
        schedule=[dict(signal_date=dates[i].isoformat(), execute_date=dates[i+1].isoformat()) for i in [290, 295]],
        next_date=[dict(date=d.isoformat(), next_date=(d+timedelta(days=1)).isoformat()) for d in dates[290:]],
        initial_cash='1000000', cost='0.0005', unit_step='0.00000001')
    return cfg, base, history, frozen


def test_two_accounts_have_own_identity_and_persisted_audit(tmp_path):
    from cvar_portfolio.etf_rotation.trend_accounts import run_accounts
    from cvar_portfolio.etf_rotation.audit import audit_run
    cfg, base, history, frozen = make_case()
    result = run_accounts(tmp_path, cfg, base, history, 'bond', {2020: .1}, frozen)
    assert result['completed_accounts'] == 2 and result['completed_fits'] == 0
    for arm in ['T0', 'T1']:
        dest = tmp_path/f'{arm}__cost_0.0005'
        assert read_json(dest/'status.json')['status'] == 'completed'
        assert audit_run(dest)['metrics_audit'] == 'passed'
    assert read_json(tmp_path/'T1__cost_0.0005'/'audit.json')['prefix_states_verified'] == 1


def test_failed_t1_preserves_t0(tmp_path, monkeypatch):
    import cvar_portfolio.etf_rotation.trend_accounts as module
    cfg, base, history, frozen = make_case()
    def fail(*args):
        raise ValueError('injected policy construction failure')
    monkeypatch.setattr(module, 'make_t1_targets', fail)
    with pytest.raises(ValueError, match='injected'):
        module.run_accounts(tmp_path, cfg, base, history, 'bond', {2020: .1}, frozen)
    assert read_json(tmp_path/'T0__cost_0.0005'/'status.json')['status'] == 'completed'
    failed = read_json(tmp_path/'T1__cost_0.0005'/'status.json')
    assert failed['status'] == 'failed' and failed['error_type'] == 'ValueError'
    assert 'injected' in failed['traceback']
    assert not (tmp_path/'comparison.csv').exists()


def test_partial_policy_failure_saves_decisions_states_and_scenarios(tmp_path, monkeypatch):
    import cvar_portfolio.etf_rotation.trend_accounts as module
    from cvar_portfolio.etf_rotation.radial_cvar import RadialTargets
    cfg, base, history, frozen = make_case()
    original = RadialTargets.decide
    def fail_second(self, *args):
        if self.decisions:
            raise RuntimeError('second decision fails')
        return original(self, *args)
    monkeypatch.setattr(RadialTargets, 'decide', fail_second)
    with pytest.raises((RuntimeError, ValueError)):
        module.run_accounts(tmp_path, cfg, base, history, 'bond', {2020: .1}, frozen)
    dest = tmp_path/'T1__cost_0.0005'
    assert read_json(dest/'status.json')['status'] == 'failed'
    assert len(read_json(dest/'decisions.json')) == 1
    assert len(read_json(dest/'targets.json')) == 1
    assert len(read_json(dest/'risk-contracts.json')) == 1
    assert len(list(dest.glob('risk-*.npz'))) == 1
    assert read_json(dest/'status.json')['last_decision']


def test_future_quotes_and_truncated_inputs_preserve_past_targets(tmp_path):
    import copy
    from cvar_portfolio.etf_rotation.trend_accounts import run_accounts
    cfg, base, history, frozen = make_case()
    run_accounts(tmp_path/'full', cfg, base, history, 'bond', {2020: .1}, frozen)
    changed = copy.deepcopy(frozen)
    cutoff = frozen['schedule'][-1]['signal_date']
    for row in changed['market']:
        if row['date'] > cutoff:
            row['quotes']['a']['price'] = '99'
    run_accounts(tmp_path/'changed', cfg, base, history, 'bond', {2020: .1}, changed)
    truncated = copy.deepcopy(frozen)
    truncated['days'] = [d for d in frozen['days'] if d <= cutoff]
    truncated['market'] = [r for r in frozen['market'] if r['date'] <= cutoff]
    truncated['schedule'] = frozen['schedule'][:1]
    run_accounts(tmp_path/'short', cfg, {min(base): base[min(base)]}, history,
                 'bond', {2020: .1}, truncated)
    def targets(folder):
        return read_json(tmp_path/folder/'T1__cost_0.0005'/'targets.json')
    assert targets('full') == targets('changed')
    assert targets('short') == targets('full')[:1]


def test_repeated_attempt_cannot_overwrite_completed_evidence(tmp_path):
    from cvar_portfolio.etf_rotation.trend_accounts import run_accounts
    cfg, base, history, frozen = make_case()
    run_accounts(tmp_path, cfg, base, history, 'bond', {2020: .1}, frozen)
    path = tmp_path/'T0__cost_0.0005'/'account.json'
    before = path.read_bytes()
    with pytest.raises(ValueError, match='preserve'):
        run_accounts(tmp_path, cfg, base, history, 'bond', {2020: .1}, frozen)
    assert path.read_bytes() == before
