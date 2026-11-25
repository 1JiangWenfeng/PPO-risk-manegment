from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.multiasset_ppo.joint_market import JointMarket
from cvar_portfolio.multiasset_ppo.allocation import weighted_cvar


def fake_market(reference="treasury_q5"):
    n = 260
    class Bonds:
        selection = "q5"
        market = SimpleNamespace(codes=["B0", "B1", "OLD"], issues=["I0", "I1", "I2"], events={})
        picks = {253: (0, 1)}
        events = {}
        calls = []

        def scenarios(self, cutoff, columns):
            assert cutoff == 252
            self.calls.append(tuple(columns))
            returns = np.tile(np.array([-.01, -.03, -.90])[columns], (252, 1))
            return returns, np.zeros_like(returns, dtype=bool)

    base = SimpleNamespace(dates=np.arange(n), stocks=["S"], n=1,
        probs=np.tile([.2, .6, .2], (n, 1)), forward=np.full((n, 1), -.04),
        states=pd.DataFrame({"hybrid_stock": np.full(n, .5), "single_cap": np.full(n, .1)}),
        signal=lambda day: (np.array([1.]), np.array([1.])),
        probabilities=lambda day: np.full(252, 1/252))
    # New mode must never access ETF data; old mode uses this distinct series.
    if reference == "etf":
        base.etf = np.column_stack((100*1.001**np.arange(n), np.ones(n)))
    return JointMarket(base, Bonds(), (np.ones(n)*100, np.ones(n, bool)),
                       direct_bonds=True, spot_gold=True, risk_reference=reference)


def test_new_reference_is_canonical_equal_weight_q5_without_etf_access():
    market = fake_market()
    rows, reference, _ = market.scenario_rows(253, [0], ["OLD", "B1"])
    np.testing.assert_allclose(reference, -.02)
    np.testing.assert_allclose(rows[:, 1:3], np.tile([-.90, -.03], (252, 1)))
    _, cash_reference, _ = market.scenario_rows(253, [], [])
    np.testing.assert_array_equal(cash_reference, reference)
    assert market.bonds.calls.count((0, 1)) == 1
    cat, p, equity, _, budget = market.context(253)
    assert budget == pytest.approx(.03)
    assert budget == pytest.approx(weighted_cvar(-(equity*cat[:, 0]+(1-equity)*reference), p))


def test_legacy_reference_keeps_511010_path():
    market = fake_market("etf")
    _, reference, _ = market.scenario_rows(253, [0], ["OLD"])
    np.testing.assert_allclose(reference, .001, atol=1e-15)
    assert market.context(253)[-1] == pytest.approx(.0195)


def test_new_reference_does_not_accept_top10_or_invalid_mode():
    market = fake_market()
    market.bonds.selection = "top10"
    with pytest.raises(ValueError, match="requires direct Q5"):
        JointMarket(market.base, market.bonds, market.spot, direct_bonds=True,
                    spot_gold=True, risk_reference="treasury_q5")
    with pytest.raises(ValueError, match="unknown risk reference"):
        JointMarket(market.base, market.bonds, market.spot, direct_bonds=True,
                    spot_gold=True, risk_reference="unknown")


def test_reference_ignores_data_after_cutoff():
    market = fake_market()
    before = market.context(253)
    market.base.forward[252:] = 999
    market.spot[0][253:] = 999
    market.base.states.loc[253:, "hybrid_stock"] = 0
    market._cache.clear()
    after = market.context(253)
    np.testing.assert_array_equal(before[0], after[0])
    assert before[-1] == after[-1]


def test_stock_only_base_loads_without_etf_files(tmp_path, monkeypatch):
    import json
    from cvar_portfolio.multiasset_ppo import data
    cache = tmp_path / "cache"
    for directory in ("inputs", "market-cache/prepared", "market-cache/raw"):
        (cache/directory).mkdir(parents=True, exist_ok=True)
    (cache/"inputs/schema.json").write_text(json.dumps(dict(
        dates=[20200102, 20200103], stock_codes=["S"], codes=["S", "511010.SH"])))
    np.save(cache/"market-cache/prices.npy", [[10., 100.], [11., 101.]])
    np.save(cache/"market-cache/prepared/returns.npy", [[.1], [.2]])
    for name in ("close", "high", "low", "volume", "amt", "pct_chg"):
        np.save(cache/f"market-cache/raw/{name}.npy", np.ones((2, 1)))
    pd.DataFrame(dict(date=[20200102, 20200103], p_low=[.2, .2], p_normal=[.6, .6],
                      p_stress=[.2, .2])).to_parquet(cache/"inputs/states.parquet")
    monkeypatch.setattr(data, "CACHE", cache)
    monkeypatch.setattr(data, "original_modules", lambda: (None, None))
    market = data.Market(tmp_path/"forward", None)
    assert market.codes == ["S"] and market.etf is None
    np.testing.assert_array_equal(market.dates, [20200102, 20200103])
    assert market.quotes(1, ["S"]) == {"S": 11.}
    with pytest.raises(KeyError):
        market.quotes(1, ["511010.SH"])


def test_reference_change_preserves_asset_scenarios():
    new, old = fake_market(), fake_market("etf")
    rows_new, ref_new, _ = new.scenario_rows(253, [0], ["B0", "B1"])
    rows_old, ref_old, _ = old.scenario_rows(253, [0], ["B0", "B1"])
    np.testing.assert_array_equal(rows_new, rows_old)
    assert not np.array_equal(ref_new, ref_old)
