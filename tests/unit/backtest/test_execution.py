"""VWAP execution of target weights (design §13.1).

The executor marks the pre-trade book at the execution-day VWAP, sells first,
buys with the released cash and scales every valid buy by one common factor when
the requirement exceeds that cash. Untradable orders never fill, no substitute
asset is ever chosen and cash never goes negative.

Each fixture is small enough to recompute by hand; the docstrings name the
amounts the assertions rely on.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from execution_fixtures import EXEC, SIGNAL, ledger, snapshot, targets

from cvar_portfolio.backtest import (
    ExecutionResult,
    ExecutionSnapshot,
    TargetWeights,
    execute_targets,
    position_table,
    trade_table,
)
from cvar_portfolio.contracts import (
    ACTUAL_WEIGHT_COLUMNS,
    COL_ACTUAL_WEIGHT,
    COL_CLOSE,
    COL_COST,
    COL_EXEC_DATE,
    COL_FILL_STATUS,
    COL_FILLED_NOTIONAL,
    COL_IS_STALE,
    COL_SIDE,
    COL_TS_CODE,
    LEDGER_TRADE_COLUMNS,
)


def test_untradable_buy_leaves_the_cash_in_the_book() -> None:
    # NAV 1000; A has vwap 0 (blocked), B trades at 10 for 50 shares = 500.
    pre = ledger(1000.0, {})
    market = snapshot({"A": 0.0, "B": 10.0})
    target = targets({"A": 0.5, "B": 0.5}, cash_weight=0.0)

    result = execute_targets(pre, target, market, cost_rate=0.001)

    blocked = result.fills[0]
    assert result.nav_exec == pytest.approx(1000.0)
    assert [fill.ts_code for fill in result.fills] == ["A", "B"]
    assert (blocked.ts_code, blocked.side) == ("A", "buy")
    assert blocked.fill_status == "untradable"
    assert blocked.filled_shares == 0.0
    assert blocked.filled_notional == 0.0
    assert blocked.cost == 0.0
    assert result.cash_after == pytest.approx(1000.0 - 500.0 * 1.001)
    assert result.cash_after >= 0.0
    assert result.ledger.position("A") is None
    assert [fill.ts_code for fill in result.unfilled] == ["A"]


def test_half_blocked_target_is_reported_in_the_fill_rate() -> None:
    # NAV 1000, target 50 / 50 with no cash: A cannot trade, B fills its 500.
    # The requested notional is the whole 1000 of stock targets, so the block
    # must show up as an unfilled amount instead of a perfect fill rate.
    pre = ledger(1000.0, {})
    market = snapshot({"A": 0.0, "B": 10.0})
    target = targets({"A": 0.5, "B": 0.5}, cash_weight=0.0)

    result = execute_targets(pre, target, market, cost_rate=0.0)

    assert 0.0 < result.fill_rate < 1.0
    assert result.fill_rate == pytest.approx(0.5)
    assert result.unfilled_notional > 0.0
    assert result.unfilled_notional == pytest.approx(500.0)
    # Cash never goes negative here, so nothing is clamped.
    assert result.cash_clamp_adjustment == 0.0


def test_untradable_sell_retains_the_held_shares() -> None:
    # A holds 100 shares whose last close is 12; NAV 100 + 1200 = 1300. The
    # target is all cash, but A has no usable VWAP, so the exit cannot happen.
    pre = ledger(100.0, {"A": (100.0, 12.0)})
    market = snapshot({"A": 0.0}, close={"A": 0.0})
    target = targets({}, cash_weight=1.0)

    result = execute_targets(pre, target, market, cost_rate=0.001)

    fill = result.fills[0]
    assert result.nav_exec == pytest.approx(1300.0)
    assert result.stale_marks == ("A",)
    assert (fill.side, fill.fill_status) == ("sell", "partial_exit_blocked")
    assert fill.desired_shares == 0.0
    assert fill.filled_shares == 0.0
    assert fill.unfilled_notional == pytest.approx(1200.0)
    assert result.cash_after == pytest.approx(100.0)
    assert result.ledger.shares("A") == 100.0
    kept = result.ledger.position("A")
    assert kept is not None
    assert (kept.last_price, kept.stale_days) == (12.0, 1)


def test_upgrade_of_an_unpriceable_holding_is_reported_as_a_buy() -> None:
    # A is held at no price at all (VWAP 0, close 0, last close 0) while the
    # target raises it to 100%. The order cannot be sized, but it is a buy, not
    # an exit, and the shares stay on the book.
    pre = ledger(100.0, {"A": (100.0, 0.0)})
    market = snapshot({"A": 0.0}, close={"A": 0.0})
    target = targets({"A": 1.0}, cash_weight=0.0)

    result = execute_targets(pre, target, market, cost_rate=0.0)

    fill = result.fills[0]
    assert (fill.side, fill.fill_status) == ("buy", "unpriceable")
    assert fill.filled_shares == 0.0
    assert result.cash_after == pytest.approx(100.0)
    assert result.ledger.shares("A") == 100.0


def test_sell_proceeds_fund_the_buys() -> None:
    # NAV 1000 + 1000 * 10 = 11000. Target 50 / 45 / 5: sell 450 A at 10
    # (4500, cost 4.5), buy 450 B at 11 (4950, cost 4.95); the buy requirement
    # 4954.95 exceeds the 1000 pre-trade cash, so only the sale can fund it.
    pre = ledger(1000.0, {"A": (1000.0, 10.0)})
    market = snapshot({"A": 10.0, "B": 11.0})
    target = targets({"A": 0.50, "B": 0.45}, cash_weight=0.05)

    result = execute_targets(pre, target, market, cost_rate=0.001)

    assert result.cash_before == 1000.0
    assert result.buy_notional * 1.001 > result.cash_before
    assert [fill.ts_code for fill in result.fills] == ["A", "B"]
    assert [fill.side for fill in result.fills] == ["sell", "buy"]
    assert [fill.fill_status for fill in result.fills] == ["filled", "filled"]
    assert result.sell_notional == pytest.approx(4500.0)
    assert result.buy_notional == pytest.approx(4950.0)
    assert result.total_cost == pytest.approx(9.45)
    assert result.cash_after == pytest.approx(540.55)
    assert result.fill_rate == pytest.approx(1.0)
    assert result.target_actual_deviation == pytest.approx(0.5 * 9.45 / 11000.0)
    assert result.ledger.shares("A") == pytest.approx(550.0)
    assert result.ledger.shares("B") == pytest.approx(450.0)


def test_insufficient_cash_scales_every_buy_by_the_same_factor() -> None:
    # NAV 1000, no holdings, 30bp per side. Desired 60 A (600) and 19.5 B
    # (390) need 990 * 1.03 = 1019.70 > 1000, so both fill at 1000 / 1019.70.
    pre = ledger(1000.0, {})
    market = snapshot({"A": 10.0, "B": 20.0})
    target = targets({"A": 0.60, "B": 0.39}, cash_weight=0.01)
    factor = 1000.0 / 1019.7

    result = execute_targets(pre, target, market, cost_rate=0.03)

    ratios = [
        fill.filled_shares / fill.desired_shares for fill in result.fills
    ]
    assert ratios == [pytest.approx(factor, abs=1e-12)] * 2
    assert [fill.fill_status for fill in result.fills] == ["scaled", "scaled"]
    assert result.fill_rate == pytest.approx(factor, abs=1e-12)
    assert result.unfilled_notional == pytest.approx(990.0 - 990.0 * factor)
    assert result.cash_after == pytest.approx(0.0, abs=1e-9)
    assert result.cash_after >= 0.0
    assert result.ledger.cash >= 0.0
    # Scaling to the last unit of cash leaves float dust, which is clamped and
    # now reported instead of disappearing.
    assert result.cash_clamp_adjustment == pytest.approx(0.0, abs=1e-9)


def test_target_that_cannot_be_afforded_is_not_reoptimised() -> None:
    # All-in A costs 3% on the way in, so the buy is scaled and the achieved
    # weight stays strictly below the target. No substitute asset is bought.
    pre = ledger(1000.0, {})
    market = snapshot({"A": 10.0, "B": 10.0})
    target = targets({"A": 1.0}, cash_weight=0.0)

    result = execute_targets(pre, target, market, cost_rate=0.03)

    actual = result.ledger.shares("A") * 10.0 / result.nav_exec
    assert actual < 1.0
    assert result.target_actual_deviation > 0.0
    assert {position.ts_code for position in result.ledger.positions} <= {
        "A"
    }
    assert result.ledger.cash == pytest.approx(0.0, abs=1e-9)
    assert result.fills[0].fill_status == "scaled"


@pytest.mark.parametrize("cost_rate", [0.001, 0.030])
def test_cost_is_exactly_notional_times_rate(cost_rate: float) -> None:
    # NAV 5000 + 100 * 50 = 10000: sell 20 A at 50 (1000) and buy 220 B at 25
    # (5500), so the charged cost is 6500 * rate.
    pre = ledger(5000.0, {"A": (100.0, 50.0)})
    market = snapshot({"A": 50.0, "B": 25.0})
    target = targets({"A": 0.40, "B": 0.55}, cash_weight=0.05)

    result = execute_targets(pre, target, market, cost_rate=cost_rate)

    for fill in result.fills:
        assert fill.cost == pytest.approx(
            fill.filled_notional * cost_rate, abs=1e-12
        )
    assert result.total_cost == pytest.approx(6500.0 * cost_rate)
    assert sum(fill.cost for fill in result.fills) == pytest.approx(
        result.total_cost, abs=1e-12
    )
    assert result.cash_after == pytest.approx(
        5000.0 + 1000.0 * (1.0 - cost_rate) - 5500.0 * (1.0 + cost_rate)
    )


def test_cash_and_shares_reconcile_across_the_execution() -> None:
    # NAV 2500 + 300 * 9 + 100 * 38 = 9000. A's 30% target is exactly its 300
    # held shares at 9, so A never trades; B trims 52.63 of its 100 shares at 38
    # (2000) and C buys 240 at 15 (3600). Every traded share changes hands at
    # the same VWAP, so the only value lost is the cost.
    pre = ledger(2500.0, {"A": (300.0, 8.0), "B": (100.0, 40.0)})
    market = snapshot({"A": 9.0, "B": 38.0, "C": 15.0})
    target = targets({"A": 0.3, "B": 0.2, "C": 0.4}, cash_weight=0.1)

    result = execute_targets(pre, target, market, cost_rate=0.001)

    before = pre.cash + sum(
        position.shares * market.vwap[position.ts_code]
        for position in pre.positions
    )
    after = result.cash_after + sum(
        position.shares * market.vwap[position.ts_code]
        for position in result.ledger.positions
    )
    assert before == pytest.approx(9000.0)
    assert after == pytest.approx(before - result.total_cost, abs=1e-9)


def test_execution_does_not_mutate_the_pre_trade_ledger() -> None:
    pre = ledger(1000.0, {"A": (1000.0, 10.0)})
    positions_before = pre.positions
    market = snapshot({"A": 10.0, "B": 11.0})
    target = targets({"A": 0.50, "B": 0.45}, cash_weight=0.05)

    result = execute_targets(pre, target, market, cost_rate=0.001)

    assert pre.cash == 1000.0
    assert pre.positions is positions_before
    assert pre.shares("A") == 1000.0
    assert result.ledger is not pre
    assert result.ledger.trade_date == EXEC


def test_duplicate_target_assets_are_rejected() -> None:
    with pytest.raises(ValueError):
        TargetWeights(
            signal_date=SIGNAL,
            exec_date=EXEC,
            assets=("A", "A"),
            weights=np.array([0.5, 0.5]),
            cash_weight=0.0,
        )


def test_target_weights_must_sum_to_one_with_cash() -> None:
    with pytest.raises(ValueError):
        TargetWeights(
            signal_date=SIGNAL,
            exec_date=EXEC,
            assets=("A",),
            weights=np.array([0.5]),
            cash_weight=0.0,
        )


def test_target_weights_compare_and_hash_by_value() -> None:
    first = targets({"A": 0.6, "B": 0.3}, cash_weight=0.1)
    second = TargetWeights(
        signal_date=SIGNAL,
        exec_date=EXEC,
        assets=("A", "B"),
        weights=np.array([0.6, 0.3], dtype=float),
        cash_weight=0.1,
    )
    third = targets({"A": 0.5, "B": 0.4}, cash_weight=0.1)

    assert first == second
    assert hash(first) == hash(second)
    assert first != third
    assert hash(first) != hash(third)
    assert len({first, second, third}) == 2


def test_stale_target_exec_date_against_the_snapshot_is_rejected() -> None:
    pre = ledger(100.0, {})
    market = snapshot({"A": 10.0}, trade_date=dt.date(2024, 3, 6))
    target = targets({"A": 1.0}, cash_weight=0.0)

    with pytest.raises(ValueError, match="exec_date"):
        execute_targets(pre, target, market, cost_rate=0.001)


def test_ledger_dated_on_the_execution_day_is_rejected() -> None:
    pre = ledger(100.0, {}, trade_date=EXEC)
    market = snapshot({"A": 10.0})
    target = targets({"A": 1.0}, cash_weight=0.0)

    with pytest.raises(ValueError, match="before the execution day"):
        execute_targets(pre, target, market, cost_rate=0.001)


def test_negative_cost_rate_is_rejected() -> None:
    pre = ledger(100.0, {})
    market = snapshot({"A": 10.0})
    target = targets({"A": 1.0}, cash_weight=0.0)

    with pytest.raises(ValueError, match="cost_rate"):
        execute_targets(pre, target, market, cost_rate=-0.001)


def test_vwap_marks_the_pre_trade_book_not_the_last_close() -> None:
    # 100 shares last closed at 10 but trade at a 12 VWAP: NAV is 1200 and the
    # desired 100 shares equal the holding, so nothing trades.
    pre = ledger(0.0, {"A": (100.0, 10.0)})
    market = snapshot({"A": 12.0})
    target = targets({"A": 1.0}, cash_weight=0.0)

    result = execute_targets(pre, target, market, cost_rate=0.001)

    assert result.nav_exec == pytest.approx(1200.0)
    assert result.fills == ()
    assert result.ledger.shares("A") == 100.0
    assert result.ledger.position("A").last_price == pytest.approx(12.0)


def test_full_exit_releases_cash_and_removes_the_position() -> None:
    # All cash target: sell all 100 A at 10 for 1000, pay 1, keep 999.
    pre = ledger(0.0, {"A": (100.0, 10.0)})
    market = snapshot({"A": 10.0})
    target = targets({}, cash_weight=1.0)

    result = execute_targets(pre, target, market, cost_rate=0.001)

    assert result.sell_notional == pytest.approx(1000.0)
    assert result.cash_after == pytest.approx(999.0)
    assert result.ledger.positions == ()
    assert result.ledger.cash == pytest.approx(999.0)


def test_identical_inputs_produce_identical_fills() -> None:
    pre = ledger(2500.0, {"A": (300.0, 8.0), "B": (100.0, 40.0)})
    market = snapshot({"A": 9.0, "B": 38.0, "C": 15.0})
    target = targets({"A": 0.3, "B": 0.2, "C": 0.4}, cash_weight=0.1)

    first = execute_targets(pre, target, market, cost_rate=0.001)
    second = execute_targets(pre, target, market, cost_rate=0.001)

    assert first.fills == second.fills
    assert first.ledger == second.ledger
    assert first.target_actual_deviation == second.target_actual_deviation


def test_trade_table_matches_the_contract_columns() -> None:
    pre = ledger(1000.0, {"A": (1000.0, 10.0)})
    market = snapshot({"A": 10.0, "B": 11.0})
    target = targets({"A": 0.50, "B": 0.45}, cash_weight=0.05)
    result = execute_targets(pre, target, market, cost_rate=0.001)

    table = trade_table(result, target.signal_date)

    assert table.columns == list(LEDGER_TRADE_COLUMNS)
    assert table.height == len(result.fills)
    assert table.schema[COL_EXEC_DATE] == pl.Date
    assert table[COL_TS_CODE].to_list() == ["A", "B"]
    assert table[COL_SIDE].to_list() == ["sell", "buy"]
    assert table[COL_FILL_STATUS].to_list() == ["filled", "filled"]
    assert table[COL_FILLED_NOTIONAL].sum() == pytest.approx(
        result.buy_notional + result.sell_notional
    )
    assert table[COL_COST].sum() == pytest.approx(result.total_cost)


def test_trade_table_of_an_empty_execution_keeps_the_contract_schema() -> None:
    pre = ledger(0.0, {"A": (100.0, 10.0)})
    market = snapshot({"A": 12.0})
    target = targets({"A": 1.0}, cash_weight=0.0)
    result = execute_targets(pre, target, market, cost_rate=0.001)

    table = trade_table(result, target.signal_date)

    assert table.height == 0
    assert table.columns == list(LEDGER_TRADE_COLUMNS)


def test_position_table_reports_weights_and_staleness() -> None:
    pre = ledger(1000.0, {"A": (1000.0, 10.0)})
    market = snapshot({"A": 10.0, "B": 11.0})
    target = targets({"A": 0.50, "B": 0.45}, cash_weight=0.05)
    result = execute_targets(pre, target, market, cost_rate=0.001)
    close = {"A": 10.0}

    table = position_table(result.ledger, close)

    assert table.columns == list(ACTUAL_WEIGHT_COLUMNS)
    assert table[COL_TS_CODE].to_list() == ["A", "B"]
    assert table[COL_IS_STALE].to_list() == [False, True]
    assert table[COL_CLOSE].to_list() == [10.0, 11.0]
    weights = table[COL_ACTUAL_WEIGHT].to_list()
    total = result.ledger.nav(close)
    assert weights[0] == pytest.approx(5500.0 / total)
    assert weights[1] == pytest.approx(4950.0 / total)
    assert sum(weights) + result.ledger.cash / total == pytest.approx(1.0)


def test_execution_result_is_frozen_and_carries_its_ledger() -> None:
    pre = ledger(1000.0, {})
    market = snapshot({"A": 10.0})
    target = targets({"A": 1.0}, cash_weight=0.0)
    result = execute_targets(pre, target, market, cost_rate=0.001)

    assert isinstance(result, ExecutionResult)
    assert isinstance(market, ExecutionSnapshot)
    assert result.ledger.trade_date == result.exec_date == EXEC
    assert result.ledger.cash == pytest.approx(result.cash_after)
    assert result.ledger.cash >= 0.0
    # An all-in buy can leave float dust; the clamp is reported, not hidden.
    assert 0.0 <= result.cash_clamp_adjustment < 1e-9
