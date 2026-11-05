"""Immutable cash/holdings ledger (design §13.2).

The ledger is the only record of what the backtest owns. It is frozen, sorted by
asset code and carries share counts (not lots). ``apply`` returns a new book
dated at the execution day and never mutates the book it was called on, so an
earlier snapshot stays auditable after later executions.

Every fixture is hand-computable: cash, shares and one price per asset.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import FrozenInstanceError, replace

import pytest
from execution_fixtures import EXEC, SIGNAL, ledger, snapshot, targets

from cvar_portfolio.backtest import PortfolioLedger, Position, execute_targets


def test_positions_are_sorted_by_asset_code() -> None:
    pre = ledger(500.0, {"B": (10.0, 20.0), "A": (5.0, 40.0)})

    assert [position.ts_code for position in pre.positions] == ["A", "B"]
    assert pre.shares("A") == 5.0
    assert pre.shares("missing") == 0.0
    assert pre.position("missing") is None
    assert pre.position("B") == Position("B", 10.0, 20.0)


def test_duplicate_symbols_and_invalid_books_are_rejected() -> None:
    duplicate = (Position("A", 1.0, 10.0), Position("A", 2.0, 10.0))
    with pytest.raises(ValueError):
        PortfolioLedger(trade_date=SIGNAL, cash=0.0, positions=duplicate)
    with pytest.raises(ValueError):
        Position("A", -1.0, 10.0)
    with pytest.raises(ValueError):
        Position("A", 1.0, -10.0)
    with pytest.raises(ValueError):
        PortfolioLedger(trade_date=SIGNAL, cash=-1.0, positions=())


def test_nav_and_weights_include_cash_and_fall_back_to_the_last_close() -> None:
    pre = ledger(200.0, {"A": (10.0, 30.0)})

    assert pre.nav({"A": 50.0}) == pytest.approx(700.0)
    assert pre.nav({}) == pytest.approx(500.0)
    assert pre.nav({"A": 0.0}) == pytest.approx(500.0)
    weights = pre.weights({"A": 50.0})
    assert sorted(weights) == ["A", "CASH"]
    assert weights["A"] == pytest.approx(500.0 / 700.0)
    assert weights["CASH"] == pytest.approx(200.0 / 700.0)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_ledger_is_frozen() -> None:
    pre = ledger(100.0, {"A": (1.0, 10.0)})

    with pytest.raises(FrozenInstanceError):
        pre.cash = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        pre.positions = ()  # type: ignore[misc]


def test_apply_returns_a_new_ledger_dated_at_the_execution_day() -> None:
    # NAV 100 + 10 * 10 = 200; A already holds its 50% target, B buys 5 shares
    # at 20 for 100, which is exactly the cash on the book.
    pre = ledger(100.0, {"A": (10.0, 10.0)})
    market = snapshot({"A": 10.0, "B": 20.0})
    target = targets({"A": 0.5, "B": 0.5}, cash_weight=0.0)
    result = execute_targets(pre, target, market, cost_rate=0.0)
    assert result.nav_exec == pytest.approx(200.0)

    post = pre.apply(result)

    assert post is not pre
    assert post.trade_date == EXEC
    assert post.cash == pytest.approx(result.cash_after)
    assert post.cash == pytest.approx(0.0, abs=1e-12)
    assert post.shares("A") == pytest.approx(10.0)
    assert post.shares("B") == pytest.approx(5.0)
    assert pre.trade_date == SIGNAL
    assert pre.cash == 100.0
    assert pre.shares("A") == 10.0
    assert pre.position("B") is None


def test_apply_rejects_a_result_whose_ledger_is_dated_differently() -> None:
    pre = ledger(100.0, {})
    market = snapshot({"A": 10.0})
    target = targets({"A": 1.0}, cash_weight=0.0)
    result = execute_targets(pre, target, market, cost_rate=0.001)
    tampered = replace(result, ledger=replace(result.ledger, trade_date=SIGNAL))

    with pytest.raises(ValueError):
        pre.apply(tampered)


def test_apply_rejects_a_result_dated_before_the_ledger() -> None:
    pre = ledger(100.0, {}, trade_date=dt.date(2024, 3, 6))
    market = snapshot({"A": 10.0})
    target = targets({"A": 1.0}, cash_weight=0.0)
    result = execute_targets(ledger(100.0, {}), target, market, cost_rate=0.0)

    with pytest.raises(ValueError):
        pre.apply(result)
