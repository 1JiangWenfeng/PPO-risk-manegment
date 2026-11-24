from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.treasury_top10.data import ContractEvent, Market, contract_events
from cvar_portfolio.treasury_top10.ledger import FEE, INITIAL, run_account, verify_book
from cvar_portfolio.treasury_top10.panel import attach_labels, build_features, candidate_sessions
from cvar_portfolio.treasury_top10.run import _lists


def market():
    days = tuple(date(2021, 1, 1) + timedelta(days=i) for i in range(35))
    p = np.full((35, 3), 100.0)
    return Market(days, ("01.SH", "01.SZ", "02.SH"), ("A", "A", "B"),
                  np.full(3, np.datetime64("2020-01-01")),
                  np.full(3, np.datetime64("2028-01-01")),
                  np.full(3, np.datetime64("NaT", "D")),
                  p.copy(), p.copy(), p.copy() / 40, p.copy() / 20, p.copy() / 5,
                  np.array(days, dtype="datetime64[D]"), np.full((35, 8), 2.0), {}, {})


def test_history_and_market_dedup_are_causal():
    original = market()
    before = build_features(original)
    tomorrow = original.traded.copy()
    tomorrow[24:, 0] = np.nan
    revised_curve = original.curve.copy()
    revised_curve[24:] = 999
    revised = replace(original, traded=tomorrow, curve=revised_curve)
    early = pl.col("session") <= 23
    assert before.filter(early).equals(build_features(revised).filter(early))
    rows = before.filter(pl.col("session") == 23)
    assert rows["ts_code"].to_list() == ["01.SH", "02.SH"]
    assert rows["curve_source_date"].to_list() == [original.dates[22]] * 2
    assert rows["ytm_source_date"].to_list() == [original.dates[22]] * 2


def test_five_day_label_credits_coupon_after_entry_and_requires_exit_quote():
    sample = market()
    p = sample.traded.copy()
    p[26, 0] = 101
    p[26, 2] = np.nan
    events = {21: (ContractEvent("A", sample.dates[21], "interest", 5, "notice", False),),
              24: (ContractEvent("A", sample.dates[24], "interest", 2, "notice", False),)}
    sample = replace(sample, traded=p, events=events)
    day = attach_labels(sample, build_features(sample)).filter(pl.col("session") == 20)
    assert day["return_5d"].to_list() == [pytest.approx(0.03), None]
    assert day["exit_date"].to_list() == [sample.dates[26]] * 2
    assert day["label_status"].to_list() == ["valid", "missing_exit_quote"]


def test_contract_events_prefer_notice_and_reject_conflict():
    sample = market()
    calendar = np.array([sample.dates[20], sample.dates[23]], dtype="datetime64[D]")
    dates = [sample.dates[21]] * 2
    frame = pl.DataFrame(dict(issue_key=["A", "A"], cashflow_date=dates,
                             cashflow_type=["interest", "interest"],
                             amount_cny_per_100_face=[2.0, 2.0],
                             date_status=["calculated_nominal_unadjusted", "issuer_notice_nominal"],
                             settlement_verified=["False", "False"]))
    result, count = contract_events(frame, calendar)
    assert count["duplicate_rows"] == 1
    assert result[1][0].date_status == "issuer_notice_nominal"
    conflict = frame.with_columns(pl.Series("amount_cny_per_100_face", [2., 3.]))
    with pytest.raises(ValueError, match="conflicting"):
        contract_events(conflict, calendar)


def test_ledger_preserves_unsold_position_and_credits_cashflows_once():
    sample = market()
    p = sample.traded.copy()
    p[25, 0] = np.nan
    event_day = sample.dates[26]
    events = {26: (ContractEvent("A", event_day, "principal", 100, "notice", False),
                   ContractEvent("A", event_day, "interest", 2, "notice", False))}
    sample = replace(sample, traded=p, events=events)
    signals = (19, 24)
    nav, orders, cashflows, positions = run_account(
        sample, {19: (0,), 24: (2,)}, signals, sample.dates[20], sample.dates[27])
    assert len(orders) == 3
    assert [r["status"] for r in orders] == ["filled", "no_trade_quote", "filled"]
    assert orders[0]["fee"] == pytest.approx(INITIAL / 10 * FEE)
    assert {r["issue_key"] for r in positions if r["date"] == sample.dates[25]} == {"A", "B"}
    assert {r["issue_key"] for r in positions if r["date"] == event_day} == {"B"}
    assert [r["kind"] for r in cashflows] == ["interest", "principal"]
    assert [r["cash"] for r in cashflows] == [2000.0, 100000.0]
    assert verify_book(nav, orders, cashflows, positions)["max_nav_error"] < 1e-6


def test_ledger_keeps_original_venue_when_representative_changes():
    sample = market()
    start, end = sample.dates[20], sample.dates[31]
    signals = candidate_sessions(sample, start, end)
    assert signals == (19, 24, 29)
    nav, _, _, positions = run_account(
        sample, {19: (0,), 24: (1,), 29: (1,)}, signals, start, end)
    assert {r["code"] for r in positions} == {"01.SH"}
    assert min(row["cash"] for row in nav) > 0


def test_quintile_rounds_up_and_uses_dynamic_equal_weights():
    sample = market()
    scores = pl.DataFrame(dict(session=[19] * 6, signal_date=[sample.dates[19]] * 6,
                               ts_code=list("ABCDEF"), issue_key=list("ABCDEF"),
                               column=list(range(6)), huber=[6, 4, 5, 3, 2, 1],
                               version_year=[2020] * 6))
    selection, _ = _lists(scores, "huber", quintile=True)
    assert selection == {19: (0, 2)}
    nav, orders, flows, positions = run_account(
        sample, selection, (19,), sample.dates[20], sample.dates[21],
        slots_by_signal={19: 2})
    assert [r["requested_units"] for r in orders] == [INITIAL / 2 / 100] * 2
    assert nav[0]["cash"] == pytest.approx(0, abs=1e-8)
    assert verify_book(nav, orders, flows, positions)["max_nav_error"] < 1e-6
