"""Paired core comparisons pinned on hand-built backtest artifacts (design §14.1).

The fixtures deliberately give one strategy an extra date so alignment, dropped
date reporting and the recomputation of every metric on the intersection are
observable rather than assumed.
"""

from __future__ import annotations

import dataclasses
import datetime as dt

import polars as pl
import pytest

from cvar_portfolio.backtest.engine import BacktestArtifacts
from cvar_portfolio.contracts import ArtifactManifest
from cvar_portfolio.evaluation.comparisons import (
    CORE_STRATEGIES,
    PRIMARY_RISK_METRICS,
    SECONDARY_RETURN_METRICS,
    ComparisonBundle,
    build_core_comparisons,
)
from cvar_portfolio.evaluation.metrics import (
    MetricSet,
    build_weekly_returns,
    compute_metrics,
)

DAY = dt.timedelta(days=1)
DATES = [dt.date(2024, 1, 1) + index * DAY for index in range(4)]


def _calendar() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "trade_date": DATES,
            "week_id": [f"W{index // 2}" for index in range(len(DATES))],
        },
        schema_overrides={"trade_date": pl.Date, "week_id": pl.String},
    )


def _manifest(name: str, dates: list[dt.date]) -> ArtifactManifest:
    return ArtifactManifest(
        path=f"artifacts/stage4/backtest/{name}",
        as_of_date=dates[-1],
        schema_version="test",
        config_hash="0" * 64,
        content_hash="0" * 64,
        byte_size=0,
        row_count=0,
        date_range=(dates[0], dates[-1]),
    )


def _artifacts(
    name: str,
    returns: list[float],
    *,
    dates: list[dt.date] | None = None,
    target_violation: float = 0.0,
    actual_violation: float = 0.0,
    budget: float = 0.05,
) -> BacktestArtifacts:
    used = list(DATES if dates is None else dates)[: len(returns)]
    navs: list[float] = []
    nav = 1.0
    for value in returns:
        nav *= 1.0 + value
        navs.append(nav)
    daily = pl.DataFrame(
        {
            "trade_date": used,
            "nav": navs,
            "daily_return": returns,
            "cash": [0.5 * value for value in navs],
            "cost": [0.0] * len(used),
        },
        schema_overrides={"trade_date": pl.Date},
    )
    audit = pl.DataFrame(
        {
            "signal_date": used,
            "budget": [budget] * len(used),
            "target_violation": [target_violation] * len(used),
            "actual_violation": [actual_violation] * len(used),
        },
        schema_overrides={"signal_date": pl.Date},
    )
    targets = pl.DataFrame(
        {
            "signal_date": used,
            "ts_code": ["A"] * len(used),
            "target_weight": [0.5] * len(used),
            "cash_weight": [0.5] * len(used),
        },
        schema_overrides={"signal_date": pl.Date},
    )
    actuals = pl.DataFrame(
        {
            "trade_date": used,
            "ts_code": ["A"] * len(used),
            "actual_weight": [0.5] * len(used),
        },
        schema_overrides={"trade_date": pl.Date},
    )
    trades = pl.DataFrame(
        {
            "exec_date": used,
            "filled_notional": [0.1] * len(used),
            "unfilled_notional": [0.0] * len(used),
        },
        schema_overrides={"exec_date": pl.Date},
    )
    solves = pl.DataFrame(
        {
            "signal_date": used,
            "solver_status": ["optimal"] * len(used),
            "cvar_budget_violation": [0.0] * len(used),
            "fallback_reason": [""] * len(used),
        },
        schema_overrides={"signal_date": pl.Date},
    )
    return BacktestArtifacts(
        daily=daily,
        targets=targets,
        actuals=actuals,
        trades=trades,
        solves=solves,
        cvar_audit=audit,
        manifest=_manifest(name, used),
    )


def _runs(
    *,
    main: list[float] | None = None,
    static: list[float] | None = None,
    factor: list[float] | None = None,
    soft: list[float] | None = None,
    main_dates: list[dt.date] | None = None,
    static_dates: list[dt.date] | None = None,
) -> dict[str, BacktestArtifacts]:
    return {
        "main": _artifacts("main", main or [-0.01, 0.0], dates=main_dates),
        "static_cvar": _artifacts(
            "static_cvar", static or [-0.02, 0.0], dates=static_dates
        ),
        "factor_alpha": _artifacts("factor_alpha", factor or [-0.03, 0.0]),
        "soft_cvar": _artifacts("soft_cvar", soft or [-0.04, 0.0]),
    }


def test_missing_core_strategy_raises_a_named_key_error() -> None:
    runs = _runs()
    del runs["soft_cvar"]

    with pytest.raises(KeyError, match="soft_cvar"):
        build_core_comparisons(runs, calendar=_calendar())


def test_three_comparisons_name_their_ids_and_controls() -> None:
    bundle = build_core_comparisons(_runs(), calendar=_calendar())

    assert isinstance(bundle, ComparisonBundle)
    assert [item.comparison_id for item in bundle.comparisons] == [
        "regime_value",
        "alpha_value",
        "hard_vs_soft",
    ]
    assert [item.treatment for item in bundle.comparisons] == ["main"] * 3
    assert [item.control for item in bundle.comparisons] == [
        "static_cvar",
        "factor_alpha",
        "soft_cvar",
    ]
    for item in bundle.comparisons:
        assert item.hypothesis
        assert item.common_start == DATES[0]
        assert item.common_end == DATES[1]
        assert set(item.primary_risk_metrics) == set(PRIMARY_RISK_METRICS)
        assert set(item.secondary_return_metrics) == set(SECONDARY_RETURN_METRICS)
    metric_fields = {field.name for field in dataclasses.fields(MetricSet)}
    assert set(PRIMARY_RISK_METRICS) <= metric_fields
    assert set(SECONDARY_RETURN_METRICS) <= metric_fields
    assert set(CORE_STRATEGIES) == {
        "main",
        "static_cvar",
        "factor_alpha",
        "soft_cvar",
    }


def test_alignment_drops_unpaired_dates_and_reports_them() -> None:
    runs = _runs(
        main=[-0.01, -0.02, -0.50],
        static=[-0.01, -0.02],
        main_dates=DATES[:3],
        static_dates=DATES[:2],
    )

    bundle = build_core_comparisons(runs, calendar=_calendar())
    regime = bundle.comparisons[0]

    assert regime.common_start == DATES[0]
    assert regime.common_end == DATES[1]
    assert regime.dropped_dates == {"main": 1, "static_cvar": 0}
    table = bundle.alignment_table.filter(pl.col("comparison_id") == "regime_value")
    assert table["strategy"].to_list() == ["main", "static_cvar"]
    assert table["n_common_dates"].to_list() == [2, 2]
    assert table["n_dropped"].to_list() == [1, 0]


def test_metrics_are_recomputed_on_the_intersection_not_the_full_sample() -> None:
    runs = _runs(
        main=[-0.01, -0.02, -0.50],
        static=[-0.01, -0.02],
        main_dates=DATES[:3],
        static_dates=DATES[:2],
    )
    full = compute_metrics(
        runs["main"].daily,
        build_weekly_returns(runs["main"].daily, _calendar()),
        audit=runs["main"].cvar_audit,
    )

    bundle = build_core_comparisons(runs, calendar=_calendar())
    aligned = bundle.comparisons[0].treatment_metrics

    assert full.realized_daily_cvar_95 == pytest.approx(0.50)
    assert aligned.realized_daily_cvar_95 == pytest.approx(0.02)
    assert aligned.n_days == 2
    assert aligned.start == DATES[0]
    assert aligned.end == DATES[1]


def test_differences_are_treatment_minus_control() -> None:
    runs = _runs(
        main=[-0.01, 0.0],
        static=[-0.05, 0.0],
        factor=[-0.02, 0.0],
        soft=[-0.03, 0.0],
    )

    bundle = build_core_comparisons(runs, calendar=_calendar())
    regime, alpha, hard_soft = bundle.comparisons

    assert regime.differences["realized_daily_cvar_95"] == pytest.approx(-0.04)
    assert alpha.differences["realized_daily_cvar_95"] == pytest.approx(-0.01)
    assert hard_soft.differences["realized_daily_cvar_95"] == pytest.approx(-0.02)
    assert regime.differences["max_drawdown"] == pytest.approx(
        regime.treatment_metrics.max_drawdown - regime.control_metrics.max_drawdown
    )


def test_metric_table_lists_each_strategy_once_in_long_form() -> None:
    bundle = build_core_comparisons(_runs(), calendar=_calendar())

    assert bundle.metric_table.columns == ["strategy", "metric", "value"]
    assert set(bundle.metric_table["strategy"].to_list()) == set(CORE_STRATEGIES)
    pairs = bundle.metric_table.select(["strategy", "metric"]).unique()
    assert pairs.height == bundle.metric_table.height
    assert "n_days" not in bundle.metric_table["metric"].to_list()


def test_stress_metrics_stay_none_without_regime_states() -> None:
    bundle = build_core_comparisons(_runs(), calendar=_calendar())

    for item in bundle.comparisons:
        assert item.treatment_metrics.stress_cvar is None
        assert item.control_metrics.stress_max_drawdown is None
