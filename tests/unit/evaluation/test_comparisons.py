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
    METADATA_FIELDS,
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


def _calendar(dates: list[dt.date] | None = None) -> pl.DataFrame:
    used = DATES if dates is None else dates
    return pl.DataFrame(
        {
            "trade_date": used,
            "week_id": [f"W{index // 2}" for index in range(len(used))],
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
    actual_violations: list[float] | None = None,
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
    actual_rows = (
        [actual_violation] * len(used)
        if actual_violations is None
        else actual_violations
    )
    audit = pl.DataFrame(
        {
            "signal_date": used,
            "budget": [budget] * len(used),
            "target_violation": [target_violation] * len(used),
            "actual_violation": actual_rows,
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
            "side": ["buy"] * len(used),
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


def test_actual_layer_is_filtered_on_its_execution_date() -> None:
    # main covers five days, static the middle three, so the common slice is
    # days[1..3]. The audit row whose signal is days[0] executes on days[1] and
    # belongs to the slice; the row whose signal is days[3] executes on days[4]
    # and must not leak its 0.9 violation into the slice.
    days = [DATES[0] + index * DAY for index in range(5)]
    runs = {
        "main": _artifacts(
            "main",
            [-0.01] * 5,
            dates=days,
            actual_violations=[0.0, 0.0, 0.0, 0.9, 0.9],
        ),
        "static_cvar": _artifacts("static_cvar", [-0.01] * 3, dates=days[1:4]),
        "factor_alpha": _artifacts("factor_alpha", [-0.01, 0.0]),
        "soft_cvar": _artifacts("soft_cvar", [-0.01, 0.0]),
    }

    bundle = build_core_comparisons(runs, calendar=_calendar(days))
    regime = bundle.comparisons[0]

    assert regime.common_start == days[1]
    assert regime.common_end == days[3]
    # The slice's actual layer holds the executions on days[1], days[2] and
    # days[3] -- the audit rows signalled on days[0], days[1] and days[2], all
    # compliant. The row signalled on days[3] executes on days[4] and is out.
    assert regime.treatment_metrics.actual_violation_max == pytest.approx(0.0)
    assert regime.treatment_metrics.actual_violation_frequency == 0.0

    main_row = bundle.alignment_table.filter(
        (pl.col("comparison_id") == "regime_value")
        & (pl.col("strategy") == "main")
    )
    assert main_row["n_target_audit_rows"].to_list() == [3]
    assert main_row["n_actual_audit_rows"].to_list() == [3]

    static_row = bundle.alignment_table.filter(
        (pl.col("comparison_id") == "regime_value")
        & (pl.col("strategy") == "static_cvar")
    )
    # static_cvar's audit only covers days[1..3]; its last signal never
    # executes inside the run, so the actual layer keeps two of its three rows.
    assert static_row["n_target_audit_rows"].to_list() == [3]
    assert static_row["n_actual_audit_rows"].to_list() == [2]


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

    assert full.realized_daily_cvar == pytest.approx(0.50)
    assert aligned.realized_daily_cvar == pytest.approx(0.02)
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

    assert regime.differences["realized_daily_cvar"] == pytest.approx(-0.04)
    assert alpha.differences["realized_daily_cvar"] == pytest.approx(-0.01)
    assert hard_soft.differences["realized_daily_cvar"] == pytest.approx(-0.02)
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


def test_metric_table_carries_both_measured_flags() -> None:
    # The audit fixtures supply target and actual violations, so the solver
    # layers are measured (1.0); two days cannot fill the 252-day realised
    # window, so that layer is unmeasured (0.0). Without these rows a report
    # could not tell a "not measured" zero from a compliant one.
    bundle = build_core_comparisons(_runs(), calendar=_calendar())
    table = bundle.metric_table

    for flag in ("audit_layers_measured", "realized_layer_measured"):
        rows = table.filter(pl.col("metric") == flag)
        assert rows["strategy"].to_list() == list(CORE_STRATEGIES)
        expected = 1.0 if flag == "audit_layers_measured" else 0.0
        assert rows["value"].to_list() == [expected] * len(CORE_STRATEGIES)


def test_metric_metadata_is_neither_a_difference_nor_a_metric_row() -> None:
    """``cvar_alpha``/``cvar_window`` describe the computation, not an outcome.

    Every strategy carries the same confidence level and window, so the ``0.95``
    that leaked into ``differences`` and into the long-form table was a constant
    posing as a measured difference. ``cvar_window`` is an int and never leaked,
    which made the pair look inconsistent as well. The exclusion must not be
    overbroad: the realised CVaR itself has to stay in both places.
    """
    metric_fields = {field.name for field in dataclasses.fields(MetricSet)}
    assert METADATA_FIELDS == {"cvar_alpha", "cvar_window"}
    assert METADATA_FIELDS <= metric_fields

    bundle = build_core_comparisons(_runs(), calendar=_calendar())
    rows = set(bundle.metric_table["metric"].to_list())

    for item in bundle.comparisons:
        assert "cvar_alpha" not in item.differences
        assert "cvar_window" not in item.differences
        assert "realized_daily_cvar" in item.differences
    assert "cvar_alpha" not in rows
    assert "cvar_window" not in rows
    assert "realized_daily_cvar" in rows


def test_stress_metrics_stay_none_without_regime_states() -> None:
    bundle = build_core_comparisons(_runs(), calendar=_calendar())

    for item in bundle.comparisons:
        assert item.treatment_metrics.stress_cvar is None
        assert item.control_metrics.stress_max_drawdown is None
