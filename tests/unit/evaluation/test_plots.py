"""Report figures: pinned registry, layer labels, null-not-zero and determinism.

The figures are drawn from :class:`~cvar_portfolio.evaluation.report.ReportRun`
tables (NAV, cash, regime, turnover) plus the core comparison bundle, because a
``ComparisonBundle`` alone carries no path to plot. The tests therefore build
the same small synthetic runs the integration fixture uses, at a size that
keeps two full builds cheap.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from cvar_portfolio.backtest.engine import BacktestArtifacts
from cvar_portfolio.contracts import ArtifactManifest, sha256_file
from cvar_portfolio.evaluation import plots
from cvar_portfolio.evaluation.bootstrap import (
    BOOTSTRAP_METRICS,
    paired_stationary_bootstrap,
)
from cvar_portfolio.evaluation.comparisons import (
    CORE_STRATEGIES,
    build_core_comparisons,
)
from cvar_portfolio.evaluation.report import ReportRun
from cvar_portfolio.pipeline.run import RunManifest

DAY = dt.timedelta(days=1)

#: ``(drift, amplitude)`` of the synthetic daily-return pattern per strategy.
PROFILES = {
    "main": (0.0020, 0.010),
    "static_cvar": (0.0015, 0.009),
    "factor_alpha": (0.0010, 0.008),
    "soft_cvar": (0.0200, 0.012),
}

_CYCLE = (1.0, -0.8, 0.6, -0.4)


def _days(count: int) -> list[dt.date]:
    return [dt.date(2024, 1, 1) + index * DAY for index in range(count)]


def _calendar(days: list[dt.date]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "trade_date": days,
            "week_id": [day.isocalendar().week for day in days],
        },
        schema={"trade_date": pl.Date, "week_id": pl.Int64},
    )


def _daily(days: list[dt.date], label: str) -> pl.DataFrame:
    drift, amplitude = PROFILES[label]
    returns = [0.0] + [
        drift + amplitude * _CYCLE[index % len(_CYCLE)]
        for index in range(1, len(days))
    ]
    nav: list[float] = [1_000_000.0]
    for value in returns[1:]:
        nav.append(nav[-1] * (1.0 + value))
    return pl.DataFrame(
        {
            "trade_date": days,
            "nav": nav,
            "daily_return": returns,
            "cash": [value * 0.4 for value in nav],
            "gross_exposure": [0.6] * len(days),
            "cost": [value * 0.00005 for value in nav],
            "is_signal_date": [day.weekday() == 4 for day in days],
            "stale_positions": [0] * len(days),
            "zero_written": [[] for _ in days],
        }
    )


def _signal_dates(days: list[dt.date]) -> list[dt.date]:
    return [day for index, day in enumerate(days) if index % 4 == 0]


def _audit(days: list[dt.date]) -> pl.DataFrame:
    signals = _signal_dates(days)
    return pl.DataFrame(
        {
            "signal_date": signals,
            "budget": [0.02] * len(signals),
            "target_cvar": [0.015] * len(signals),
            "actual_cvar": [0.018] * len(signals),
            "target_violation": [0.0] * len(signals),
            "actual_violation": [0.0] * len(signals),
            "scale": [1.0] * len(signals),
            "scale_as_of": signals,
            "scale_rows": [252] * len(signals),
        }
    )


def _regime(days: list[dt.date]) -> pl.DataFrame:
    signals = _signal_dates(days)
    return pl.DataFrame(
        {
            "signal_date": signals,
            "p_low": [0.1] * len(signals),
            "p_normal": [0.3] * len(signals),
            "p_stress": [0.6] * len(signals),
            "state": ["stress"] * len(signals),
        }
    )


def _manifest(label: str) -> RunManifest:
    return RunManifest(
        run_id=f"run-{label}",
        label=label,
        kind="core",
        dimension=None,
        config_hash="a" * 16,
        strategy_hash="b" * 16,
        code_hash="c" * 64,
        source_hash=None,
        stages=(),
        artifacts=(),
    )


def _run(label: str, days: list[dt.date]) -> ReportRun:
    daily = _daily(days, label)
    calendar = _calendar(days)
    return ReportRun(
        manifest=_manifest(label),
        daily=daily,
        regime=_regime(days),
        cvar_audit=_audit(days),
        calendar=calendar,
    )


def _runs(days: list[dt.date]) -> dict[str, ReportRun]:
    return {label: _run(label, days) for label in CORE_STRATEGIES}


def _artifact(label: str, days: list[dt.date]) -> ArtifactManifest:
    return ArtifactManifest(
        path=f"artifacts/{label}",
        as_of_date=days[-1],
        schema_version="test",
        config_hash="0" * 64,
        content_hash="0" * 64,
        byte_size=0,
        row_count=0,
        date_range=(days[0], days[-1]),
    )


def _bundle(runs: dict[str, ReportRun], days: list[dt.date]):
    artifacts = {
        label: BacktestArtifacts(
            daily=run.daily,
            targets=pl.DataFrame(),
            # ``build_core_comparisons`` filters actuals on trade_date even when
            # the frame is empty, so the schema must carry the column.
            actuals=pl.DataFrame(schema={"trade_date": pl.Date}),
            trades=pl.DataFrame(),
            solves=pl.DataFrame(),
            cvar_audit=run.cvar_audit,
            manifest=_artifact(label, days),
        )
        for label, run in runs.items()
    }
    return build_core_comparisons(
        artifacts, calendar=_calendar(days), risk_free=0.0
    )


def _bootstrap(runs: dict[str, ReportRun], days: list[dt.date]):
    treatment = runs["main"].daily["daily_return"].to_numpy()
    control = runs["soft_cvar"].daily["daily_return"].to_numpy()
    return {
        "hard_vs_soft": {
            metric: paired_stationary_bootstrap(
                treatment,
                control,
                mean_block=3,
                repetitions=10,
                seed=7,
                metrics=[metric],
                dates=days,
                confidence=0.95,
            )
            for metric in BOOTSTRAP_METRICS
        }
    }


@pytest.fixture(scope="module")
def days() -> list[dt.date]:
    return _days(40)


@pytest.fixture(scope="module")
def runs(days: list[dt.date]) -> dict[str, ReportRun]:
    return _runs(days)


@pytest.fixture(scope="module")
def bundle(runs: dict[str, ReportRun], days: list[dt.date]):
    return _bundle(runs, days)


@pytest.fixture(scope="module")
def bootstrap(runs: dict[str, ReportRun], days: list[dt.date]):
    return _bootstrap(runs, days)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_figure_registry_is_pinned() -> None:
    assert plots.REQUIRED_FIGURES == (
        "nav_gross_net",
        "drawdown_gross_net",
        "rolling_cvar_budget",
        "regime_probabilities",
        "cash_exposure",
        "turnover_cost_fill",
        "comparison_intervals",
    )
    assert list(plots.FIGURES) == list(plots.REQUIRED_FIGURES)
    for figure_id in plots.REQUIRED_FIGURES:
        spec = plots.FIGURES[figure_id]
        assert spec.figure_id == figure_id
        assert spec.title.strip()
        assert spec.x_label.strip()
        assert spec.y_label.strip()
        assert spec.series_labels
        assert all(label.strip() for label in spec.series_labels)
        assert spec.unit.strip()


def test_legend_names_the_gross_net_and_cvar_layers() -> None:
    for figure_id in ("nav_gross_net", "drawdown_gross_net"):
        labels = plots.FIGURES[figure_id].series_labels
        assert "net" in labels
        assert "gross" in labels
    labels = plots.FIGURES["rolling_cvar_budget"].series_labels
    for layer in ("target", "actual", "realized"):
        assert layer in labels


# --------------------------------------------------------------------------- #
# Null, never zero
# --------------------------------------------------------------------------- #
def test_unmeasured_realized_layer_is_null_not_zero() -> None:
    short_days = _days(3)
    short = _run("main", short_days)
    frame = plots.rolling_cvar_frame(short, alpha=0.95, window=5)
    assert frame.columns == [
        "trade_date",
        "realized_cvar",
        "target",
        "actual",
        "realized",
    ]
    assert frame["realized_cvar"].null_count() == frame.height
    assert frame["realized"].null_count() == frame.height
    # A zero would read as "compliant"; every cell must be unknown instead.
    assert frame["realized_cvar"].drop_nulls().len() == 0
    assert frame["target"].null_count() == 0


def test_measured_realized_layer_is_populated(days: list[dt.date]) -> None:
    run = _run("main", days)
    frame = plots.rolling_cvar_frame(run, alpha=0.95, window=10)
    assert frame["realized_cvar"].null_count() == 9
    values = frame["realized_cvar"].drop_nulls()
    assert values.len() == frame.height - 9
    assert float(values.max()) > 0.0
    assert frame["realized"].drop_nulls().len() > 0


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #
def test_build_figures_writes_seven_pngs(
    tmp_path: Path,
    runs: dict[str, ReportRun],
    bundle,
    bootstrap,
) -> None:
    output = tmp_path / "figures"
    manifests = plots.build_figures(
        runs, bundle, output, bootstrap=bootstrap
    )
    assert len(manifests) == len(plots.REQUIRED_FIGURES)
    for manifest, figure_id in zip(manifests, plots.REQUIRED_FIGURES):
        path = output / f"{figure_id}.png"
        assert path.is_file()
        assert path.suffix == ".png"
        assert manifest.path.endswith(f"{figure_id}.png")
        assert manifest.content_hash == sha256_file(path)
        assert manifest.byte_size == path.stat().st_size


def test_two_builds_are_byte_identical(
    tmp_path: Path,
    runs: dict[str, ReportRun],
    bundle,
    bootstrap,
) -> None:
    first = plots.build_figures(
        runs, bundle, tmp_path / "a", bootstrap=bootstrap
    )
    second = plots.build_figures(
        runs, bundle, tmp_path / "b", bootstrap=bootstrap
    )
    assert [item.content_hash for item in first] == [
        item.content_hash for item in second
    ]
    assert [item.byte_size for item in first] == [
        item.byte_size for item in second
    ]


def test_comparison_intervals_without_bootstrap_still_builds(
    tmp_path: Path,
    runs: dict[str, ReportRun],
    bundle,
) -> None:
    manifests = plots.build_figures(
        runs, bundle, tmp_path / "no-bootstrap", bootstrap=None
    )
    assert len(manifests) == len(plots.REQUIRED_FIGURES)
    assert (tmp_path / "no-bootstrap" / "comparison_intervals.png").is_file()


def test_interval_figure_labels_one_entry_per_comparison_metric(
    tmp_path: Path,
    runs: dict[str, ReportRun],
    bundle,
    bootstrap,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each (comparison, metric) gets its own row, label and value.

    A result carries the metrics it was computed for, and the drawer emits only
    the metric being looked up, so the y labels cannot drift out of step with
    the plotted values and a result registered under two metric keys cannot
    contribute its metrics twice. ``_save`` is captured instead of writing a
    PNG.
    """
    captured: list[list[str]] = []

    def record(fig, path) -> None:
        captured.append(
            [
                label.get_text()
                for ax in fig.axes
                for label in ax.get_yticklabels()
            ]
        )
        plots.plt.close(fig)

    monkeypatch.setattr(plots, "_save", record)
    plots._draw_intervals(
        tmp_path / "intervals.png",
        plots.FIGURES["comparison_intervals"],
        runs,
        bundle,
        bootstrap,
        0.95,
        252,
    )

    # The same two-metric result is registered under both of its metric keys.
    treatment = runs["main"].daily["daily_return"].to_numpy()
    control = runs["soft_cvar"].daily["daily_return"].to_numpy()
    shared_metrics = ("sharpe", "max_drawdown")
    shared = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=3,
        repetitions=10,
        seed=7,
        metrics=list(shared_metrics),
        dates=_days(40),
        confidence=0.95,
    )
    doubled = {
        "hard_vs_soft": {
            **bootstrap["hard_vs_soft"],
            **{metric: shared for metric in shared_metrics},
        }
    }
    plots._draw_intervals(
        tmp_path / "intervals-doubled.png",
        plots.FIGURES["comparison_intervals"],
        runs,
        bundle,
        doubled,
        0.95,
        252,
    )

    expected = [
        [f"hard_vs_soft:{metric}" for metric in BOOTSTRAP_METRICS]
    ]
    assert shared.metrics == shared_metrics
    assert captured == [*expected, *expected]
