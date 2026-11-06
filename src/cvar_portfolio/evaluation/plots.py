"""Deterministic report figures for the Stage 5 evaluation.

The plan sketched ``build_figures(bundle, output_dir)``, but a
:class:`~cvar_portfolio.evaluation.comparisons.ComparisonBundle` carries only
aligned metric sets and long-form tables -- it has no path to draw. Task 4's
controller therefore overrides that signature with the richer one implemented
here::

    build_figures(runs, comparisons, output_dir, *, bootstrap=None, ...)

where ``runs`` maps a run label to its :class:`~cvar_portfolio.evaluation.report.ReportRun`
(imported only under ``TYPE_CHECKING`` so this module never imports
``report.py`` at run time and the dependency stays ``report -> plots``).

Determinism
-----------
Everything that leaks into the PNG is pinned: the Agg backend is selected
before ``pyplot`` is imported, a fixed ``rcParams`` subset (font family,
sizes, figure size, ``dpi=150``, ``savefig.bbox="tight"``) is applied, and
``savefig`` writes ``metadata={"Software": "cvar-portfolio"}`` so the default
matplotlib version string is not embedded. Titles never contain dates or
wall-clock stamps, series are drawn in a fixed order (``CORE_STRATEGIES``),
and dates are formatted numerically (``%Y-%m-%d``), so two builds of the same
inputs are byte-identical.

Null, never zero
----------------
The realized CVaR layer is *not measured* until a full ``cvar.scenarios``
window exists. :func:`rolling_cvar_frame` keeps those cells null and the
figure omits the series with a "not measured" note; plotting a zero would read
as "compliant" in a risk report.
"""

from __future__ import annotations

import datetime as dt
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Final

import matplotlib

matplotlib.use("Agg")  # noqa: E402 - must precede the pyplot import

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from ..contracts import ArtifactManifest  # noqa: E402
from ..paths import resolve_output  # noqa: E402
from ..risk import empirical_cvar  # noqa: E402
from .bootstrap import BOOTSTRAP_METRICS, BootstrapResult  # noqa: E402
from .comparisons import CORE_STRATEGIES, ComparisonBundle  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover - typing only (report imports this module)
    from .report import ReportRun

__all__ = [
    "FIGURES",
    "REQUIRED_FIGURES",
    "FigureSpec",
    "build_figures",
    "rolling_cvar_frame",
]

#: Fixed rcParams subset: nothing OS- or locale-dependent reaches the bytes.
_RC: Final[dict[str, object]] = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.figsize": (8.0, 4.5),
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.unicode_minus": False,
}
matplotlib.rcParams.update(_RC)

#: Fallback schema tag when the caller does not supply one.
_FALLBACK_SCHEMA = "report-v1"


@dataclass(frozen=True, slots=True)
class FigureSpec:
    """One required figure: id, labels and the series it draws.

    ``series_labels`` names *every* series the drawer adds to the legend, in
    drawing order; the registry is what the integration test pins, so a drawer
    and its declaration cannot drift apart silently.
    """

    figure_id: str
    title: str
    x_label: str
    y_label: str
    series_labels: tuple[str, ...]
    unit: str


FIGURES: Final[dict[str, FigureSpec]] = {
    "nav_gross_net": FigureSpec(
        figure_id="nav_gross_net",
        title="Core strategies: net and gross NAV",
        x_label="trade date",
        y_label="NAV (normalised to 1.0)",
        series_labels=("net", "gross"),
        unit="ratio",
    ),
    "drawdown_gross_net": FigureSpec(
        figure_id="drawdown_gross_net",
        title="Core strategies: drawdown of net and gross NAV",
        x_label="trade date",
        y_label="drawdown (loss-signed)",
        series_labels=("net", "gross"),
        unit="share",
    ),
    "rolling_cvar_budget": FigureSpec(
        figure_id="rolling_cvar_budget",
        title="Main run: rolling empirical CVaR and the two budget layers",
        x_label="trade date",
        y_label="daily CVaR / violation (loss)",
        series_labels=("realized_cvar", "target", "actual", "realized"),
        unit="daily_loss",
    ),
    "regime_probabilities": FigureSpec(
        figure_id="regime_probabilities",
        title="Main run: market-state probabilities at signal dates",
        x_label="signal date",
        y_label="probability",
        series_labels=("p_low", "p_normal", "p_stress"),
        unit="probability",
    ),
    "cash_exposure": FigureSpec(
        figure_id="cash_exposure",
        title="Main run: cash weight and gross exposure",
        x_label="trade date",
        y_label="share of NAV",
        series_labels=("cash", "gross_exposure"),
        unit="share",
    ),
    "turnover_cost_fill": FigureSpec(
        figure_id="turnover_cost_fill",
        title="Main run: turnover, cost and fill rate by signal date",
        x_label="signal date",
        y_label="turnover (share), cost (bp), fill rate (share)",
        series_labels=("turnover", "cost_bps", "fill_rate"),
        unit="mixed (share, bp, share)",
    ),
    "comparison_intervals": FigureSpec(
        figure_id="comparison_intervals",
        title="Core comparisons: treatment - control with the 95% interval",
        x_label="treatment - control",
        y_label="comparison / bootstrap metric",
        series_labels=("observed", "ci_low", "ci_high"),
        unit="metric units",
    ),
}

#: Required figure ids, in registry order.
REQUIRED_FIGURES: Final[tuple[str, ...]] = tuple(FIGURES)


# --------------------------------------------------------------------------- #
# Rolling CVaR layer
# --------------------------------------------------------------------------- #
def rolling_cvar_frame(
    run: "ReportRun", *, alpha: float, window: int
) -> pl.DataFrame:
    """Rolling empirical CVaR against the two audit budget layers.

    Columns, in this order:

    * ``trade_date`` -- every valued day of the run;
    * ``realized_cvar`` -- :func:`cvar_portfolio.risk.empirical_cvar` of the
      trailing ``window`` daily returns, **null** until the window is full;
    * ``target`` / ``actual`` -- ``target_cvar`` / ``actual_cvar`` of the most
      recent signal-date audit row at or before the trade date (as-of);
    * ``realized`` -- ``max(0, realized_cvar - budget)`` of the most recent
      audit budget, **null** wherever either input is unmeasured.

    A cell is null, never zero: a zero violation would read as compliance.
    """
    if window < 1:
        raise ValueError(f"window must be positive, got {window}")
    daily = run.daily.sort("trade_date")
    if daily.height == 0:
        raise ValueError("cannot build a rolling CVaR frame from an empty daily table")
    dates = daily["trade_date"].to_list()
    returns = np.asarray(daily["daily_return"].to_list(), dtype=float)

    realized_cvar: list[float | None] = [None] * len(dates)
    for index in range(window - 1, len(returns)):
        realized_cvar[index] = empirical_cvar(
            returns[index - window + 1 : index + 1], alpha
        )

    audit = run.cvar_audit
    if audit.height and "signal_date" in audit.columns:
        audit = audit.drop_nulls(["signal_date"]).sort("signal_date")
    else:
        audit = pl.DataFrame(
            schema={
                "signal_date": pl.Date,
                "budget": pl.Float64,
                "target_cvar": pl.Float64,
                "actual_cvar": pl.Float64,
            }
        )
    signal_dates = audit["signal_date"].to_list()

    def _as_of(column: str) -> list[float | None]:
        if column not in audit.columns:
            return [None] * len(dates)
        values = audit[column].cast(pl.Float64, strict=False).to_list()
        result: list[float | None] = []
        for day in dates:
            position = bisect_right(signal_dates, day) - 1
            result.append(
                None if position < 0 or values[position] is None
                else float(values[position])
            )
        return result

    target = _as_of("target_cvar")
    actual = _as_of("actual_cvar")
    budget = _as_of("budget")
    realized: list[float | None] = []
    for index, value in enumerate(realized_cvar):
        if value is None or budget[index] is None:
            realized.append(None)
        else:
            realized.append(max(0.0, value - float(budget[index])))

    return pl.DataFrame(
        {
            "trade_date": dates,
            "realized_cvar": realized_cvar,
            "target": target,
            "actual": actual,
            "realized": realized,
        },
        schema_overrides={
            "realized_cvar": pl.Float64,
            "target": pl.Float64,
            "actual": pl.Float64,
            "realized": pl.Float64,
        },
    )


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def _core_runs(runs: Mapping[str, "ReportRun"]) -> list[tuple[str, "ReportRun"]]:
    return [(label, runs[label]) for label in CORE_STRATEGIES if label in runs]


def _main_run(runs: Mapping[str, "ReportRun"]) -> "ReportRun":
    if "main" in runs:
        return runs["main"]
    core = _core_runs(runs)
    if not core:
        raise ValueError("no core strategy run was supplied to the figure builder")
    return core[0][1]


def _date_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")


def _legend(ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(loc="best", frameon=False)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(
        path,
        format="png",
        dpi=150,
        bbox_inches="tight",
        metadata={"Software": "cvar-portfolio"},
    )
    plt.close(fig)


def _nav_series(run: "ReportRun") -> tuple[list[dt.date], np.ndarray, np.ndarray]:
    """Dates, net NAV and gross NAV normalised to 1.0 at the first mark."""
    daily = run.daily.sort("trade_date")
    dates = daily["trade_date"].to_list()
    nav = np.asarray(daily["nav"].to_list(), dtype=float)
    if "cost" in daily.columns:
        cost = np.nan_to_num(
            np.asarray(daily["cost"].to_list(), dtype=float), nan=0.0
        )
    else:
        cost = np.zeros_like(nav)
    if nav.size == 0 or nav[0] <= 0.0:
        raise ValueError("daily NAV is empty or starts non-positive")
    net = nav / nav[0]
    gross_raw = nav + np.cumsum(cost)
    gross = gross_raw / gross_raw[0]
    return dates, net, gross


def _draw_nav(path: Path, spec: FigureSpec, runs, comparisons, bootstrap, alpha, window):
    fig, ax = plt.subplots()
    for label, run in _core_runs(runs):
        dates, net, gross = _nav_series(run)
        net_line, = ax.plot(dates, net, linestyle="-", label=f"{label} net")
        ax.plot(
            dates,
            gross,
            linestyle="--",
            color=net_line.get_color(),
            label=f"{label} gross",
        )
    ax.set_title(spec.title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(spec.y_label)
    _legend(ax)
    _date_axis(ax)
    _save(fig, path)


def _draw_drawdown(path: Path, spec: FigureSpec, runs, comparisons, bootstrap, alpha, window):
    fig, ax = plt.subplots()
    for label, run in _core_runs(runs):
        dates, net, gross = _nav_series(run)
        net_dd = np.maximum.accumulate(net) - net
        net_dd = net_dd / np.maximum.accumulate(net)
        gross_dd = np.maximum.accumulate(gross) - gross
        gross_dd = gross_dd / np.maximum.accumulate(gross)
        net_line, = ax.plot(dates, net_dd, linestyle="-", label=f"{label} net")
        ax.plot(
            dates,
            gross_dd,
            linestyle="--",
            color=net_line.get_color(),
            label=f"{label} gross",
        )
    ax.set_title(spec.title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(spec.y_label)
    ax.set_ylim(bottom=0.0)
    _legend(ax)
    _date_axis(ax)
    _save(fig, path)


def _draw_rolling_cvar(path: Path, spec: FigureSpec, runs, comparisons, bootstrap, alpha, window):
    frame = rolling_cvar_frame(_main_run(runs), alpha=alpha, window=window)
    dates = frame["trade_date"].to_list()
    styles = {
        "realized_cvar": {"linestyle": "-", "linewidth": 1.0},
        "target": {"linestyle": "--"},
        "actual": {"linestyle": ":"},
        "realized": {"linestyle": "-.", "linewidth": 1.2},
    }
    fig, ax = plt.subplots()
    missing: list[str] = []
    for name in spec.series_labels:
        values = frame[name].to_list()
        if all(value is None for value in values):
            missing.append(name)
            continue
        drawn = [np.nan if value is None else float(value) for value in values]
        ax.plot(dates, drawn, label=name, **styles[name])
    ax.set_title(spec.title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(spec.y_label)
    _legend(ax)
    if missing:
        fig.text(
            0.01,
            0.01,
            "not measured (window shorter than cvar.scenarios): "
            + ", ".join(missing),
            fontsize=7,
        )
    _date_axis(ax)
    _save(fig, path)


def _draw_regime(path: Path, spec: FigureSpec, runs, comparisons, bootstrap, alpha, window):
    regime = _main_run(runs).regime
    if regime.height == 0:
        raise ValueError("the main run has no regime probabilities to draw")
    ordered = regime.sort("signal_date")
    dates = ordered["signal_date"].to_list()
    columns = ["p_low", "p_normal", "p_stress"]
    values = [np.asarray(ordered[name].to_list(), dtype=float) for name in columns]
    fig, ax = plt.subplots()
    ax.stackplot(dates, *values, labels=columns)
    ax.set_title(spec.title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(spec.y_label)
    ax.set_ylim(0.0, 1.0)
    _legend(ax)
    _date_axis(ax)
    _save(fig, path)


def _draw_cash(path: Path, spec: FigureSpec, runs, comparisons, bootstrap, alpha, window):
    daily = _main_run(runs).daily.sort("trade_date")
    dates = daily["trade_date"].to_list()
    nav = np.asarray(daily["nav"].to_list(), dtype=float)
    cash = np.asarray(daily["cash"].to_list(), dtype=float)
    gross = np.asarray(daily["gross_exposure"].to_list(), dtype=float)
    # A zero NAV has no cash share: leave it nan rather than dividing by zero.
    cash_share = np.full(nav.shape, np.nan, dtype=float)
    np.divide(cash, nav, out=cash_share, where=nav > 0.0)
    fig, ax = plt.subplots()
    ax.plot(dates, cash_share, label="cash")
    ax.plot(dates, gross, label="gross_exposure")
    ax.set_title(spec.title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(spec.y_label)
    _legend(ax)
    _date_axis(ax)
    _save(fig, path)


def _signal_activity(trades: pl.DataFrame, daily: pl.DataFrame):
    """Per-signal-date turnover, cost (bp of NAV) and fill rate."""
    columns = {
        "signal_date": [],
        "turnover": [],
        "cost_bps": [],
        "fill_rate": [],
    }
    if trades.height == 0 or "signal_date" not in trades.columns:
        return columns
    ordered = daily.sort("trade_date")
    days = ordered["trade_date"].to_list()
    navs = np.asarray(ordered["nav"].to_list(), dtype=float)

    def _nav_as_of(day: dt.date) -> float | None:
        position = bisect_right(days, day) - 1
        return None if position < 0 else float(navs[position])

    filled: dict[dt.date, float] = {}
    unfilled: dict[dt.date, float] = {}
    buys: dict[dt.date, float] = {}
    sells: dict[dt.date, float] = {}
    cost: dict[dt.date, float] = {}
    for row in trades.select(
        ["signal_date", "side", "filled_notional", "unfilled_notional", "cost"]
    ).iter_rows(named=True):
        signal = row["signal_date"]
        if signal is None:
            continue
        notional = abs(float(row["filled_notional"] or 0.0))
        filled[signal] = filled.get(signal, 0.0) + notional
        unfilled[signal] = unfilled.get(signal, 0.0) + abs(
            float(row["unfilled_notional"] or 0.0)
        )
        cost[signal] = cost.get(signal, 0.0) + float(row["cost"] or 0.0)
        if row["side"] == "buy":
            buys[signal] = buys.get(signal, 0.0) + notional
        elif row["side"] == "sell":
            sells[signal] = sells.get(signal, 0.0) + notional
    for signal in sorted(filled):
        nav = _nav_as_of(signal)
        if nav is None or nav <= 0.0:
            continue
        traded = max(buys.get(signal, 0.0), sells.get(signal, 0.0))
        total = filled[signal] + unfilled[signal]
        columns["signal_date"].append(signal)
        columns["turnover"].append(traded / nav)
        columns["cost_bps"].append(cost.get(signal, 0.0) / nav * 1e4)
        columns["fill_rate"].append(
            filled[signal] / total if total > 0.0 else 0.0
        )
    return columns


def _draw_turnover(path: Path, spec: FigureSpec, runs, comparisons, bootstrap, alpha, window):
    run = _main_run(runs)
    activity = _signal_activity(run.trades, run.daily)
    fig, ax = plt.subplots()
    dates = activity["signal_date"]
    if dates:
        ax.plot(dates, activity["turnover"], label="turnover")
        ax.plot(dates, activity["cost_bps"], label="cost_bps")
        ax.plot(dates, activity["fill_rate"], label="fill_rate")
    else:
        fig.text(0.01, 0.01, "no executed trades recorded", fontsize=7)
    ax.set_title(spec.title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(spec.y_label)
    _legend(ax)
    if dates:
        _date_axis(ax)
    _save(fig, path)


def _draw_intervals(path: Path, spec: FigureSpec, runs, comparisons, bootstrap, alpha, window):
    fig, ax = plt.subplots()
    # One row per (comparison, metric) pair: a result registered under several
    # metric keys contributes only the metric being looked up, so the y
    # positions never drift out of step with the values and no label repeats.
    rows: list[tuple[str, str, BootstrapResult]] = []
    if bootstrap:
        for comparison in comparisons.comparisons:
            results = bootstrap.get(comparison.comparison_id, {})
            for metric in BOOTSTRAP_METRICS:
                result = results.get(metric)
                if result is None or metric not in result.metrics:
                    continue
                rows.append(
                    (f"{comparison.comparison_id}:{metric}", metric, result)
                )
    if rows:
        positions = np.arange(len(rows), dtype=float)
        observed = np.asarray([r.observed[m] for _, m, r in rows])
        low = np.asarray([r.ci_low[m] for _, m, r in rows])
        high = np.asarray([r.ci_high[m] for _, m, r in rows])
        # A percentile band can lie entirely on one side of the observed value
        # (maximum drawdown only moves away from zero), so clip the whiskers at
        # zero instead of handing matplotlib a negative length.
        errors = np.vstack(
            [
                np.maximum(observed - low, 0.0),
                np.maximum(high - observed, 0.0),
            ]
        )
        ax.errorbar(
            observed,
            positions,
            xerr=errors,
            fmt="o",
            markersize=3,
            capsize=3,
            linewidth=0.9,
            label="observed with 95% interval",
        )
        ax.set_yticks(positions)
        ax.set_yticklabels([name for name, _, _ in rows], fontsize=7)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_ylim(-0.75, len(rows) - 0.25)
        _legend(ax)
    else:
        ax.axvline(0.0, color="black", linewidth=0.8)
        fig.text(0.01, 0.01, "no bootstrap input", fontsize=7)
    ax.set_title(spec.title)
    ax.set_xlabel(spec.x_label)
    ax.set_ylabel(spec.y_label)
    _save(fig, path)


_DRAWERS: Final[dict[str, Callable[..., None]]] = {
    "nav_gross_net": _draw_nav,
    "drawdown_gross_net": _draw_drawdown,
    "rolling_cvar_budget": _draw_rolling_cvar,
    "regime_probabilities": _draw_regime,
    "cash_exposure": _draw_cash,
    "turnover_cost_fill": _draw_turnover,
    "comparison_intervals": _draw_intervals,
}


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #
def _as_of(runs: Mapping[str, "ReportRun"]) -> dt.date:
    days = [
        run.daily["trade_date"].max()
        for run in runs.values()
        if run.daily.height and "trade_date" in run.daily.columns
    ]
    return max(days) if days else dt.date(1970, 1, 1)


def _config_hash(runs: Mapping[str, "ReportRun"]) -> str:
    for run in runs.values():
        return run.manifest.config_hash
    return ""


def build_figures(
    runs: Mapping[str, "ReportRun"],
    comparisons: ComparisonBundle,
    output_dir: Path,
    *,
    bootstrap: Mapping[str, Mapping[str, BootstrapResult]] | None = None,
    alpha: float = 0.95,
    window: int = 252,
    as_of_date: dt.date | None = None,
    schema_version: str = "",
    config_hash: str = "",
) -> list[ArtifactManifest]:
    """Write the seven required PNGs and return one manifest per figure.

    Args:
        runs: ``label -> ReportRun``; the four core labels drive the NAV,
            drawdown and comparison figures, ``main`` drives the rest.
        comparisons: The three core comparisons (alignment table source).
        output_dir: Directory receiving ``<figure_id>.png``; must live inside
            the repository (``ArtifactManifest.build`` rejects escapes).
        bootstrap: ``comparison id -> metric -> BootstrapResult``; ``None``
            draws the empty comparison frame with a "no bootstrap input" note.
        alpha: CVaR confidence level of the rolling layer.
        window: Rolling window (``cvar.scenarios``) of the realized layer.
        as_of_date: Manifest ``as_of_date``; defaults to the last valued day.
        schema_version: Manifest schema tag; defaults to ``"report-v1"``.
        config_hash: Manifest config fingerprint; defaults to the first run's.

    Returns:
        Manifests in :data:`REQUIRED_FIGURES` order (files are byte-identical
        across two builds of the same inputs).
    """
    output = resolve_output(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    as_of = as_of_date or _as_of(runs)
    schema = schema_version or _FALLBACK_SCHEMA
    fingerprint = config_hash or _config_hash(runs)

    manifests: list[ArtifactManifest] = []
    for figure_id in REQUIRED_FIGURES:
        spec = FIGURES[figure_id]
        path = output / f"{figure_id}.png"
        _DRAWERS[figure_id](
            path, spec, runs, comparisons, bootstrap, alpha, window
        )
        manifests.append(
            ArtifactManifest.build(
                path,
                as_of_date=as_of,
                schema_version=schema,
                config_hash=fingerprint,
            )
        )
    return manifests
