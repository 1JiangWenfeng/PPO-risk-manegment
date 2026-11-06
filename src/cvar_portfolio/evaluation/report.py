"""Reproducible Stage 5 report: tables, figures, provenance and verification.

The report is built only from *completed* runs. Every artifact recorded in a
run manifest is re-hashed before it is read, so a figure or table can never
describe bytes the run did not attest; the report itself then re-hashes what it
wrote in :func:`verify_report`.

What the report owns
--------------------
* :func:`load_run` -- verifies and loads one ``artifacts/runs/<id>`` tree. It
  never reads ``panel.parquet`` (millions of rows): the data-audit table takes
  its row count, date range and source hash from the artifact record.
* :func:`build_report` -- the three core comparisons, the paired bootstrap,
  seven figures, ten tables and a deterministic ``report_manifest.json``.
* :func:`verify_report` -- re-hashes every listed artifact and every source
  run manifest; the CLI exposes it as ``--verify-only``.

Determinism
-----------
No wall-clock value reaches an artifact or the manifest: rows are sorted, floats
are written with ``repr`` (locale-independent), paths are relative to the
report directory, and nothing is timestamped. Two builds of the same runs
produce byte-identical figures, tables and manifest.

The figure signature
--------------------
``plots.build_figures`` takes the loaded runs plus the comparison bundle, not
the bundle alone -- a ``ComparisonBundle`` carries no NAV, cash, regime or
turnover path to draw. This module imports ``plots``; ``plots`` never imports
this module at run time.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl

from ..config import ConfigError, ExperimentConfig, load_config
from ..contracts import ArtifactManifest, sha256_file
from ..paths import (
    REPO_ROOT,
    PathEscapeError,
    relative_to_repo,
    resolve_output,
)
from ..pipeline.run import (
    DEFAULT_ROOT,
    FrozenOverlayError,
    PipelineError,
    RunManifest,
    RunSpec,
    build_experiment_matrix,
)
from . import plots
from .bootstrap import (
    BOOTSTRAP_METRICS,
    BootstrapResult,
    paired_stationary_bootstrap,
)
from .comparisons import (
    CORE_STRATEGIES,
    METADATA_FIELDS,
    PRIMARY_RISK_METRICS,
    SECONDARY_RETURN_METRICS,
    ComparisonBundle,
    build_core_comparisons,
)
from .metrics import (
    MetricSet,
    audit_by_execution_date,
    build_weekly_returns,
    compute_metrics,
)

__all__ = [
    "BOOTSTRAP_METRICS",
    "PRIMARY_RISK_METRICS",
    "REPORT_VERSION",
    "REQUIRED_TABLES",
    "ReportError",
    "ReportManifest",
    "ReportRun",
    "ReportVerification",
    "SECONDARY_RETURN_METRICS",
    "build_report",
    "load_run",
    "resolve_specs",
    "verify_report",
]

#: Version tag of the report contract.
REPORT_VERSION: Final = "cvar-portfolio-report-v1"

#: Default configuration; the report describes the frozen matrix it defines.
DEFAULT_CONFIG: Final = "configs/main.yaml"

#: Required table ids, in the order the brief lists them.
REQUIRED_TABLES: Final[tuple[str, ...]] = (
    "data_audit",
    "validation_folds",
    "hmm_diagnostics",
    "alpha_metrics",
    "main_oos_metrics",
    "core_ablations",
    "bootstrap_intervals",
    "robustness",
    "execution_diagnostics",
    "alignment",
)

#: The disclosure strings every report carries, verbatim.
_BASE_DISCLOSURES: Final[tuple[str, ...]] = (
    "final test 2024-01..2026-09 is non-blind; it has been inspected and was "
    "not used to select parameters",
    "gamma/rho are provisional priors, not validation selections",
    "realized CVaR window equals cvar.scenarios, so realized metrics are not "
    "directly comparable across robustness arms",
    "figures are built from the loaded ReportRun tables and the core "
    "comparison bundle, not from the ComparisonBundle alone",
)


class ReportError(RuntimeError):
    """Raised on any report contract violation (missing run, bad artifact...)."""


# --------------------------------------------------------------------------- #
# Metric units
# --------------------------------------------------------------------------- #
#: Unit of every ``MetricSet`` field a table reports.
_METRIC_UNITS: Final[dict[str, str]] = {
    "realized_daily_cvar": "daily_loss",
    "max_drawdown": "share",
    "max_drawdown_duration": "trading_days",
    "worst_daily_return": "daily_return",
    "worst_weekly_return": "weekly_return",
    "target_violation_frequency": "share",
    "target_violation_mean": "daily_loss",
    "target_violation_max": "daily_loss",
    "actual_violation_frequency": "share",
    "actual_violation_mean": "daily_loss",
    "actual_violation_max": "daily_loss",
    "realized_violation_frequency": "share",
    "realized_violation_mean": "daily_loss",
    "realized_violation_max": "daily_loss",
    "audit_layers_measured": "flag",
    "realized_layer_measured": "flag",
    "stress_cvar": "daily_loss",
    "stress_max_drawdown": "share",
    "stress_volatility": "annualized",
    "stress_loss_day_ratio": "share",
    "annualized_return_net": "annualized",
    "annualized_return_gross": "annualized",
    "annualized_volatility": "annualized",
    "sharpe": "ratio",
    "sortino": "ratio",
    "calmar": "ratio",
    "cumulative_cost": "nav_share",
    "turnover_annualized": "annualized_share",
    "mean_cash_ratio": "share",
    "fill_rate": "share",
    "unfilled_notional": "currency",
    "solve_failure_rate": "share",
    "fallback_rate": "share",
    "tolerance_violation_rate": "share",
    "target_actual_deviation": "share",
    "n_days": "count",
    "n_weeks": "count",
}

_BOOTSTRAP_UNITS: Final[dict[str, str]] = {
    "cvar_95": "daily_loss",
    "annualized_return": "annualized",
    "sharpe": "ratio",
    "max_drawdown": "share",
    "annualized_volatility": "annualized",
}

_ALPHA_UNIT: Final = (
    "ndcg_50:ratio;rank_ic:ratio;icir:ratio;"
    "top_50_mean_forward_return_bps:bps"
)

_TABLE_UNITS: Final[dict[str, str]] = {
    "data_audit": "item-specific",
    "validation_folds": "iso_date",
    "hmm_diagnostics": "mixed (date, flag, count, probability, ratio)",
    "alpha_metrics": _ALPHA_UNIT,
    "main_oos_metrics": "mixed (metric-specific)",
    "core_ablations": "mixed (metric-specific)",
    "bootstrap_intervals": "mixed (metric-specific)",
    "robustness": "mixed (metric-specific)",
    "execution_diagnostics": "mixed (share, currency, ratio, bp)",
    "alignment": "mixed (iso_date, count)",
}

_TABLE_CAPTIONS: Final[dict[str, str]] = {
    "data_audit": "数据审计：源文件哈希、面板行数与日期范围、证券数与股票池规模。",
    "validation_folds": "验证折与锁定最终测试窗口。",
    "hmm_diagnostics": "HMM/规则回退的月度诊断（收敛、迭代、占用率、状态映射）。",
    "alpha_metrics": "Alpha 模型的 NDCG@50、Rank IC、ICIR 与头部组合前瞻收益。",
    "main_oos_metrics": "主策略在验证期与最终测试期的风险优先指标（两段分列）。",
    "core_ablations": "三个预注册核心对比的全部主要与次要指标，未按显著性筛选。",
    "bootstrap_intervals": "配对平稳块自举的差值分位区间（每个对比 × 指标一行）。",
    "robustness": "稳健性运行相对主策略的指标差值，按维度披露改动叶子。",
    "execution_diagnostics": "每段运行的执行、求解与容差诊断。",
    "alignment": "每个对比与策略的共同窗口、评估日期数与丢弃日期数。",
}

TABLE_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "data_audit": ("item", "value"),
    "validation_folds": (
        "fold",
        "train_start",
        "train_end",
        "validate_start",
        "validate_end",
        "final_test_start",
        "final_test_end",
        "role",
    ),
    "hmm_diagnostics": (
        "month_start",
        "month_end",
        "model_source",
        "converged",
        "iterations",
        "log_likelihood",
        "occupancy_low",
        "occupancy_normal",
        "occupancy_stress",
        "state_map",
        "chosen_seed",
    ),
    "alpha_metrics": (
        "model_id",
        "fold",
        "signal_dates",
        "rows",
        "ndcg_50",
        "rank_ic",
        "icir",
        "top_50_mean_forward_return_bps",
        "window_start",
        "window_end",
        "unit",
    ),
    "main_oos_metrics": (
        "strategy_id",
        "sample",
        "metric",
        "value",
        "unit",
        "window_start",
        "window_end",
    ),
    "core_ablations": (
        "comparison_id",
        "treatment",
        "control",
        "metric",
        "treatment_value",
        "control_value",
        "difference",
        "unit",
        "window_start",
        "window_end",
        "hypothesis",
    ),
    "bootstrap_intervals": (
        "comparison_id",
        "metric",
        "observed",
        "ci_low",
        "ci_high",
        "confidence",
        "mean_block",
        "repetitions",
        "n_dates",
        "window_start",
        "window_end",
        "unit",
    ),
    "robustness": (
        "run_id",
        "label",
        "dimension",
        "changed_leaves",
        "metric",
        "value",
        "unit",
        "delta_vs_main",
        "window_start",
        "window_end",
    ),
    "execution_diagnostics": (
        "run_id",
        "strategy_id",
        "signal_dates",
        "fill_rate",
        "unfilled_notional",
        "solve_failure_rate",
        "fallback_rate",
        "tolerance_violation_rate",
        "max_cvar_residual",
        "mean_turnover",
        "turnover_budget",
        "cost_bps_per_side",
        "window_start",
        "window_end",
    ),
    "alignment": (
        "comparison_id",
        "strategy",
        "common_start",
        "common_end",
        "n_common_dates",
        "n_dropped",
        "n_target_audit_rows",
        "n_actual_audit_rows",
    ),
}


# --------------------------------------------------------------------------- #
# Run loading
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ReportRun:
    """One verified run and the tables the report may read.

    ``panel.parquet`` is deliberately absent: the data audit uses the artifact
    record, not the 10-million-row frame. So are ``weekly.parquet`` and
    ``alpha_models.json``: no table consumes them. Fields after ``manifest``
    default to empty so unit tests can build a minimal run.
    """

    manifest: RunManifest
    spec: RunSpec | None = None
    daily: pl.DataFrame = field(default_factory=pl.DataFrame)
    metrics: dict[str, Any] = field(default_factory=dict)
    regime: pl.DataFrame = field(default_factory=pl.DataFrame)
    regime_diagnostics: pl.DataFrame = field(default_factory=pl.DataFrame)
    scores: pl.DataFrame = field(default_factory=pl.DataFrame)
    labels: pl.DataFrame = field(default_factory=pl.DataFrame)
    universe: pl.DataFrame = field(default_factory=pl.DataFrame)
    calendar: pl.DataFrame = field(default_factory=pl.DataFrame)
    trades: pl.DataFrame = field(default_factory=pl.DataFrame)
    solves: pl.DataFrame = field(default_factory=pl.DataFrame)
    cvar_audit: pl.DataFrame = field(default_factory=pl.DataFrame)
    targets: pl.DataFrame = field(default_factory=pl.DataFrame)
    actuals: pl.DataFrame = field(default_factory=pl.DataFrame)


def _run_root(root: str | Path) -> Path:
    try:
        return resolve_output(root)
    except (PathEscapeError, OSError) as exc:
        raise ReportError(f"run root {root!r} is not a repository path: {exc}") from exc


def _artifact_by_name(run_id: str, manifest: RunManifest, name: str) -> ArtifactManifest:
    for artifact in manifest.artifacts:
        if Path(artifact.path).name == name:
            return artifact
    raise ReportError(f"run {run_id}: manifest records no {name} artifact")


def _artifact_path(run_id: str, artifact: ArtifactManifest) -> Path:
    """Resolve one manifest-recorded artifact path inside the repository.

    The path comes from a JSON manifest, which is the one input the report must
    not trust: a tampered ``"../data/..."`` or an absolute path would otherwise
    be read and hashed from wherever it points.
    """
    try:
        return resolve_output(artifact.path)
    except (PathEscapeError, OSError) as exc:
        raise ReportError(
            f"run {run_id}: artifact path {artifact.path!r} is not inside the "
            f"repository: {exc}"
        ) from exc


def _read_frame(run_id: str, manifest: RunManifest, name: str) -> pl.DataFrame:
    artifact = _artifact_by_name(run_id, manifest, name)
    path = _artifact_path(run_id, artifact)
    try:
        return pl.read_parquet(path)
    except Exception as exc:  # noqa: BLE001 - any read failure is a report error
        raise ReportError(
            f"run {run_id}: cannot read {artifact.path}: {exc}"
        ) from exc


def _read_json(run_id: str, manifest: RunManifest, name: str) -> Any:
    artifact = _artifact_by_name(run_id, manifest, name)
    path = _artifact_path(run_id, artifact)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError(
            f"run {run_id}: cannot read {artifact.path}: {exc}"
        ) from exc


def load_run(
    run_id: str,
    *,
    root: str | Path = DEFAULT_ROOT,
    specs_by_id: Mapping[str, RunSpec] | None = None,
    include_diagnostics: bool = True,
) -> ReportRun:
    """Verify and load one completed run.

    Every artifact recorded in the run manifest is re-hashed (size and sha256)
    before anything is read; that is the report's own attestation, and it holds
    even for the artifacts whose bytes ``include_diagnostics=False`` skips: the
    attestation is not weakened by not parsing them. The checkout code hash is
    *not* compared -- that is :func:`pipeline.run.verify_manifest`'s job, not the
    report's.

    Args:
        run_id: Run directory name under ``root``; must be the manifest's own
            ``run_id``.
        root: Run root holding ``<run_id>/manifest.json``.
        specs_by_id: The frozen matrix, used to reject unknown run ids and to
            attach the matching :class:`RunSpec`.
        include_diagnostics: Read ``scores``/``labels``/``universe``/
            ``regime_diagnostics``. Only ``main`` feeds the tables that use
            them, so every other run skips those parses.

    Raises:
        ReportError: On a missing/unparsable manifest, a run id outside the
            frozen matrix, a run id that resolves outside the run root, a
            manifest recorded under another run id, a missing artifact, a path
            escaping the repository, or a size/hash mismatch.
    """
    if specs_by_id is not None and run_id not in specs_by_id:
        raise ReportError(
            f"run {run_id} is not defined by the frozen experiment matrix; "
            "the report only describes matrix runs"
        )
    root_path = _run_root(root)
    try:
        run_dir = resolve_output(run_id, root=root_path)
    except (PathEscapeError, OSError) as exc:
        raise ReportError(
            f"run {run_id}: not a repository path inside the run root: {exc}"
        ) from exc
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ReportError(f"run {run_id}: missing manifest at {manifest_path}")
    try:
        manifest = RunManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ReportError(f"run {run_id}: unparsable manifest: {exc}") from exc
    if manifest.run_id != run_id:
        raise ReportError(
            f"run {run_id}: manifest belongs to {manifest.run_id}"
        )

    for artifact in manifest.artifacts:
        path = _artifact_path(run_id, artifact)
        if not path.is_file():
            raise ReportError(
                f"run {run_id}: missing artifact {artifact.path}"
            )
        try:
            size = path.stat().st_size
            digest = sha256_file(path)
        except OSError as exc:
            raise ReportError(
                f"run {run_id}: unreadable artifact {artifact.path}: {exc}"
            ) from exc
        if size != artifact.byte_size:
            raise ReportError(
                f"run {run_id}: size mismatch for {artifact.path}: recorded "
                f"{artifact.byte_size}, found {size}"
            )
        if digest != artifact.content_hash:
            raise ReportError(
                f"run {run_id}: hash mismatch for {artifact.path}: recorded "
                f"{artifact.content_hash[:16]}, found {digest[:16]}"
            )

    return ReportRun(
        manifest=manifest,
        spec=None if specs_by_id is None else specs_by_id.get(run_id),
        daily=_read_frame(run_id, manifest, "daily.parquet"),
        metrics=_read_json(run_id, manifest, "metrics.json"),
        regime=_read_frame(run_id, manifest, "regime_probabilities.parquet"),
        regime_diagnostics=(
            _read_frame(run_id, manifest, "regime_diagnostics.parquet")
            if include_diagnostics
            else pl.DataFrame()
        ),
        scores=(
            _read_frame(run_id, manifest, "scores.parquet")
            if include_diagnostics
            else pl.DataFrame()
        ),
        labels=(
            _read_frame(run_id, manifest, "labels.parquet")
            if include_diagnostics
            else pl.DataFrame()
        ),
        universe=(
            _read_frame(run_id, manifest, "universe.parquet")
            if include_diagnostics
            else pl.DataFrame()
        ),
        calendar=_read_frame(run_id, manifest, "calendar.parquet"),
        trades=_read_frame(run_id, manifest, "trades.parquet"),
        solves=_read_frame(run_id, manifest, "solves.parquet"),
        cvar_audit=_read_frame(run_id, manifest, "cvar_audit.parquet"),
        targets=_read_frame(run_id, manifest, "targets.parquet"),
        actuals=_read_frame(run_id, manifest, "actuals.parquet"),
    )


def resolve_specs(
    config_path: str | Path = DEFAULT_CONFIG,
    overlays: Sequence[str | Path] | None = None,
) -> tuple[ExperimentConfig, dict[str, RunSpec]]:
    """Build the frozen matrix and return ``(main config, run_id -> spec)``.

    Overlay discovery matches ``scripts/run_experiment.py``: every YAML under
    ``configs/ablations`` and ``configs/robustness``. Any configuration or
    overlay error becomes a :class:`ReportError`.
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if overlays is None:
        configs = REPO_ROOT / "configs"
        overlay_paths = [
            *sorted((configs / "ablations").glob("*.yaml")),
            *sorted((configs / "robustness").glob("*.yaml")),
        ]
    else:
        overlay_paths = [Path(item) for item in overlays]
    try:
        config = load_config(path)
        matrix = build_experiment_matrix(config, overlay_paths)
    except (ConfigError, PipelineError, FrozenOverlayError, PathEscapeError) as exc:
        raise ReportError(
            f"cannot resolve the frozen experiment matrix: {exc}"
        ) from exc
    return config, {spec.run_id: spec for spec in matrix}


# --------------------------------------------------------------------------- #
# Small frame helpers
# --------------------------------------------------------------------------- #
def _filter_between(
    frame: pl.DataFrame, column: str, start: dt.date, end: dt.date
) -> pl.DataFrame:
    if column not in frame.columns:
        if frame.height:
            raise ReportError(f"table has no {column!r} column to slice on")
        return frame
    return frame.filter((pl.col(column) >= start) & (pl.col(column) <= end))


def _regime_states(daily: pl.DataFrame, regime: pl.DataFrame) -> pl.DataFrame:
    """``trade_date, state`` carried as-of, exactly like the evaluate stage."""
    if "state" not in regime.columns:
        raise ReportError(
            "regime_probabilities.parquet lacks the state column required by "
            "the stress metrics"
        )
    observed = (
        regime.select(pl.col("signal_date").alias("trade_date"), pl.col("state"))
        .drop_nulls(["state", "trade_date"])
        .unique(subset=["trade_date"], keep="last")
        .sort("trade_date")
    )
    days = daily.select("trade_date").unique().sort("trade_date")
    return days.join_asof(observed, on="trade_date", strategy="backward")


def _common_dates(left: pl.DataFrame, right: pl.DataFrame) -> list[dt.date]:
    if "trade_date" not in left.columns or "trade_date" not in right.columns:
        return []
    return sorted(
        set(left["trade_date"].to_list()) & set(right["trade_date"].to_list())
    )


def _metrics_for_window(
    run: ReportRun,
    start: dt.date,
    end: dt.date,
    config: ExperimentConfig,
) -> MetricSet | None:
    """Recompute ``compute_metrics`` on one run's slice, or ``None`` if empty.

    The two audit layers keep their own date key: ``audit`` is the signal-dated
    table feeding the target layer and the realized-layer budgets, while
    ``actual_audit`` keeps only the rows whose *execution* day falls in the
    window. A signal dated ``end`` executes on ``end + 1`` and must leave the
    window; a signal dated ``start - 1`` executes on ``start`` and must enter
    it.
    """
    daily = _filter_between(run.daily, "trade_date", start, end).sort("trade_date")
    if daily.height == 0:
        return None
    weekly = build_weekly_returns(daily, run.calendar)
    return compute_metrics(
        daily,
        weekly,
        risk_free=config.evaluation.risk_free_rate,
        states=_regime_states(daily, run.regime),
        cvar_alpha=config.cvar.alpha,
        cvar_window=config.cvar.scenarios,
        audit=_filter_between(run.cvar_audit, "signal_date", start, end),
        actual_audit=audit_by_execution_date(
            run.cvar_audit, run.daily, start, end
        ),
        targets=_filter_between(run.targets, "signal_date", start, end),
        actuals=_filter_between(run.actuals, "trade_date", start, end),
        trades=_filter_between(run.trades, "exec_date", start, end),
        solves=_filter_between(run.solves, "signal_date", start, end),
    )


def _metric_rows(metrics: MetricSet) -> Iterable[tuple[str, float, str]]:
    for field in dataclasses.fields(MetricSet):
        if field.name in METADATA_FIELDS:
            continue
        value = getattr(metrics, field.name)
        if value is None:
            continue
        if isinstance(value, bool):
            value = 1.0 if value else 0.0
        if not isinstance(value, (int, float)):
            continue
        yield field.name, value, _METRIC_UNITS.get(field.name, "value")


# --------------------------------------------------------------------------- #
# Table builders
# --------------------------------------------------------------------------- #
def _table_data_audit(run: ReportRun) -> list[dict[str, Any]]:
    items: dict[str, Any] = {}
    panel = _artifact_by_name(run.manifest.run_id, run.manifest, "panel.parquet")
    if panel.source_hash:
        items["source_sha256"] = panel.source_hash
    if panel.row_count is not None:
        items["panel_rows"] = panel.row_count
    if panel.date_range is not None:
        start, end = panel.date_range
        items["panel_date_range"] = f"{start.isoformat()}..{end.isoformat()}"
    # The source parquet's own byte size is not recorded anywhere; the row is
    # omitted rather than invented (only the derived panel artifact has one).
    labels = _artifact_by_name(run.manifest.run_id, run.manifest, "labels.parquet")
    if labels.row_count is not None:
        items["label_rows"] = labels.row_count

    universe = run.universe
    if universe.height and "ts_code" in universe.columns:
        items["securities"] = universe["ts_code"].n_unique()
    if universe.height and "signal_date" in universe.columns:
        eligible = (
            universe.filter(pl.col("eligible"))
            if "eligible" in universe.columns
            else universe
        )
        counts = eligible.group_by("signal_date").len()["len"].to_list()
        if counts:
            items["universe_signal_dates"] = len(counts)
            items["universe_size_min"] = min(counts)
            items["universe_size_median"] = statistics.median(counts)
            items["universe_size_max"] = max(counts)
    return [
        {"item": key, "value": items[key]} for key in sorted(items)
    ]


def _table_validation_folds(config: ExperimentConfig) -> list[dict[str, Any]]:
    folds = config.folds
    rows: list[dict[str, Any]] = []
    for definition in folds.definitions:
        rows.append(
            {
                "fold": definition.name,
                "train_start": definition.train_start,
                "train_end": definition.train_end,
                "validate_start": definition.validate_start,
                "validate_end": definition.validate_end,
                "final_test_start": folds.final_test_start,
                "final_test_end": folds.final_test_end,
                "role": "fold",
            }
        )
    # The locked final-test window is listed as its own evaluation row; the
    # validate_* columns carry its bounds so one column set describes both.
    last = folds.definitions[-1]
    rows.append(
        {
            "fold": "final_test",
            "train_start": last.train_start,
            "train_end": last.train_end,
            "validate_start": folds.final_test_start,
            "validate_end": folds.final_test_end,
            "final_test_start": folds.final_test_start,
            "final_test_end": folds.final_test_end,
            "role": "final_test",
        }
    )
    return rows


def _table_hmm_diagnostics(run: ReportRun) -> list[dict[str, Any]]:
    frame = run.regime_diagnostics
    columns = TABLE_COLUMNS["hmm_diagnostics"]
    if frame.height == 0:
        return []
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ReportError(
            f"run {run.manifest.run_id}: regime_diagnostics.parquet is missing "
            f"{missing}"
        )
    return [
        dict(row)
        for row in frame.select(list(columns))
        .sort("month_start")
        .iter_rows(named=True)
    ]


def _table_alpha_metrics(run: ReportRun) -> list[dict[str, Any]]:
    from ..alpha.metrics import ranking_metrics

    scores = run.scores
    labels = run.labels
    required_scores = ("signal_date", "ts_code", "raw_score", "model_id", "fold")
    missing = [name for name in required_scores if name not in scores.columns]
    if missing:
        raise ReportError(
            f"run {run.manifest.run_id}: scores.parquet is missing {missing}"
        )
    # ``relevance_20`` is not decoration: ``ranking_metrics`` requires it as the
    # graded-gain column of ``ndcg_50`` (alpha/metrics.py:191,220-227).
    joined = scores.join(
        labels.select(
            ["signal_date", "ts_code", "forward_vwap_return", "relevance_20"]
        ),
        on=["signal_date", "ts_code"],
        how="inner",
    )
    if joined.height == 0:
        return []
    rows: list[dict[str, Any]] = []
    pairs = (
        joined.select(["model_id", "fold"])
        .unique()
        .sort(["model_id", "fold"])
        .iter_rows(named=True)
    )
    for pair in pairs:
        group = joined.filter(
            (pl.col("model_id") == pair["model_id"])
            & (pl.col("fold") == pair["fold"])
        )
        if group.height == 0:
            continue
        metrics = ranking_metrics(
            group,
            score_col="raw_score",
            label_col="forward_vwap_return",
            k=50,
        )
        top_returns: list[float] = []
        for date_group in group.partition_by("signal_date", maintain_order=True):
            ordered = date_group.sort("raw_score", descending=True)
            head = ordered["forward_vwap_return"].head(50).to_list()
            if head:
                top_returns.append(float(np.mean(head)))
        rows.append(
            {
                "model_id": pair["model_id"],
                "fold": pair["fold"],
                "signal_dates": group["signal_date"].n_unique(),
                "rows": group.height,
                "ndcg_50": metrics.mean_ndcg,
                "rank_ic": metrics.mean_rank_ic,
                "icir": metrics.icir,
                "top_50_mean_forward_return_bps": (
                    float(np.mean(top_returns)) * 1e4 if top_returns else 0.0
                ),
                "window_start": group["signal_date"].min(),
                "window_end": group["signal_date"].max(),
                "unit": _ALPHA_UNIT,
            }
        )
    return rows


def _table_main_oos_metrics(
    run: ReportRun, config: ExperimentConfig
) -> list[dict[str, Any]]:
    windows = {
        "final_test": (
            config.folds.final_test_start,
            config.folds.final_test_end,
        ),
        "validation": (
            min(item.validate_start for item in config.folds.definitions),
            max(item.validate_end for item in config.folds.definitions),
        ),
    }
    rows: list[dict[str, Any]] = []
    for sample, (start, end) in windows.items():
        metrics = _metrics_for_window(run, start, end, config)
        if metrics is None:
            continue
        slice_start = max(start, run.daily["trade_date"].min())
        slice_end = min(end, run.daily["trade_date"].max())
        for metric, value, unit in _metric_rows(metrics):
            rows.append(
                {
                    "strategy_id": "main",
                    "sample": sample,
                    "metric": metric,
                    "value": value,
                    "unit": unit,
                    "window_start": slice_start,
                    "window_end": slice_end,
                }
            )
    return sorted(rows, key=lambda row: (row["sample"], row["metric"]))


def _table_core_ablations(bundle: ComparisonBundle) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison in bundle.comparisons:
        for metric in (*PRIMARY_RISK_METRICS, *SECONDARY_RETURN_METRICS):
            treatment = getattr(comparison.treatment_metrics, metric, None)
            control = getattr(comparison.control_metrics, metric, None)
            difference = comparison.differences.get(metric)
            rows.append(
                {
                    "comparison_id": comparison.comparison_id,
                    "treatment": comparison.treatment,
                    "control": comparison.control,
                    "metric": metric,
                    "treatment_value": treatment,
                    "control_value": control,
                    "difference": difference,
                    "unit": _METRIC_UNITS.get(metric, "value"),
                    "window_start": comparison.common_start,
                    "window_end": comparison.common_end,
                    "hypothesis": comparison.hypothesis,
                }
            )
    return sorted(rows, key=lambda row: (row["comparison_id"], row["metric"]))


def _table_bootstrap_intervals(
    bundle: ComparisonBundle,
    bootstrap: Mapping[str, Mapping[str, BootstrapResult]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison in bundle.comparisons:
        results = bootstrap.get(comparison.comparison_id, {})
        for metric in BOOTSTRAP_METRICS:
            result = results.get(metric)
            if result is None:
                continue
            rows.append(
                {
                    "comparison_id": comparison.comparison_id,
                    "metric": metric,
                    "observed": result.observed[metric],
                    "ci_low": result.ci_low[metric],
                    "ci_high": result.ci_high[metric],
                    "confidence": result.confidence,
                    "mean_block": result.mean_block,
                    "repetitions": result.repetitions,
                    "n_dates": result.n_dates,
                    "window_start": (
                        result.dates[0]
                        if result.dates
                        else comparison.common_start
                    ),
                    "window_end": (
                        result.dates[-1] if result.dates else comparison.common_end
                    ),
                    "unit": _BOOTSTRAP_UNITS.get(metric, "value"),
                }
            )
    return sorted(rows, key=lambda row: (row["comparison_id"], row["metric"]))


def _table_robustness(
    loaded: Mapping[str, ReportRun],
    main_run: ReportRun,
    main_config: ExperimentConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    main_cache: dict[tuple[dt.date, dt.date], MetricSet | None] = {}
    for label, run in loaded.items():
        if label == "main":
            continue
        spec = run.spec
        kind = spec.kind if spec is not None else run.manifest.kind
        if kind not in ("robustness", "comparison"):
            continue
        dates = _common_dates(run.daily, main_run.daily)
        if not dates:
            continue
        start, end = dates[0], dates[-1]
        config = spec.config if spec is not None else main_config
        metrics = _metrics_for_window(run, start, end, config)
        if metrics is None:
            continue
        key = (start, end)
        if key not in main_cache:
            main_cache[key] = _metrics_for_window(main_run, start, end, main_config)
        main_metrics = main_cache[key]
        if main_metrics is None:
            continue
        # RunSpec.changed_paths already holds the frozen overlay leaves of this
        # arm; recomputing them against the main config would duplicate work.
        changed = ",".join(spec.changed_paths) if spec is not None else ""
        for metric in (*PRIMARY_RISK_METRICS, *SECONDARY_RETURN_METRICS):
            value = getattr(metrics, metric, None)
            baseline = getattr(main_metrics, metric, None)
            if value is None or baseline is None:
                continue
            rows.append(
                {
                    "run_id": run.manifest.run_id,
                    "label": label,
                    "dimension": spec.dimension if spec is not None else run.manifest.dimension,
                    "changed_leaves": changed,
                    "metric": metric,
                    "value": value,
                    "unit": _METRIC_UNITS.get(metric, "value"),
                    "delta_vs_main": float(value) - float(baseline),
                    "window_start": start,
                    "window_end": end,
                }
            )
    return sorted(rows, key=lambda row: (row["label"], row["metric"]))


def _table_execution_diagnostics(
    loaded: Mapping[str, ReportRun], main_config: ExperimentConfig
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, run in loaded.items():
        config = run.spec.config if run.spec is not None else main_config
        metrics = run.metrics
        solves = run.solves
        if solves.height and "signal_date" in solves.columns:
            signal_dates = solves["signal_date"].n_unique()
        elif "is_signal_date" in run.daily.columns:
            signal_dates = int(run.daily["is_signal_date"].sum() or 0)
        else:
            signal_dates = 0
        max_residual = None
        mean_turnover = None
        if solves.height and "cvar_residual" in solves.columns:
            max_residual = solves["cvar_residual"].cast(pl.Float64, strict=False).max()
        if solves.height and "turnover" in solves.columns:
            mean_turnover = solves["turnover"].cast(pl.Float64, strict=False).mean()
        rows.append(
            {
                "run_id": run.manifest.run_id,
                "strategy_id": label,
                "signal_dates": signal_dates,
                # An absent metric stays an empty cell: a 0.0 here would be
                # indistinguishable from a measured zero rate.
                "fill_rate": metrics.get("fill_rate"),
                "unfilled_notional": metrics.get("unfilled_notional"),
                "solve_failure_rate": metrics.get("solve_failure_rate"),
                "fallback_rate": metrics.get("fallback_rate"),
                "tolerance_violation_rate": metrics.get(
                    "tolerance_violation_rate"
                ),
                "max_cvar_residual": max_residual,
                "mean_turnover": mean_turnover,
                "turnover_budget": config.turnover.cap,
                "cost_bps_per_side": config.cost.per_side_rate * 1e4,
                "window_start": run.daily["trade_date"].min(),
                "window_end": run.daily["trade_date"].max(),
            }
        )
    return sorted(rows, key=lambda row: row["run_id"])


def _table_alignment(bundle: ComparisonBundle) -> list[dict[str, Any]]:
    frame = bundle.alignment_table.sort(["comparison_id", "strategy"])
    return [dict(row) for row in frame.iter_rows(named=True)]


# --------------------------------------------------------------------------- #
# CSV output
# --------------------------------------------------------------------------- #
def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    return str(value)


def _write_csv(
    path: Path, columns: tuple[str, ...], rows: Sequence[Mapping[str, Any]]
) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(columns), lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _format_value(row.get(name)) for name in columns})
    return path


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ReportManifest:
    """Deterministic JSON manifest of one report build."""

    report_version: str
    source_runs: tuple[dict[str, Any], ...]
    figures: tuple[dict[str, Any], ...]
    tables: tuple[dict[str, Any], ...]
    bootstrap: dict[str, Any]
    disclosures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_version": self.report_version,
            "source_runs": [dict(entry) for entry in self.source_runs],
            "figures": [dict(entry) for entry in self.figures],
            "tables": [dict(entry) for entry in self.tables],
            "bootstrap": dict(self.bootstrap),
            "disclosures": list(self.disclosures),
        }

    def to_json(self) -> str:
        return (
            json.dumps(
                self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2
            )
            + "\n"
        )


@dataclass(frozen=True, slots=True)
class ReportVerification:
    """Result of re-hashing a report directory against its manifest."""

    ok: bool
    checked: int
    failures: tuple[str, ...]


def _entry(
    output_dir: Path,
    entry_id: str,
    path: Path,
    source_runs: Iterable[str],
    unit: str,
) -> dict[str, Any]:
    return {
        "id": entry_id,
        "path": path.relative_to(output_dir).as_posix(),
        "content_hash": sha256_file(path),
        "byte_size": path.stat().st_size,
        "source_runs": sorted(set(source_runs)),
        "unit": unit,
    }


def _source_run_entry(manifest_path: Path, manifest: RunManifest) -> dict[str, Any]:
    return {
        "run_id": manifest.run_id,
        "label": manifest.label,
        "kind": manifest.kind,
        "dimension": manifest.dimension,
        "manifest_hash": sha256_file(manifest_path),
        "manifest_path": relative_to_repo(manifest_path),
        "config_hash": manifest.config_hash,
        "strategy_hash": manifest.strategy_hash,
        "code_hash": manifest.code_hash,
        "source_hash": manifest.source_hash,
    }


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #
def _bootstrap_all(
    bundle: ComparisonBundle,
    runs: Mapping[str, ReportRun],
    config: ExperimentConfig,
) -> dict[str, dict[str, BootstrapResult]]:
    settings = config.evaluation.bootstrap
    results: dict[str, dict[str, BootstrapResult]] = {}
    for comparison in bundle.comparisons:
        treatment = runs[comparison.treatment]
        control = runs[comparison.control]
        dates = _common_dates(treatment.daily, control.daily)
        if len(dates) < 2:
            raise ReportError(
                f"comparison {comparison.comparison_id}: treatment and control "
                f"share {len(dates)} date(s), a paired bootstrap needs two"
            )
        if settings.mean_block_length > len(dates):
            raise ReportError(
                f"comparison {comparison.comparison_id}: mean block "
                f"{settings.mean_block_length} exceeds the {len(dates)} common "
                "dates"
            )
        treatment_of = dict(
            zip(
                treatment.daily["trade_date"].to_list(),
                treatment.daily["daily_return"].to_list(),
                strict=True,
            )
        )
        control_of = dict(
            zip(
                control.daily["trade_date"].to_list(),
                control.daily["daily_return"].to_list(),
                strict=True,
            )
        )
        left = np.asarray([float(treatment_of[day]) for day in dates], dtype=float)
        right = np.asarray([float(control_of[day]) for day in dates], dtype=float)
        results[comparison.comparison_id] = {
            metric: paired_stationary_bootstrap(
                left,
                right,
                mean_block=settings.mean_block_length,
                repetitions=settings.repetitions,
                seed=settings.seed,
                metrics=[metric],
                dates=dates,
                confidence=settings.confidence,
            )
            for metric in BOOTSTRAP_METRICS
        }
    return results


def _figure_sources(figure_id: str, loaded: Mapping[str, ReportRun]) -> list[str]:
    core = [
        loaded[label].manifest.run_id
        for label in CORE_STRATEGIES
        if label in loaded
    ]
    main = loaded["main"].manifest.run_id if "main" in loaded else core[0]
    if figure_id in ("nav_gross_net", "drawdown_gross_net", "comparison_intervals"):
        return core
    return [main]


def _table_sources(table_id: str, loaded: Mapping[str, ReportRun]) -> list[str]:
    core = [
        loaded[label].manifest.run_id
        for label in CORE_STRATEGIES
        if label in loaded
    ]
    main = loaded["main"].manifest.run_id if "main" in loaded else core[0]
    if table_id in (
        "data_audit",
        "validation_folds",
        "hmm_diagnostics",
        "alpha_metrics",
        "main_oos_metrics",
    ):
        return [main]
    if table_id in ("core_ablations", "bootstrap_intervals", "alignment"):
        return core
    if table_id == "robustness":
        sources = [main]
        for label, run in loaded.items():
            kind = run.spec.kind if run.spec is not None else run.manifest.kind
            if kind in ("robustness", "comparison"):
                sources.append(run.manifest.run_id)
        return sources
    return [run.manifest.run_id for run in loaded.values()]


def _disclosures(loaded: Mapping[str, ReportRun]) -> tuple[str, ...]:
    notes = list(_BASE_DISCLOSURES)
    unmeasured = [
        run.manifest.run_id
        for run in loaded.values()
        if not bool(run.metrics.get("realized_layer_measured", False))
    ]
    if unmeasured:
        notes.append(
            "the realized CVaR layer is recorded as 0.0 with "
            "realized_layer_measured=false in "
            f"{len(unmeasured)} run(s) whose sample is shorter than "
            "cvar.scenarios, so a zero there means \"not measured\", not "
            "\"compliant\""
        )
    return tuple(notes)


def _write_report_md(
    path: Path,
    manifest: ReportManifest,
    figure_links: Mapping[str, str],
) -> None:
    lines = [
        "# CVaR 组合评价报告",
        "",
        f"- report version: `{manifest.report_version}`",
        "- 本报告只汇总已完成的冻结矩阵运行；所有源工件在读取前均已复核字节哈希。",
        "",
        "## 来源运行",
        "",
    ]
    for run in manifest.source_runs:
        lines.append(
            f"- `{run['run_id']}` label=`{run['label']}` kind=`{run['kind']}` "
            f"config=`{run['config_hash']}` strategy=`{run['strategy_hash']}`"
        )
    lines.extend(["", "## 表格", ""])
    for entry in manifest.tables:
        caption = _TABLE_CAPTIONS.get(entry["id"], entry["id"])
        lines.append(
            f"- `{entry['id']}` — {caption} "
            f"（[`{entry['path']}`]({entry['path']})；source runs: "
            f"{', '.join(entry['source_runs']) or '-'}）"
        )
    lines.extend(["", "## 图", ""])
    for entry in manifest.figures:
        link = figure_links.get(entry["id"], entry["path"])
        sources = ", ".join(entry["source_runs"]) or "-"
        lines.append(
            f"- `{entry['id']}` — [图片]({link})（source runs: {sources}）"
        )
    lines.extend(["", "## 披露", ""])
    for disclosure in manifest.disclosures:
        lines.append(f"- {disclosure}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def build_report(
    run_ids: Sequence[str] | None,
    output_dir: str | Path,
    *,
    root: str | Path = DEFAULT_ROOT,
    config_path: str | Path = DEFAULT_CONFIG,
    overlays: Sequence[str | Path] | None = None,
) -> ReportManifest:
    """Build every required figure/table from verified runs and return the manifest.

    Args:
        run_ids: Run ids to include; ``None`` selects every matrix run with a
            manifest on disk. All four :data:`CORE_STRATEGIES` must be present.
        output_dir: Report directory (inside the repository).
        root: Run root (``artifacts/runs`` by default).
        config_path: Experiment configuration defining the frozen matrix.
        overlays: Overlay files; ``None`` discovers ``configs/ablations`` and
            ``configs/robustness`` exactly as ``scripts/run_experiment.py``.

    Raises:
        ReportError: On an unknown run id, a missing core run, a missing or
            tampered artifact, or an unusable configuration.
    """
    config, specs_by_id = resolve_specs(config_path, overlays)
    main_spec = next(
        spec for spec in specs_by_id.values() if spec.label == "main"
    )

    if run_ids is None:
        root_path = _run_root(root)
        requested = [
            run_id
            for run_id in specs_by_id
            if (root_path / run_id / "manifest.json").is_file()
        ]
    else:
        requested = list(dict.fromkeys(run_ids))
    unknown = [run_id for run_id in requested if run_id not in specs_by_id]
    if unknown:
        raise ReportError(
            "run id(s) not defined by the frozen experiment matrix: "
            + ", ".join(unknown)
        )

    loaded: dict[str, ReportRun] = {}
    for run_id in requested:
        spec = specs_by_id[run_id]
        run = load_run(
            run_id,
            root=root,
            specs_by_id=specs_by_id,
            include_diagnostics=(spec.label == "main"),
        )
        existing = loaded.get(run.manifest.label)
        if existing is not None and existing.manifest.run_id != run.manifest.run_id:
            raise ReportError(
                f"duplicate run label {run.manifest.label!r}: run "
                f"{existing.manifest.run_id} and run {run.manifest.run_id} "
                "both claim it"
            )
        loaded[run.manifest.label] = run
    missing = [label for label in CORE_STRATEGIES if label not in loaded]
    if missing:
        raise ReportError(
            "missing required core run(s): "
            + ", ".join(missing)
            + "; every report needs all four core strategies"
        )

    main_run = loaded["main"]
    core_artifacts = {
        label: _backtest_artifacts(loaded[label]) for label in CORE_STRATEGIES
    }
    # Only the core comparison table consumes the stress metrics; every core
    # strategy carries the same regime table shape as ``main``.
    core_states = {
        label: _regime_states(loaded[label].daily, loaded[label].regime)
        for label in CORE_STRATEGIES
    }
    bundle = build_core_comparisons(
        core_artifacts,
        calendar=main_run.calendar,
        risk_free=config.evaluation.risk_free_rate,
        states=core_states,
        cvar_alpha=config.cvar.alpha,
        cvar_window=config.cvar.scenarios,
    )
    bootstrap = _bootstrap_all(bundle, loaded, config)

    output = resolve_output(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables_dir = output / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    figure_paths = plots.build_figures(
        loaded,
        bundle,
        output,
        bootstrap=bootstrap,
        alpha=config.cvar.alpha,
        window=config.cvar.scenarios,
        as_of_date=config.folds.final_test_end,
        schema_version=config.project.schema_version,
        config_hash=main_spec.config_hash,
    )
    figure_entries = sorted(
        (
            _entry(
                output,
                Path(artifact.path).stem,
                output / Path(artifact.path).name,
                _figure_sources(Path(artifact.path).stem, loaded),
                plots.FIGURES[Path(artifact.path).stem].unit,
            )
            for artifact in figure_paths
        ),
        key=lambda entry: entry["id"],
    )

    builders: dict[str, list[dict[str, Any]]] = {
        "data_audit": _table_data_audit(main_run),
        "validation_folds": _table_validation_folds(config),
        "hmm_diagnostics": _table_hmm_diagnostics(main_run),
        "alpha_metrics": _table_alpha_metrics(main_run),
        "main_oos_metrics": _table_main_oos_metrics(main_run, config),
        "core_ablations": _table_core_ablations(bundle),
        "bootstrap_intervals": _table_bootstrap_intervals(bundle, bootstrap),
        "robustness": _table_robustness(loaded, main_run, config),
        "execution_diagnostics": _table_execution_diagnostics(loaded, config),
        "alignment": _table_alignment(bundle),
    }
    table_entries: list[dict[str, Any]] = []
    for table_id in REQUIRED_TABLES:
        path = _write_csv(
            tables_dir / f"{table_id}.csv",
            TABLE_COLUMNS[table_id],
            builders[table_id],
        )
        table_entries.append(
            _entry(
                output,
                table_id,
                path,
                _table_sources(table_id, loaded),
                _TABLE_UNITS[table_id],
            )
        )
    table_entries.sort(key=lambda entry: entry["id"])

    source_runs = sorted(
        (
            _source_run_entry(
                _run_root(root) / run.manifest.run_id / "manifest.json",
                run.manifest,
            )
            for run in loaded.values()
        ),
        key=lambda entry: entry["run_id"],
    )
    settings = config.evaluation.bootstrap
    manifest = ReportManifest(
        report_version=REPORT_VERSION,
        source_runs=tuple(source_runs),
        figures=tuple(figure_entries),
        tables=tuple(table_entries),
        bootstrap={
            "method": settings.method,
            "mean_block": settings.mean_block_length,
            "repetitions": settings.repetitions,
            "seed": settings.seed,
            "confidence": settings.confidence,
            "sensitivities": list(settings.block_length_sensitivity),
        },
        disclosures=_disclosures(loaded),
    )
    (output / "report_manifest.json").write_text(
        manifest.to_json(), encoding="utf-8", newline="\n"
    )
    _write_report_md(
        output / "report.md",
        manifest,
        {
            entry["id"]: entry["path"]
            for entry in figure_entries
        },
    )
    return manifest


def _backtest_artifacts(run: ReportRun):
    from ..backtest.engine import BacktestArtifacts

    return BacktestArtifacts(
        daily=run.daily,
        targets=run.targets,
        actuals=run.actuals,
        trades=run.trades,
        solves=run.solves,
        cvar_audit=run.cvar_audit,
        manifest=_artifact_by_name(
            run.manifest.run_id, run.manifest, "daily.parquet"
        ),
    )


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def verify_report(output_dir: str | Path) -> ReportVerification:
    """Re-hash a report directory against ``report_manifest.json``.

    Checks every listed figure/table byte hash and size, that every required id
    is listed, that no listed file is missing, and that every source run's
    ``manifest.json`` still hashes to its recorded ``manifest_hash``. Recorded
    paths are confined before they are opened -- figures/tables to the report
    directory, source manifests to the repository -- so a tampered manifest
    cannot point verification at a file outside it; an escape is reported as a
    verification failure, not raised.
    """
    try:
        output = resolve_output(output_dir)
    except (PathEscapeError, OSError) as exc:
        return ReportVerification(
            ok=False, checked=0, failures=(f"report path {output_dir!r}: {exc}",)
        )
    manifest_path = output / "report_manifest.json"
    if not manifest_path.is_file():
        return ReportVerification(
            ok=False,
            checked=0,
            failures=(f"missing report manifest: {manifest_path}",),
        )
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ReportVerification(
            ok=False,
            checked=0,
            failures=(f"unparsable report manifest: {exc}",),
        )
    if not isinstance(data, Mapping):
        return ReportVerification(
            ok=False, checked=0, failures=("report manifest is not a mapping",)
        )

    failures: list[str] = []
    checked = 0
    for section, required in (
        ("figures", plots.REQUIRED_FIGURES),
        ("tables", REQUIRED_TABLES),
    ):
        entries = data.get(section) or []
        ids = {str(entry.get("id")) for entry in entries if isinstance(entry, Mapping)}
        absent = [entry_id for entry_id in required if entry_id not in ids]
        if absent:
            failures.append(
                f"{section}: missing required id(s): {', '.join(absent)}"
            )
        for entry in entries:
            if not isinstance(entry, Mapping):
                failures.append(f"{section}: malformed entry {entry!r}")
                continue
            entry_id = str(entry.get("id"))
            checked += 1
            recorded = entry.get("path")
            try:
                path = resolve_output(str(recorded), root=output)
            except (PathEscapeError, OSError):
                failures.append(
                    "figure/table path escapes the report directory: "
                    f"{entry_id} at {recorded}"
                )
                continue
            if not path.is_file():
                failures.append(
                    f"missing {section} artifact: {entry_id} at {recorded}"
                )
                continue
            digest = sha256_file(path)
            size = path.stat().st_size
            if digest != entry.get("content_hash"):
                failures.append(
                    f"hash mismatch: {entry_id} recorded "
                    f"{str(entry.get('content_hash'))[:16]} found {digest[:16]}"
                )
            if size != entry.get("byte_size"):
                failures.append(
                    f"size mismatch: {entry_id} recorded "
                    f"{entry.get('byte_size')} found {size}"
                )

    for run in data.get("source_runs") or []:
        if not isinstance(run, Mapping):
            failures.append(f"malformed source run entry {run!r}")
            continue
        checked += 1
        run_id = str(run.get("run_id"))
        recorded_path = run.get("manifest_path")
        if not recorded_path:
            failures.append(f"source run {run_id}: no manifest_path recorded")
            continue
        try:
            path = resolve_output(str(recorded_path))
        except (PathEscapeError, OSError):
            failures.append(
                "source manifest path escapes the repository: "
                f"{run_id} at {recorded_path}"
            )
            continue
        if not path.is_file():
            failures.append(
                f"missing source manifest: {run_id} at {recorded_path}"
            )
            continue
        if sha256_file(path) != run.get("manifest_hash"):
            failures.append(f"source manifest hash mismatch: {run_id}")

    return ReportVerification(
        ok=not failures, checked=checked, failures=tuple(failures)
    )
