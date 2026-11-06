"""Stage DAG, code fingerprint and the six production stage adapters.

The orchestrator in :mod:`cvar_portfolio.pipeline.run` treats every stage as a
pure function of its declared configuration paths and its upstream stage keys.
This module owns:

* the frozen :data:`STAGES` DAG (dependencies, output file names, the config
  sections each stage reads);
* :func:`code_hash`, the package-wide code fingerprint mixed into every stage
  key;
* :func:`default_registry`, which wires each stage to the module that already
  implements it. No research logic is duplicated here: the adapters only read
  upstream artifacts, call the documented functions and write the declared
  outputs.

The production adapters need the real pipeline history (Stage 1 labels, Stage 2
features, Stage 3 retraining and the locked final-test window), so the
integration suite exercises them at call-sequence level; the ``backtest`` and
``evaluate`` adapters are additionally run end to end on the synthetic frames of
``tests/integration/backtest_fixtures.py``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date as dt_date
from pathlib import Path
from typing import TYPE_CHECKING, Final

import polars as pl

from ..alpha.base import COL_MODEL_ID
from ..config import ExperimentConfig, canonical_json
from ..contracts import (
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
    ArtifactManifest,
    sha256_file,
)
from ..paths import relative_to_repo

if TYPE_CHECKING:  # pragma: no cover - typing only (run imports this module)
    from .run import StrategyTemplate

__all__ = [
    "STAGES",
    "PipelineError",
    "StageContext",
    "StageDefinition",
    "StageRunner",
    "code_hash",
    "default_registry",
]


class PipelineError(RuntimeError):
    """Raised when a stage, a runner contract or a manifest is unusable."""


# --------------------------------------------------------------------------- #
# Stage DAG
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class StageDefinition:
    """One node of the pipeline DAG.

    Attributes:
        name: Stage name, also the directory under ``_stages/``.
        depends_on: Direct dependency stage names, in evaluation order.
        outputs: Declared output file names. A runner must return exactly these
            names, each mapped to ``<stage directory>/<name>``.
        config_paths: Dotted paths of the configuration sections the stage
            reads. Every value is canonicalised into the stage key, so a change
            inside one of these sections reruns the stage.
        strategy_scoped: When true the strategy template is part of the stage
            key as well. Only ``backtest`` sets it: the core ablations share one
            :class:`ExperimentConfig` and differ only in the template, so the
            backtest stage must not be shared between them.
    """

    name: str
    depends_on: tuple[str, ...]
    outputs: tuple[str, ...]
    config_paths: tuple[str, ...]
    strategy_scoped: bool = False


STAGES: Final[tuple[StageDefinition, ...]] = (
    StageDefinition(
        "data",
        (),
        ("panel.parquet", "calendar.parquet", "universe.parquet", "labels.parquet"),
        # ``alpha.label_bins``/``alpha.label_range`` set the weekly relevance
        # bins of ``labels.parquet`` (``data/labels.py``), so the ``alpha``
        # section belongs to this stage's key: without it a resume would reuse
        # labels built with different bins and train on stale relevance.
        ("alpha", "data", "universe"),
    ),
    StageDefinition(
        "features",
        ("data",),
        ("stock_features.parquet", "market_features.parquet"),
        ("alpha", "universe"),
    ),
    StageDefinition(
        "regime",
        ("features",),
        ("regime_probabilities.parquet", "regime_diagnostics.parquet"),
        ("hmm", "rule_baseline"),
    ),
    StageDefinition(
        "alpha",
        ("features", "regime"),
        (
            "scores.parquet",
            "score_versions.parquet",
            "score_groups.parquet",
            "alpha_models.json",
        ),
        ("alpha", "folds"),
    ),
    StageDefinition(
        "backtest",
        ("data", "alpha"),
        (
            "daily.parquet",
            "targets.parquet",
            "actuals.parquet",
            "trades.parquet",
            "solves.parquet",
            "cvar_audit.parquet",
        ),
        # ``folds.definitions[0].validate_start`` and ``folds.final_test_end``
        # set the window the adapter backtests (``run_backtest_stage``).
        (
            "candidates",
            "cost",
            "cvar",
            "folds",
            "optimizer",
            "states",
            "strategy",
            "turnover",
        ),
        strategy_scoped=True,
    ),
    StageDefinition(
        "evaluate",
        ("backtest",),
        ("metrics.json", "weekly.parquet"),
        # ``cvar.alpha``/``cvar.scenarios`` are the alpha and window of the CVaR
        # metrics the adapter computes (``run_evaluate_stage``).
        ("cvar", "evaluation"),
    ),
)

STAGE_NAMES: Final[tuple[str, ...]] = tuple(stage.name for stage in STAGES)


def stage_definition(name: str) -> StageDefinition:
    """Return the definition of ``name`` (raises :class:`PipelineError`)."""
    for stage in STAGES:
        if stage.name == name:
            return stage
    raise PipelineError(f"unknown pipeline stage {name!r}; known stages: {list(STAGE_NAMES)}")


# --------------------------------------------------------------------------- #
# Code fingerprint
# --------------------------------------------------------------------------- #
def code_hash() -> str:
    """Return the SHA-256 of every ``*.py`` under ``src/cvar_portfolio``.

    The hash is over the sorted ``(package-relative POSIX path, SHA-256 of the
    file bytes)`` pairs, so a change to any stage module, adapter or helper
    invalidates every stage key that was computed before the edit.
    """
    package_root = Path(__file__).resolve().parents[1]
    entries: list[list[str]] = []
    for path in sorted(package_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        entries.append(
            [path.relative_to(package_root).as_posix(), sha256_file(path)]
        )
    digest = hashlib.sha256(canonical_json(entries).encode("utf-8")).hexdigest()
    return digest


# --------------------------------------------------------------------------- #
# Execution contract
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class StageContext:
    """Everything a stage runner may read.

    Attributes:
        run_id: Id of the run being executed.
        config: The run's frozen configuration.
        template: The run's strategy template.
        directory: The stage-key directory the runner writes into.
        upstream: ``stage -> {output file name: path}`` for every stage completed
            earlier in the DAG (direct dependencies and their ancestors), so a
            stage can read a transitive input without declaring a second
            dependency.
    """

    run_id: str
    config: ExperimentConfig
    template: "StrategyTemplate"
    directory: Path
    upstream: Mapping[str, Mapping[str, Path]]


StageRunner = Callable[[StageContext], Mapping[str, Path]]


# --------------------------------------------------------------------------- #
# Adapter helpers
# --------------------------------------------------------------------------- #
def _upstream(context: StageContext, stage: str, name: str) -> Path:
    try:
        path = Path(context.upstream[stage][name])
    except KeyError:
        raise PipelineError(
            f"stage {context.directory.name!r} requires upstream artifact "
            f"{stage}/{name}, which was not produced"
        ) from None
    if not path.is_file():
        raise PipelineError(
            f"stage {context.directory.name!r}: upstream artifact {stage}/{name} "
            f"is missing at {path}"
        )
    return path


def _output(context: StageContext, name: str) -> Path:
    return context.directory / name


def _relocate(source: Path, destination: Path) -> Path:
    """Move ``source`` and its manifest sidecar to the flat declared name.

    Stage 1's writer owns a nested ``universe/`` / ``labels/`` layout; the
    pipeline contract stores every declared artifact directly in the stage-key
    directory. The sidecar's recorded path is rewritten so it stays truthful.
    """
    if not source.is_file():
        raise PipelineError(f"stage 1 artifact was not written: {source}")
    sidecar = source.with_name(source.name + ".manifest.json")
    destination_sidecar = destination.with_name(destination.name + ".manifest.json")
    source.replace(destination)
    if sidecar.is_file():
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        payload["path"] = relative_to_repo(destination)
        sidecar.replace(destination_sidecar)
        destination_sidecar.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )
    return destination


def _write_parquet(frame: pl.DataFrame, path: Path) -> Path:
    frame.write_parquet(path)
    return path


# --------------------------------------------------------------------------- #
# Adapters
# --------------------------------------------------------------------------- #
def run_data_stage(context: StageContext) -> Mapping[str, Path]:
    """Normalize the source parquet, build the calendar, the universe and labels."""
    from ..data import labels as labels_module
    from ..data import panel as panel_module
    from ..data.calendar import build_trading_calendar

    source = Path(context.config.data.source_path)
    if not source.is_file():
        raise PipelineError(f"data stage: source parquet not found: {source}")

    panel_path = _output(context, "panel.parquet")
    panel_manifest = panel_module.build_daily_panel(source, panel_path, context.config)

    panel = pl.read_parquet(panel_path)
    calendar = build_trading_calendar(panel["trade_date"])
    calendar_path = _write_parquet(calendar, _output(context, "calendar.parquet"))

    labels_module.build_stage1_artifacts(
        panel_path,
        calendar_path,
        context.directory,
        context.config,
        source_hash=panel_manifest.source_hash,
        write_labels=True,
    )
    universe_path = _relocate(
        context.directory / "universe" / "weekly_universe.parquet",
        _output(context, "universe.parquet"),
    )
    labels_path = _relocate(
        context.directory / "labels" / "weekly_labels.parquet",
        _output(context, "labels.parquet"),
    )
    return {
        "panel.parquet": panel_path,
        "calendar.parquet": calendar_path,
        "universe.parquet": universe_path,
        "labels.parquet": labels_path,
    }


def run_features_stage(context: StageContext) -> Mapping[str, Path]:
    """Build the weekly market and stock feature tables from the panel."""
    from ..features.market import build_weekly_market_features
    from ..features.stock import build_weekly_stock_features

    panel = pl.scan_parquet(_upstream(context, "data", "panel.parquet"))
    universes = pl.read_parquet(_upstream(context, "data", "universe.parquet"))

    market = build_weekly_market_features(panel, universes)
    market_path = _write_parquet(
        market, _output(context, "market_features.parquet")
    )
    stock = build_weekly_stock_features(
        panel, universes, context.config, regime_probs=None
    )
    stock_path = _write_parquet(stock, _output(context, "stock_features.parquet"))
    return {
        "stock_features.parquet": stock_path,
        "market_features.parquet": market_path,
    }


def run_regime_stage(context: StageContext) -> Mapping[str, Path]:
    """Fit the monthly HMM / rule walk-forward on the market features."""
    from ..regime.walkforward import run_regime_walkforward

    market = pl.read_parquet(_upstream(context, "features", "market_features.parquet"))
    schedule = market.select("signal_date")
    probabilities, diagnostics = run_regime_walkforward(
        market, schedule, context.config
    )
    probabilities_path = _write_parquet(
        probabilities, _output(context, "regime_probabilities.parquet")
    )
    diagnostics_path = _write_parquet(
        diagnostics, _output(context, "regime_diagnostics.parquet")
    )
    return {
        "regime_probabilities.parquet": probabilities_path,
        "regime_diagnostics.parquet": diagnostics_path,
    }


def run_alpha_stage(context: StageContext) -> Mapping[str, Path]:
    """Train both alpha models, score the locked window and add the factor arm."""
    from ..alpha.dataset import build_alpha_dataset, make_annual_folds
    from ..alpha.factors import FACTOR_MODEL_ID, FixedFactorModel
    from ..alpha.walkforward import (
        SCORE_TABLE_COLUMNS,
        VERSION_COLUMNS,
        GROUP_DIAGNOSTIC_COLUMNS,
        AlphaModelSpec,
        run_alpha_final_test,
        run_alpha_walkforward,
    )

    features = pl.read_parquet(
        _upstream(context, "features", "stock_features.parquet")
    )
    labels = pl.read_parquet(_upstream(context, "data", "labels.parquet"))
    universe = pl.read_parquet(_upstream(context, "data", "universe.parquet"))
    regime = pl.read_parquet(
        _upstream(context, "regime", "regime_probabilities.parquet")
    )
    calendar = pl.read_parquet(_upstream(context, "data", "calendar.parquet"))

    dataset = build_alpha_dataset(features, labels, regime, universe, context.config)
    folds = make_annual_folds(calendar, context.config)

    score_frames: list[pl.DataFrame] = []
    version_frames: list[pl.DataFrame] = []
    group_frames: list[pl.DataFrame] = []
    models: dict[str, str] = {}
    for role in ("main", "ablation"):
        spec = AlphaModelSpec.from_config(context.config, role=role)
        validation = run_alpha_walkforward(dataset, folds, spec)
        final_test = run_alpha_final_test(
            dataset,
            spec,
            start=context.config.folds.final_test_start,
            end=context.config.folds.final_test_end,
            allow_final_test=True,
        )
        score_frames.extend((validation.scores, final_test.scores))
        version_frames.extend((validation.versions, final_test.versions))
        group_frames.extend(
            (validation.group_diagnostics, final_test.group_diagnostics)
        )
        models[spec.model] = spec.model_id

    # The fixed-factor arm is untrained but is needed twice: as the factor-alpha
    # ablation and as the equal-weight basket that calibrates the CVaR budget
    # scale (design sections 9.3 and 11.3). Its percentile blend is point-in-time
    # by construction, so scoring the whole dataset adds no leakage.
    factor_scores = (
        FixedFactorModel(context.config).fit(dataset).score(dataset).with_columns(
            pl.lit(FACTOR_MODEL_ID, dtype=pl.String).alias("model_version"),
            pl.lit("fixed_factor", dtype=pl.String).alias("fold"),
        )
    )
    score_frames.append(factor_scores)

    scores = pl.concat(
        [frame.select(list(SCORE_TABLE_COLUMNS)) for frame in score_frames]
    ).sort(["signal_date", "ts_code", "model_id"])
    versions = pl.concat(
        [frame.select(list(VERSION_COLUMNS)) for frame in version_frames]
    )
    groups = pl.concat(
        [frame.select(list(GROUP_DIAGNOSTIC_COLUMNS)) for frame in group_frames]
    )

    scores_path = _write_parquet(scores, _output(context, "scores.parquet"))
    versions_path = _write_parquet(
        versions, _output(context, "score_versions.parquet")
    )
    groups_path = _write_parquet(groups, _output(context, "score_groups.parquet"))
    models_path = _output(context, "alpha_models.json")
    models_path.write_text(
        json.dumps(models, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    return {
        "scores.parquet": scores_path,
        "score_versions.parquet": versions_path,
        "score_groups.parquet": groups_path,
        "alpha_models.json": models_path,
    }


def _reference_window(
    scores: pl.DataFrame,
    calendar: pl.DataFrame,
    *,
    model: str,
    validate_start: dt_date,
    final_test_end: dt_date,
    scenarios: int,
) -> tuple[dt_date, dt_date]:
    """Window of the fixed-factor reference series behind the CVaR budget scale.

    Design §11.3 calibrates the scale on the **training** reference returns, and
    the engine reads them through ``ReferenceSeries.before(cutoff)``. The first
    in-window signal's cutoff is that signal itself (it anchors its month), so
    the series has to start early enough to leave ``scenarios`` daily returns
    before it. Starting the series at ``validate_start`` instead would leave the
    first signal with only the few observations between the window start and
    itself, and the engine would reject the calibration.
    """
    signal_dates = (
        scores.filter(pl.col(COL_MODEL_ID) == model)
        .get_column(COL_SIGNAL_DATE)
        .unique()
        .sort()
    )
    if signal_dates.len() == 0:
        raise PipelineError(
            f"the score table has no {model!r} rows, so the CVaR budget "
            "reference cannot be calibrated; the alpha stage must emit the "
            "fixed-factor arm"
        )
    first = signal_dates.min()
    in_window = [
        day
        for day in signal_dates.to_list()
        if validate_start <= day <= final_test_end
    ]
    if not in_window:
        raise PipelineError(
            f"the {model!r} reference has no signal between {validate_start} "
            f"and {final_test_end}, so the CVaR budget cannot be calibrated"
        )
    first_cutoff = in_window[0]
    if first >= first_cutoff:
        raise PipelineError(
            f"the {model!r} reference starts at {first}, not before the first "
            f"validation signal {first_cutoff}; the CVaR budget scale needs "
            "training-window returns"
        )
    training_days = sum(
        1
        for day in calendar.get_column(COL_TRADE_DATE).to_list()
        if first <= day < first_cutoff
    )
    if training_days < scenarios:
        raise PipelineError(
            f"only {training_days} trading day(s) of reference history precede "
            f"the first validation signal {first_cutoff}, fewer than the "
            f"{scenarios}-day calibration window"
        )
    return first, final_test_end


def run_backtest_stage(context: StageContext) -> Mapping[str, Path]:
    """Run the weekly walk-forward backtest for the template's strategy."""
    from ..alpha.factors import FACTOR_MODEL_ID
    from ..backtest.engine import (
        BacktestInputs,
        reference_daily_returns,
        run_backtest,
    )

    panel = pl.read_parquet(_upstream(context, "data", "panel.parquet"))
    calendar = pl.read_parquet(_upstream(context, "data", "calendar.parquet"))
    universes = pl.read_parquet(_upstream(context, "data", "universe.parquet"))
    scores = pl.read_parquet(_upstream(context, "alpha", "scores.parquet"))
    regime = pl.read_parquet(
        _upstream(context, "regime", "regime_probabilities.parquet")
    )

    models_path = _upstream(context, "alpha", "alpha_models.json")
    models = json.loads(models_path.read_text(encoding="utf-8"))
    source = context.template.alpha_source
    if source == "fixed_factor":
        alpha_model = FACTOR_MODEL_ID
    else:
        if source not in models:
            raise PipelineError(
                f"alpha source {source!r} is not recorded in {models_path}; "
                f"known sources: {sorted(models)}"
            )
        alpha_model = str(models[source])

    if FACTOR_MODEL_ID not in set(scores["model_id"].to_list()):
        raise PipelineError(
            "the score table has no "
            f"{FACTOR_MODEL_ID!r} rows, so the CVaR budget reference cannot be "
            "calibrated; the alpha stage must emit the fixed-factor arm"
        )

    strategy = context.template.resolve(
        context.config, alpha_model, name=context.run_id
    )
    start = context.config.folds.definitions[0].validate_start
    end = context.config.folds.final_test_end
    reference_start, reference_end = _reference_window(
        scores,
        calendar,
        model=FACTOR_MODEL_ID,
        validate_start=start,
        final_test_end=end,
        scenarios=context.config.cvar.scenarios,
    )
    reference = reference_daily_returns(
        panel,
        calendar,
        scores,
        start=reference_start,
        end=reference_end,
        candidates=context.config.candidates.count,
        model=FACTOR_MODEL_ID,
    )
    reference_dates = tuple(
        day
        for day in calendar[COL_TRADE_DATE].to_list()
        if reference_start <= day <= reference_end
    )

    artifacts = run_backtest(
        BacktestInputs(
            panel=panel,
            calendar=calendar,
            universes=universes,
            scores=scores,
            regime=regime,
            start=start,
            end=end,
            reference_returns=reference,
            reference_dates=reference_dates,
            scale_history_end=None,
        ),
        strategy,
        context.config,
    )

    frames = {
        "daily.parquet": artifacts.daily,
        "targets.parquet": artifacts.targets,
        "actuals.parquet": artifacts.actuals,
        "trades.parquet": artifacts.trades,
        "solves.parquet": artifacts.solves,
        "cvar_audit.parquet": artifacts.cvar_audit,
    }
    return {
        name: _write_parquet(frame, _output(context, name))
        for name, frame in frames.items()
    }


def run_evaluate_stage(context: StageContext) -> Mapping[str, Path]:
    """Aggregate the backtest into weekly returns and the frozen metric set.

    The per-run stage owns the path metrics only. The three paired core
    comparisons of design section 14.1 need the *four* core runs' daily series
    on their common dates and are therefore built by
    :func:`cvar_portfolio.evaluation.comparisons.build_core_comparisons` (and
    the Task 4 report builder), not inside a single run's stage.

    The regime table is read as a *transitive* upstream (``backtest <- alpha <-
    regime``), so its key is already inside this stage's key and the stress
    metrics cannot silently describe a different regime model than the
    backtest's budgets did.

    The two audit layers keep their own date key. The stage passes the audit
    table as the *signal*-dated target layer and derives the *execution*-dated
    actual layer with
    :func:`cvar_portfolio.evaluation.metrics.audit_by_execution_date`, because
    the engine measures ``actual_violation`` on the day the target is filled.
    The attested ``metrics.json`` therefore reports the same actual layer the
    report tables recompute, instead of a signal-dated one.
    """
    import dataclasses

    from ..evaluation.metrics import (
        audit_by_execution_date,
        build_weekly_returns,
        compute_metrics,
    )

    daily = pl.read_parquet(_upstream(context, "backtest", "daily.parquet"))
    targets = pl.read_parquet(_upstream(context, "backtest", "targets.parquet"))
    actuals = pl.read_parquet(_upstream(context, "backtest", "actuals.parquet"))
    trades = pl.read_parquet(_upstream(context, "backtest", "trades.parquet"))
    solves = pl.read_parquet(_upstream(context, "backtest", "solves.parquet"))
    audit = pl.read_parquet(_upstream(context, "backtest", "cvar_audit.parquet"))
    calendar = pl.read_parquet(_upstream(context, "data", "calendar.parquet"))
    regime = pl.read_parquet(
        _upstream(context, "regime", "regime_probabilities.parquet")
    )

    weekly = build_weekly_returns(daily, calendar)
    metrics = compute_metrics(
        daily,
        weekly,
        risk_free=context.config.evaluation.risk_free_rate,
        states=_regime_states(daily, regime),
        cvar_alpha=context.config.cvar.alpha,
        cvar_window=context.config.cvar.scenarios,
        audit=audit,
        actual_audit=audit_by_execution_date(
            audit, daily, daily[COL_TRADE_DATE].min(), daily[COL_TRADE_DATE].max()
        ),
        targets=targets,
        actuals=actuals,
        trades=trades,
        solves=solves,
    )
    metrics_path = _output(context, "metrics.json")
    metrics_path.write_text(
        json.dumps(
            dataclasses.asdict(metrics),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    weekly_path = _write_parquet(weekly, _output(context, "weekly.parquet"))
    return {"metrics.json": metrics_path, "weekly.parquet": weekly_path}


def _regime_states(daily: pl.DataFrame, regime: pl.DataFrame) -> pl.DataFrame:
    """Regime state of every valued day, as ``trade_date, state``.

    ``regime_probabilities`` carries one row per *signal* date while ``daily``
    is valued on every trade date, so the state is carried forward with an
    as-of join: a valued day only ever sees the state published on or before
    it, which keeps the stress metrics point-in-time. Days before the first
    signal date get a null state and therefore belong to no stress window.
    """
    if "state" not in regime.columns:
        raise PipelineError(
            "regime/regime_probabilities.parquet lacks the state column "
            "required by the stress metrics"
        )
    observed = (
        regime.select(
            pl.col("signal_date").alias(COL_TRADE_DATE), pl.col("state")
        )
        .drop_nulls(["state", COL_TRADE_DATE])
        .unique(subset=[COL_TRADE_DATE], keep="last")
        .sort(COL_TRADE_DATE)
    )
    days = daily.select(COL_TRADE_DATE).unique().sort(COL_TRADE_DATE)
    return days.join_asof(observed, on=COL_TRADE_DATE, strategy="backward")


def default_registry() -> dict[str, StageRunner]:
    """Return the production runner for every stage of :data:`STAGES`."""
    return {
        "data": run_data_stage,
        "features": run_features_stage,
        "regime": run_regime_stage,
        "alpha": run_alpha_stage,
        "backtest": run_backtest_stage,
        "evaluate": run_evaluate_stage,
    }
