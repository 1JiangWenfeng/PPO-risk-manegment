"""Frozen experiment configuration.

``configs/main.yaml`` is the single source of truth for every approved primary
value in ``docs/superpowers/specs/2026-11-05-cvar-ml-portfolio-design.md``.
Model, test and script code must read those values through :func:`load_config`;
duplicating literals elsewhere is forbidden.

Every section is parsed into an immutable (``frozen=True, slots=True``)
dataclass. :meth:`ExperimentConfig.fingerprint` hashes a canonical JSON
rendering of the whole object with SHA-256 and truncates to
:data:`FINGERPRINT_HEX_CHARS` hexadecimal characters (64 bits), so any single
field mutation changes the fingerprint while repeated loads of the same file
are byte-identical.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "AlphaConfig",
    "AlphaModelConfig",
    "BootstrapConfig",
    "CandidateConfig",
    "ConfigError",
    "CostConfig",
    "CvarConfig",
    "CvarScenarioSetting",
    "DataConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "FINGERPRINT_HEX_CHARS",
    "FixedFactorConfig",
    "FoldConfig",
    "FoldsConfig",
    "HmmConfig",
    "OptimizerConfig",
    "ProjectConfig",
    "RuleBaselineConfig",
    "SignalConfig",
    "StateConfig",
    "StrategyConfig",
    "TurnoverConfig",
    "UniverseConfig",
    "canonical_json",
    "load_config",
    "load_config_mapping",
]

#: Length of the truncated SHA-256 fingerprint (16 hex chars = 64 bits).
FINGERPRINT_HEX_CHARS = 16

_JSON_SEPARATORS = (",", ":")
_CANONICAL_FLOAT_FORMAT = ".12g"

#: Market state names, in ascending risk order. Design section 8.1 fixes them.
STATE_NAMES: tuple[str, str, str] = ("low", "normal", "stress")

#: Admissible provenances of ``strategy.gamma``/``strategy.rho`` (design §10.3).
SELECTION_SOURCES: tuple[str, str] = ("validation_sweep", "provisional_prior")


class ConfigError(ValueError):
    """Raised when ``main.yaml`` is missing, malformed or internally inconsistent."""


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ProjectConfig:
    name: str
    version: str
    schema_version: str


@dataclass(frozen=True, slots=True)
class SignalConfig:
    frequency: str
    rule: str
    execution: str
    daily_valuation: bool


@dataclass(frozen=True, slots=True)
class DataConfig:
    source_path: Path
    read_only: bool
    start_date: date
    end_date: date
    warmup_year: int


@dataclass(frozen=True, slots=True)
class UniverseConfig:
    size: int
    min_history_days: int
    recent20_days: int
    recent20_min: int
    recent5_days: int
    recent5_min: int
    require_positive_signal_volume: bool
    require_positive_signal_amount: bool
    require_complete_features: bool
    ranking_metric: str
    ranking_order: str
    tie_break: str
    sensitivity_sizes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CandidateConfig:
    count: int
    sensitivity_counts: tuple[int, ...]
    scenario_validity_min_ratio: float
    incumbent_rule: str
    incumbent_zero_score: bool


@dataclass(frozen=True, slots=True)
class CvarScenarioSetting:
    alpha: float
    scenarios: int


@dataclass(frozen=True, slots=True)
class CvarConfig:
    alpha: float
    scenarios: int
    scenario_return_source: str
    risk_unit: str
    cash_daily_return: float
    linearization: str
    missing_return_fill: float
    sensitivities: tuple[CvarScenarioSetting, ...]
    budget_scale_rule: str
    budget_scale_source: str


@dataclass(frozen=True, slots=True)
class TurnoverConfig:
    cap: float
    definition: str
    sensitivities: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class CostConfig:
    per_side_rate: float
    charge_timing: str
    sensitivities: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StateConfig:
    """State-conditional cash floors, stock caps and CVaR budget multipliers.

    All tuples are aligned with :attr:`names` (``low``, ``normal``, ``stress``).
    """

    names: tuple[str, ...]
    cash_floors: tuple[float, ...]
    stock_caps: tuple[float, ...]
    budget_multiplier_grids: tuple[tuple[float, ...], ...]

    def state_index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise ConfigError(
                f"unknown market state {name!r}; expected one of {self.names}"
            ) from None

    def cash_floor(self, name: str) -> float:
        return self.cash_floors[self.state_index(name)]

    def stock_cap(self, name: str) -> float:
        return self.stock_caps[self.state_index(name)]

    def budget_multiplier_grid(self, name: str) -> tuple[float, ...]:
        return self.budget_multiplier_grids[self.state_index(name)]

    def valid_budget_triples(self) -> tuple[tuple[float, float, float], ...]:
        """Return ``(stress, normal, low)`` multiplier triples that satisfy the
        strict risk ordering ``B_stress < B_normal < B_low`` (design section 11.3).
        """
        stress_grid = self.budget_multiplier_grid("stress")
        normal_grid = self.budget_multiplier_grid("normal")
        low_grid = self.budget_multiplier_grid("low")
        triples = tuple(
            (stress, normal, low)
            for stress in stress_grid
            for normal in normal_grid
            for low in low_grid
            if stress < normal < low
        )
        if not triples:
            raise ConfigError(
                "no state budget multiplier triple satisfies the required strict "
                "ordering B_stress < B_normal < B_low: "
                f"stress={stress_grid}, normal={normal_grid}, low={low_grid}"
            )
        return triples


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    objective: str
    gamma_candidates: tuple[float, ...]
    solver_order: tuple[str, ...]
    weights_sum_tolerance: float
    cvar_tolerance: float
    min_active_weight: float
    cash_cost_reserve: str
    fallback_order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    """Frozen optimizer parameters of the primary strategy (design §12.1, §12.3).

    Attributes:
        gamma: Ridge penalty of the primary objective
            ``score_percentile - gamma * ||w||^2``. Load-time validation requires
            it to be a member of :attr:`OptimizerConfig.gamma_candidates`, so the
            frozen grid stays the only admissible source.
        rho: Soft-arm penalty per unit of CVaR budget excess (design §12.3).
        selection_source: Where ``gamma``/``rho`` came from: ``validation_sweep``
            when a rolling-validation sweep produced them, or
            ``provisional_prior`` when they were set in advance because no sweep
            was run. The distinction is reported, never silently dropped.

    Neither ``gamma`` nor ``rho`` was selected by rolling validation in this
    implementation; ``configs/main.yaml`` records that as
    ``selection_source: provisional_prior``.
    """

    gamma: float
    rho: float
    selection_source: str


@dataclass(frozen=True, slots=True)
class HmmConfig:
    n_states: int
    covariance_type: str
    seeds: tuple[int, ...]
    probability_type: str
    retrain_frequency: str
    zscore_clip: float
    state_mapping_rule: str
    fallback_order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RuleBaselineConfig:
    volatility_window: int
    drawdown_window: int
    stress_quantile: float
    low_quantile: float
    threshold_source: str
    state_mapping_rule: str


@dataclass(frozen=True, slots=True)
class FixedFactorConfig:
    name: str
    sign: int


@dataclass(frozen=True, slots=True)
class AlphaModelConfig:
    """Frozen LightGBM search space for one alpha model (design §10.3).

    ``grid`` holds the exact candidate parameter sets of the implementation
    default search space; the walk-forward coordinator (plan Stage 3 Task 3)
    selects among them on validation folds. Every value is a plain number so
    the grid can be hashed into the model id and the config fingerprint.
    """

    objective: str
    eval_at: tuple[int, ...]
    n_estimators: int
    early_stopping_rounds: int
    random_state: int
    grid: tuple[Mapping[str, float | int], ...]


@dataclass(frozen=True, slots=True)
class AlphaConfig:
    main_model: str
    label_bins: int
    ablation_model: str
    score_transform: str
    winsorize_quantiles: tuple[float, float]
    zero_variance_policy: str
    factor_combination: str
    fixed_factors: tuple[FixedFactorConfig, ...]
    label_range: tuple[int, int]
    lambdarank: AlphaModelConfig
    regression: AlphaModelConfig


@dataclass(frozen=True, slots=True)
class FoldConfig:
    name: str
    train_start: date
    train_end: date
    validate_start: date
    validate_end: date


@dataclass(frozen=True, slots=True)
class FoldsConfig:
    purge_trading_days: int
    max_training_years: int
    final_test_start: date
    final_test_end: date
    monthly_retrain: bool
    definitions: tuple[FoldConfig, ...]


@dataclass(frozen=True, slots=True)
class BootstrapConfig:
    method: str
    mean_block_length: int
    repetitions: int
    seed: int
    confidence: float
    block_length_sensitivity: tuple[int, ...]
    paired: bool


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    risk_free_rate: float
    primary_risk_metrics: tuple[str, ...]
    secondary_return_metrics: tuple[str, ...]
    implementation_metrics: tuple[str, ...]
    bootstrap: BootstrapConfig


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    project: ProjectConfig
    signal: SignalConfig
    data: DataConfig
    universe: UniverseConfig
    candidates: CandidateConfig
    cvar: CvarConfig
    turnover: TurnoverConfig
    cost: CostConfig
    states: StateConfig
    optimizer: OptimizerConfig
    strategy: StrategyConfig
    hmm: HmmConfig
    rule_baseline: RuleBaselineConfig
    alpha: AlphaConfig
    folds: FoldsConfig
    evaluation: EvaluationConfig

    def fingerprint(self) -> str:
        """Return the truncated SHA-256 of the canonical JSON form.

        The value is deterministic for identical configurations and changes
        when any field (float, int, string, date, sequence element) changes.
        """
        digest = hashlib.sha256(canonical_json(self).encode("utf-8")).hexdigest()
        return digest[:FINGERPRINT_HEX_CHARS]


# --------------------------------------------------------------------------- #
# Canonical JSON
# --------------------------------------------------------------------------- #
def _canonical(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _canonical(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, Enum):
        return _canonical(value.value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        # Stable, locale-independent rendering (e.g. 0.1 -> "0.1", 0.0 -> "0").
        return format(value, _CANONICAL_FLOAT_FORMAT)
    raise TypeError(f"cannot canonicalise value of type {type(value)!r}")


def canonical_json(value: Any) -> str:
    """Return a canonical JSON string: sorted keys, ISO dates, stable floats."""
    return json.dumps(
        _canonical(value),
        sort_keys=True,
        separators=_JSON_SEPARATORS,
        ensure_ascii=False,
    )


# --------------------------------------------------------------------------- #
# YAML reading helpers
# --------------------------------------------------------------------------- #
_TOP_LEVEL_KEYS = (
    "project",
    "signal",
    "data",
    "universe",
    "candidates",
    "cvar",
    "turnover",
    "cost",
    "states",
    "optimizer",
    "strategy",
    "hmm",
    "rule_baseline",
    "alpha",
    "folds",
    "evaluation",
)

_PROJECT_KEYS = ("name", "version", "schema_version")
_SIGNAL_KEYS = ("frequency", "rule", "execution", "daily_valuation")
_DATA_KEYS = ("source_path", "read_only", "start_date", "end_date", "warmup_year")
_UNIVERSE_KEYS = (
    "size",
    "min_history_days",
    "recent20_days",
    "recent20_min",
    "recent5_days",
    "recent5_min",
    "require_positive_signal_volume",
    "require_positive_signal_amount",
    "require_complete_features",
    "ranking_metric",
    "ranking_order",
    "tie_break",
    "sensitivity_sizes",
)
_CANDIDATE_KEYS = (
    "count",
    "sensitivity_counts",
    "scenario_validity_min_ratio",
    "incumbent_rule",
    "incumbent_zero_score",
)
_CVAR_KEYS = (
    "alpha",
    "scenarios",
    "scenario_return_source",
    "risk_unit",
    "cash_daily_return",
    "linearization",
    "missing_return_fill",
    "sensitivities",
    "budget_scale_rule",
    "budget_scale_source",
)
_TURNOVER_KEYS = ("cap", "definition", "sensitivities")
_COST_KEYS = ("per_side_rate", "charge_timing", "sensitivities")
_STATE_KEYS = ("names", "cash_floor", "stock_cap", "budget_multiplier")
_OPTIMIZER_KEYS = (
    "objective",
    "gamma_candidates",
    "solver_order",
    "weights_sum_tolerance",
    "cvar_tolerance",
    "min_active_weight",
    "cash_cost_reserve",
    "fallback_order",
)
_HMM_KEYS = (
    "n_states",
    "covariance_type",
    "seeds",
    "probability_type",
    "retrain_frequency",
    "zscore_clip",
    "state_mapping_rule",
    "fallback_order",
)
_STRATEGY_KEYS = ("gamma", "rho", "selection_source")
_RULE_KEYS = (
    "volatility_window",
    "drawdown_window",
    "stress_quantile",
    "low_quantile",
    "threshold_source",
    "state_mapping_rule",
)
_ALPHA_KEYS = (
    "main_model",
    "label_bins",
    "ablation_model",
    "score_transform",
    "winsorize_quantiles",
    "zero_variance_policy",
    "factor_combination",
    "fixed_factors",
    "label_range",
    "lambdarank",
    "regression",
)
_ALPHA_MODEL_KEYS = (
    "objective",
    "eval_at",
    "n_estimators",
    "early_stopping_rounds",
    "random_state",
    "grid",
)
_FIXED_FACTOR_KEYS = ("name", "sign")
_FOLD_KEYS = (
    "purge_trading_days",
    "max_training_years",
    "final_test_start",
    "final_test_end",
    "monthly_retrain",
    "definitions",
)
_FOLD_DEFINITION_KEYS = ("name", "train_start", "train_end", "validate_start", "validate_end")
_EVALUATION_KEYS = (
    "risk_free_rate",
    "primary_risk_metrics",
    "secondary_return_metrics",
    "implementation_metrics",
    "bootstrap",
)
_BOOTSTRAP_KEYS = (
    "method",
    "mean_block_length",
    "repetitions",
    "seed",
    "confidence",
    "block_length_sensitivity",
    "paired",
)
_CVAR_SENSITIVITY_KEYS = ("alpha", "scenarios")


def _check_keys(section: Mapping[str, Any], allowed: Sequence[str], where: str) -> None:
    unknown = sorted(set(section) - set(allowed))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(unknown)}")
    missing = [key for key in allowed if key not in section]
    if missing:
        raise ConfigError(f"{where}: missing required key(s) {', '.join(missing)}")


def _get(section: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"missing required key {where}.{key}")
    return section[key]


def _mapping(
    parent: Mapping[str, Any], key: str, allowed: Sequence[str], where: str
) -> Mapping[str, Any]:
    value = _get(parent, key, where)
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where}.{key} must be a mapping, got {type(value).__name__}")
    _check_keys(value, allowed, f"{where}.{key}")
    return value


def _string(section: Mapping[str, Any], key: str, where: str) -> str:
    value = _get(section, key, where)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}.{key} must be a non-empty string, got {value!r}")
    return value


def _boolean(section: Mapping[str, Any], key: str, where: str) -> bool:
    value = _get(section, key, where)
    if not isinstance(value, bool):
        raise ConfigError(f"{where}.{key} must be a boolean, got {value!r}")
    return value


def _number(section: Mapping[str, Any], key: str, where: str) -> float:
    value = _get(section, key, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}.{key} must be a number, got {value!r}")
    return float(value)


def _finite_number(section: Mapping[str, Any], key: str, where: str) -> float:
    value = _number(section, key, where)
    if not math.isfinite(value):
        raise ConfigError(f"{where}.{key} must be finite, got {value!r}")
    return value


def _integer(section: Mapping[str, Any], key: str, where: str) -> int:
    value = _get(section, key, where)
    if isinstance(value, bool):
        raise ConfigError(f"{where}.{key} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ConfigError(f"{where}.{key} must be an integer, got {value!r}")


def _date_value(section: Mapping[str, Any], key: str, where: str) -> date:
    value = _get(section, key, where)
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ConfigError(f"{where}.{key} must be an ISO date, got {value!r}") from exc
    raise ConfigError(f"{where}.{key} must be an ISO date, got {value!r}")


def _sequence(section: Mapping[str, Any], key: str, where: str) -> list[Any]:
    value = _get(section, key, where)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{where}.{key} must be a list, got {type(value).__name__}")
    return list(value)


def _number_list(section: Mapping[str, Any], key: str, where: str) -> tuple[float, ...]:
    items = _sequence(section, key, where)
    for index, item in enumerate(items):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ConfigError(f"{where}.{key}[{index}] must be a number, got {item!r}")
    return tuple(float(item) for item in items)


def _integer_list(section: Mapping[str, Any], key: str, where: str) -> tuple[int, ...]:
    items = _sequence(section, key, where)
    for index, item in enumerate(items):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ConfigError(f"{where}.{key}[{index}] must be an integer, got {item!r}")
    return tuple(int(item) for item in items)


def _string_list(section: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    items = _sequence(section, key, where)
    for index, item in enumerate(items):
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"{where}.{key}[{index}] must be a non-empty string, got {item!r}")
    return tuple(items)


# --------------------------------------------------------------------------- #
# Section loaders
# --------------------------------------------------------------------------- #
def _load_project(root: Mapping[str, Any]) -> ProjectConfig:
    section = _mapping(root, "project", _PROJECT_KEYS, "config")
    return ProjectConfig(
        name=_string(section, "name", "config.project"),
        version=_string(section, "version", "config.project"),
        schema_version=_string(section, "schema_version", "config.project"),
    )


def _load_signal(root: Mapping[str, Any]) -> SignalConfig:
    section = _mapping(root, "signal", _SIGNAL_KEYS, "config")
    return SignalConfig(
        frequency=_string(section, "frequency", "config.signal"),
        rule=_string(section, "rule", "config.signal"),
        execution=_string(section, "execution", "config.signal"),
        daily_valuation=_boolean(section, "daily_valuation", "config.signal"),
    )


def _load_data(root: Mapping[str, Any]) -> DataConfig:
    section = _mapping(root, "data", _DATA_KEYS, "config")
    raw_path = _string(section, "source_path", "config.data")
    return DataConfig(
        source_path=Path(raw_path),
        read_only=_boolean(section, "read_only", "config.data"),
        start_date=_date_value(section, "start_date", "config.data"),
        end_date=_date_value(section, "end_date", "config.data"),
        warmup_year=_integer(section, "warmup_year", "config.data"),
    )


def _load_universe(root: Mapping[str, Any]) -> UniverseConfig:
    section = _mapping(root, "universe", _UNIVERSE_KEYS, "config")
    where = "config.universe"
    return UniverseConfig(
        size=_integer(section, "size", where),
        min_history_days=_integer(section, "min_history_days", where),
        recent20_days=_integer(section, "recent20_days", where),
        recent20_min=_integer(section, "recent20_min", where),
        recent5_days=_integer(section, "recent5_days", where),
        recent5_min=_integer(section, "recent5_min", where),
        require_positive_signal_volume=_boolean(
            section, "require_positive_signal_volume", where
        ),
        require_positive_signal_amount=_boolean(
            section, "require_positive_signal_amount", where
        ),
        require_complete_features=_boolean(section, "require_complete_features", where),
        ranking_metric=_string(section, "ranking_metric", where),
        ranking_order=_string(section, "ranking_order", where),
        tie_break=_string(section, "tie_break", where),
        sensitivity_sizes=_integer_list(section, "sensitivity_sizes", where),
    )


def _load_candidates(root: Mapping[str, Any]) -> CandidateConfig:
    section = _mapping(root, "candidates", _CANDIDATE_KEYS, "config")
    where = "config.candidates"
    return CandidateConfig(
        count=_integer(section, "count", where),
        sensitivity_counts=_integer_list(section, "sensitivity_counts", where),
        scenario_validity_min_ratio=_number(section, "scenario_validity_min_ratio", where),
        incumbent_rule=_string(section, "incumbent_rule", where),
        incumbent_zero_score=_boolean(section, "incumbent_zero_score", where),
    )


def _load_cvar(root: Mapping[str, Any]) -> CvarConfig:
    section = _mapping(root, "cvar", _CVAR_KEYS, "config")
    where = "config.cvar"
    raw_sensitivities = _sequence(section, "sensitivities", where)
    sensitivities: list[CvarScenarioSetting] = []
    for index, item in enumerate(raw_sensitivities):
        item_where = f"{where}.sensitivities[{index}]"
        if not isinstance(item, Mapping):
            raise ConfigError(f"{item_where} must be a mapping")
        _check_keys(item, _CVAR_SENSITIVITY_KEYS, item_where)
        sensitivities.append(
            CvarScenarioSetting(
                alpha=_number(item, "alpha", item_where),
                scenarios=_integer(item, "scenarios", item_where),
            )
        )
    return CvarConfig(
        alpha=_number(section, "alpha", where),
        scenarios=_integer(section, "scenarios", where),
        scenario_return_source=_string(section, "scenario_return_source", where),
        risk_unit=_string(section, "risk_unit", where),
        cash_daily_return=_number(section, "cash_daily_return", where),
        linearization=_string(section, "linearization", where),
        missing_return_fill=_number(section, "missing_return_fill", where),
        sensitivities=tuple(sensitivities),
        budget_scale_rule=_string(section, "budget_scale_rule", where),
        budget_scale_source=_string(section, "budget_scale_source", where),
    )


def _load_turnover(root: Mapping[str, Any]) -> TurnoverConfig:
    section = _mapping(root, "turnover", _TURNOVER_KEYS, "config")
    where = "config.turnover"
    return TurnoverConfig(
        cap=_number(section, "cap", where),
        definition=_string(section, "definition", where),
        sensitivities=_number_list(section, "sensitivities", where),
    )


def _load_cost(root: Mapping[str, Any]) -> CostConfig:
    section = _mapping(root, "cost", _COST_KEYS, "config")
    where = "config.cost"
    return CostConfig(
        per_side_rate=_number(section, "per_side_rate", where),
        charge_timing=_string(section, "charge_timing", where),
        sensitivities=_number_list(section, "sensitivities", where),
    )


def _load_states(root: Mapping[str, Any]) -> StateConfig:
    section = _mapping(root, "states", _STATE_KEYS, "config")
    where = "config.states"
    names = _string_list(section, "names", where)
    cash_floors = _number_list(section, "cash_floor", where)
    stock_caps = _number_list(section, "stock_cap", where)

    raw_grids = _get(section, "budget_multiplier", where)
    if not isinstance(raw_grids, Mapping):
        raise ConfigError(f"{where}.budget_multiplier must be a mapping keyed by state name")
    _check_keys(raw_grids, names, f"{where}.budget_multiplier")

    grids: list[tuple[float, ...]] = []
    for name in names:
        raw_grid = raw_grids[name]
        if isinstance(raw_grid, (str, bytes)) or not isinstance(raw_grid, Sequence):
            raise ConfigError(f"{where}.budget_multiplier.{name} must be a list")
        grid: list[float] = []
        for index, item in enumerate(raw_grid):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ConfigError(
                    f"{where}.budget_multiplier.{name}[{index}] must be a number, got {item!r}"
                )
            grid.append(float(item))
        grids.append(tuple(grid))

    return StateConfig(
        names=names,
        cash_floors=cash_floors,
        stock_caps=stock_caps,
        budget_multiplier_grids=tuple(grids),
    )


def _load_optimizer(root: Mapping[str, Any]) -> OptimizerConfig:
    section = _mapping(root, "optimizer", _OPTIMIZER_KEYS, "config")
    where = "config.optimizer"
    return OptimizerConfig(
        objective=_string(section, "objective", where),
        gamma_candidates=_number_list(section, "gamma_candidates", where),
        solver_order=_string_list(section, "solver_order", where),
        weights_sum_tolerance=_number(section, "weights_sum_tolerance", where),
        cvar_tolerance=_number(section, "cvar_tolerance", where),
        min_active_weight=_number(section, "min_active_weight", where),
        cash_cost_reserve=_string(section, "cash_cost_reserve", where),
        fallback_order=_string_list(section, "fallback_order", where),
    )


def _load_strategy(root: Mapping[str, Any]) -> StrategyConfig:
    section = _mapping(root, "strategy", _STRATEGY_KEYS, "config")
    where = "config.strategy"
    gamma = _finite_number(section, "gamma", where)
    if gamma < 0.0:
        raise ConfigError(f"{where}.gamma must be non-negative, got {gamma}")
    rho = _finite_number(section, "rho", where)
    if rho <= 0.0:
        raise ConfigError(f"{where}.rho must be positive, got {rho}")
    selection_source = _string(section, "selection_source", where)
    if selection_source not in SELECTION_SOURCES:
        raise ConfigError(
            f"{where}.selection_source must be one of {list(SELECTION_SOURCES)}, "
            f"got {selection_source!r}"
        )
    return StrategyConfig(
        gamma=gamma, rho=rho, selection_source=selection_source
    )


def _load_hmm(root: Mapping[str, Any]) -> HmmConfig:
    section = _mapping(root, "hmm", _HMM_KEYS, "config")
    where = "config.hmm"
    return HmmConfig(
        n_states=_integer(section, "n_states", where),
        covariance_type=_string(section, "covariance_type", where),
        seeds=_integer_list(section, "seeds", where),
        probability_type=_string(section, "probability_type", where),
        retrain_frequency=_string(section, "retrain_frequency", where),
        zscore_clip=_number(section, "zscore_clip", where),
        state_mapping_rule=_string(section, "state_mapping_rule", where),
        fallback_order=_string_list(section, "fallback_order", where),
    )


def _load_rule_baseline(root: Mapping[str, Any]) -> RuleBaselineConfig:
    section = _mapping(root, "rule_baseline", _RULE_KEYS, "config")
    where = "config.rule_baseline"
    return RuleBaselineConfig(
        volatility_window=_integer(section, "volatility_window", where),
        drawdown_window=_integer(section, "drawdown_window", where),
        stress_quantile=_number(section, "stress_quantile", where),
        low_quantile=_number(section, "low_quantile", where),
        threshold_source=_string(section, "threshold_source", where),
        state_mapping_rule=_string(section, "state_mapping_rule", where),
    )


def _load_alpha_model(
    section: Mapping[str, Any], key: str, where: str
) -> AlphaModelConfig:
    model_where = f"{where}.{key}"
    model_section = _mapping(section, key, _ALPHA_MODEL_KEYS, model_where)

    raw_grid = _sequence(model_section, "grid", model_where)
    grid: list[Mapping[str, float | int]] = []
    for index, entry in enumerate(raw_grid):
        entry_where = f"{model_where}.grid[{index}]"
        if not isinstance(entry, Mapping) or not entry:
            raise ConfigError(f"{entry_where} must be a non-empty mapping")
        parameters: dict[str, float | int] = {}
        for name, value in entry.items():
            if not isinstance(name, str) or not name.strip():
                raise ConfigError(f"{entry_where} has an invalid parameter name {name!r}")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(
                    f"{entry_where}.{name} must be a number, got {value!r}"
                )
            parameters[name] = value
        grid.append(parameters)
    if not grid:
        raise ConfigError(f"{model_where}.grid must not be empty")

    return AlphaModelConfig(
        objective=_string(model_section, "objective", model_where),
        eval_at=_integer_list(model_section, "eval_at", model_where),
        n_estimators=_integer(model_section, "n_estimators", model_where),
        early_stopping_rounds=_integer(
            model_section, "early_stopping_rounds", model_where
        ),
        random_state=_integer(model_section, "random_state", model_where),
        grid=tuple(grid),
    )


def _load_alpha(root: Mapping[str, Any]) -> AlphaConfig:
    section = _mapping(root, "alpha", _ALPHA_KEYS, "config")
    where = "config.alpha"

    raw_factors = _sequence(section, "fixed_factors", where)
    factors: list[FixedFactorConfig] = []
    for index, item in enumerate(raw_factors):
        item_where = f"{where}.fixed_factors[{index}]"
        if not isinstance(item, Mapping):
            raise ConfigError(f"{item_where} must be a mapping")
        _check_keys(item, _FIXED_FACTOR_KEYS, item_where)
        factors.append(
            FixedFactorConfig(
                name=_string(item, "name", item_where),
                sign=_integer(item, "sign", item_where),
            )
        )

    winsorize = _number_list(section, "winsorize_quantiles", where)
    if len(winsorize) != 2:
        raise ConfigError(f"{where}.winsorize_quantiles must contain exactly 2 numbers")

    label_range = _integer_list(section, "label_range", where)
    if len(label_range) != 2:
        raise ConfigError(f"{where}.label_range must contain exactly 2 integers")

    return AlphaConfig(
        main_model=_string(section, "main_model", where),
        label_bins=_integer(section, "label_bins", where),
        ablation_model=_string(section, "ablation_model", where),
        score_transform=_string(section, "score_transform", where),
        winsorize_quantiles=(winsorize[0], winsorize[1]),
        zero_variance_policy=_string(section, "zero_variance_policy", where),
        factor_combination=_string(section, "factor_combination", where),
        fixed_factors=tuple(factors),
        label_range=(label_range[0], label_range[1]),
        lambdarank=_load_alpha_model(section, "lambdarank", where),
        regression=_load_alpha_model(section, "regression", where),
    )


def _load_folds(root: Mapping[str, Any]) -> FoldsConfig:
    section = _mapping(root, "folds", _FOLD_KEYS, "config")
    where = "config.folds"

    raw_definitions = _sequence(section, "definitions", where)
    definitions: list[FoldConfig] = []
    for index, item in enumerate(raw_definitions):
        item_where = f"{where}.definitions[{index}]"
        if not isinstance(item, Mapping):
            raise ConfigError(f"{item_where} must be a mapping")
        _check_keys(item, _FOLD_DEFINITION_KEYS, item_where)
        definitions.append(
            FoldConfig(
                name=_string(item, "name", item_where),
                train_start=_date_value(item, "train_start", item_where),
                train_end=_date_value(item, "train_end", item_where),
                validate_start=_date_value(item, "validate_start", item_where),
                validate_end=_date_value(item, "validate_end", item_where),
            )
        )

    return FoldsConfig(
        purge_trading_days=_integer(section, "purge_trading_days", where),
        max_training_years=_integer(section, "max_training_years", where),
        final_test_start=_date_value(section, "final_test_start", where),
        final_test_end=_date_value(section, "final_test_end", where),
        monthly_retrain=_boolean(section, "monthly_retrain", where),
        definitions=tuple(definitions),
    )


def _load_evaluation(root: Mapping[str, Any]) -> EvaluationConfig:
    section = _mapping(root, "evaluation", _EVALUATION_KEYS, "config")
    where = "config.evaluation"
    bootstrap_section = _mapping(section, "bootstrap", _BOOTSTRAP_KEYS, where)
    bootstrap_where = f"{where}.bootstrap"
    bootstrap = BootstrapConfig(
        method=_string(bootstrap_section, "method", bootstrap_where),
        mean_block_length=_integer(bootstrap_section, "mean_block_length", bootstrap_where),
        repetitions=_integer(bootstrap_section, "repetitions", bootstrap_where),
        seed=_integer(bootstrap_section, "seed", bootstrap_where),
        confidence=_number(bootstrap_section, "confidence", bootstrap_where),
        block_length_sensitivity=_integer_list(
            bootstrap_section, "block_length_sensitivity", bootstrap_where
        ),
        paired=_boolean(bootstrap_section, "paired", bootstrap_where),
    )
    return EvaluationConfig(
        risk_free_rate=_number(section, "risk_free_rate", where),
        primary_risk_metrics=_string_list(section, "primary_risk_metrics", where),
        secondary_return_metrics=_string_list(section, "secondary_return_metrics", where),
        implementation_metrics=_string_list(section, "implementation_metrics", where),
        bootstrap=bootstrap,
    )


# --------------------------------------------------------------------------- #
# Cross-section validation
# --------------------------------------------------------------------------- #
def _in_unit_interval(value: float, name: str) -> None:
    if not 0.0 < value < 1.0:
        raise ConfigError(f"{name} must be strictly between 0 and 1, got {value}")


def _validate(config: ExperimentConfig) -> None:
    states = config.states
    if states.names != STATE_NAMES:
        raise ConfigError(
            f"config.states.names must be exactly {list(STATE_NAMES)}, got {list(states.names)}"
        )
    if not (
        len(states.cash_floors)
        == len(states.stock_caps)
        == len(states.budget_multiplier_grids)
        == len(states.names)
    ):
        raise ConfigError(
            "config.states: cash_floor, stock_cap and budget_multiplier must each "
            "provide exactly one entry per state in names"
        )
    low_cash, normal_cash, stress_cash = states.cash_floors
    if not low_cash <= normal_cash <= stress_cash:
        raise ConfigError(
            "config.states.cash_floor must be non-decreasing from low to stress, got "
            f"{list(states.cash_floors)}"
        )
    low_cap, normal_cap, stress_cap = states.stock_caps
    if not low_cap >= normal_cap >= stress_cap:
        raise ConfigError(
            "config.states.stock_cap must be non-increasing from low to stress, got "
            f"{list(states.stock_caps)}"
        )
    for floor in states.cash_floors:
        if not 0.0 <= floor < 1.0:
            raise ConfigError(f"config.states.cash_floor values must be in [0, 1), got {floor}")
    for cap in states.stock_caps:
        _in_unit_interval(cap, "config.states.stock_cap values")
    for name in states.names:
        if not states.budget_multiplier_grid(name):
            raise ConfigError(f"config.states.budget_multiplier.{name} must not be empty")
        for multiplier in states.budget_multiplier_grid(name):
            if multiplier <= 0.0:
                raise ConfigError(
                    f"config.states.budget_multiplier.{name} values must be positive, "
                    f"got {multiplier}"
                )
    # Raises ConfigError when B_stress < B_normal < B_low is unreachable.
    states.valid_budget_triples()

    universe = config.universe
    if universe.size <= 0:
        raise ConfigError(f"config.universe.size must be positive, got {universe.size}")
    if universe.min_history_days <= 0:
        raise ConfigError("config.universe.min_history_days must be positive")
    if universe.recent20_min > universe.recent20_days:
        raise ConfigError("config.universe.recent20_min cannot exceed recent20_days")
    if universe.recent5_min > universe.recent5_days:
        raise ConfigError("config.universe.recent5_min cannot exceed recent5_days")

    candidates = config.candidates
    if not 0 < candidates.count <= universe.size:
        raise ConfigError(
            "config.candidates.count must be positive and no larger than universe.size, got "
            f"{candidates.count} vs {universe.size}"
        )
    if not 0.0 < candidates.scenario_validity_min_ratio <= 1.0:
        raise ConfigError(
            "config.candidates.scenario_validity_min_ratio must be in (0, 1]"
        )

    cvar = config.cvar
    _in_unit_interval(cvar.alpha, "config.cvar.alpha")
    if cvar.scenarios < 2:
        raise ConfigError("config.cvar.scenarios must be at least 2")
    for setting in cvar.sensitivities:
        _in_unit_interval(setting.alpha, "config.cvar.sensitivities[*].alpha")
        if setting.scenarios < 2:
            raise ConfigError("config.cvar.sensitivities[*].scenarios must be at least 2")

    if not 0.0 < config.turnover.cap <= 1.0:
        raise ConfigError("config.turnover.cap must be in (0, 1]")
    for cap in config.turnover.sensitivities:
        if not 0.0 < cap <= 1.0:
            raise ConfigError("config.turnover.sensitivities values must be in (0, 1]")
    if config.cost.per_side_rate < 0.0:
        raise ConfigError("config.cost.per_side_rate must be non-negative")
    for rate in config.cost.sensitivities:
        if rate < 0.0:
            raise ConfigError("config.cost.sensitivities values must be non-negative")

    if config.hmm.n_states != len(states.names):
        raise ConfigError(
            f"config.hmm.n_states ({config.hmm.n_states}) must match the number of "
            f"declared states ({len(states.names)})"
        )
    rule = config.rule_baseline
    for name, value in (
        ("config.rule_baseline.stress_quantile", rule.stress_quantile),
        ("config.rule_baseline.low_quantile", rule.low_quantile),
    ):
        _in_unit_interval(value, name)
    if rule.low_quantile >= rule.stress_quantile:
        raise ConfigError(
            "config.rule_baseline.low_quantile must be below stress_quantile"
        )

    alpha = config.alpha
    if alpha.label_bins < 2:
        raise ConfigError("config.alpha.label_bins must be at least 2")
    if alpha.label_range != (0, alpha.label_bins - 1):
        raise ConfigError(
            "config.alpha.label_range must be (0, label_bins - 1), got "
            f"{list(alpha.label_range)} for {alpha.label_bins} bins"
        )
    winsor_low, winsor_high = alpha.winsorize_quantiles
    if not 0.0 <= winsor_low < winsor_high <= 1.0:
        raise ConfigError("config.alpha.winsorize_quantiles must satisfy 0 <= low < high <= 1")
    if not alpha.fixed_factors:
        raise ConfigError("config.alpha.fixed_factors must not be empty")
    for factor in alpha.fixed_factors:
        if factor.sign not in (-1, 1):
            raise ConfigError(
                f"config.alpha.fixed_factors[{factor.name}].sign must be -1 or 1"
            )
    if alpha.lambdarank.objective != "lambdarank":
        raise ConfigError(
            "config.alpha.lambdarank.objective must be 'lambdarank', got "
            f"{alpha.lambdarank.objective!r}"
        )
    if alpha.regression.objective != "regression":
        raise ConfigError(
            "config.alpha.regression.objective must be 'regression', got "
            f"{alpha.regression.objective!r}"
        )
    for name, model in (
        ("lambdarank", alpha.lambdarank),
        ("regression", alpha.regression),
    ):
        where = f"config.alpha.{name}"
        if model.n_estimators < 1:
            raise ConfigError(f"{where}.n_estimators must be positive")
        if model.early_stopping_rounds < 0:
            raise ConfigError(f"{where}.early_stopping_rounds must be non-negative")
        if model.random_state < 0:
            raise ConfigError(f"{where}.random_state must be non-negative")
        if any(value < 1 for value in model.eval_at):
            raise ConfigError(f"{where}.eval_at values must be positive")
        if not model.grid:
            raise ConfigError(f"{where}.grid must not be empty")

    folds = config.folds
    if folds.purge_trading_days < 5:
        raise ConfigError(
            "config.folds.purge_trading_days must be at least 5 trading days (label span)"
        )
    if folds.max_training_years < 1:
        raise ConfigError("config.folds.max_training_years must be positive")
    if not folds.definitions:
        raise ConfigError("config.folds.definitions must not be empty")
    previous_validate_end: date | None = None
    for fold in folds.definitions:
        where = f"config.folds.definitions[{fold.name}]"
        if not fold.train_start < fold.train_end < fold.validate_start <= fold.validate_end:
            raise ConfigError(
                f"{where}: expected train_start < train_end < validate_start <= validate_end"
            )
        if previous_validate_end is not None and fold.validate_start <= previous_validate_end:
            raise ConfigError(f"{where}: validate windows must increase and must not overlap")
        previous_validate_end = fold.validate_end
        if fold.validate_start >= folds.final_test_start:
            raise ConfigError(f"{where}: validation window must precede the final test window")
    if folds.final_test_start >= folds.final_test_end:
        raise ConfigError("config.folds.final_test_start must precede final_test_end")
    if config.data.start_date >= config.data.end_date:
        raise ConfigError("config.data.start_date must precede end_date")
    if config.data.end_date < folds.final_test_end:
        raise ConfigError(
            "config.data.end_date must cover the final test end "
            f"({folds.final_test_end.isoformat()})"
        )
    first_train_year = min(fold.train_start.year for fold in folds.definitions)
    if config.data.warmup_year >= first_train_year:
        raise ConfigError(
            "config.data.warmup_year must precede the first training year, got "
            f"{config.data.warmup_year} vs {first_train_year}"
        )
    if not config.data.read_only:
        raise ConfigError(
            "config.data.read_only must stay true: the raw parquet is never modified"
        )

    optimizer = config.optimizer
    if not optimizer.solver_order:
        raise ConfigError("config.optimizer.solver_order must not be empty")
    for name, tolerance in (
        ("config.optimizer.weights_sum_tolerance", optimizer.weights_sum_tolerance),
        ("config.optimizer.cvar_tolerance", optimizer.cvar_tolerance),
        ("config.optimizer.min_active_weight", optimizer.min_active_weight),
    ):
        if tolerance <= 0.0:
            raise ConfigError(f"{name} must be positive")

    strategy = config.strategy
    if strategy.gamma not in optimizer.gamma_candidates:
        raise ConfigError(
            "config.strategy.gamma must be one of config.optimizer.gamma_candidates "
            f"{list(optimizer.gamma_candidates)}, got {strategy.gamma}"
        )

    bootstrap = config.evaluation.bootstrap
    if bootstrap.repetitions < 1:
        raise ConfigError("config.evaluation.bootstrap.repetitions must be positive")
    if bootstrap.mean_block_length < 1:
        raise ConfigError("config.evaluation.bootstrap.mean_block_length must be positive")
    _in_unit_interval(bootstrap.confidence, "config.evaluation.bootstrap.confidence")
    if not bootstrap.block_length_sensitivity:
        raise ConfigError("config.evaluation.bootstrap.block_length_sensitivity must not be empty")


# --------------------------------------------------------------------------- #
# Public loader
# --------------------------------------------------------------------------- #
def load_config_mapping(
    raw: Mapping[str, Any], *, origin: str = "<mapping>"
) -> ExperimentConfig:
    """Validate an already-parsed configuration mapping into a frozen config.

    This is the single validation path: :func:`load_config` only reads YAML and
    delegates here, so an overlay resolved in memory (``configs/ablations``,
    ``configs/robustness``) is checked exactly like ``configs/main.yaml`` and
    cannot bypass a type or frozen-value check.

    Args:
        raw: Mapping with the same top-level sections as ``configs/main.yaml``.
        origin: Name used in every error message; callers pass the file the
            mapping was read from so a failure names the offending file.

    Raises:
        ConfigError: If the mapping is not a mapping, has unknown or missing
            keys, or violates a frozen design constraint (including
            ``B_stress < B_normal < B_low`` and
            ``strategy.gamma in optimizer.gamma_candidates``).
    """
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{origin} must contain a YAML mapping at the top level")
    _check_keys(raw, _TOP_LEVEL_KEYS, "config")

    config = ExperimentConfig(
        project=_load_project(raw),
        signal=_load_signal(raw),
        data=_load_data(raw),
        universe=_load_universe(raw),
        candidates=_load_candidates(raw),
        cvar=_load_cvar(raw),
        turnover=_load_turnover(raw),
        cost=_load_cost(raw),
        states=_load_states(raw),
        optimizer=_load_optimizer(raw),
        strategy=_load_strategy(raw),
        hmm=_load_hmm(raw),
        rule_baseline=_load_rule_baseline(raw),
        alpha=_load_alpha(raw),
        folds=_load_folds(raw),
        evaluation=_load_evaluation(raw),
    )
    _validate(config)
    return config


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate ``main.yaml`` into an immutable :class:`ExperimentConfig`.

    Raises:
        ConfigError: If the file is missing, not a mapping, has unknown or
            missing keys, or violates a frozen design constraint (including
            ``B_stress < B_normal < B_low``).
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"configuration file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return load_config_mapping(raw, origin=str(config_path))
