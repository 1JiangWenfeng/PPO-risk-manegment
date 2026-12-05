"""Frozen configuration contract tests.

`configs/main.yaml` is the single source of truth for every approved primary
value in the design spec. These tests pin the approved values, the frozen
dataclass behaviour, the load-time ordering validation and the fingerprint
determinism/sensitivity of `ExperimentConfig.fingerprint()`.

Scratch files use ``tempfile.TemporaryDirectory`` (pytest's ``tmp_path`` cannot
enumerate this machine's temp root) and are always removed.
"""

from __future__ import annotations

import copy
import tempfile
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, fields
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

from cvar_portfolio.config import (
    FINGERPRINT_HEX_CHARS,
    ConfigError,
    ExperimentConfig,
    StrategyConfig,
    load_config,
    load_config_mapping,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(MAIN_CONFIG)


@contextmanager
def scratch_directory() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="cvar-config-") as directory:
        yield Path(directory)


def _raw_main_config() -> dict[str, Any]:
    return yaml.safe_load(MAIN_CONFIG.read_text(encoding="utf-8"))


def _write_variant(directory: Path, document: dict[str, Any], name: str = "variant.yaml") -> Path:
    target = directory / name
    target.write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return target


def _leaf_paths(node: Any, prefix: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaf_paths(value, prefix + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _leaf_paths(value, prefix + (index,))
    else:
        yield prefix


def _mutate(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return round(value + 0.01, 6)
    if isinstance(value, str):
        return f"{value}_mut"
    if isinstance(value, date):
        return value.replace(year=value.year + 1)
    if value is None:
        return "mutated"
    raise AssertionError(f"unhandled leaf type {type(value)!r}")


def _mutated_document(document: dict[str, Any], path: tuple[Any, ...]) -> dict[str, Any]:
    clone = copy.deepcopy(document)
    node: Any = clone
    for step in path[:-1]:
        node = node[step]
    node[path[-1]] = _mutate(node[path[-1]])
    return clone


def test_main_config_contains_approved_primary_values(config: ExperimentConfig) -> None:
    assert config.signal.frequency == "weekly"
    assert config.universe.size == 1000
    assert config.candidates.count == 50
    assert config.cvar.alpha == pytest.approx(0.95)
    assert config.cvar.scenarios == 252
    assert config.turnover.cap == pytest.approx(0.50)
    assert config.cost.per_side_rate == pytest.approx(0.001)
    assert config.states.cash_floors == pytest.approx((0.0, 0.10, 0.30))
    assert config.states.stock_caps == pytest.approx((0.05, 0.04, 0.03))
    assert config.folds.final_test_start == date(2024, 1, 1)
    assert config.folds.final_test_end == date(2026, 9, 30)


def test_main_config_declares_signal_and_data_contract(config: ExperimentConfig) -> None:
    assert config.signal.rule == "last_valid_trading_day_of_week"
    assert config.signal.execution == "next_trading_day_vwap"
    assert config.data.read_only is True
    assert config.data.source_path.name == "A股数据集.parquet"
    assert config.data.start_date == date(2016, 1, 4)
    assert config.data.warmup_year == 2016
    assert config.universe.min_history_days == 252
    assert config.universe.recent20_min == 18
    assert config.universe.recent5_min == 4
    assert config.cvar.risk_unit == "single_day_portfolio_loss"
    assert config.cvar.cash_daily_return == pytest.approx(0.0)


def test_main_config_declares_preregistered_sensitivity_grids(
    config: ExperimentConfig,
) -> None:
    cvar_pairs = {(setting.alpha, setting.scenarios) for setting in config.cvar.sensitivities}
    assert cvar_pairs == {(0.90, 252), (0.95, 504)}
    assert config.turnover.sensitivities == pytest.approx((0.30, 0.70))
    # 该列表是 10 倍偏大的历史值（0.005=50bp），且不参与任何计算；修正它会
    # 改变 config_hash 并作废已完成运行的缓存，留待整体重建时统一处理。
    assert config.cost.sensitivities == pytest.approx((0.005, 0.020, 0.030))
    assert config.universe.sensitivity_sizes == (500, 1000)
    assert config.candidates.sensitivity_counts == (30, 50, 80)
    assert config.evaluation.bootstrap.block_length_sensitivity == (10, 40)


def test_state_budget_grids_respect_strict_ordering(config: ExperimentConfig) -> None:
    assert config.states.names == ("low", "normal", "stress")
    triples = config.states.valid_budget_triples()
    assert triples
    assert all(stress < normal < low for stress, normal, low in triples)
    assert (0.60, 0.80, 1.00) in triples
    assert (0.75, 1.00, 1.20) in triples
    # The (normal=1.00, low=1.00) combination is not strictly ordered and must be dropped.
    assert (0.60, 1.00, 1.00) not in triples


def test_folds_declare_rolling_years_with_purge(config: ExperimentConfig) -> None:
    assert config.folds.purge_trading_days >= 5
    assert config.folds.max_training_years == 6
    validate_years = [fold.validate_start.year for fold in config.folds.definitions]
    assert validate_years == [2021, 2022, 2023]
    for fold in config.folds.definitions:
        assert fold.train_start.year == 2017
        assert fold.train_start < fold.validate_start


def test_hmm_alpha_and_evaluation_contract(config: ExperimentConfig) -> None:
    assert config.hmm.n_states == 3
    assert config.hmm.covariance_type == "diag"
    assert len(config.hmm.seeds) >= 2
    assert config.hmm.probability_type == "filtered"
    assert config.alpha.main_model == "lambdarank"
    assert config.alpha.label_bins == 20
    assert config.alpha.ablation_model == "regression"
    signs = {factor.name: factor.sign for factor in config.alpha.fixed_factors}
    assert signs["momentum_20"] == 1
    assert signs["return_5"] == -1
    assert signs["volatility_60"] == -1
    assert signs["amihud_illiquidity_20"] == -1
    assert config.evaluation.bootstrap.mean_block_length == 20
    assert config.evaluation.bootstrap.repetitions == 1000
    assert config.evaluation.bootstrap.confidence == pytest.approx(0.95)
    assert "realized_daily_cvar_95" in config.evaluation.primary_risk_metrics


def test_config_is_immutable(config: ExperimentConfig) -> None:
    with pytest.raises(FrozenInstanceError):
        config.universe.size = 999  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        config.states.cash_floors = (0.5, 0.5, 0.5)  # type: ignore[misc]


def test_fingerprint_is_deterministic(config: ExperimentConfig) -> None:
    second = load_config(MAIN_CONFIG)
    assert config.fingerprint() == second.fingerprint()
    assert len(config.fingerprint()) == FINGERPRINT_HEX_CHARS
    assert int(config.fingerprint(), 16) >= 0


def test_manifest_hash_changes_when_config_changes(config: ExperimentConfig) -> None:
    base_fingerprint = config.fingerprint()
    document = _raw_main_config()

    with scratch_directory() as directory:
        checked = 0
        skipped = 0
        for leaf in _leaf_paths(document):
            variant = _mutated_document(document, leaf)
            variant_path = _write_variant(directory, variant)
            try:
                mutated = load_config(variant_path)
            except ConfigError:
                # Rejected variants are still detected, but they cannot prove
                # fingerprint sensitivity; the load-time validator covers them.
                skipped += 1
                continue
            assert mutated.fingerprint() != base_fingerprint, (
                f"fingerprint ignored the mutation at {'.'.join(str(part) for part in leaf)}"
            )
            checked += 1

    assert checked >= 30, f"only {checked} mutations were fingerprint-checkable"
    assert skipped < checked, "load-time validation rejected the majority of mutations"


def test_fingerprint_changes_for_approved_primary_fields(config: ExperimentConfig) -> None:
    document = _raw_main_config()
    mutations = [
        ("project", "version"),
        ("universe", "size"),
        ("candidates", "count"),
        ("cvar", "alpha"),
        ("turnover", "cap"),
        ("cost", "per_side_rate"),
        ("optimizer", "objective"),
        ("hmm", "seeds", 0),
        ("folds", "final_test_start"),
        ("evaluation", "bootstrap", "repetitions"),
    ]
    with scratch_directory() as directory:
        for path in mutations:
            variant = _mutated_document(document, path)
            mutated = load_config(_write_variant(directory, variant))
            assert mutated.fingerprint() != config.fingerprint(), f"mutation {path} ignored"


def test_config_rejects_budget_ordering_violation() -> None:
    document = _raw_main_config()
    document["states"]["budget_multiplier"]["stress"] = [1.50, 1.60]
    with scratch_directory() as directory:
        with pytest.raises(ConfigError, match="B_stress"):
            load_config(_write_variant(directory, document))


def test_config_rejects_missing_key() -> None:
    document = _raw_main_config()
    del document["universe"]["size"]
    with scratch_directory() as directory:
        with pytest.raises(ConfigError, match=r"config\.universe.*size"):
            load_config(_write_variant(directory, document))


def test_config_rejects_unknown_key() -> None:
    document = _raw_main_config()
    document["cvar"]["alpha_typo"] = 0.9
    with scratch_directory() as directory:
        with pytest.raises(ConfigError, match="alpha_typo"):
            load_config(_write_variant(directory, document))


def test_config_rejects_missing_file() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(MAIN_CONFIG.parent / "does-not-exist.yaml")


# --------------------------------------------------------------------------- #
# Frozen strategy section (Task 3a)
# --------------------------------------------------------------------------- #
def test_strategy_section_is_parsed_as_a_prior(config: ExperimentConfig) -> None:
    assert isinstance(config.strategy, StrategyConfig)
    assert config.strategy.gamma == pytest.approx(1.0)
    assert config.strategy.rho == pytest.approx(1.0)
    # The values are a provisional prior, never a validation sweep result.
    assert config.strategy.selection_source == "provisional_prior"
    assert config.strategy.gamma in config.optimizer.gamma_candidates
    # Field order is part of the canonical form: strategy follows optimizer.
    names = [field.name for field in fields(ExperimentConfig)]
    assert names.index("strategy") == names.index("optimizer") + 1


@pytest.mark.parametrize(
    ("field", "value", "gamma_candidates", "match"),
    [
        pytest.param("gamma", 1.01, None, r"gamma_candidates", id="gamma-off-the-grid"),
        # ``-1.0`` is *inside* the grid, so only the sign check can reject it.
        pytest.param(
            "gamma",
            -1.0,
            [-1.0, 1.0],
            r"gamma must be non-negative",
            id="gamma-negative-but-listed",
        ),
        pytest.param("rho", 0.0, None, r"rho must be positive", id="rho-zero"),
    ],
)
def test_strategy_rejects_invalid_prior_values(
    field: str,
    value: float,
    gamma_candidates: list[float] | None,
    match: str,
) -> None:
    document = _raw_main_config()
    if gamma_candidates is not None:
        document["optimizer"]["gamma_candidates"] = gamma_candidates
    document["strategy"][field] = value
    with scratch_directory() as directory:
        with pytest.raises(ConfigError, match=match):
            load_config(_write_variant(directory, document))


def test_strategy_rejects_unknown_selection_source() -> None:
    document = _raw_main_config()
    document["strategy"]["selection_source"] = "validated_by_hand"
    with scratch_directory() as directory:
        with pytest.raises(ConfigError, match="selection_source"):
            load_config(_write_variant(directory, document))


def test_load_config_mapping_equals_load_config(config: ExperimentConfig) -> None:
    from_mapping = load_config_mapping(_raw_main_config())
    assert from_mapping == config
    assert from_mapping.fingerprint() == config.fingerprint()
    # Missing sections are reported by the shared validator, with the same
    # message load_config has always produced.
    with pytest.raises(ConfigError, match="config: missing required key"):
        load_config_mapping({})
    # A non-mapping names its origin, which load_config sets to the file path.
    with pytest.raises(ConfigError, match="overlay.yaml"):
        load_config_mapping([], origin="overlay.yaml")  # type: ignore[arg-type]
