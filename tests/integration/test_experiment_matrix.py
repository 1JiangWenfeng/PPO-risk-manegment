"""Frozen experiment matrix: overlay resolution and config identity.

Every overlay under ``configs/ablations`` and ``configs/robustness`` extends
``configs/main.yaml``, deep-merges only its declared sections and is then
validated by the same :func:`load_config_mapping` path as ``main.yaml``, so an
overlay can never bypass a type or frozen-value check.

Metadata keys (never merged into the config): ``extends``, ``suite``,
``label``, ``strategy`` and ``runs``. ``strategy`` holds partial overrides of
the pipeline strategy template; the frozen gamma/rho remain the run config's
own ``strategy.gamma``/``strategy.rho`` and are never template keys.

Task 3a adds only these config-loading cases; Task 3b appends the matrix runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cvar_portfolio.alpha.factors import FACTOR_MODEL_ID
from cvar_portfolio.config import ExperimentConfig, load_config, load_config_mapping
from cvar_portfolio.pipeline.run import (
    APPROVED_DIMENSIONS,
    METADATA_KEYS,
    STRATEGY_TEMPLATE_KEYS,
    SUITES,
    FrozenOverlayError,
    RunSpec,
    build_experiment_matrix,
    changed_leaf_paths as _changed_leaves,
    deep_merge as _deep_merge,
    flatten_leaves as _leaf_values,
    load_yaml_mapping as _load,
    without_metadata as _without_metadata,
)
from cvar_portfolio.pipeline.stages import stage_definition

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "configs"
MAIN = CONFIGS / "main.yaml"
ABLATIONS = CONFIGS / "ablations"
ROBUSTNESS = CONFIGS / "robustness"

#: ``METADATA_KEYS``, ``STRATEGY_TEMPLATE_KEYS``, ``SUITES`` and the YAML merge
#: helpers are imported from :mod:`cvar_portfolio.pipeline.run`, which owns the
#: overlay convention; these tests pin the behaviour of those same helpers.

ABLATION_OVERLAYS = ("static_cvar", "factor_alpha", "soft_cvar", "rule_regime", "regression")
ROBUSTNESS_OVERLAYS = ("risk", "cost", "turnover", "universe")

ALL_OVERLAYS = [
    *(ABLATIONS / f"{name}.yaml" for name in ABLATION_OVERLAYS),
    *(ROBUSTNESS / f"{name}.yaml" for name in ROBUSTNESS_OVERLAYS),
]

#: Leaf paths (dotted) each robustness dimension may change.
DIMENSION_LEAVES: dict[str, frozenset[tuple[Any, ...]]] = {
    "risk": frozenset({("cvar", "alpha"), ("cvar", "scenarios")}),
    "cost": frozenset({("cost", "per_side_rate")}),
    "turnover": frozenset({("turnover", "cap")}),
    "universe": frozenset({("universe", "size")}),
    "candidates": frozenset({("candidates", "count")}),
}

#: Exact value every robustness run must set, per run label. The design grid is
#: the research contract, so the magnitudes are pinned, not just the leaf set: a
#: run that quietly moved ``per_side_rate`` to ``0.05`` or ``universe.size`` to
#: ``450`` must fail here. A run may repeat main's own value (``cvar_90_252``
#: keeps ``scenarios: 252``, ``cvar_95_504`` keeps ``alpha: 0.95``); the value is
#: pinned all the same.
RUN_LEAF_VALUES: dict[str, dict[tuple[Any, ...], float]] = {
    "cvar_90_252": {("cvar", "alpha"): 0.90, ("cvar", "scenarios"): 252},
    "cvar_95_504": {("cvar", "alpha"): 0.95, ("cvar", "scenarios"): 504},
    "cost_5bp": {("cost", "per_side_rate"): 0.0005},
    "cost_20bp": {("cost", "per_side_rate"): 0.002},
    "cost_30bp": {("cost", "per_side_rate"): 0.003},
    "turnover_30": {("turnover", "cap"): 0.30},
    "turnover_70": {("turnover", "cap"): 0.70},
    "pool_500": {("universe", "size"): 500},
    "candidates_30": {("candidates", "count"): 30},
    "candidates_80": {("candidates", "count"): 80},
}

#: Base values of ``configs/main.yaml`` that :data:`RUN_LEAF_VALUES` perturbs.
#: The grid is a perturbation of these, so a silently changed base value must
#: fail loudly instead of quietly shifting every robustness run.
MAIN_LEAF_VALUES: dict[tuple[Any, ...], float] = {
    ("cost", "per_side_rate"): 0.001,
    ("turnover", "cap"): 0.50,
    ("universe", "size"): 1000,
    ("candidates", "count"): 50,
    ("cvar", "alpha"): 0.95,
    ("cvar", "scenarios"): 252,
}


def _resolve(path: Path) -> dict[str, Any]:
    """Resolve ``extends`` and deep-merge the overlay's config sections."""
    overlay = _load(path)
    base_path = (path.parent / str(overlay["extends"])).resolve()
    assert base_path == MAIN.resolve(), f"{path} extends {base_path}, not main.yaml"
    return _deep_merge(_load(base_path), _without_metadata(overlay))


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(MAIN)


@pytest.fixture(scope="module")
def main_document() -> dict[str, Any]:
    return _load(MAIN)


# --------------------------------------------------------------------------- #
# Overlay convention
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("path", ALL_OVERLAYS, ids=lambda path: path.stem)
def test_overlay_resolves_through_the_deep_merge_path(
    path: Path, main_document: dict[str, Any]
) -> None:
    overlay = _load(path)
    assert overlay["extends"] == "../main.yaml"
    assert overlay["suite"] in SUITES
    # No overlay may declare a config section at the top level: config changes
    # live inside a single-run body or inside ``runs``.
    assert set(overlay) - METADATA_KEYS == set(), (
        f"{path.name} declares a non-metadata top-level key"
    )

    if "runs" in overlay:
        assert set(overlay) == {"extends", "suite", "runs"}
        assert overlay["runs"], f"{path.name} declares no run"
        for run in overlay["runs"]:
            sections = set(run) - METADATA_KEYS - {"dimension"}
            assert sections <= set(main_document), (
                f"{path.name}:{run['label']} declares an unknown config section"
            )
            assert "label" in run
            assert run["dimension"] in DIMENSION_LEAVES
    else:
        assert overlay["label"], f"{path.name} declares no label"
        assert set(overlay.get("strategy", {})) <= STRATEGY_TEMPLATE_KEYS

    # The deep-merged mapping validates exactly like main.yaml.
    resolved = load_config_mapping(_resolve(path), origin=str(path))
    assert isinstance(resolved, ExperimentConfig)


@pytest.mark.parametrize(
    "name", [*ABLATION_OVERLAYS, *("risk", "cost", "turnover", "universe")]
)
def test_overlay_fingerprint_identity(name: str) -> None:
    """Template-only ablations keep main's config; robustness runs change it."""
    path = (
        ABLATIONS / f"{name}.yaml"
        if name in ABLATION_OVERLAYS
        else ROBUSTNESS / f"{name}.yaml"
    )
    main = load_config(MAIN)
    overlay = _load(path)
    if "runs" in overlay:
        base = _load(MAIN)
        for run in overlay["runs"]:
            body = {
                key: value
                for key, value in run.items()
                if key not in {"label", "dimension", "strategy"}
            }
            resolved = load_config_mapping(
                _deep_merge(base, body), origin=f"{path.name}:{run['label']}"
            )
            assert resolved.fingerprint() != main.fingerprint(), run["label"]
    else:
        # The ablation overlays are pure pipeline metadata: they override the
        # strategy template, not the frozen ExperimentConfig, so their config
        # (and fingerprint) must stay exactly main's.
        assert _resolve(path) == _load(MAIN)
        assert load_config_mapping(_resolve(path), origin=str(path)).fingerprint() == (
            main.fingerprint()
        )


# --------------------------------------------------------------------------- #
# Ablation arms
# --------------------------------------------------------------------------- #
def test_static_cvar_uses_the_normal_state_budget() -> None:
    overlay = _load(ABLATIONS / "static_cvar.yaml")
    strategy = overlay["strategy"]
    assert strategy["dynamic_budget"] is False
    assert strategy["static_state"] == "normal"
    assert set(strategy) == {"dynamic_budget", "static_state"}


def test_factor_alpha_switches_to_the_frozen_factor_model() -> None:
    overlay = _load(ABLATIONS / "factor_alpha.yaml")
    assert overlay["strategy"] == {"alpha_source": "fixed_factor"}
    # The template value selects the frozen, untrained factor model id.
    assert FACTOR_MODEL_ID.startswith(overlay["strategy"]["alpha_source"])


def test_soft_cvar_switches_the_penalty_method() -> None:
    overlay = _load(ABLATIONS / "soft_cvar.yaml")
    assert overlay["strategy"] == {"method": "soft"}


def test_rule_regime_switches_the_regime_source() -> None:
    overlay = _load(ABLATIONS / "rule_regime.yaml")
    assert overlay["strategy"] == {"regime_source": "rule"}


# --------------------------------------------------------------------------- #
# Robustness runs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ROBUSTNESS_OVERLAYS)
def test_robustness_runs_change_only_their_dimension(
    name: str, config: ExperimentConfig, main_document: dict[str, Any]
) -> None:
    path = ROBUSTNESS / f"{name}.yaml"
    overlay = _load(path)
    assert overlay["suite"] == "robustness"

    labels = [run["label"] for run in overlay["runs"]]
    assert len(labels) == len(set(labels))

    base_values = _leaf_values(main_document)
    changed_by_dimension: dict[str, set[tuple[Any, ...]]] = {}
    for run in overlay["runs"]:
        dimension = run["dimension"]
        body = {
            key: value
            for key, value in run.items()
            if key not in {"label", "dimension", "strategy"}
        }
        assert body, f"{path.name}:{run['label']} changes nothing"
        merged = _deep_merge(main_document, body)
        resolved = load_config_mapping(merged, origin=f"{path.name}:{run['label']}")

        # Magnitudes first: every leaf the run may set must hold the design-grid
        # value exactly, including leaves that happen to repeat main's value.
        assert run["label"] in RUN_LEAF_VALUES, (
            f"{path.name}:{run['label']} is not part of the pinned design grid"
        )
        expected = RUN_LEAF_VALUES[run["label"]]
        merged_values = _leaf_values(merged)
        for leaf, value in expected.items():
            assert leaf in merged_values, (
                f"{path.name}:{run['label']} does not set "
                f"{'.'.join(str(part) for part in leaf)}"
            )
            assert merged_values[leaf] == value, (
                f"{path.name}:{run['label']} sets "
                f"{'.'.join(str(part) for part in leaf)} to {merged_values[leaf]}, "
                f"expected {value}"
            )
        expected_changed = {
            leaf for leaf, value in expected.items() if base_values[leaf] != value
        }
        assert set(expected) <= set(DIMENSION_LEAVES[dimension]), (
            f"{path.name}:{run['label']} pins a leaf outside dimension {dimension!r}"
        )

        changed = _changed_leaves(main_document, merged)
        # A run only ever touches leaves of its own dimension. Within a file the
        # runs of one dimension together cover every declared leaf (a value can
        # coincide with main's, e.g. ``cvar_90_252`` keeps ``scenarios: 252``).
        assert changed == expected_changed, (
            f"{path.name}:{run['label']} changed "
            f"{sorted('.'.join(str(part) for part in path_) for path_ in changed)}"
        )
        assert changed <= set(DIMENSION_LEAVES[dimension]), (
            f"{path.name}:{run['label']} changed "
            f"{sorted('.'.join(str(part) for part in path_) for path_ in changed)}"
        )
        changed_by_dimension.setdefault(dimension, set()).update(changed)
        assert resolved.fingerprint() != config.fingerprint()

    for dimension, changed in changed_by_dimension.items():
        assert changed == set(DIMENSION_LEAVES[dimension]), (
            f"{path.name}: dimension {dimension!r} changed "
            f"{sorted('.'.join(str(part) for part in path_) for path_ in changed)}"
        )


def test_robustness_grid_perturbs_the_main_base_values(
    config: ExperimentConfig, main_document: dict[str, Any]
) -> None:
    """The grid's base is ``configs/main.yaml``: pin those leaves too."""
    main_values = _leaf_values(main_document)
    for leaf, value in MAIN_LEAF_VALUES.items():
        dotted = ".".join(str(part) for part in leaf)
        assert main_values[leaf] == value, (
            f"configs/main.yaml sets {dotted} to {main_values[leaf]}, expected {value}"
        )

    # The same leaves, as the validated configuration exposes them.
    assert config.cost.per_side_rate == MAIN_LEAF_VALUES[("cost", "per_side_rate")]
    assert config.turnover.cap == MAIN_LEAF_VALUES[("turnover", "cap")]
    assert config.universe.size == MAIN_LEAF_VALUES[("universe", "size")]
    assert config.candidates.count == MAIN_LEAF_VALUES[("candidates", "count")]
    assert config.cvar.alpha == MAIN_LEAF_VALUES[("cvar", "alpha")]
    assert config.cvar.scenarios == MAIN_LEAF_VALUES[("cvar", "scenarios")]

    # Every run label of the grid is pinned; a new run must be added to the table.
    declared = {
        run["label"]
        for path in (ROBUSTNESS / f"{name}.yaml" for name in ROBUSTNESS_OVERLAYS)
        for run in _load(path)["runs"]
    }
    assert declared == set(RUN_LEAF_VALUES)


# --------------------------------------------------------------------------- #
# Frozen run matrix (Task 3b)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def matrix(config: ExperimentConfig) -> list[RunSpec]:
    return build_experiment_matrix(config, ALL_OVERLAYS)


def _config_value(config: ExperimentConfig, dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        node = getattr(node, part)
    return node


def _write_overlay(
    directory: Path, name: str, document: dict[str, Any]
) -> Path:
    """Write a temporary overlay whose base is the frozen ``configs/main.yaml``.

    JSON is valid YAML, so the orchestrator reads it through the same
    :func:`load_yaml_mapping` path as the committed overlays.
    """
    path = directory / f"{name}.json"
    path.write_text(
        json.dumps({"extends": MAIN.as_posix(), **document}),
        encoding="utf-8",
    )
    return path


def test_matrix_has_exactly_four_core_runs(matrix: list[RunSpec]) -> None:
    core = [spec for spec in matrix if spec.kind == "core"]
    assert [spec.label for spec in core] == [
        "main",
        "static_cvar",
        "factor_alpha",
        "soft_cvar",
    ]
    assert matrix[0] is core[0]
    assert core[0].overlay is None
    assert core[0].changed_paths == ()
    assert core[0].dimension is None
    for spec in core[1:]:
        assert spec.dimension is None
        assert spec.overlay is not None
        assert spec.changed_paths == ()


def test_core_ablations_change_the_strategy_not_the_config(
    matrix: list[RunSpec],
) -> None:
    main = matrix[0]
    for spec in matrix[1:]:
        if spec.kind != "core":
            continue
        assert spec.config.fingerprint() == main.config_hash
        assert spec.config_hash == main.config_hash
        # strategy_hash covers the template, so every arm is a distinct run.
        assert spec.strategy_hash != main.strategy_hash
        assert spec.run_id != main.run_id


def test_matrix_has_exactly_two_comparison_runs(matrix: list[RunSpec]) -> None:
    comparisons = [spec for spec in matrix if spec.kind == "comparison"]
    assert [spec.label for spec in comparisons] == ["rule_regime", "regression_alpha"]
    for spec in comparisons:
        assert spec.dimension is None
        assert spec.changed_paths == ()
        assert spec.config_hash == matrix[0].config_hash
        assert spec.strategy_hash != matrix[0].strategy_hash


def test_matrix_has_exactly_ten_robustness_runs(matrix: list[RunSpec]) -> None:
    robustness = [spec for spec in matrix if spec.kind == "robustness"]
    assert len(robustness) == 10
    assert {spec.label for spec in robustness} == set(RUN_LEAF_VALUES)

    for spec in robustness:
        assert spec.dimension in APPROVED_DIMENSIONS
        approved = set(APPROVED_DIMENSIONS[spec.dimension])
        assert {
            ".".join(str(part) for part in leaf)
            for leaf in RUN_LEAF_VALUES[spec.label]
        } <= approved

        # The pinned magnitudes, read back from the validated run config.
        for leaf, value in RUN_LEAF_VALUES[spec.label].items():
            dotted = ".".join(str(part) for part in leaf)
            assert _config_value(spec.config, dotted) == value, (
                f"{spec.label} sets {dotted} to "
                f"{_config_value(spec.config, dotted)}, expected {value}"
            )

        # A run changes exactly the leaves whose value moved away from main; a
        # risk run may repeat main's own value in the other leaf, so the
        # *dimension* (not the run) is what must cover the approved leaf set.
        expected = {
            ".".join(str(part) for part in leaf)
            for leaf, value in RUN_LEAF_VALUES[spec.label].items()
            if MAIN_LEAF_VALUES[leaf] != value
        }
        assert set(spec.changed_paths) == expected
        assert spec.changed_paths == tuple(sorted(expected))
        assert expected <= approved
        assert spec.config.fingerprint() == spec.config_hash
        assert spec.config_hash != matrix[0].config_hash
        assert spec.run_id != matrix[0].run_id


def test_matrix_is_sixteen_unique_runs(matrix: list[RunSpec]) -> None:
    assert len(matrix) == 16
    assert len({spec.run_id for spec in matrix}) == len(matrix)
    hexdigits = set("0123456789abcdef")
    for spec in matrix:
        assert len(spec.run_id) == 16
        assert set(spec.run_id) <= hexdigits
        assert len(spec.config_hash) == 16
        assert len(spec.strategy_hash) == 16


#: A frozen field smuggled into an overlay, and the text the rejection must name.
SMUGGLED_FIELDS: dict[str, tuple[dict[str, Any], str]] = {
    "final_test_start": (
        {"folds": {"final_test_start": "2025-01-01"}},
        "folds.final_test_start",
    ),
    "final_test_end": (
        {"folds": {"final_test_end": "2025-06-30"}},
        "folds.final_test_end",
    ),
    "lambdarank": (
        {"alpha": {"lambdarank": {"n_estimators": 500}}},
        "alpha.lambdarank",
    ),
    "fixed_factors": (
        {"alpha": {"fixed_factors": [{"name": "momentum_20", "sign": -1}]}},
        "alpha.fixed_factors",
    ),
}


@pytest.mark.parametrize("key", sorted(SMUGGLED_FIELDS))
def test_core_overlay_cannot_smuggle_a_frozen_field(
    config: ExperimentConfig, tmp_path: Path, key: str
) -> None:
    body, expected = SMUGGLED_FIELDS[key]
    path = _write_overlay(
        tmp_path,
        f"core-{key}",
        {"suite": "core", "label": f"evil_{key}", **body},
    )
    with pytest.raises(FrozenOverlayError) as excinfo:
        build_experiment_matrix(config, [path])
    message = str(excinfo.value)
    assert expected in message
    assert path.name in message


@pytest.mark.parametrize("key", sorted(SMUGGLED_FIELDS))
def test_robustness_run_cannot_smuggle_a_frozen_field(
    config: ExperimentConfig, tmp_path: Path, key: str
) -> None:
    body, expected = SMUGGLED_FIELDS[key]
    path = _write_overlay(
        tmp_path,
        f"robustness-{key}",
        {
            "suite": "robustness",
            "runs": [
                {
                    "label": f"evil_{key}",
                    "dimension": "cost",
                    "cost": {"per_side_rate": 0.002},
                    **body,
                }
            ],
        },
    )
    with pytest.raises(FrozenOverlayError) as excinfo:
        build_experiment_matrix(config, [path])
    assert expected in str(excinfo.value)


def test_robustness_dimension_must_be_approved(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    path = _write_overlay(
        tmp_path,
        "bad-dimension",
        {
            "suite": "robustness",
            "runs": [
                {
                    "label": "leverage_2",
                    "dimension": "leverage",
                    "turnover": {"cap": 0.60},
                }
            ],
        },
    )
    with pytest.raises(FrozenOverlayError, match="leverage"):
        build_experiment_matrix(config, [path])


def test_strategy_template_rejects_config_derived_fields(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    """``gamma`` stays the run config's own value, never a template override."""
    path = _write_overlay(
        tmp_path,
        "explicit-gamma",
        {
            "suite": "core",
            "label": "explicit_gamma",
            "strategy": {"gamma": 2.0},
        },
    )
    with pytest.raises(FrozenOverlayError) as excinfo:
        build_experiment_matrix(config, [path])
    assert "gamma" in str(excinfo.value)


def test_duplicate_experiments_collapse_keeping_the_first_label(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    first = _write_overlay(
        tmp_path,
        "first-soft",
        {"suite": "core", "label": "first_soft", "strategy": {"method": "soft"}},
    )
    second = _write_overlay(
        tmp_path,
        "second-soft",
        {"suite": "core", "label": "second_soft", "strategy": {"method": "soft"}},
    )
    specs = build_experiment_matrix(config, [first, second])
    assert [spec.label for spec in specs] == ["main", "first_soft"]

    # The surviving run is the same experiment as the committed soft_cvar arm.
    frozen = build_experiment_matrix(config, ALL_OVERLAYS)
    soft_cvar = next(spec for spec in frozen if spec.label == "soft_cvar")
    assert specs[1].run_id == soft_cvar.run_id
    assert specs[1].strategy_hash == soft_cvar.strategy_hash

    # An overlay that changes nothing collapses into the main run itself.
    plain = _write_overlay(tmp_path, "plain", {"suite": "core", "label": "plain"})
    collapsed = build_experiment_matrix(config, [plain])
    assert [spec.label for spec in collapsed] == ["main"]
    assert collapsed[0].run_id == specs[0].run_id


def test_run_ids_are_stable_and_sensitive_to_the_cost_rate(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    first = build_experiment_matrix(config, ALL_OVERLAYS)
    second = build_experiment_matrix(config, ALL_OVERLAYS)
    assert [spec.run_id for spec in first] == [spec.run_id for spec in second]

    path = _write_overlay(
        tmp_path,
        "cost-copy",
        {
            "suite": "robustness",
            "runs": [
                {
                    "label": "cost_20bp_copy",
                    "dimension": "cost",
                    "cost": {"per_side_rate": 0.002},
                }
            ],
        },
    )
    specs = build_experiment_matrix(config, [path])
    main, changed = specs
    assert changed.label == "cost_20bp_copy"
    assert changed.changed_paths == ("cost.per_side_rate",)
    # Cost enters both the config fingerprint and the resolved strategy.
    assert changed.config_hash != main.config_hash
    assert changed.strategy_hash != main.strategy_hash
    assert changed.run_id != main.run_id

    # The identical experiment already in the matrix gets the identical id.
    frozen = next(spec for spec in first if spec.label == "cost_20bp")
    assert changed.run_id == frozen.run_id


# --------------------------------------------------------------------------- #
# Stage config projections
# --------------------------------------------------------------------------- #
def test_stage_config_projections_cover_the_leaves_the_adapters_read() -> None:
    """A configuration leaf an adapter reads must enter that stage's key.

    ``config_paths`` is the only thing that makes a stage key -- and therefore
    a resume -- sensitive to a configuration change, so a leaf the adapter
    reads without being declared lets a reuse mix two configurations silently.
    """
    # ``run_evaluate_stage`` reads ``config.cvar.alpha`` and
    # ``config.cvar.scenarios`` as the alpha and window of the CVaR metrics.
    assert {"cvar"} <= set(stage_definition("evaluate").config_paths)
    # ``run_backtest_stage`` reads ``folds.definitions[0].validate_start`` and
    # ``folds.final_test_end`` as the window it backtests.
    assert {"folds"} <= set(stage_definition("backtest").config_paths)


# --------------------------------------------------------------------------- #
# Reference window behind the CVaR budget scale
# --------------------------------------------------------------------------- #
def _reference_frames(first_signal: str, validate_start: str, n_days: int):
    """A calendar of ``n_days`` trading days and one score row per signal."""
    import datetime as _dt

    import polars as pl

    start = _dt.date.fromisoformat(first_signal)
    days = [start + _dt.timedelta(days=index) for index in range(n_days)]
    calendar = pl.DataFrame({"trade_date": days})
    scores = pl.DataFrame(
        {
            "signal_date": days[::5],
            "model_id": [FACTOR_MODEL_ID] * len(days[::5]),
        }
    )
    return scores, calendar, _dt.date.fromisoformat(validate_start)


def test_reference_window_starts_before_the_first_validation_signal() -> None:
    """The budget scale needs training history, not the backtest window.

    The adapter used to build the reference series over
    ``[validate_start, final_test_end]``, so the first validation signal saw
    only the handful of trading days between the window start and itself and
    the 252-day calibration raised. The window must begin at the first date the
    fixed-factor arm can be priced.
    """
    import datetime as _dt

    from cvar_portfolio.pipeline.stages import _reference_window

    scores, calendar, validate_start = _reference_frames("2017-01-02", "2021-01-04", 1500)
    final_test_end = _dt.date(2026, 9, 30)

    first, end = _reference_window(
        scores,
        calendar,
        model=FACTOR_MODEL_ID,
        validate_start=validate_start,
        final_test_end=final_test_end,
        scenarios=252,
    )

    assert first == _dt.date(2017, 1, 2)
    assert first < validate_start
    assert end == final_test_end


def test_reference_window_rejects_too_little_training_history() -> None:
    """A series that cannot fill one scenario window before validation stops."""
    import datetime as _dt

    from cvar_portfolio.pipeline.stages import PipelineError, _reference_window

    scores, calendar, validate_start = _reference_frames("2020-12-27", "2021-01-04", 20)
    with pytest.raises(PipelineError, match="calibration window"):
        _reference_window(
            scores,
            calendar,
            model=FACTOR_MODEL_ID,
            validate_start=validate_start,
            final_test_end=_dt.date(2026, 9, 30),
            scenarios=252,
        )


def test_reference_window_requires_the_fixed_factor_arm() -> None:
    """Without the reference scores the budget scale cannot be calibrated."""
    import datetime as _dt

    import polars as pl

    from cvar_portfolio.pipeline.stages import PipelineError, _reference_window

    _, calendar, validate_start = _reference_frames("2017-01-02", "2021-01-04", 1500)
    scores = pl.DataFrame(
        {
            "signal_date": [validate_start],
            "model_id": ["lambdarank"],
        }
    )
    with pytest.raises(PipelineError, match="fixed-factor arm"):
        _reference_window(
            scores,
            calendar,
            model=FACTOR_MODEL_ID,
            validate_start=validate_start,
            final_test_end=_dt.date(2026, 9, 30),
            scenarios=252,
        )
