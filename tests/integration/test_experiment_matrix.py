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

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from cvar_portfolio.alpha.factors import FACTOR_MODEL_ID
from cvar_portfolio.config import ExperimentConfig, load_config, load_config_mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "configs"
MAIN = CONFIGS / "main.yaml"
ABLATIONS = CONFIGS / "ablations"
ROBUSTNESS = CONFIGS / "robustness"

#: Top-level overlay keys that are pipeline metadata, never config sections.
METADATA_KEYS = frozenset({"extends", "suite", "label", "strategy", "runs"})

#: Keys the pipeline strategy template accepts (``configs/main.yaml`` strategy
#: keeps gamma/rho/selection_source, which are never template keys).
STRATEGY_TEMPLATE_KEYS = frozenset(
    {
        "alpha_source",
        "score_mode",
        "method",
        "dynamic_budget",
        "static_state",
        "multipliers",
        "regime_source",
        "scale_refit",
    }
)

SUITES = frozenset({"core", "comparison", "robustness"})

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
    "cost_5bp": {("cost", "per_side_rate"): 0.005},
    "cost_20bp": {("cost", "per_side_rate"): 0.020},
    "cost_30bp": {("cost", "per_side_rate"): 0.030},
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


def _load(path: Path) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(document, Mapping), f"{path} is not a YAML mapping"
    return dict(document)


def _deep_merge(base: Any, overlay: Any) -> Any:
    """Recursively merge ``overlay`` onto ``base`` without mutating either."""
    if isinstance(base, Mapping) and isinstance(overlay, Mapping):
        merged = copy.deepcopy(dict(base))
        for key, value in overlay.items():
            if key in merged:
                merged[key] = _deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    return copy.deepcopy(overlay)


def _without_metadata(document: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in document.items() if key not in METADATA_KEYS}


def _resolve(path: Path) -> dict[str, Any]:
    """Resolve ``extends`` and deep-merge the overlay's config sections."""
    overlay = _load(path)
    base_path = (path.parent / str(overlay["extends"])).resolve()
    assert base_path == MAIN.resolve(), f"{path} extends {base_path}, not main.yaml"
    return _deep_merge(_load(base_path), _without_metadata(overlay))


def _leaf_values(
    node: Any, prefix: tuple[Any, ...] = ()
) -> dict[tuple[Any, ...], Any]:
    if isinstance(node, Mapping):
        if not node:
            return {prefix: {}}
        values: dict[tuple[Any, ...], Any] = {}
        for key, value in node.items():
            values.update(_leaf_values(value, (*prefix, key)))
        return values
    if isinstance(node, list):
        if not node:
            return {prefix: []}
        values = {}
        for index, value in enumerate(node):
            values.update(_leaf_values(value, (*prefix, index)))
        return values
    return {prefix: node}


def _changed_leaves(
    base: Mapping[str, Any], candidate: Mapping[str, Any]
) -> set[tuple[Any, ...]]:
    base_values = _leaf_values(base)
    candidate_values = _leaf_values(candidate)
    changed = {
        path
        for path, value in candidate_values.items()
        if path not in base_values or base_values[path] != value
    }
    return changed | (set(base_values) - set(candidate_values))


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
