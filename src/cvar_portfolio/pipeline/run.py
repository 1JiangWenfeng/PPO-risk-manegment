"""Frozen experiment matrix, content-addressed stage runner and locking.

This module implements plan Task 3 of the Stage 5 evaluation/reporting plan:

* :func:`build_experiment_matrix` turns ``configs/main.yaml`` plus the eight
  overlay files into the frozen :class:`RunSpec` matrix. Overlays may only
  switch the strategy template (ablations) or one approved robustness
  dimension; everything else raises :class:`FrozenOverlayError`, so the frozen
  fields of design section 10 -- ``folds.final_test_start``,
  ``folds.final_test_end``, ``alpha.*``, ``data.*``, ``evaluation.bootstrap``,
  ``project`` and ``signal`` -- are unreachable by construction;
* :func:`run_pipeline` walks :data:`~cvar_portfolio.pipeline.stages.STAGES` in
  declaration order, keys every stage by its code, its declared configuration
  sections and its upstream keys, and reuses a stage only when its recorded
  artifacts still hash exactly;
* :func:`verify_manifest` re-hashes an emitted run and reports every problem;
* :func:`freeze_lock` / :func:`verify_lock` freeze the matrix digest and the
  validation selections before any final-test work starts.

Deviations from a literal reading of the stage-key formula are documented next
to the code: the ``backtest`` key also carries the strategy template (the four
core arms share one ``ExperimentConfig`` and would otherwise collide), and each
stage stores its canonical key payload as ``key.json`` so verification can
genuinely recompute the key.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..config import ExperimentConfig, canonical_json, load_config_mapping
from ..contracts import ArtifactManifest, sha256_file
from ..data.panel import ensure_artifact_root
from ..paths import PathEscapeError, relative_to_repo, resolve_output
from .stages import (
    STAGES,
    PipelineError,
    StageContext,
    StageDefinition,
    StageRunner,
    code_hash,
    default_registry,
)

__all__ = [
    "APPROVED_DIMENSIONS",
    "DEFAULT_ROOT",
    "FrozenOverlayError",
    "METADATA_KEYS",
    "PipelineLockError",
    "RunManifest",
    "RunSpec",
    "STAGE_NAMES",
    "STRATEGY_TEMPLATE_KEYS",
    "SUITES",
    "StageRecord",
    "StrategyTemplate",
    "VerificationReport",
    "build_experiment_matrix",
    "changed_leaf_paths",
    "config_changed_paths",
    "deep_merge",
    "flatten_leaves",
    "freeze_lock",
    "load_yaml_mapping",
    "run_pipeline",
    "verify_lock",
    "verify_manifest",
    "without_metadata",
]

#: Repository-relative directory the CLI uses when ``--out`` is not given.
DEFAULT_ROOT: Path = Path("artifacts/runs")

#: Top-level overlay keys that are pipeline metadata, never config sections.
METADATA_KEYS: frozenset[str] = frozenset(
    {"extends", "suite", "label", "runs", "dimension", "strategy"}
)

#: Admissible overlay suites (they also become ``RunSpec.kind``).
SUITES: frozenset[str] = frozenset({"core", "comparison", "robustness"})

#: Approved robustness dimensions: the only config leaves a run may change.
APPROVED_DIMENSIONS: dict[str, tuple[str, ...]] = {
    "risk": ("cvar.alpha", "cvar.scenarios"),
    "cost": ("cost.per_side_rate",),
    "turnover": ("turnover.cap",),
    "universe": ("universe.size",),
    "candidates": ("candidates.count",),
}

STAGE_NAMES: tuple[str, ...] = tuple(stage.name for stage in STAGES)


class FrozenOverlayError(PipelineError):
    """Raised when an overlay tries to change a frozen research value."""


class PipelineLockError(PipelineError):
    """Raised when the frozen matrix lock is missing or does not match."""


# --------------------------------------------------------------------------- #
# Strategy template
# --------------------------------------------------------------------------- #
_ALPHA_SOURCES: tuple[str, ...] = ("lambdarank", "regression", "fixed_factor")
_SCORE_MODES: tuple[str, ...] = ("scores", "equal_weight")
_METHODS: tuple[str, ...] = ("hard", "soft")
_REGIME_SOURCES: tuple[str, ...] = ("hmm", "rule")
_SCALE_REFITS: tuple[str, ...] = ("monthly", "weekly")


@dataclass(frozen=True, slots=True)
class StrategyTemplate:
    """Pipeline-level strategy switches (everything else is the run's config).

    ``gamma``, ``rho``, ``candidates``, ``cost_rate`` and ``turnover_cap`` are
    deliberately *not* template fields: :meth:`resolve` reads them from the
    run's own :class:`ExperimentConfig`, so a robustness run that changes
    ``cost.per_side_rate`` or ``candidates.count`` automatically changes the
    strategy it executes without a second place to keep in sync.
    """

    alpha_source: str = "lambdarank"
    score_mode: str = "scores"
    method: str = "hard"
    dynamic_budget: bool = True
    static_state: str | None = None
    multipliers: tuple[float, float, float] | None = None
    regime_source: str = "hmm"
    scale_refit: str = "monthly"

    def __post_init__(self) -> None:
        for name, allowed in (
            ("alpha_source", _ALPHA_SOURCES),
            ("score_mode", _SCORE_MODES),
            ("method", _METHODS),
            ("regime_source", _REGIME_SOURCES),
            ("scale_refit", _SCALE_REFITS),
        ):
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"{name} must be one of {list(allowed)}, got {value!r}")
        if not self.dynamic_budget and not self.static_state:
            raise ValueError(
                "static_state is required when dynamic_budget is False"
            )
        if self.multipliers is not None:
            values = tuple(float(value) for value in self.multipliers)
            if len(values) != 3 or any(not value > 0.0 for value in values):
                raise ValueError(
                    "multipliers must hold three positive values "
                    f"(low, normal, stress), got {values}"
                )
            object.__setattr__(self, "multipliers", values)

    def resolve(
        self,
        config: ExperimentConfig,
        alpha_model_id: str,
        *,
        name: str | None = None,
    ) -> "Any":
        """Build the concrete :class:`~cvar_portfolio.backtest.engine.StrategySpec`.

        The config-derived values always come from the run's own configuration:
        ``gamma=config.strategy.gamma``, ``rho=config.strategy.rho``,
        ``candidates=config.candidates.count``,
        ``cost_rate=config.cost.per_side_rate`` and
        ``turnover_cap=config.turnover.cap``. ``name`` defaults to a
        configuration-derived id; the pipeline passes the run id.
        """
        from ..backtest.engine import StrategySpec

        return StrategySpec(
            name=name or f"strategy-{config.fingerprint()}",
            alpha_model=alpha_model_id,
            score_mode=self.score_mode,
            method=self.method,
            rho=config.strategy.rho,
            dynamic_budget=self.dynamic_budget,
            static_state=self.static_state,
            multipliers=self.multipliers,
            gamma=config.strategy.gamma,
            candidates=config.candidates.count,
            cost_rate=config.cost.per_side_rate,
            turnover_cap=config.turnover.cap,
            scale_refit=self.scale_refit,
            regime_source=self.regime_source,
        )


STRATEGY_TEMPLATE_KEYS: frozenset[str] = frozenset(
    field.name for field in fields(StrategyTemplate)
)


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RunSpec:
    """One row of the frozen experiment matrix."""

    run_id: str
    label: str
    kind: str
    dimension: str | None
    config: ExperimentConfig
    template: StrategyTemplate
    config_hash: str
    strategy_hash: str
    overlay: str | None
    changed_paths: tuple[str, ...]


# --------------------------------------------------------------------------- #
# YAML overlay helpers (shared with tests/integration/test_experiment_matrix.py)
# --------------------------------------------------------------------------- #
def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Read ``path`` and require a YAML mapping at the top level."""
    source = Path(path)
    try:
        document = yaml.safe_load(source.read_text(encoding="utf-8"))
    except OSError as exc:  # pragma: no cover - missing overlay
        raise PipelineError(f"cannot read overlay {source}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise PipelineError(f"{source} must contain a YAML mapping")
    return dict(document)


def deep_merge(base: Any, overlay: Any) -> Any:
    """Recursively merge ``overlay`` onto ``base`` without mutating either."""
    if isinstance(base, Mapping) and isinstance(overlay, Mapping):
        merged = copy.deepcopy(dict(base))
        for key, value in overlay.items():
            if key in merged:
                merged[key] = deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    return copy.deepcopy(overlay)


def without_metadata(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``document`` without the overlay metadata keys."""
    return {
        key: value for key, value in document.items() if key not in METADATA_KEYS
    }


def flatten_leaves(
    node: Any, prefix: tuple[Any, ...] = ()
) -> dict[tuple[Any, ...], Any]:
    """Flatten a nested mapping/list into ``dotted-path tuple -> leaf`` pairs."""
    if isinstance(node, Mapping):
        if not node:
            return {prefix: {}}
        values: dict[tuple[Any, ...], Any] = {}
        for key, value in node.items():
            values.update(flatten_leaves(value, (*prefix, key)))
        return values
    if isinstance(node, list):
        if not node:
            return {prefix: []}
        values = {}
        for index, value in enumerate(node):
            values.update(flatten_leaves(value, (*prefix, index)))
        return values
    return {prefix: node}


def changed_leaf_paths(
    base: Mapping[str, Any], candidate: Mapping[str, Any]
) -> set[tuple[Any, ...]]:
    """Return the leaf paths whose value differs between two mappings."""
    base_values = flatten_leaves(base)
    candidate_values = flatten_leaves(candidate)
    changed = {
        path
        for path, value in candidate_values.items()
        if path not in base_values or base_values[path] != value
    }
    return changed | (set(base_values) - set(candidate_values))


def _dotted(path: tuple[Any, ...]) -> str:
    return ".".join(str(part) for part in path)


def _declared_keys(body: Mapping[str, Any]) -> list[str]:
    """Dotted leaf paths a (validated or invalid) config body declares."""
    return sorted(_dotted(path) for path in flatten_leaves(body) if path)


def config_changed_paths(
    main: ExperimentConfig, candidate: ExperimentConfig
) -> tuple[str, ...]:
    """Dotted config leaves that differ between ``main`` and ``candidate``."""
    changed = changed_leaf_paths(
        dataclasses.asdict(main), dataclasses.asdict(candidate)
    )
    return tuple(sorted(_dotted(path) for path in changed))


def _template_from(overrides: Any, origin: str) -> StrategyTemplate:
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping):
        raise FrozenOverlayError(f"{origin}: strategy must be a mapping")
    unknown = sorted(set(overrides) - STRATEGY_TEMPLATE_KEYS)
    if unknown:
        raise FrozenOverlayError(
            f"{origin}: strategy template key(s) not allowed: {', '.join(unknown)}"
        )
    values = dict(overrides)
    if "multipliers" in values and isinstance(values["multipliers"], list):
        values["multipliers"] = tuple(values["multipliers"])
    try:
        return StrategyTemplate(**values)
    except (TypeError, ValueError) as exc:
        raise FrozenOverlayError(f"{origin}: invalid strategy template: {exc}") from exc


def _strategy_hash(template: StrategyTemplate, config: ExperimentConfig) -> str:
    payload = {
        "template": template,
        "gamma": config.strategy.gamma,
        "rho": config.strategy.rho,
        "candidates": config.candidates.count,
        "cost_rate": config.cost.per_side_rate,
        "turnover_cap": config.turnover.cap,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def _run_id(config_hash: str, strategy_hash: str) -> str:
    payload = {"config": config_hash, "strategy": strategy_hash}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def _make_spec(
    *,
    label: str,
    kind: str,
    dimension: str | None,
    config: ExperimentConfig,
    template: StrategyTemplate,
    overlay: str | None,
    changed_paths: Sequence[str],
) -> RunSpec:
    config_hash = config.fingerprint()
    strategy_hash = _strategy_hash(template, config)
    return RunSpec(
        run_id=_run_id(config_hash, strategy_hash),
        label=label,
        kind=kind,
        dimension=dimension,
        config=config,
        template=template,
        config_hash=config_hash,
        strategy_hash=strategy_hash,
        overlay=overlay,
        changed_paths=tuple(changed_paths),
    )


def _overlay_label(path: Path) -> str:
    try:
        return relative_to_repo(path)
    except (PathEscapeError, ValueError):
        return path.as_posix()


def _overlay_base(path: Path, document: Mapping[str, Any]) -> tuple[Path, dict[str, Any]]:
    if "extends" not in document:
        raise PipelineError(f"{path}: overlay must declare 'extends'")
    base_path = (path.parent / str(document["extends"])).resolve()
    if not base_path.is_file():
        raise PipelineError(f"{path}: extended configuration not found: {base_path}")
    return base_path, load_yaml_mapping(base_path)


def _overlay_suite(path: Path, document: Mapping[str, Any]) -> str:
    suite = document.get("suite")
    if suite not in SUITES:
        raise PipelineError(
            f"{path}: suite must be one of {sorted(SUITES)}, got {suite!r}"
        )
    return str(suite)


def _overlay_specs(main: ExperimentConfig, path: Path) -> list[RunSpec]:
    document = load_yaml_mapping(path)
    _, base = _overlay_base(path, document)
    suite = _overlay_suite(path, document)
    overlay_id = _overlay_label(path)

    if "runs" in document:
        unexpected = sorted(set(document) - METADATA_KEYS)
        if unexpected:
            raise FrozenOverlayError(
                f"{path}: multi-run overlay declares config section(s) "
                f"outside 'runs': {', '.join(unexpected)}"
            )
        raw_runs = document["runs"]
        if not isinstance(raw_runs, Sequence) or isinstance(raw_runs, (str, bytes)):
            raise PipelineError(f"{path}: 'runs' must be a list")
        if not raw_runs:
            raise PipelineError(f"{path}: 'runs' must not be empty")

        specs: list[RunSpec] = []
        covered: dict[str, set[str]] = {}
        for index, raw_run in enumerate(raw_runs):
            if not isinstance(raw_run, Mapping):
                raise PipelineError(f"{path}: runs[{index}] must be a mapping")
            label = raw_run.get("label")
            if not isinstance(label, str) or not label.strip():
                raise PipelineError(f"{path}: runs[{index}] has no label")
            origin = f"{path}:{label}"
            body = without_metadata(raw_run)
            template = _template_from(raw_run.get("strategy", {}), origin)

            if suite == "robustness":
                dimension = raw_run.get("dimension")
                if dimension not in APPROVED_DIMENSIONS:
                    raise FrozenOverlayError(
                        f"{origin}: dimension {dimension!r} is not approved; "
                        f"allowed dimensions: {sorted(APPROVED_DIMENSIONS)}"
                    )
                dimension = str(dimension)
            else:
                if "dimension" in raw_run:
                    raise FrozenOverlayError(
                        f"{origin}: only robustness runs may declare a dimension"
                    )
                dimension = None
                offending = _declared_keys(body)
                if offending:
                    raise FrozenOverlayError(
                        f"{origin}: non-robustness overlay may not change "
                        f"configuration; offending key(s): {', '.join(offending)}"
                    )

            config = load_config_mapping(deep_merge(base, body), origin=origin)
            changed = config_changed_paths(main, config)

            if suite == "robustness":
                approved = set(APPROVED_DIMENSIONS[dimension])
                extra = sorted(set(changed) - approved)
                if extra:
                    raise FrozenOverlayError(
                        f"{origin}: dimension {dimension!r} may only change "
                        f"{sorted(approved)}; offending key(s): {', '.join(extra)}"
                    )
                covered.setdefault(dimension, set()).update(changed)
            elif changed:
                raise FrozenOverlayError(
                    f"{origin}: non-robustness overlay may not change "
                    f"configuration; offending key(s): {', '.join(changed)}"
                )

            specs.append(
                _make_spec(
                    label=label,
                    kind=suite,
                    dimension=dimension,
                    config=config,
                    template=template,
                    overlay=overlay_id,
                    changed_paths=changed,
                )
            )

        # The frozen overlays repeat main's own value in some runs (for example
        # ``cvar_90_252`` keeps ``scenarios: 252``), so a single run may change
        # a strict subset of its dimension. The dimension *as a whole* must still
        # touch every approved leaf in both directions: a missing leaf is as
        # wrong as an extra one.
        for dimension, leaves in covered.items():
            approved = set(APPROVED_DIMENSIONS[dimension])
            missing = sorted(approved - leaves)
            if missing:
                raise FrozenOverlayError(
                    f"{path}: dimension {dimension!r} never changes "
                    f"{missing}; the frozen grid must cover every approved leaf"
                )
        return specs

    if suite == "robustness":
        raise PipelineError(
            f"{path}: a robustness overlay must declare a 'runs' list with an "
            "explicit dimension per run"
        )

    label = document.get("label")
    if not isinstance(label, str) or not label.strip():
        raise PipelineError(f"{path}: overlay declares no label")
    body = without_metadata(document)
    offending = _declared_keys(body)
    if offending:
        raise FrozenOverlayError(
            f"{path}: non-robustness overlay may not change configuration; "
            f"offending key(s): {', '.join(offending)}"
        )
    config = load_config_mapping(deep_merge(base, body), origin=str(path))
    changed = config_changed_paths(main, config)
    if changed:
        raise FrozenOverlayError(
            f"{path}: non-robustness overlay may not change configuration; "
            f"offending key(s): {', '.join(changed)}"
        )
    return [
        _make_spec(
            label=label,
            kind=suite,
            dimension=None,
            config=config,
            template=_template_from(document.get("strategy", {}), str(path)),
            overlay=overlay_id,
            changed_paths=(),
        )
    ]


def build_experiment_matrix(
    main: ExperimentConfig, overlays: list[Path]
) -> list[RunSpec]:
    """Build the frozen run matrix: ``main`` first, then one run per overlay run.

    The main run is always emitted with the default strategy template and an
    empty ``changed_paths``. Overlay documents are resolved against the file
    named by ``extends`` and deep-merged there; the resulting mapping goes
    through :func:`~cvar_portfolio.config.load_config_mapping`, so an overlay
    can never bypass a type or frozen-value check.

    Duplicate experiments (same ``run_id``) collapse to the first occurrence, so
    two overlays that describe the same strategy yield one run.

    Raises:
        FrozenOverlayError: On a non-robustness overlay that carries config
            sections, a robustness run outside its approved dimension, a
            dimension outside :data:`APPROVED_DIMENSIONS`, or an unknown
            strategy-template key.
        PipelineError: On a malformed overlay (missing ``extends``/``label``/
            ``runs``, unknown suite).
    """
    specs = [
        _make_spec(
            label="main",
            kind="core",
            dimension=None,
            config=main,
            template=StrategyTemplate(),
            overlay=None,
            changed_paths=(),
        )
    ]
    for overlay_path in overlays:
        specs.extend(_overlay_specs(main, Path(overlay_path)))

    collapsed: list[RunSpec] = []
    seen: set[str] = set()
    for spec in specs:
        if spec.run_id in seen:
            continue
        seen.add(spec.run_id)
        collapsed.append(spec)
    return collapsed


# --------------------------------------------------------------------------- #
# Stage keys
# --------------------------------------------------------------------------- #
def _config_section(config: ExperimentConfig, path: str) -> Any:
    node: Any = config
    for part in path.split("."):
        try:
            node = getattr(node, part)
        except AttributeError:
            raise PipelineError(
                f"stage configuration path {path!r} does not exist on the config"
            ) from None
    return node


def _stage_config(
    stage: StageDefinition, config: ExperimentConfig
) -> dict[str, Any]:
    """This stage's declared configuration projection."""
    return {
        path: _config_section(config, path) for path in stage.config_paths
    }


def _stage_payload(
    stage: StageDefinition,
    spec: RunSpec,
    upstream_keys: Mapping[str, str],
    *,
    code_digest: str,
) -> dict[str, Any]:
    """Canonical key payload of one stage (also persisted as ``key.json``)."""
    payload: dict[str, Any] = {
        "stage": stage.name,
        "code": code_digest,
        "config": _stage_config(stage, spec.config),
        "upstream": [upstream_keys[dependency] for dependency in stage.depends_on],
    }
    if stage.strategy_scoped:
        # The four core arms share one ExperimentConfig and differ only in the
        # template; without this the backtest stage would be shared between
        # main, static_cvar, factor_alpha and soft_cvar.
        payload["strategy_template"] = spec.template
    return payload


def _payload_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def _payload_config_digest(payload: Mapping[str, Any]) -> str:
    """Fingerprint of the config projection a stage key payload carries.

    :attr:`StageRecord.config_hash` is exactly this value for the stage that
    wrote the payload, so resume and :func:`verify_manifest` compare the same
    two numbers by construction. A payload without a config object can vouch
    for no fingerprint at all, so it digests to the empty string and matches no
    record.
    """
    config = payload.get("config")
    if not isinstance(config, Mapping):
        return ""
    return _payload_digest(config)


def _stage_config_hash(stage: StageDefinition, config: ExperimentConfig) -> str:
    """Stage-local config fingerprint shared by every run with this stage key."""
    return _payload_digest(_stage_config(stage, config))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )


def _canonical_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(canonical_json(payload))


# --------------------------------------------------------------------------- #
# Manifests
# --------------------------------------------------------------------------- #
def _artifact_from_dict(data: Mapping[str, Any]) -> ArtifactManifest:
    raw_range = data.get("date_range")
    return ArtifactManifest(
        path=str(data["path"]),
        as_of_date=date.fromisoformat(str(data["as_of_date"])),
        schema_version=str(data["schema_version"]),
        config_hash=str(data["config_hash"]),
        content_hash=str(data["content_hash"]),
        byte_size=int(data["byte_size"]),
        row_count=(
            None if data.get("row_count") is None else int(data["row_count"])
        ),
        source_hash=data.get("source_hash"),
        date_range=(
            None
            if not raw_range
            else (
                date.fromisoformat(str(raw_range[0])),
                date.fromisoformat(str(raw_range[1])),
            )
        ),
        created_utc=str(data.get("created_utc", "")),
    )


def _artifact_payload(artifact: ArtifactManifest) -> dict[str, Any]:
    """Artifact record without its wall-clock ``created_utc``.

    The build timestamp is wall-clock data, so serialising it would make two
    identical runs write different ``manifest.json`` bytes and different
    manifest hashes. The timestamp is still recorded by the artifact's own
    ``.manifest.json`` sidecar; the run manifest only attests content.
    """
    payload = artifact.to_dict()
    payload.pop("created_utc", None)
    return payload


@dataclass(frozen=True, slots=True)
class StageRecord:
    """Audit record of one stage execution (``stage.json``).

    ``config_hash`` is the *stage-local* config fingerprint -- the canonical
    hash of this stage's ``config_paths`` projection, which the key payload
    carries too. Stage directories are shared by every run whose stage keys
    match, so a run-level fingerprint here would stamp a shared artifact with
    whichever runner happened to build it first; the stage-local value is
    identical for every sharer of the key by construction.

    ``elapsed_seconds`` is an in-memory diagnostic only: it is not serialised,
    because a wall-clock field in ``stage.json`` would destroy the byte
    identity of two identical runs.
    """

    name: str
    key: str
    status: str
    config_paths: tuple[str, ...]
    inputs: tuple[str, ...]
    artifacts: tuple[ArtifactManifest, ...]
    config_hash: str = ""
    elapsed_seconds: float = field(compare=False, default=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "key": self.key,
            "status": self.status,
            "config_hash": self.config_hash,
            "config_paths": list(self.config_paths),
            "inputs": list(self.inputs),
            "artifacts": [
                _artifact_payload(artifact) for artifact in self.artifacts
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageRecord":
        return cls(
            name=str(data["name"]),
            key=str(data["key"]),
            status=str(data["status"]),
            config_paths=tuple(str(value) for value in data["config_paths"]),
            inputs=tuple(str(value) for value in data["inputs"]),
            artifacts=tuple(
                _artifact_from_dict(item) for item in data["artifacts"]
            ),
            config_hash=str(data.get("config_hash", "")),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Deterministic audit record of one completed run (``manifest.json``).

    ``created_utc`` and the per-stage ``elapsed_seconds`` are in-memory audit
    fields: both are excluded from equality *and* from :meth:`to_dict`, so two
    runs of the same inputs and code write byte-identical ``manifest.json``
    files and therefore the same manifest hash. A run-level ``config_hash``
    stays here; the per-stage fingerprints live on :class:`StageRecord`.
    """

    run_id: str
    label: str
    kind: str
    dimension: str | None
    config_hash: str
    strategy_hash: str
    code_hash: str
    source_hash: str | None
    stages: tuple[StageRecord, ...]
    artifacts: tuple[ArtifactManifest, ...]
    created_utc: str = field(compare=False, default="")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "label": self.label,
            "kind": self.kind,
            "dimension": self.dimension,
            "config_hash": self.config_hash,
            "strategy_hash": self.strategy_hash,
            "code_hash": self.code_hash,
            "source_hash": self.source_hash,
            "stages": [stage.to_dict() for stage in self.stages],
            "artifacts": [
                _artifact_payload(artifact) for artifact in self.artifacts
            ],
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunManifest":
        return cls(
            run_id=str(data["run_id"]),
            label=str(data["label"]),
            kind=str(data["kind"]),
            dimension=(
                None if data.get("dimension") is None else str(data["dimension"])
            ),
            config_hash=str(data["config_hash"]),
            strategy_hash=str(data["strategy_hash"]),
            code_hash=str(data["code_hash"]),
            source_hash=data.get("source_hash"),
            stages=tuple(
                StageRecord.from_dict(item) for item in data["stages"]
            ),
            artifacts=tuple(
                _artifact_from_dict(item) for item in data["artifacts"]
            ),
            created_utc=str(data.get("created_utc", "")),
        )


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Result of re-hashing one run's manifest and every recorded artifact."""

    run_id: str
    ok: bool
    checked: int
    failures: tuple[str, ...]
    manifest_hash: str


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
def _resolve_root(root: Path | None) -> Path:
    path = DEFAULT_ROOT if root is None else Path(root)
    return ensure_artifact_root(resolve_output(path))


def _utc_now() -> str:
    """Wall-clock UTC stamp with microsecond precision.

    Microseconds are load-bearing for the determinism tests: at second
    granularity two consecutive runs land in the same second and a comparison
    of ``created_utc`` could not tell them apart.
    """
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _artifact_manifest(
    path: Path, config: ExperimentConfig, config_hash: str
) -> ArtifactManifest:
    """Build an artifact manifest, adopting provenance from its sidecar.

    ``config_hash`` is the *stage-local* fingerprint of
    :func:`_stage_config_hash`, not the run fingerprint: the stage directory is
    shared between runs with the same stage key, so the artifact must be
    stamped with a value every sharer agrees on.

    The stage builders write ``<file>.manifest.json`` sidecars carrying the
    source hash (and their own row/date metadata). The orchestrator rebuilds
    the manifest from the bytes on disk but preserves those fields, so a run
    manifest can name the source parquet without hashing 400 MB again.

    A sidecar that also records ``content_hash`` or ``byte_size`` vouches for
    the bytes it describes, so those two are *checked* against the freshly
    hashed artifact and raise on mismatch: adopting ``source_hash`` from a
    sidecar that describes a different file would attest provenance the run
    never verified. A sidecar without those keys (the common case) keeps the
    adoption-only behaviour.

    Raises:
        PipelineError: If a sidecar's ``content_hash``/``byte_size`` disagrees
            with the artifact bytes.
    """
    manifest = ArtifactManifest.build(
        path,
        as_of_date=config.folds.final_test_end,
        schema_version=config.project.schema_version,
        config_hash=config_hash,
    )
    sidecar = path.with_name(path.name + ".manifest.json")
    if not sidecar.is_file():
        return manifest
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return manifest
    if not isinstance(data, Mapping):
        return manifest
    disagreements = [
        key
        for key, actual in (
            ("content_hash", manifest.content_hash),
            ("byte_size", manifest.byte_size),
        )
        if key in data and data[key] != actual
    ]
    if disagreements:
        raise PipelineError(
            f"sidecar {sidecar} disagrees with the artifact bytes on "
            f"{', '.join(disagreements)}; refusing to adopt its provenance"
        )
    updates: dict[str, Any] = {}
    try:
        if data.get("source_hash"):
            updates["source_hash"] = str(data["source_hash"])
        if data.get("row_count") is not None:
            updates["row_count"] = int(data["row_count"])
        if data.get("as_of_date"):
            updates["as_of_date"] = date.fromisoformat(str(data["as_of_date"]))
        if data.get("date_range"):
            raw = data["date_range"]
            updates["date_range"] = (
                date.fromisoformat(str(raw[0])),
                date.fromisoformat(str(raw[1])),
            )
    except (TypeError, ValueError, IndexError):
        pass
    return replace(manifest, **updates) if updates else manifest


def _validated_runner_outputs(
    stage: StageDefinition,
    returned: Any,
    stage_dir: Path,
) -> dict[str, Path]:
    if not isinstance(returned, Mapping):
        raise PipelineError(
            f"stage {stage.name!r} returned {type(returned).__name__}; "
            "a mapping of declared output names to paths is required"
        )
    expected = set(stage.outputs)
    got = {str(name) for name in returned}
    if expected != got:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        raise PipelineError(
            f"stage {stage.name!r} returned the wrong output names; "
            f"missing={missing}, undeclared={extra}"
        )
    paths: dict[str, Path] = {}
    for name in stage.outputs:
        raw = Path(returned[name])
        candidate = raw if raw.is_absolute() else stage_dir / raw
        target = stage_dir / name
        if candidate.resolve() != target.resolve():
            raise PipelineError(
                f"stage {stage.name!r} must write {name!r} to {target}, "
                f"but returned {candidate}"
            )
        if not target.is_file():
            raise PipelineError(
                f"stage {stage.name!r} declared {name!r} but did not write {target}"
            )
        paths[name] = target
    return paths


def _confined_artifact(path: str) -> Path:
    """Resolve a recorded artifact path, refusing anything outside the repo.

    Manifest and ``stage.json`` paths are read back from disk, so they are
    untrusted input: joining one onto ``REPO_ROOT`` unchecked would let a
    ``..`` segment reach a sibling workspace or the read-only source data. The
    confinement utility that every other writer uses is applied here too, and
    its error becomes the pipeline's own.

    Raises:
        PipelineError: If ``path`` resolves outside the repository.
    """
    try:
        return resolve_output(path)
    except (PathEscapeError, OSError) as exc:
        raise PipelineError(
            f"artifact path is not confined to the repository: {path}: {exc}"
        ) from exc


def _reusable_record(
    stage: StageDefinition, key: str, stage_dir: Path
) -> StageRecord | None:
    """Return the verified record of ``stage_dir``, or ``None`` to rerun.

    The persisted ``key.json`` is required as well: without it the stage cannot
    prove which payload produced its artifacts, and :func:`verify_manifest`
    would report the run as broken while resume called the stage ``reused``.
    Reading both from the same directory keeps the two in agreement -- a
    missing, unparsable or mismatching payload reruns the stage, which rewrites
    it. For the same reason ``stage.json``'s stage fingerprint must equal the
    config projection of that payload: a fingerprint describing another
    projection would be reported as a mismatch by verification while resume
    reused the stage.
    """
    record_path = stage_dir / "stage.json"
    if not record_path.is_file():
        return None
    try:
        record = StageRecord.from_dict(
            json.loads(record_path.read_text(encoding="utf-8"))
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if record.name != stage.name or record.key != key:
        return None
    if record.status not in ("ran", "reused"):
        return None
    payload_path = stage_dir / "key.json"
    if not payload_path.is_file():
        return None
    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping) or _payload_digest(payload) != key:
        return None
    if record.config_hash != _payload_config_digest(payload):
        return None
    if {Path(artifact.path).name for artifact in record.artifacts} != set(
        stage.outputs
    ):
        return None
    for artifact in record.artifacts:
        # The recorded path is untrusted input: it must resolve inside the
        # repository *and* inside this stage directory, or the stage cannot
        # vouch for the bytes the manifest will hash under it.
        try:
            path = _confined_artifact(artifact.path)
        except PipelineError:
            return None
        if not path.is_relative_to(stage_dir.resolve()):
            return None
        if not path.is_file():
            return None
        try:
            if path.stat().st_size != artifact.byte_size:
                return None
            if sha256_file(path) != artifact.content_hash:
                return None
        except OSError:
            return None
    return record


def run_pipeline(
    spec: RunSpec,
    *,
    resume: bool = True,
    registry: Mapping[str, StageRunner] | None = None,
    root: Path | None = None,
) -> RunManifest:
    """Execute ``spec`` in DAG order and return its run manifest.

    Semantics:
        * a stage is reused only when its ``stage.json`` has the same key, a
          successful status and every recorded artifact still matches its byte
          hash and size;
        * any stage that runs marks every downstream stage dirty, even when the
          downstream key is unchanged;
        * ``resume=False`` reruns everything.

    Args:
        spec: Frozen run specification.
        resume: Reuse verified stages (default) or rerun all of them.
        registry: Test injection point; defaults to
            :func:`~cvar_portfolio.pipeline.stages.default_registry`.
        root: Run root; defaults to ``artifacts/runs``.

    Raises:
        PipelineError: On a missing runner, a runner output contract violation
            or a stage-key configuration path that does not resolve.
        PathEscapeError: When ``root`` is outside the repository or outside a
            gitignored artifact root.
    """
    root_path = _resolve_root(root)
    runners = dict(registry) if registry is not None else default_registry()
    absent = [stage.name for stage in STAGES if stage.name not in runners]
    if absent:
        raise PipelineError(f"no runner registered for stage(s): {', '.join(absent)}")

    code_digest = code_hash()
    stages_root = root_path / "_stages"
    stages_root.mkdir(parents=True, exist_ok=True)
    run_dir = root_path / spec.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    completed: dict[str, dict[str, Path]] = {}
    keys: dict[str, str] = {}
    records: list[StageRecord] = []
    dirty = False

    for stage in STAGES:
        payload = _stage_payload(stage, spec, keys, code_digest=code_digest)
        key = _payload_digest(payload)
        keys[stage.name] = key
        stage_dir = stages_root / stage.name / key

        reusable = None
        if resume and not dirty:
            reusable = _reusable_record(stage, key, stage_dir)
        if reusable is not None:
            paths = {name: stage_dir / name for name in stage.outputs}
            records.append(replace(reusable, status="reused"))
            completed[stage.name] = paths
            continue

        dirty = True
        stage_dir.mkdir(parents=True, exist_ok=True)
        context = StageContext(
            run_id=spec.run_id,
            config=spec.config,
            template=spec.template,
            directory=stage_dir,
            upstream={
                name: dict(paths) for name, paths in completed.items()
            },
        )
        started = time.perf_counter()
        returned = runners[stage.name](context)
        elapsed = time.perf_counter() - started
        paths = _validated_runner_outputs(stage, returned, stage_dir)
        stage_config_hash = _stage_config_hash(stage, spec.config)
        artifacts = tuple(
            _artifact_manifest(paths[name], spec.config, stage_config_hash)
            for name in stage.outputs
        )
        record = StageRecord(
            name=stage.name,
            key=key,
            status="ran",
            config_paths=stage.config_paths,
            inputs=tuple(keys[dependency] for dependency in stage.depends_on),
            artifacts=artifacts,
            config_hash=stage_config_hash,
            elapsed_seconds=elapsed,
        )
        _write_json(stage_dir / "key.json", _canonical_payload(payload))
        _write_json(stage_dir / "stage.json", record.to_dict())
        # Per-stage timing sidecar. It is not a declared output, so it is
        # neither hashed nor recorded in the manifest: the stage directory is
        # shared by every run with this key, and rewriting a wall-clock file
        # there must not change the bytes any sibling run hashed.
        _write_json(
            stage_dir / "timings.json",
            {
                "stage": stage.name,
                "key": key,
                "elapsed_seconds": float(elapsed),
            },
        )
        records.append(record)
        completed[stage.name] = dict(paths)

    stages = tuple(records)
    artifacts = tuple(
        artifact for stage in stages for artifact in stage.artifacts
    )
    manifest = RunManifest(
        run_id=spec.run_id,
        label=spec.label,
        kind=spec.kind,
        dimension=spec.dimension,
        config_hash=spec.config_hash,
        strategy_hash=spec.strategy_hash,
        code_hash=code_digest,
        source_hash=next(
            (
                artifact.source_hash
                for artifact in artifacts
                if artifact.source_hash
            ),
            None,
        ),
        stages=stages,
        artifacts=artifacts,
        created_utc=_utc_now(),
    )
    (run_dir / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def _statuses_agree(persisted: str, recorded: str) -> bool:
    """Whether a ``stage.json`` status and its manifest status can coexist.

    ``resume`` rewrites the status of a reused stage in the *manifest* only;
    the stage directory keeps the ``"ran"`` it was written with, because the
    directory is shared by every run with that key. That documented pair is the
    single allowed disagreement -- any other value must match exactly, so a
    tampered status cannot pass as a reuse.
    """
    if persisted == recorded:
        return True
    return {persisted, recorded} <= {"ran", "reused"}


def verify_manifest(
    run_id: str, *, root: Path | None = None
) -> VerificationReport:
    """Re-read and re-hash one run's manifest and every recorded artifact.

    Detected problems: missing/unparsable manifest, a ``run_id`` or artifact
    path that escapes the run root/repository/stage root, missing artifact,
    byte-hash or size mismatch, a recorded ``code_hash`` that differs from the
    current package code hash (reported, the rest is still verified), a stage
    sequence that is not exactly :data:`STAGE_NAMES`, a stage record that does
    not list exactly its declared outputs, a stage whose key no longer matches
    its recomputed key, a stage fingerprint that no longer matches the config
    projection of its key payload -- in the manifest record or in the
    ``stage.json`` it was written to -- and a missing or unparsable stage
    record.

    The report is a description of an *incomplete* manifest too, not only of a
    corrupted one: deleting a stage record (or one artifact entry inside it)
    from ``manifest.json`` used to verify ``ok`` because only the entries still
    listed were checked.
    """
    root_path = _resolve_root(root)
    try:
        run_dir = resolve_output(run_id, root=root_path)
    except (PathEscapeError, OSError) as exc:
        return VerificationReport(
            run_id=run_id,
            ok=False,
            checked=0,
            failures=(f"run id escapes the run root: {run_id!r}: {exc}",),
            manifest_hash="",
        )
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return VerificationReport(
            run_id=run_id,
            ok=False,
            checked=0,
            failures=(f"missing manifest: {manifest_path}",),
            manifest_hash="",
        )
    try:
        manifest = RunManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return VerificationReport(
            run_id=run_id,
            ok=False,
            checked=0,
            failures=(f"unparsable manifest {manifest_path}: {exc}",),
            manifest_hash="",
        )

    failures: list[str] = []
    checked = 0
    stages_root = (root_path / "_stages").resolve()
    for artifact in manifest.artifacts:
        checked += 1
        try:
            path = _confined_artifact(artifact.path)
        except PipelineError:
            failures.append(
                f"artifact path escapes the repository: {artifact.path}"
            )
            continue
        if not path.is_relative_to(stages_root):
            failures.append(
                f"artifact path is outside the stage root: {artifact.path}"
            )
            continue
        if not path.is_file():
            failures.append(f"missing artifact: {artifact.path}")
            continue
        try:
            size = path.stat().st_size
            digest = sha256_file(path)
        except OSError as exc:
            failures.append(f"unreadable artifact {artifact.path}: {exc}")
            continue
        if size != artifact.byte_size:
            failures.append(
                f"size mismatch: {artifact.path} recorded {artifact.byte_size} "
                f"found {size}"
            )
        if digest != artifact.content_hash:
            failures.append(
                f"hash mismatch: {artifact.path} recorded "
                f"{artifact.content_hash[:16]} found {digest[:16]}"
            )

    # An omitted stage record would otherwise go unnoticed: only the records
    # still listed would be re-hashed, so a truncated manifest would verify.
    recorded_names = tuple(record.name for record in manifest.stages)
    if recorded_names != STAGE_NAMES:
        failures.append(
            f"stages: manifest records {list(recorded_names)}, expected "
            f"{list(STAGE_NAMES)}"
        )
    expected_outputs = {
        stage.name: frozenset(stage.outputs) for stage in STAGES
    }

    current_code = code_hash()
    if manifest.code_hash != current_code:
        failures.append(
            f"code_hash changed: recorded {manifest.code_hash[:16]} current "
            f"{current_code[:16]}"
        )

    for record in manifest.stages:
        expected = expected_outputs.get(record.name)
        recorded_outputs = {Path(a.path).name for a in record.artifacts}
        if expected is not None and recorded_outputs != expected:
            failures.append(
                f"stage artifacts: {record.name} records "
                f"missing={sorted(expected - recorded_outputs)} "
                f"extra={sorted(recorded_outputs - expected)}"
            )
        payload_path = (
            root_path / "_stages" / record.name / record.key / "key.json"
        )
        if not payload_path.is_file():
            failures.append(
                f"missing stage key payload: "
                f"{payload_path.relative_to(root_path).as_posix()}"
            )
            continue
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(
                f"unparsable stage key payload "
                f"{payload_path.relative_to(root_path).as_posix()}: {exc}"
            )
            continue
        recomputed = _payload_digest(payload)
        if recomputed != record.key:
            failures.append(
                f"stage key mismatch: {record.name} recorded {record.key} "
                f"recomputed {recomputed}"
            )
        config_digest = _payload_config_digest(payload)
        if record.config_hash != config_digest:
            failures.append(
                f"stage fingerprint mismatch: {record.name} recorded "
                f"{record.config_hash} recomputed {config_digest}"
            )
        record_path = payload_path.with_name("stage.json")
        if not record_path.is_file():
            failures.append(
                f"missing stage record: "
                f"{record_path.relative_to(root_path).as_posix()}"
            )
            continue
        try:
            persisted = StageRecord.from_dict(
                json.loads(record_path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            failures.append(
                f"unparsable stage record "
                f"{record_path.relative_to(root_path).as_posix()}: {exc}"
            )
            continue
        if persisted.config_hash != config_digest:
            failures.append(
                f"stage fingerprint mismatch: {record.name} stage.json recorded "
                f"{persisted.config_hash} recomputed {config_digest}"
            )
        # The persisted record must describe the same execution the manifest
        # reports; nothing else read these two fields before, so a tampered
        # ``key`` or a truncated artifact list verified ok.
        if persisted.key != record.key:
            failures.append(
                f"stage key mismatch: {record.name} stage.json recorded "
                f"{persisted.key} manifest recorded {record.key}"
            )
        if not _statuses_agree(persisted.status, record.status):
            failures.append(
                f"stage status mismatch: {record.name} stage.json recorded "
                f"{persisted.status} manifest recorded {record.status}"
            )
        persisted_outputs = {Path(a.path).name for a in persisted.artifacts}
        if expected is not None and persisted_outputs != expected:
            failures.append(
                f"stage record artifacts: {record.name} stage.json records "
                f"missing={sorted(expected - persisted_outputs)} "
                f"extra={sorted(persisted_outputs - expected)}"
            )

    manifest_hash = hashlib.sha256(
        canonical_json(manifest.to_dict()).encode("utf-8")
    ).hexdigest()
    return VerificationReport(
        run_id=run_id,
        ok=not failures,
        checked=checked,
        failures=tuple(failures),
        manifest_hash=manifest_hash,
    )


# --------------------------------------------------------------------------- #
# Locking
# --------------------------------------------------------------------------- #
def _matrix_digest(specs: Sequence[RunSpec]) -> str:
    payload = [
        [spec.run_id, spec.config_hash, spec.strategy_hash] for spec in specs
    ]
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _selections(specs: Sequence[RunSpec]) -> dict[str, Any]:
    if not specs:
        raise PipelineError("cannot freeze an empty run matrix")
    main = next((spec for spec in specs if spec.label == "main"), specs[0])
    strategy = main.config.strategy
    return {
        "gamma": strategy.gamma,
        "rho": strategy.rho,
        "selection_source": strategy.selection_source,
    }


def _lock_runs(specs: Sequence[RunSpec]) -> list[dict[str, str]]:
    return [
        {
            "run_id": spec.run_id,
            "label": spec.label,
            "kind": spec.kind,
            "config_hash": spec.config_hash,
            "strategy_hash": spec.strategy_hash,
        }
        for spec in specs
    ]


def freeze_lock(specs: Sequence[RunSpec], *, root: Path | None = None) -> Path:
    """Write ``<root>/lock.json`` freezing the matrix and its selections.

    Returns the lock path. The digest covers ``(run_id, config_hash,
    strategy_hash)`` in matrix order. The payload carries no wall clock, so the
    frozen lock is byte-stable: freezing the same matrix twice produces
    identical bytes, and a byte comparison is evidence that nothing moved.
    """
    root_path = _resolve_root(root)
    root_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "matrix_digest": _matrix_digest(specs),
        "runs": _lock_runs(specs),
        "selections": _selections(specs),
    }
    lock_path = root_path / "lock.json"
    _write_json(lock_path, payload)
    return lock_path


def verify_lock(specs: Sequence[RunSpec], *, root: Path | None = None) -> None:
    """Raise :class:`PipelineLockError` unless the lock matches ``specs``."""
    root_path = _resolve_root(root)
    lock_path = root_path / "lock.json"
    if not lock_path.is_file():
        raise PipelineLockError(
            f"no frozen matrix lock at {lock_path}; run --mode validate "
            "--write-lock before any final-test work"
        )
    try:
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineLockError(f"unparsable matrix lock {lock_path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise PipelineLockError(f"matrix lock {lock_path} is not a mapping")

    expected_digest = _matrix_digest(specs)
    if payload.get("matrix_digest") != expected_digest:
        raise PipelineLockError(
            f"matrix lock {lock_path} does not match the runs about to execute: "
            f"recorded digest {payload.get('matrix_digest')}, expected "
            f"{expected_digest}"
        )
    expected_runs = _lock_runs(specs)
    if payload.get("runs") != expected_runs:
        raise PipelineLockError(
            f"matrix lock {lock_path} records different runs than the matrix "
            "about to execute"
        )
    expected_selections = _selections(specs)
    if payload.get("selections") != expected_selections:
        raise PipelineLockError(
            f"matrix lock {lock_path} records selections "
            f"{payload.get('selections')}, expected {expected_selections}"
        )
