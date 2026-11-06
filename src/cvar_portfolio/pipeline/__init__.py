"""Experiment-matrix orchestration: frozen overlays, stage DAG, resume, locks.

The package exposes the pieces the CLI and the tests need:

* :mod:`cvar_portfolio.pipeline.stages` -- the stage DAG, its cache-key code
  fingerprint and the six production adapters that call the existing stage
  modules;
* :mod:`cvar_portfolio.pipeline.run` -- the frozen experiment matrix
  (:class:`RunSpec`), the content-addressed runner
  (:func:`run_pipeline`), manifest verification and the lock file.

Nothing in this package re-implements research logic: every adapter calls the
module that owns the stage.
"""

from __future__ import annotations

from .run import (
    APPROVED_DIMENSIONS,
    FrozenOverlayError,
    PipelineLockError,
    RunManifest,
    RunSpec,
    StageRecord,
    StrategyTemplate,
    VerificationReport,
    build_experiment_matrix,
    freeze_lock,
    run_pipeline,
    verify_lock,
    verify_manifest,
)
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
    "FrozenOverlayError",
    "PipelineError",
    "PipelineLockError",
    "RunManifest",
    "RunSpec",
    "STAGES",
    "StageContext",
    "StageDefinition",
    "StageRecord",
    "StageRunner",
    "StrategyTemplate",
    "VerificationReport",
    "build_experiment_matrix",
    "code_hash",
    "default_registry",
    "freeze_lock",
    "run_pipeline",
    "verify_lock",
    "verify_manifest",
]
