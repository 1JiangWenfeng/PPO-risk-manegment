"""Reproducible research package for ML-assisted A-share allocation with
state-conditional CVaR risk control.

Public entry points:

- :func:`cvar_portfolio.config.load_config` — read the frozen main configuration.
- :class:`cvar_portfolio.config.ExperimentConfig` — immutable configuration tree.
- :class:`cvar_portfolio.contracts.ArtifactManifest` — audit record for artifacts.
- :mod:`cvar_portfolio.paths` — workspace-safe output path resolution.
"""

from __future__ import annotations

from .config import ExperimentConfig, load_config
from .contracts import ArtifactManifest

__all__ = ["ArtifactManifest", "ExperimentConfig", "__version__", "load_config"]

#: Package version; keep in sync with ``pyproject.toml``.
__version__ = "0.1.0"
