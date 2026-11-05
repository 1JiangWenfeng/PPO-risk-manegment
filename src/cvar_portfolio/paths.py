"""Workspace path resolution for generated artifacts.

Every output written by this package must live inside the repository working
tree. Absolute paths and ``..`` segments that resolve outside the repository
are *rejected* with :class:`PathEscapeError` instead of being silently
normalised, so a mistyped configuration can never write over the read-only
source data or a sibling workspace.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "OUTPUT_ROOTS",
    "PathEscapeError",
    "REPO_ROOT",
    "relative_to_repo",
    "repo_root",
    "resolve_output",
]

#: Repository root, derived from this file (``<root>/src/cvar_portfolio/paths.py``).
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

#: Top-level directories that generated artifacts may use.
OUTPUT_ROOTS: tuple[str, ...] = ("artifacts", "results", "models", "logs")


class PathEscapeError(ValueError):
    """Raised when a requested output path resolves outside the repository."""


def repo_root() -> Path:
    """Return the repository root directory."""
    return REPO_ROOT


def resolve_output(path: str | Path, *, root: Path | None = None) -> Path:
    """Resolve ``path`` inside the repository and reject any escape.

    Args:
        path: Output path, absolute or relative to the repository root.
        root: Optional workspace root override (defaults to :data:`REPO_ROOT`).

    Returns:
        Absolute, normalised path guaranteed to be strictly inside ``root``.

    Raises:
        PathEscapeError: If the path resolves outside ``root`` (including
            ``..`` segments, absolute paths from another drive/directory, or
            the root directory itself).
    """
    workspace = Path(root).resolve() if root is not None else REPO_ROOT
    candidate = Path(path)
    resolved = (candidate if candidate.is_absolute() else workspace / candidate).resolve()

    if resolved == workspace or not resolved.is_relative_to(workspace):
        raise PathEscapeError(
            f"output path {path!r} escapes the workspace {workspace}: "
            "generated files must be written inside the repository"
        )
    return resolved


def relative_to_repo(path: str | Path) -> str:
    """Return ``path`` as a repository-relative POSIX string for manifests."""
    resolved = resolve_output(path)
    return resolved.relative_to(REPO_ROOT).as_posix()
