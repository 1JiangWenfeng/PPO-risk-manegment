"""Report CLI: build the evaluation report or verify an existing one.

Examples
--------
    python scripts/build_report.py
    python scripts/build_report.py --run-id <run_id> --out artifacts/report
    python scripts/build_report.py --fixtures .pytest_tmp/runs --out results/report
    python scripts/build_report.py --verify-only --out artifacts/report

The path bootstrap lets the script run without an editable install, exactly like
``scripts/run_experiment.py``. ``--run-id`` defaults to every matrix run present
on disk; all four core runs must be present or the build stops with a
``ReportError``. ``--fixtures`` is an alias for ``--runs-root`` (the plan's
name). ``--verify-only`` re-hashes a report directory and exits 0 on success or
2 with one line per failure.

Exit codes: 0 on success, 2 on a report/config/path error or a failed
verification.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:  # allow running without an editable install
    sys.path.insert(0, str(SRC_ROOT))

from cvar_portfolio.config import ConfigError  # noqa: E402
from cvar_portfolio.evaluation.report import (  # noqa: E402
    DEFAULT_CONFIG,
    build_report,
    verify_report,
)
from cvar_portfolio.paths import PathEscapeError  # noqa: E402
from cvar_portfolio.pipeline.run import (  # noqa: E402
    DEFAULT_ROOT,
    PipelineError,
)
from cvar_portfolio.evaluation.report import ReportError  # noqa: E402

DEFAULT_OUT = "artifacts/report"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"experiment configuration (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--runs-root",
        "--fixtures",
        dest="runs_root",
        metavar="DIR",
        default=DEFAULT_ROOT.as_posix(),
        help=(
            "run root holding <run_id>/manifest.json "
            f"(default: {DEFAULT_ROOT.as_posix()}); --fixtures is an alias"
        ),
    )
    parser.add_argument(
        "--run-id",
        action="append",
        default=None,
        help="run id to include (repeatable; default: every matrix run on disk)",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"report directory inside the repository (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--overlay",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "overlay YAML used to rebuild the matrix (repeatable; default: "
            "every configs/ablations/*.yaml and configs/robustness/*.yaml)"
        ),
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="re-hash an existing report and exit 0 (ok) or 2 (failures)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.verify_only:
            result = verify_report(args.out)
            if result.ok:
                print(f"ok: {result.checked} artifact(s) verified in {args.out}")
                return 0
            for failure in result.failures:
                print(failure, file=sys.stderr)
            return 2

        overlays = (
            [Path(path) for path in args.overlay] if args.overlay else None
        )
        manifest = build_report(
            args.run_id,
            args.out,
            root=args.runs_root,
            config_path=args.config,
            overlays=overlays,
        )
        print(
            f"report={args.out} figures={len(manifest.figures)} "
            f"tables={len(manifest.tables)} runs={len(manifest.source_runs)}"
        )
        return 0
    except (
        ReportError,
        PipelineError,
        ConfigError,
        PathEscapeError,
        FileNotFoundError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        # ``build_core_comparisons`` reports a data problem (no common date, a
        # missing strategy, a wrong artifact type) with these built-in errors;
        # print the message instead of a traceback and keep exit code 2.
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
