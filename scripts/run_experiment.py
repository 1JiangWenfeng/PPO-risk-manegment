"""Experiment-matrix CLI: validate, run the frozen matrix, verify manifests.

Examples
--------
    python scripts/run_experiment.py --mode validate
    python scripts/run_experiment.py --mode validate --write-lock
    python scripts/run_experiment.py --mode test --run-id <run_id>
    python scripts/run_experiment.py --mode verify-manifest --all

Modes
-----
``validate``
    Build the matrix, run every immutability check and print one line per run
    (``run_id``, kind, label, ``config_hash``, changed leaves). With
    ``--write-lock`` it also freezes ``<out>/lock.json``.
``test``
    Verify the frozen lock, then run the selected runs (default: all) and print
    each manifest path with the verification result. Final-test work never
    starts without a matching lock.
``verify-manifest``
    Re-hash the manifests of ``--run-id`` or ``--all`` and exit 2 when any run
    is not ok.

``--dry-run`` prints the plan for any mode and performs no writes, no lock
verification and no stage execution.

Exit codes: 0 on success, 2 on a pipeline/overlay/lock/config/path error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:  # allow running without an editable install
    sys.path.insert(0, str(SRC_ROOT))

from cvar_portfolio.config import ConfigError, load_config  # noqa: E402
from cvar_portfolio.data.panel import ensure_artifact_root  # noqa: E402
from cvar_portfolio.paths import (  # noqa: E402
    REPO_ROOT,
    PathEscapeError,
    resolve_output,
)
from cvar_portfolio.pipeline.run import (  # noqa: E402
    DEFAULT_ROOT,
    FrozenOverlayError,
    PipelineLockError,
    RunSpec,
    build_experiment_matrix,
    freeze_lock,
    run_pipeline,
    verify_lock,
    verify_manifest,
)
from cvar_portfolio.pipeline.stages import PipelineError  # noqa: E402

DEFAULT_CONFIG = "configs/main.yaml"

_MODES = ("validate", "test", "verify-manifest")


def _default_overlays() -> list[Path]:
    configs = REPO_ROOT / "configs"
    return [
        *sorted((configs / "ablations").glob("*.yaml")),
        *sorted((configs / "robustness").glob("*.yaml")),
    ]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"experiment configuration (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default="validate",
        help="validate the matrix, run it, or verify manifests (default: validate)",
    )
    parser.add_argument(
        "--run-id",
        action="append",
        default=None,
        help="run id to execute or verify (repeatable; default: the whole matrix)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse verified stages (default: true; use --no-resume to rerun all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan and perform no writes, lock checks or stage runs",
    )
    parser.add_argument(
        "--overlay",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "overlay YAML to include (repeatable; default: every "
            "configs/ablations/*.yaml and configs/robustness/*.yaml)"
        ),
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_ROOT.as_posix(),
        help=f"run root inside the repository (default: {DEFAULT_ROOT.as_posix()})",
    )
    parser.add_argument(
        "--write-lock",
        action="store_true",
        help="freeze <out>/lock.json (validate mode only)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="verify every matrix run (verify-manifest mode only)",
    )
    return parser.parse_args(argv)


def _root_path(root: str | Path) -> Path:
    return ensure_artifact_root(resolve_output(root))


def _print_plan(specs: list[RunSpec]) -> None:
    for spec in specs:
        print(
            f"{spec.run_id} {spec.kind:<10} {spec.label:<16} "
            f"config={spec.config_hash} changed={list(spec.changed_paths)}"
        )


def _select(specs: list[RunSpec], run_ids: list[str] | None) -> list[RunSpec]:
    if not run_ids:
        return list(specs)
    by_id = {spec.run_id: spec for spec in specs}
    unknown = [run_id for run_id in run_ids if run_id not in by_id]
    if unknown:
        raise PipelineError(
            "unknown run id(s): "
            + ", ".join(unknown)
            + "; known ids: "
            + ", ".join(by_id)
        )
    return [by_id[run_id] for run_id in run_ids]


def _validate(args: argparse.Namespace, specs: list[RunSpec], root: Path) -> int:
    _print_plan(specs)
    if not args.write_lock:
        return 0
    if args.dry_run:
        print(f"dry-run: would freeze {len(specs)} run(s) at {root / 'lock.json'}")
        return 0
    lock_path = freeze_lock(specs, root=root)
    print(f"lock={lock_path}")
    return 0


def _traced_registry() -> dict:
    """Wrap every stage runner with start/end timing on stderr."""
    import time

    from cvar_portfolio.pipeline.stages import default_registry

    def wrap(name: str, runner):
        def traced(context):
            begin = time.perf_counter()
            print(f"stage-start {name} run={context.run_id}", file=sys.stderr, flush=True)
            try:
                return runner(context)
            finally:
                print(
                    f"stage-end {name} run={context.run_id} "
                    f"{time.perf_counter() - begin:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

        return traced

    return {name: wrap(name, runner) for name, runner in default_registry().items()}


def _install_signal_trace() -> None:
    """Print per-signal wall time and its build/solve breakdown."""
    import os
    import time

    if os.environ.get("CVAR_TRACE_SIGNALS") != "1":
        return
    from cvar_portfolio.backtest import engine

    original_plan = engine.plan_signal
    original_solve = engine.solve_with_relaxation
    original_build = engine.build_scenarios
    state = {"solves": 0, "build_s": 0.0, "solve_s": 0.0}
    last = {"t": time.perf_counter(), "solves": 0, "build_s": 0.0, "solve_s": 0.0}

    def timed_build(*args, **kwargs):
        begin = time.perf_counter()
        try:
            return original_build(*args, **kwargs)
        finally:
            state["build_s"] += time.perf_counter() - begin

    def counted_solve(*args, **kwargs):
        begin = time.perf_counter()
        try:
            return original_solve(*args, **kwargs)
        finally:
            state["solves"] += 1
            state["solve_s"] += time.perf_counter() - begin

    def traced_plan(view, *args, **kwargs):
        result = original_plan(view, *args, **kwargs)
        now = time.perf_counter()
        solves = state["solves"] - last["solves"]
        build_s = state["build_s"] - last["build_s"]
        solve_s = state["solve_s"] - last["solve_s"]
        print(
            f"signal {view.as_of} wall={now - last['t']:.2f}s solves={solves}"
            f" build={build_s:.2f}s solve={solve_s:.2f}s",
            file=sys.stderr,
            flush=True,
        )
        last.update(
            t=now, solves=state["solves"], build_s=state["build_s"],
            solve_s=state["solve_s"],
        )
        return result

    engine.build_scenarios = timed_build
    engine.solve_with_relaxation = counted_solve
    engine.plan_signal = traced_plan


def _test(args: argparse.Namespace, specs: list[RunSpec], root: Path) -> int:
    import os

    selected = _select(specs, args.run_id)
    if args.dry_run:
        _print_plan(selected)
        return 0
    # The lock covers the frozen matrix as a whole; a subset may be executed
    # only after the full matrix has been frozen and re-verified.
    verify_lock(specs, root=root)
    registry = _traced_registry() if os.environ.get("CVAR_TRACE_STAGES") == "1" else None
    _install_signal_trace()
    failures = 0
    for spec in selected:
        manifest = run_pipeline(
            spec, resume=args.resume, root=root, registry=registry
        )
        report = verify_manifest(spec.run_id, root=root)
        manifest_path = root / spec.run_id / "manifest.json"
        print(
            f"{manifest.run_id} manifest={manifest_path} ok={report.ok}"
        )
        if not report.ok:
            failures += 1
            for failure in report.failures:
                print(f"  {failure}")
    return 0 if failures == 0 else 2


def _verify(args: argparse.Namespace, specs: list[RunSpec], root: Path) -> int:
    if args.all:
        targets = list(specs)
    elif args.run_id:
        targets = _select(specs, args.run_id)
    else:
        raise PipelineError(
            "verify-manifest needs --run-id (repeatable) or --all"
        )
    if args.dry_run:
        _print_plan(targets)
        return 0
    failures = 0
    for spec in targets:
        report = verify_manifest(spec.run_id, root=root)
        manifest_path = root / spec.run_id / "manifest.json"
        print(
            f"{spec.run_id} manifest={manifest_path} ok={report.ok} "
            f"checked={report.checked}"
        )
        if not report.ok:
            failures += 1
            for failure in report.failures:
                print(f"  {failure}")
    return 0 if failures == 0 else 2


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.write_lock and args.mode != "validate":
            raise PipelineError("--write-lock is only valid with --mode validate")
        if args.all and args.mode != "verify-manifest":
            raise PipelineError("--all is only valid with --mode verify-manifest")

        config = load_config(args.config)
        overlays = (
            [Path(path) for path in args.overlay]
            if args.overlay
            else _default_overlays()
        )
        specs = build_experiment_matrix(config, overlays)
        root = _root_path(args.out)

        if args.mode == "validate":
            return _validate(args, specs, root)
        if args.mode == "test":
            return _test(args, specs, root)
        return _verify(args, specs, root)
    except (
        PipelineError,
        FrozenOverlayError,
        PipelineLockError,
        ConfigError,
        PathEscapeError,
        FileNotFoundError,
    ) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
