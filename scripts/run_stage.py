"""Stage 1 data-contract CLI: audit, calendar, panel, universe and labels.

Examples
--------
    python scripts/run_stage.py --stage audit --config configs/main.yaml
    python scripts/run_stage.py --stage all --out artifacts/stage1

Every artifact goes through :mod:`cvar_portfolio.paths`, so nothing can be
written outside the repository's gitignored artifact roots. The source parquet
is opened read-only and verified unchanged (hash) by the panel build. The
universe/label stages read the panel and calendar artifacts written by the
earlier stages.

Exit codes: 0 on success, 2 on a contract/config/path error.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import polars as pl

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:  # allow running without an editable install
    sys.path.insert(0, str(SRC_ROOT))

from cvar_portfolio.config import ConfigError, load_config  # noqa: E402
from cvar_portfolio.contracts import (  # noqa: E402
    CALENDAR_COLUMNS,
    COL_FORWARD_VWAP_RETURN,
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
    ArtifactManifest,
    DataContractError,
    sha256_file,
)
from cvar_portfolio.data.audit import audit_source  # noqa: E402
from cvar_portfolio.data.calendar import build_trading_calendar  # noqa: E402
from cvar_portfolio.data.labels import (  # noqa: E402
    LABEL_DROP_REASONS,
    build_stage1_artifacts,
)
from cvar_portfolio.data.panel import build_daily_panel, ensure_artifact_root  # noqa: E402
from cvar_portfolio.data.universe import EXCLUSION_REASONS  # noqa: E402
from cvar_portfolio.paths import PathEscapeError, resolve_output  # noqa: E402

DEFAULT_CONFIG = "configs/main.yaml"
DEFAULT_OUT = "artifacts/stage1"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        choices=("audit", "calendar", "panel", "universe", "labels", "all"),
        default="audit",
        help="which stage to run (default: audit)",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"experiment configuration (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"artifact directory inside the repository (default: {DEFAULT_OUT})",
    )
    return parser.parse_args(argv)


def _run_audit(source: Path, out_dir: Path) -> None:
    report = audit_source(source)
    target = out_dir / "audit" / "source_audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report.to_json(), encoding="utf-8")

    print("[audit] " + str(source))
    print(
        "  rows={rows:,} codes={codes:,} dates={dates:,} "
        "range={start}..{end} duplicate_keys={dups}".format(
            rows=report.row_count,
            codes=report.distinct_ts_codes,
            dates=report.distinct_trade_dates,
            start=report.min_trade_date,
            end=report.max_trade_date,
            dups=report.duplicate_key_count,
        )
    )
    nulls = {k: v for k, v in report.null_counts.items() if v}
    print(f"  nulls={nulls}")
    nonpositive = {k: v for k, v in report.nonpositive_counts.items() if v}
    print(f"  non_positive={nonpositive}")
    lead = report.lead_return
    print(
        "  y_ret_1d: compared={compared_rows:,} match_rate={rate:.6f} worst_dev={dev:.3e} "
        "tolerance={tol:.0e}".format(
            compared_rows=lead.compared_rows,
            rate=lead.match_rate,
            dev=lead.worst_deviation,
            tol=lead.tolerance,
        )
    )
    pct = report.pct_change
    print(
        "  pct_chg/100 vs same-day close: compared={compared:,} raw>50bp={raw:,} "
        "clean>50bp={clean:,} worst={dev:.6f} within_1bp={share:.6f}".format(
            compared=pct.compared_rows,
            raw=pct.raw_deviation_over_50bps,
            clean=pct.clean_deviation_over_50bps,
            dev=pct.worst_deviation,
            share=pct.within_1bp_share,
        )
    )
    ohlc = report.ohlc
    print(
        "  ohlc: low>min(open,close)={low} high<max(open,close)={high} low>high={lgh} "
        "vwap_inside_share={share:.8f}".format(
            low=ohlc.low_above_open_or_close,
            high=ohlc.high_below_open_or_close,
            lgh=ohlc.low_above_high,
            share=ohlc.vwap_inside_low_high_share,
        )
    )
    print(f"  unresolved={list(report.unresolved_keys)}")
    for warning in report.warnings:
        print(f"  warning: {warning}")
    print(f"  report={target}")


def _run_calendar(source: Path, out_dir: Path, config) -> None:
    dates = (
        pl.scan_parquet(source)
        .select(pl.col(COL_TRADE_DATE))
        .unique()
        .collect()
        .get_column(COL_TRADE_DATE)
    )
    calendar = build_trading_calendar(dates)
    target = out_dir / "calendar" / "trading_calendar.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    calendar.write_parquet(target)

    manifest = ArtifactManifest.build(
        target,
        as_of_date=calendar[COL_TRADE_DATE].max(),
        schema_version=config.project.schema_version,
        config_hash=config.fingerprint(),
    )
    manifest = replace(
        manifest,
        date_range=(calendar[COL_TRADE_DATE].min(), calendar[COL_TRADE_DATE].max()),
        source_hash=sha256_file(source),
    )
    target.with_name(target.name + ".manifest.json").write_text(
        manifest.to_json(), encoding="utf-8"
    )
    signals = calendar.filter(pl.col("is_signal_date"))
    print(
        "[calendar] dates={:,} weeks={:,} signals={:,} range={start}..{end} path={path}".format(
            calendar.height,
            calendar["week_id"].n_unique(),
            signals.height,
            start=manifest.date_range[0],
            end=manifest.date_range[1],
            path=target,
        )
    )
    assert calendar.columns == list(CALENDAR_COLUMNS)


def _run_panel(source: Path, out_dir: Path, config) -> None:
    target = out_dir / "panel" / "daily_panel.parquet"
    manifest = build_daily_panel(source, target, config)
    print(
        "[panel] rows={rows:,} range={start}..{end} schema_version={schema} "
        "config_hash={cfg} content_hash={content} path={path}".format(
            rows=manifest.row_count or 0,
            start=manifest.date_range[0] if manifest.date_range else None,
            end=manifest.date_range[1] if manifest.date_range else None,
            schema=manifest.schema_version,
            cfg=manifest.config_hash,
            content=manifest.content_hash[:16],
            path=manifest.path,
        )
    )


def _run_stage1(out_dir: Path, config, *, write_labels: bool) -> None:
    panel_path = out_dir / "panel" / "daily_panel.parquet"
    calendar_path = out_dir / "calendar" / "trading_calendar.parquet"
    for required in (panel_path, calendar_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"{required} is missing; run --stage panel (and calendar) first"
            )

    artifacts = build_stage1_artifacts(
        panel_path, calendar_path, out_dir, config, write_labels=write_labels
    )
    universe_manifest = artifacts.manifests["universe"]
    diagnostics = artifacts.universe_diagnostics
    sizes = diagnostics["n_eligible"]
    print(
        "[universe] dates={dates} eligible mean={mean:.1f} median={median:.1f} "
        "min={minimum} max={maximum} below_{top}={below} rows={rows:,} path={path}".format(
            dates=diagnostics.height,
            mean=sizes.mean() or 0.0,
            median=sizes.median() or 0.0,
            minimum=sizes.min() or 0,
            maximum=sizes.max() or 0,
            top=config.universe.size,
            below=diagnostics.filter("below_top_n").height,
            rows=universe_manifest.row_count or 0,
            path=universe_manifest.path,
        )
    )
    exclusions = {
        reason: int(diagnostics[f"n_{reason}"].sum() or 0)
        for reason in EXCLUSION_REASONS
        if diagnostics[f"n_{reason}"].sum()
    }
    print(f"  exclusions={exclusions}")

    if not write_labels:
        return

    label_manifest = artifacts.manifests["labels"]
    labels = artifacts.labels
    drops = artifacts.label_drops
    per_date = labels.group_by(COL_SIGNAL_DATE).len()["len"]
    drop_counts = {
        reason: int(drops.filter(pl.col("reason") == reason)["count"].sum() or 0)
        for reason in LABEL_DROP_REASONS
        if drops.filter(pl.col("reason") == reason).height
    }
    big = labels.filter(pl.col(COL_FORWARD_VWAP_RETURN).abs() > 1.0).height
    print(
        "[labels] rows={rows:,} dates={dates} group min/median/max={minimum}/{median}/{maximum} "
        "abs_return_gt_100pct={big} path={path}".format(
            rows=label_manifest.row_count or 0,
            dates=per_date.len(),
            minimum=per_date.min() or 0,
            median=per_date.median() or 0,
            maximum=per_date.max() or 0,
            big=big,
            path=label_manifest.path,
        )
    )
    print(f"  drops={drop_counts}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        config = load_config(args.config)
        source = Path(config.data.source_path)
        out_dir = ensure_artifact_root(resolve_output(args.out))
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.stage in ("audit", "all"):
            _run_audit(source, out_dir)
        if args.stage in ("calendar", "all"):
            _run_calendar(source, out_dir, config)
        if args.stage in ("panel", "all"):
            _run_panel(source, out_dir, config)
        if args.stage in ("universe", "labels", "all"):
            _run_stage1(out_dir, config, write_labels=args.stage != "universe")
    except (ConfigError, DataContractError, PathEscapeError, FileNotFoundError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
