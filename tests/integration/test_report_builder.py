"""End-to-end report builder on a synthetic completed-run tree.

The run tree is written into ``tmp_path`` (which ``--basetemp=.pytest_tmp``
keeps inside the repository, so every artifact path is repo-relative and
:meth:`ArtifactManifest.build` accepts it). It carries the four core runs plus
two robustness runs, with the real stage-output names and column schemas, and a
real :class:`RunManifest` per run. ``key.json``/``stage.json`` are deliberately
absent: the report loader reads the run manifest and the artifact bytes only.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO_ROOT))

import scripts.build_report as cli  # noqa: E402

from cvar_portfolio.config import load_config  # noqa: E402
from cvar_portfolio.contracts import ArtifactManifest, sha256_file  # noqa: E402
from cvar_portfolio.evaluation import plots  # noqa: E402
from cvar_portfolio.evaluation import report as report_module  # noqa: E402
from cvar_portfolio.evaluation.comparisons import CORE_STRATEGIES  # noqa: E402
from cvar_portfolio.evaluation.metrics import (  # noqa: E402
    build_weekly_returns,
    compute_metrics,
)
from cvar_portfolio.evaluation.report import (  # noqa: E402
    ReportError,
    build_report,
    verify_report,
)
from cvar_portfolio.pipeline.run import (  # noqa: E402
    RunManifest,
    StageRecord,
    build_experiment_matrix,
)
from cvar_portfolio.pipeline.stages import STAGES  # noqa: E402

MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"

#: Source-parquet hash the fixture records on every panel artifact.
SOURCE_HASH = "5c" * 32

#: Labels written to the fixture tree: the four core runs plus two robustness
#: arms (one cost, one risk), the latter selected so both dimensions are shown.
SELECTED_LABELS = (
    "main",
    "static_cvar",
    "factor_alpha",
    "soft_cvar",
    "cost_5bp",
    "cvar_95_504",
)

#: ``(drift, amplitude)`` of the synthetic daily-return pattern per strategy.
#: ``soft_cvar`` is deliberately far more profitable than ``main`` so the
#: hard-versus-soft comparison carries a clearly negative difference.
PROFILES = {
    "main": (0.0020, 0.010),
    "static_cvar": (0.0015, 0.009),
    "factor_alpha": (0.0010, 0.008),
    "soft_cvar": (0.0200, 0.012),
}

_CYCLE = (1.0, -0.8, 0.6, -0.4)
_CODES = ("AAA", "BBB", "CCC")
_ASSET_RETURN = {"AAA": 0.010, "BBB": 0.002, "CCC": -0.005}
_RELEVANCE = {"AAA": 15, "BBB": 8, "CCC": 1}


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #
def _trading_days(count: int = 40) -> list[dt.date]:
    """40 weekdays from 2023-12-04: 20 validation days then 20 test days."""
    days: list[dt.date] = []
    day = dt.date(2023, 12, 4)
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += dt.timedelta(days=1)
    return days


DAYS = _trading_days()
SIGNALS = [day for day in DAYS if day.weekday() == 4]


def _next_day(day: dt.date) -> dt.date:
    position = DAYS.index(day)
    return DAYS[position + 1] if position + 1 < len(DAYS) else day


def _daily(label: str) -> pl.DataFrame:
    drift, amplitude = PROFILES.get(label, (0.002, 0.01))
    returns = [0.0] + [
        drift + amplitude * _CYCLE[index % len(_CYCLE)]
        for index in range(1, len(DAYS))
    ]
    nav: list[float] = [1_000_000.0]
    for value in returns[1:]:
        nav.append(nav[-1] * (1.0 + value))
    return pl.DataFrame(
        {
            "trade_date": DAYS,
            "nav": nav,
            "daily_return": returns,
            "cash": [value * 0.4 for value in nav],
            "gross_exposure": [0.6] * len(DAYS),
            "cost": [value * 0.00005 for value in nav],
            "is_signal_date": [day.weekday() == 4 for day in DAYS],
            "stale_positions": [0] * len(DAYS),
            "zero_written": [[] for _ in DAYS],
        },
        schema_overrides={"zero_written": pl.List(pl.String)},
    )


def _calendar() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "trade_date": DAYS,
            "week_id": [day.isocalendar().week for day in DAYS],
            "is_signal_date": [day.weekday() == 4 for day in DAYS],
            "next_trade_date": DAYS[1:] + [None],
        },
        schema_overrides={"next_trade_date": pl.Date},
    )


def _audit(label: str) -> pl.DataFrame:
    actual = 0.025 if label == "soft_cvar" else 0.018
    budget = 0.02
    violations = [0.001 if index == 0 else 0.0 for index in range(len(SIGNALS))]
    # ``actual_violation`` is measured when the target is filled, i.e. on the
    # next trading day, so only the last two signals carry one: the final
    # signal never executes inside the fixture's grid. That is what separates an
    # execution-dated slice from a signal-dated one.
    actual_violations = [
        0.003 if signal in SIGNALS[-2:] else 0.0 for signal in SIGNALS
    ]
    return pl.DataFrame(
        {
            "signal_date": SIGNALS,
            "budget": [budget] * len(SIGNALS),
            "target_cvar": [0.015] * len(SIGNALS),
            "actual_cvar": [actual] * len(SIGNALS),
            "target_violation": violations,
            "actual_violation": actual_violations,
            "scale": [1.0] * len(SIGNALS),
            "scale_as_of": SIGNALS,
            "scale_rows": [252] * len(SIGNALS),
        }
    )


def _solves() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "signal_date": SIGNALS,
            "solver_status": ["optimal"] * len(SIGNALS),
            "backend": ["scs"] * len(SIGNALS),
            "objective_value": [0.1] * len(SIGNALS),
            "cvar_budget": [0.02] * len(SIGNALS),
            "cvar_budget_violation": [1e-12] * len(SIGNALS),
            "cvar_residual": [1e-10] * len(SIGNALS),
            "turnover": [0.2] * len(SIGNALS),
            "weight_sum_residual": [1e-12] * len(SIGNALS),
            "fallback_reason": [""] * len(SIGNALS),
        }
    )


def _trades() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for signal in SIGNALS:
        execution = _next_day(signal)
        for code, side, notional, unfilled in (
            ("AAA", "buy", 100_000.0, 5_000.0),
            ("BBB", "sell", 60_000.0, 0.0),
        ):
            rows.append(
                {
                    "signal_date": signal,
                    "exec_date": execution,
                    "ts_code": code,
                    "side": side,
                    "target_weight": 0.2,
                    "vwap": 10.0,
                    "volume": 1_000_000.0,
                    "amt": 10_000_000.0,
                    "filled_notional": notional,
                    "filled_weight": 0.1,
                    "unfilled_notional": unfilled,
                    "cost": notional * 0.001,
                    "fill_status": "filled" if unfilled == 0.0 else "partial",
                }
            )
    return pl.DataFrame(rows)


def _targets() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "signal_date": [signal for signal in SIGNALS for _ in _CODES],
            "ts_code": [code for _ in SIGNALS for code in _CODES],
            "target_weight": [0.2] * (len(SIGNALS) * len(_CODES)),
            "cash_weight": [0.4] * (len(SIGNALS) * len(_CODES)),
            "is_incumbent": [False] * (len(SIGNALS) * len(_CODES)),
            "can_increase": [True] * (len(SIGNALS) * len(_CODES)),
            "cash_floor": [0.05] * (len(SIGNALS) * len(_CODES)),
            "stock_cap": [0.5] * (len(SIGNALS) * len(_CODES)),
            "budget": [0.02] * (len(SIGNALS) * len(_CODES)),
            "gamma": [0.5] * (len(SIGNALS) * len(_CODES)),
            "solver_status": ["optimal"] * (len(SIGNALS) * len(_CODES)),
        }
    )


def _actuals() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "trade_date": [day for day in DAYS for _ in _CODES],
            "ts_code": [code for _ in DAYS for code in _CODES],
            "actual_weight": [0.2] * (len(DAYS) * len(_CODES)),
            "shares": [1_000.0] * (len(DAYS) * len(_CODES)),
            "close": [10.0] * (len(DAYS) * len(_CODES)),
            "is_stale": [False] * (len(DAYS) * len(_CODES)),
        }
    )


def _universe() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "signal_date": [signal for signal in SIGNALS for _ in _CODES],
            "ts_code": [code for _ in SIGNALS for code in _CODES],
            "avg_amt_20": [20_000_000.0] * (len(SIGNALS) * len(_CODES)),
            "liquidity_rank": [
                rank for _ in SIGNALS for rank in range(1, len(_CODES) + 1)
            ],
            "eligible": [True] * (len(SIGNALS) * len(_CODES)),
            "exclusion_reason": [""] * (len(SIGNALS) * len(_CODES)),
        }
    )


def _labels() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "signal_date": [signal for signal in SIGNALS for _ in _CODES],
            "ts_code": [code for _ in SIGNALS for code in _CODES],
            "entry_date": [
                _next_day(signal) for signal in SIGNALS for _ in _CODES
            ],
            "exit_date": [
                _next_day(signal) + dt.timedelta(days=4)
                for signal in SIGNALS
                for _ in _CODES
            ],
            "forward_vwap_return": [
                _ASSET_RETURN[code] for _ in SIGNALS for code in _CODES
            ],
            "relevance_20": [
                _RELEVANCE[code] for _ in SIGNALS for code in _CODES
            ],
        },
        schema_overrides={"relevance_20": pl.Int64},
    )


def _scores() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for signal in SIGNALS:
        fold = "fold_1" if signal < dt.date(2024, 1, 1) else "final_test"
        for model_id in ("m_lambdarank", "m_regression"):
            for rank, code in enumerate(_CODES, start=1):
                rows.append(
                    {
                        "signal_date": signal,
                        "ts_code": code,
                        "raw_score": float(len(_CODES) - rank + 1),
                        "score_percentile": 1.0 - 0.3 * (rank - 1),
                        "model_id": model_id,
                        "model_version": f"{model_id}:2023-12",
                        "fold": fold,
                    }
                )
    return pl.DataFrame(rows)


def _regime() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "signal_date": SIGNALS,
            "model_version": ["hmm:2023-12"] * len(SIGNALS),
            "model_source": ["hmm"] * len(SIGNALS),
            "p_low": [0.1] * len(SIGNALS),
            "p_normal": [0.3] * len(SIGNALS),
            "p_stress": [0.6] * len(SIGNALS),
            "state": [
                "stress" if signal >= dt.date(2024, 1, 12) else "normal"
                for signal in SIGNALS
            ],
            "rule_p_low": [1.0] * len(SIGNALS),
            "rule_p_normal": [0.0] * len(SIGNALS),
            "rule_p_stress": [0.0] * len(SIGNALS),
            "rule_state": ["low"] * len(SIGNALS),
        }
    )


def _regime_diagnostics() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_version": ["hmm:2023-12", "hmm:2024-01"],
            "month_start": [dt.date(2023, 12, 1), dt.date(2024, 1, 1)],
            "month_end": [dt.date(2023, 12, 31), dt.date(2024, 1, 31)],
            "first_signal_date": [SIGNALS[0], SIGNALS[4]],
            "last_signal_date": [SIGNALS[3], SIGNALS[-1]],
            "n_signal_dates": [4, 4],
            "model_source": ["hmm", "hmm"],
            "fallback_reason": ["", ""],
            "train_end_date": [dt.date(2023, 11, 30), dt.date(2023, 12, 31)],
            "n_train_rows": [100, 104],
            "seeds_tried": [[7, 17, 27], [7, 17, 27]],
            "chosen_seed": [7, 17],
            "converged": [True, True],
            "iterations": [12, 14],
            "log_likelihood": [-123.5, -120.25],
            "occupancy_low": [0.20, 0.22],
            "occupancy_normal": [0.50, 0.48],
            "occupancy_stress": [0.30, 0.30],
            "state_map": ["{0: low, 1: normal, 2: stress}"] * 2,
            "risk_score_low": [0.1, 0.1],
            "risk_score_normal": [0.5, 0.5],
            "risk_score_stress": [0.9, 0.9],
            "scaler_json": ["{}", "{}"],
            "vol_p80": [0.02, 0.02],
            "vol_p40": [0.01, 0.01],
            "dd_risk_p80": [0.05, 0.05],
            "dd_risk_p40": [0.02, 0.02],
            "n_rule_train_rows": [100, 104],
        },
        schema_overrides={"seeds_tried": pl.List(pl.Int64)},
    )


def _panel() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for day in DAYS:
        for code in _CODES:
            price = 10.0 + _ASSET_RETURN[code] * 100.0 * DAYS.index(day)
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "vwap": price,
                    "pct_chg": _ASSET_RETURN[code] * 100.0,
                    "volume": 1_000_000.0,
                    "amt": price * 1_000_000.0,
                    "turn": 1.0,
                    "y_ret_1d": _ASSET_RETURN[code],
                }
            )
    return pl.DataFrame(rows)


def _features(name: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "signal_date": SIGNALS,
            "ts_code": ["AAA"] * len(SIGNALS)
            if name.startswith("stock")
            else [None] * len(SIGNALS),
            "feature_value": [0.5] * len(SIGNALS),
        },
        schema_overrides={"ts_code": pl.String},
    )


def _metrics_json(label: str) -> str:
    daily = _daily(label)
    calendar = _calendar()
    weekly = build_weekly_returns(daily, calendar)
    metrics = compute_metrics(
        daily,
        weekly,
        risk_free=0.0,
        cvar_alpha=0.95,
        cvar_window=252,
        audit=_audit(label),
        targets=_targets(),
        actuals=_actuals(),
        trades=_trades(),
        solves=_solves(),
    )
    return json.dumps(
        dataclasses.asdict(metrics),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        default=str,
    )


def _content() -> dict[str, dict[str, object]]:
    """Every declared stage output; ``label`` only reaches the backtest frames."""
    shared: dict[str, dict[str, object]] = {
        "data": {
            "panel.parquet": _panel(),
            "calendar.parquet": _calendar(),
            "universe.parquet": _universe(),
            "labels.parquet": _labels(),
        },
        "features": {
            "stock_features.parquet": _features("stock"),
            "market_features.parquet": _features("market"),
        },
        "regime": {
            "regime_probabilities.parquet": _regime(),
            "regime_diagnostics.parquet": _regime_diagnostics(),
        },
        "alpha": {
            "scores.parquet": _scores(),
            "score_versions.parquet": pl.DataFrame(
                {
                    "fold": ["fold_1"],
                    "model_version": ["m_lambdarank:2023-12"],
                    "model_id": ["m_lambdarank"],
                }
            ),
            "score_groups.parquet": pl.DataFrame(
                {
                    "fold": ["fold_1"],
                    "model_version": ["m_lambdarank:2023-12"],
                    "signal_date": [SIGNALS[0]],
                    "n_rows": [len(_CODES)],
                }
            ),
            "alpha_models.json": json.dumps(
                {"lambdarank": "m_lambdarank", "regression": "m_regression"},
                sort_keys=True,
                indent=2,
            ),
        },
    }
    return shared


# --------------------------------------------------------------------------- #
# Tree
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RunTree:
    root: Path
    specs: dict[str, object]
    ids: list[str]


def _write_run(root: Path, spec, content: dict[str, dict[str, object]]) -> None:
    run_dir = root / spec.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    records: list[StageRecord] = []
    for stage in STAGES:
        key = f"{stage.name}-{spec.run_id[:8]}"
        directory = root / "_stages" / stage.name / key
        directory.mkdir(parents=True, exist_ok=True)
        artifacts: list[ArtifactManifest] = []
        for name in stage.outputs:
            payload = content[stage.name][name]
            path = directory / name
            if isinstance(payload, pl.DataFrame):
                payload.write_parquet(path)
            else:
                path.write_text(str(payload), encoding="utf-8")
            manifest = ArtifactManifest.build(
                path,
                as_of_date=spec.config.folds.final_test_end,
                schema_version=spec.config.project.schema_version,
                config_hash=spec.config_hash,
            )
            if name == "panel.parquet":
                manifest = replace(manifest, source_hash=SOURCE_HASH)
            artifacts.append(manifest)
        records.append(
            StageRecord(
                name=stage.name,
                key=key,
                status="ran",
                config_paths=stage.config_paths,
                inputs=(),
                artifacts=tuple(artifacts),
            )
        )
    run_manifest = RunManifest(
        run_id=spec.run_id,
        label=spec.label,
        kind=spec.kind,
        dimension=spec.dimension,
        config_hash=spec.config_hash,
        strategy_hash=spec.strategy_hash,
        code_hash="ab" * 32,
        source_hash=SOURCE_HASH,
        stages=tuple(records),
        artifacts=tuple(
            artifact for record in records for artifact in record.artifacts
        ),
    )
    (run_dir / "manifest.json").write_text(
        run_manifest.to_json(), encoding="utf-8"
    )


def _build_tree(root: Path) -> RunTree:
    config = load_config(MAIN_CONFIG)
    configs = REPO_ROOT / "configs"
    overlays = [
        *sorted((configs / "ablations").glob("*.yaml")),
        *sorted((configs / "robustness").glob("*.yaml")),
    ]
    matrix = build_experiment_matrix(config, overlays)
    by_label = {spec.label: spec for spec in matrix}
    specs = {label: by_label[label] for label in SELECTED_LABELS}
    shared = _content()
    for spec in specs.values():
        content = {
            stage: dict(outputs) for stage, outputs in shared.items()
        }
        label = spec.label
        content["backtest"] = {
            "daily.parquet": _daily(label),
            "targets.parquet": _targets(),
            "actuals.parquet": _actuals(),
            "trades.parquet": _trades(),
            "solves.parquet": _solves(),
            "cvar_audit.parquet": _audit(label),
        }
        daily = _daily(label)
        content["evaluate"] = {
            "metrics.json": _metrics_json(label),
            "weekly.parquet": build_weekly_returns(daily, _calendar()),
        }
        _write_run(root, spec, content)
    return RunTree(
        root=root,
        specs=specs,
        ids=[specs[label].run_id for label in SELECTED_LABELS],
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> RunTree:
    root = tmp_path_factory.mktemp("runs") / "runs"
    return _build_tree(root)


@pytest.fixture(scope="module")
def built(tree: RunTree, tmp_path_factory):
    output = tmp_path_factory.mktemp("report") / "report"
    manifest = build_report(tree.ids, output, root=tree.root)
    return manifest, output


# --------------------------------------------------------------------------- #
# Required artifacts and provenance
# --------------------------------------------------------------------------- #
def test_report_lists_every_required_artifact_with_provenance(tree, built) -> None:
    manifest, output = built
    assert [entry["id"] for entry in manifest.figures] == sorted(
        plots.REQUIRED_FIGURES
    )
    assert [entry["id"] for entry in manifest.tables] == sorted(
        report_module.REQUIRED_TABLES
    )
    recorded = {run["run_id"] for run in manifest.source_runs}
    core_ids = {tree.specs[label].run_id for label in CORE_STRATEGIES}
    assert core_ids <= recorded
    for section in ("figures", "tables"):
        for entry in getattr(manifest, section):
            path = output / entry["path"]
            assert path.is_file(), entry["path"]
            assert entry["content_hash"] == sha256_file(path)
            assert entry["byte_size"] == path.stat().st_size
            assert entry["source_runs"], entry["id"]
            assert set(entry["source_runs"]) <= recorded
            assert entry["unit"].strip()
    for run in manifest.source_runs:
        for key in (
            "run_id",
            "label",
            "kind",
            "manifest_hash",
            "config_hash",
            "strategy_hash",
            "code_hash",
            "source_hash",
        ):
            assert key in run
        stored = tree.root / run["run_id"] / "manifest.json"
        assert run["manifest_hash"] == sha256_file(stored)
    for disclosure in (
        "final test 2024-01..2026-09 is non-blind; it has been inspected and "
        "was not used to select parameters",
        "gamma/rho are provisional priors, not validation selections",
        "realized CVaR window equals cvar.scenarios, so realized metrics are "
        "not directly comparable across robustness arms",
    ):
        assert disclosure in manifest.disclosures
    assert (output / "report.md").is_file()
    assert not json.loads(
        (output / "report_manifest.json").read_text(encoding="utf-8")
    ).get("created_utc")


def test_tables_cover_samples_units_and_windows(tree, built) -> None:
    _, output = built
    oos = _read_csv(output / "tables" / "main_oos_metrics.csv")
    samples = {row["sample"] for row in oos}
    assert samples == {"final_test", "validation"}
    for row in oos:
        assert row["strategy_id"] == "main"
        assert row["unit"].strip()
        assert row["window_start"] <= row["window_end"]

    folds = _read_csv(output / "tables" / "validation_folds.csv")
    assert [row["role"] for row in folds] == [
        "fold",
        "fold",
        "fold",
        "final_test",
    ]
    assert folds[-1]["validate_start"] == "2024-01-01"
    assert folds[-1]["validate_end"] == "2026-09-30"

    audit = {
        row["item"]: row["value"]
        for row in _read_csv(output / "tables" / "data_audit.csv")
    }
    assert audit["source_sha256"] == SOURCE_HASH
    assert int(audit["panel_rows"]) == len(DAYS) * len(_CODES)

    alpha = _read_csv(output / "tables" / "alpha_metrics.csv")
    assert {row["model_id"] for row in alpha} == {"m_lambdarank", "m_regression"}
    assert all("ndcg_50:ratio" in row["unit"] for row in alpha)

    robustness = _read_csv(output / "tables" / "robustness.csv")
    assert {row["label"] for row in robustness} == {"cost_5bp", "cvar_95_504"}
    assert {row["changed_leaves"] for row in robustness} == {
        "cost.per_side_rate",
        "cvar.scenarios",
    }

    execution = _read_csv(output / "tables" / "execution_diagnostics.csv")
    assert {row["run_id"] for row in execution} == set(tree.ids)
    assert len(execution) == len(SELECTED_LABELS)
    for row in execution:
        assert row["window_start"] <= row["window_end"]
        assert row["cost_bps_per_side"].strip()

    alignment = _read_csv(output / "tables" / "alignment.csv")
    assert {row["comparison_id"] for row in alignment} == {
        "regime_value",
        "alpha_value",
        "hard_vs_soft",
    }


def test_missing_core_run_is_named(tmp_path: Path, tree: RunTree) -> None:
    ids = [
        tree.specs[label].run_id for label in SELECTED_LABELS if label != "soft_cvar"
    ]
    with pytest.raises(ReportError, match="soft_cvar"):
        build_report(ids, tmp_path / "missing", root=tree.root)


def test_unknown_run_id_is_rejected(tmp_path: Path, tree: RunTree) -> None:
    with pytest.raises(ReportError, match="matrix"):
        build_report(["not-a-matrix-run"], tmp_path / "unknown", root=tree.root)


def test_negative_differences_are_not_filtered(built) -> None:
    _, output = built
    ablations = _read_csv(output / "tables" / "core_ablations.csv")
    hard_vs_soft = [
        row
        for row in ablations
        if row["comparison_id"] == "hard_vs_soft"
        and row["metric"] == "annualized_return_net"
    ]
    assert len(hard_vs_soft) == 1
    assert float(hard_vs_soft[0]["difference"]) < -1e-6
    assert hard_vs_soft[0]["hypothesis"].strip()
    # Every primary and secondary metric is present, significant or not.
    metrics = {
        row["metric"]
        for row in ablations
        if row["comparison_id"] == "hard_vs_soft"
    }
    expected = set(report_module.PRIMARY_RISK_METRICS) | set(
        report_module.SECONDARY_RETURN_METRICS
    )
    assert expected <= metrics

    intervals = _read_csv(output / "tables" / "bootstrap_intervals.csv")
    negative = [
        row for row in intervals if float(row["observed"]) < -1e-6
    ]
    assert negative
    assert {row["metric"] for row in intervals} == set(
        report_module.BOOTSTRAP_METRICS
    )


def test_two_builds_are_identical(tmp_path: Path, tree: RunTree) -> None:
    first = build_report(tree.ids, tmp_path / "first", root=tree.root)
    second = build_report(tree.ids, tmp_path / "second", root=tree.root)
    for section in ("figures", "tables"):
        assert [
            (entry["id"], entry["content_hash"])
            for entry in getattr(first, section)
        ] == [
            (entry["id"], entry["content_hash"])
            for entry in getattr(second, section)
        ]
    assert (tmp_path / "first" / "report_manifest.json").read_bytes() == (
        tmp_path / "second" / "report_manifest.json"
    ).read_bytes()


def test_verify_report_and_tampering(tmp_path: Path, built) -> None:
    _, output = built
    copy = tmp_path / "verify"
    shutil.copytree(output, copy)
    result = verify_report(copy)
    assert result.ok, result.failures
    assert result.checked > 0

    table = copy / "tables" / "core_ablations.csv"
    original = table.read_bytes()
    table.write_bytes(original[:-1] + (b"9" if original[-1:] != b"9" else b"8"))
    tampered = verify_report(copy)
    assert not tampered.ok
    assert any("core_ablations" in failure for failure in tampered.failures)

    listing = json.loads((copy / "report_manifest.json").read_text(encoding="utf-8"))
    listing["figures"][0]["content_hash"] = "0" * 64
    (copy / "report_manifest.json").write_text(
        json.dumps(listing, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    assert not verify_report(copy).ok


def test_cli_verify_only_exit_codes(tmp_path: Path, built) -> None:
    _, output = built
    copy = tmp_path / "cli"
    shutil.copytree(output, copy)
    assert cli.main(["--verify-only", "--out", str(copy)]) == 0
    table = copy / "tables" / "alignment.csv"
    original = table.read_bytes()
    table.write_bytes(original[:-1] + (b"9" if original[-1:] != b"9" else b"8"))
    assert cli.main(["--verify-only", "--out", str(copy)]) == 2


# --------------------------------------------------------------------------- #
# Confinement, provenance and aligned windows
# --------------------------------------------------------------------------- #
def _copy_tree(tree: RunTree, target: Path) -> Path:
    shutil.copytree(tree.root, target)
    return target


def _manifest_of(root: Path, run_id: str) -> tuple[Path, dict]:
    path = root / run_id / "manifest.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )


def test_artifact_paths_are_confined(tmp_path: Path, tree: RunTree) -> None:
    """A path read out of a manifest may not leave the repository.

    ``"tmp/../outside.parquet"`` normalises to ``<repo>/outside.parquet`` -- i.e.
    it is still inside the repository and cannot exercise the guard -- so the
    two real escapes are used: a leading ``..`` segment and an absolute path in
    a sibling directory.
    """
    run_id = tree.specs["main"].run_id
    escapes = (
        "../outside.parquet",
        (REPO_ROOT.parent / "outside.parquet").as_posix(),
    )
    for index, escape in enumerate(escapes):
        copy = _copy_tree(tree, tmp_path / f"artifact-escape-{index}")
        manifest_path, data = _manifest_of(copy, run_id)
        data["artifacts"][0]["path"] = escape
        _write_manifest(manifest_path, data)
        with pytest.raises(ReportError, match="inside the repository"):
            report_module.load_run(run_id, root=copy)


def test_report_verifier_rejects_escaping_members(tmp_path: Path, built) -> None:
    _, output = built
    copy = tmp_path / "escape-report"
    shutil.copytree(output, copy)
    listing = json.loads((copy / "report_manifest.json").read_text(encoding="utf-8"))
    listing["figures"][0]["path"] = "../escape.png"
    listing["source_runs"][0]["manifest_path"] = "../escape.json"
    (copy / "report_manifest.json").write_text(
        json.dumps(listing, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    result = verify_report(copy)
    assert not result.ok
    assert any(
        "figure/table path escapes the report directory" in failure
        for failure in result.failures
    ), result.failures
    assert any(
        "source manifest path escapes the repository" in failure
        for failure in result.failures
    ), result.failures


def test_manifest_run_id_must_match(tmp_path: Path, tree: RunTree) -> None:
    run_id = tree.specs["main"].run_id
    copy = _copy_tree(tree, tmp_path / "renamed")
    manifest_path, data = _manifest_of(copy, run_id)
    data["run_id"] = f"{run_id}-copy"
    _write_manifest(manifest_path, data)
    with pytest.raises(ReportError, match="manifest belongs to"):
        report_module.load_run(run_id, root=copy)


def test_load_run_confines_the_run_id(tmp_path: Path, tree: RunTree) -> None:
    """A caller-supplied run id may not resolve outside the run root.

    ``load_run`` joins ``manifest.json`` onto the resolved run directory, so an
    id that climbs out with ``..`` or an absolute id in a sibling directory
    must be rejected before any manifest is read.
    """
    escapes = (
        "../outside",
        (tmp_path / "outside").as_posix(),
    )
    for escape in escapes:
        with pytest.raises(
            ReportError, match="outside the run root|not a repository path"
        ):
            report_module.load_run(escape, root=tree.root)


def test_duplicate_label_is_rejected(tmp_path: Path, tree: RunTree) -> None:
    first = tree.specs["static_cvar"].run_id
    second = tree.specs["soft_cvar"].run_id
    copy = _copy_tree(tree, tmp_path / "duplicate")
    shutil.rmtree(copy / second)
    shutil.copytree(copy / first, copy / second)
    manifest_path, data = _manifest_of(copy, second)
    data["run_id"] = second
    _write_manifest(manifest_path, data)

    with pytest.raises(ReportError) as error:
        build_report([first, second], tmp_path / "duplicate-report", root=copy)
    message = str(error.value)
    assert "duplicate" in message
    assert first in message
    assert second in message


def test_oos_actual_violations_use_execution_dates(built) -> None:
    """The OOS actual layer counts the days the violations were executed on.

    The audit fixture flags only ``SIGNALS[-2:]``. Measured on the signal date
    the ``final_test`` slice would hold four rows and two violations (``0.5``);
    measured on the execution day it holds the executions of the signals dated
    ``2023-12-29`` (executes ``2024-01-01``, entering the window), ``01-05``,
    ``01-12`` and ``01-19`` -- the final signal never executes inside the grid
    -- so one violation out of four rows is ``0.25``.
    """
    _, output = built
    rows = {
        (row["sample"], row["metric"]): row["value"]
        for row in _read_csv(output / "tables" / "main_oos_metrics.csv")
    }
    assert float(
        rows[("final_test", "actual_violation_frequency")]
    ) == pytest.approx(0.25)
    assert float(
        rows[("final_test", "actual_violation_max")]
    ) == pytest.approx(0.003)
    # The compliant signals before the window keep the validation layer at 0.
    assert float(
        rows[("validation", "actual_violation_frequency")]
    ) == pytest.approx(0.0)


def test_alignment_table_reports_the_common_window(built) -> None:
    _, output = built
    alignment = _read_csv(output / "tables" / "alignment.csv")
    windows: dict[str, set[tuple[str, str]]] = {}
    for row in _read_csv(output / "tables" / "core_ablations.csv"):
        windows.setdefault(row["comparison_id"], set()).add(
            (row["window_start"], row["window_end"])
        )
    assert alignment
    for row in alignment:
        start = dt.date.fromisoformat(row["common_start"])
        end = dt.date.fromisoformat(row["common_end"])
        assert start <= end
        assert (row["common_start"], row["common_end"]) in windows[
            row["comparison_id"]
        ]


def test_unmeasured_realized_layer_disclosure_matches_the_records(built) -> None:
    manifest, _ = built
    text = " ".join(manifest.disclosures)
    # The records store 0.0 plus the flag, so the disclosure must not claim null.
    assert "realized_layer_measured=false" in text
    assert "null in the records" not in text


def test_core_ablations_carry_stress_metrics(built) -> None:
    _, output = built
    rows = [
        row
        for row in _read_csv(output / "tables" / "core_ablations.csv")
        if row["comparison_id"] == "hard_vs_soft" and row["metric"] == "stress_cvar"
    ]
    assert len(rows) == 1
    for column in ("treatment_value", "control_value"):
        assert rows[0][column].strip()
        float(rows[0][column])


def test_load_run_skips_main_only_tables(tree: RunTree) -> None:
    run_id = tree.specs["main"].run_id
    full = report_module.load_run(run_id, root=tree.root)
    lean = report_module.load_run(
        run_id, root=tree.root, include_diagnostics=False
    )
    for name in ("scores", "labels", "universe", "regime_diagnostics"):
        assert getattr(lean, name).height == 0, name
        assert getattr(full, name).height > 0, name
    # The unparsed artifacts are still attested, and the parsed ones unchanged.
    assert lean.manifest == full.manifest
    assert lean.daily.height == full.daily.height


def test_cli_reports_comparison_errors(monkeypatch, capsys) -> None:
    def boom(*args, **kwargs):
        raise ValueError("x")

    monkeypatch.setattr(cli, "build_report", boom)
    assert cli.main([]) == 2
    captured = capsys.readouterr()
    assert "ValueError" in captured.err
    assert "x" in captured.err
