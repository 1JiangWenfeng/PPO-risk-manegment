"""Replay treasury Q5 with the hash-verified, frozen Top 10 scoring source."""

import argparse
import json
from pathlib import Path

import polars as pl

from .data import FINAL_DAY, load_market
from .ledger import FEE, INITIAL
from .panel import candidate_sessions
from .run import EVALUATION_START, SELECTIONS, _book, _json, _lists, _sha256

INPUT_FILES = ("source.json", "protocol.json", "model-scores.parquet", "metrics.csv")
DELTA_FIELDS = ("sharpe", "cvar_loss", "annualized_return", "annual_volatility",
                "max_drawdown", "cumulative_return", "fees", "turnover",
                "average_holdings", "average_cash_weight", "average_duration")


def replay(source: Path, frozen: Path, output: Path):
    complete = frozen / "complete.json"
    manifest = json.loads(complete.read_text(encoding="utf-8"))
    if manifest["status"] != "completed_research_unverified":
        raise ValueError("frozen sources must come from a complete treasury experiment")
    inputs = {name: _sha256(frozen / name) for name in INPUT_FILES}
    if any(manifest["artifacts"].get(name) != value for name, value in inputs.items()):
        raise ValueError("frozen source verification failed")
    evidence = json.loads((frozen / "source.json").read_text(encoding="utf-8"))
    if _sha256(source) != evidence["sha256"]:
        raise ValueError("treasury ZIP does not match the frozen source")
    protocol = json.loads((frozen / "protocol.json").read_text(encoding="utf-8"))
    expected = dict(side_cost=FEE, initial_cash=INITIAL, rebalance_sessions=5,
                    evaluation_start=str(EVALUATION_START), evaluation_end=str(FINAL_DAY),
                    frozen_oos=True)
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError("frozen and replay execution protocols differ")
    market = load_market(source)
    signals = candidate_sessions(market, EVALUATION_START, FINAL_DAY)
    scores = pl.read_parquet(frozen / "model-scores.parquet").filter(
        pl.col("session").is_in(signals))
    if tuple(sorted(scores["session"].unique())) != signals:
        raise ValueError("frozen scores do not cover every evaluation signal")
    if (scores.select("session", "issue_key").n_unique() != scores.height
            or any(market.dates[i] != day or market.issues[c] != issue or market.codes[c] != code
                   for i, day, c, issue, code in scores.select(
                       "session", "signal_date", "column", "issue_key", "ts_code").iter_rows())):
        raise ValueError("frozen candidates disagree with the issuance or exchange-date axes")

    baseline = pl.read_csv(frozen / "metrics.csv", schema_overrides={"period": pl.String}).filter(
        pl.col("stage") == "evaluation")
    baseline_lookup = {(r["model"], r["period"]): r for r in baseline.iter_rows(named=True)}
    rows = []
    differences = []
    selections = []
    for method in SELECTIONS:
        chosen, records = _lists(scores, method, quintile=True)
        slots = {i: len(picks) for i, picks in chosen.items()}
        selections.extend(records)
        stats = _book(market, signals, chosen, EVALUATION_START, FINAL_DAY,
                      output / method, slots_by_signal=slots)
        for period, values in stats.items():
            base = baseline_lookup[method, period]
            if base["days"] != values["days"]:
                raise ValueError("compared accounts do not cover the same period")
            rows.append(dict(model=method, period=period, **values))
            differences.append(dict(model=method, period=period, **{
                name: values[name] - base[name]
                if values[name] is not None and base[name] is not None else None
                for name in DELTA_FIELDS
            }))
        print(f"completed Q5 {method}", flush=True)
    pl.from_dicts(rows, infer_schema_length=None).write_csv(output / "metrics.csv")
    pl.from_dicts(differences, infer_schema_length=None).write_csv(output / "q5-minus-top10.csv")
    picks = pl.from_dicts(selections)
    picks.write_csv(output / "q5-selection.csv")
    _json(output / "protocol.json", {
        "selection": "ceil(candidate_count / 5)",
        "sizing": "equal_weight_over_selected_issues",
        "frozen_run": str(frozen.resolve()),
        "frozen_manifest_sha256": _sha256(complete),
        "frozen_inputs_sha256": inputs,
        "frozen_execution_protocol": protocol,
        "zip_sha256": evidence["sha256"],
        "model_fits": 0,
        "signals": len(signals),
        "days": manifest["evaluation_days"],
    })
    _json(output / "complete.json", dict(
        status="completed_research_unverified",
        artifacts={p.relative_to(output).as_posix(): _sha256(p)
                   for p in sorted(output.rglob("*")) if p.is_file()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        replay(args.source, args.frozen, args.output)
    except Exception as exc:
        _json(args.output / "failed.json", dict(status="failed", error=type(exc).__name__,
                                               detail=str(exc)))
        raise


if __name__ == "__main__":
    main()
