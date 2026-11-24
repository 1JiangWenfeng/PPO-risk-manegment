"""Run annual development and a frozen treasury Top 10 evaluation."""

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from ..etf.metrics import daily_net_returns, summarize_returns
from ..etf.models import fit_ranker, predict_model, save_model
from ..etf.preprocessing import fit_processor, transform
from ..etf.ranking import mean_rank_ic
from ..etf.splits import annual_schedule, split_samples
from .data import FINAL_DAY, load_market
from .ledger import FEE, INITIAL, run_account, verify_book
from .panel import (ENTRY, EXIT, FEATURES, MIN_TRADE_DAYS, TOP, WINDOW,
                    attach_labels, build_features, candidate_sessions)

OBJECTIVES = ("huber", "mse", "lambdarank")
SCORE_FEATURES = FEATURES + tuple(f"missing_{name}" for name in FEATURES)
DEVELOPMENT_START = date(2021, 1, 1)
EVALUATION_START = date(2024, 1, 2)
BASELINE = "liquidity"
SELECTIONS = (*OBJECTIVES, BASELINE)


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=str) + "\n", encoding="utf-8")


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fit_and_score(panel, signals, dates, output):
    score_parts = []
    audits = []
    for version in annual_schedule(dates):
        year = version["version_year"]
        cutoff = version["cutoff"]
        status = f"{cutoff}T23:59:59+08:00"
        split = split_samples(panel, version, status, {})
        fit, early = (split[key].sort("signal_date", "ts_code") for key in ("fit", "earlystop"))
        processor = fit_processor(fit, FEATURES, ())
        folder = output / "models" / str(year)
        folder.mkdir(parents=True)
        _json(folder / "preprocessing.json", processor)
        fit.select("signal_date", "ts_code", "exit_date").write_parquet(folder / "fit_keys.parquet")
        early.select("signal_date", "ts_code", "exit_date").write_parquet(
            folder / "earlystop_keys.parquet")
        train = transform(fit, processor)
        valid = transform(early, processor)
        assessment_start = max(DEVELOPMENT_START, version["score_start"])
        if version["kind"] == "final_frozen":
            assessment_start = EVALUATION_START
        date_indices = [i for i in signals if assessment_start <= dates[i + 1] <= version["score_end"]]
        if not date_indices or min(dates[i] for i in date_indices) < cutoff:
            raise ValueError("training boundary overlaps an evaluation decision")
        score_pool = panel.filter(pl.col("session").is_in(date_indices))
        features = transform(score_pool, processor).select(SCORE_FEATURES).to_numpy()
        score = score_pool.select("signal_date", "ts_code", "issue_key", "session", "column",
                                  "trade_days_20", "sessions_since_trade")
        audit = dict(version, first_signal=dates[min(date_indices)],
                     latest_fit_exit=fit["exit_date"].max(),
                     latest_earlystop_exit=early["exit_date"].max(),
                     split=split["diagnostics"].row(0, named=True), models={})
        for objective in OBJECTIVES:
            model = fit_ranker(train, valid, SCORE_FEATURES, objective, {},
                               required_dimensions=len(SCORE_FEATURES))
            pred = predict_model(model, features)
            if not np.isfinite(pred).all():
                raise ValueError(f"{objective} generated nonfinite scores")
            score = score.with_columns(pl.Series(objective, pred))
            save_model(model, folder / f"{objective}.txt")
            audit["models"][objective] = model.etf_metadata
            print(f"trained {year} {objective} trees={model.best_iteration}", flush=True)
        score_parts.append(score.with_columns(pl.lit(year).alias("version_year")))
        audits.append(audit)
        _json(output / "training.json", audits)
    return pl.concat(score_parts).sort("session", "ts_code")


def _lists(scores, method, *, quintile=False):
    groups = {}
    records = []
    for (i,), day in scores.group_by("session", maintain_order=True):
        if method == BASELINE:
            ranked = day.sort(["trade_days_20", "sessions_since_trade", "ts_code"],
                              descending=[True, False, False])
            score_column = "trade_days_20"
        else:
            ranked = day.sort([method, "ts_code"], descending=[True, False])
            score_column = method
        slots = (day.height + 4) // 5 if quintile else TOP
        chosen = ranked.head(slots)
        groups[i] = tuple(chosen["column"])
        for rank, row in enumerate(chosen.iter_rows(named=True), start=1):
            records.append(dict(model=method, signal_date=row["signal_date"],
                                rank=rank, issue_key=row["issue_key"], code=row["ts_code"],
                                model_score=row[score_column], version_year=row["version_year"],
                                candidates=day.height))
    return groups, records


def _metrics(nav, order_rows, start, end):
    rows = [row for row in nav if start <= row["date"] <= end]
    if len(rows) < 2:
        raise ValueError("insufficient valuation dates")
    orders = [row for row in order_rows if start <= row["date"] <= end]
    rets = np.asarray([r["daily_net_return"] for r in rows])
    metrics = summarize_returns(rets, INITIAL)
    turnover_base = np.array([r["nav"] for r in rows]) / (1 + rets)
    return dict(metrics, days=len(rows), end_nav=rows[-1]["nav"],
                cumulative_return=float(np.expm1(np.log1p(rets).sum())),
                annual_volatility=float(np.std(rets, ddof=1) * np.sqrt(252)),
                fees=sum(row["fees"] for row in rows),
                turnover=float(np.sum(np.asarray([r["gross"] for r in rows]) / turnover_base)),
                requested_orders=len(orders),
                filled_orders=sum(r["filled_units"] > 0 for r in orders),
                missing_trade_quotes=sum(r["status"] == "no_trade_quote" for r in orders),
                average_holdings=float(np.mean([r["positions"] for r in rows])),
                average_cash_weight=float(np.mean([r["cash"] / r["nav"] for r in rows])),
                average_duration=float(np.mean([r["duration"] for r in rows])),
                stale_position_days=sum(r["stale_positions"] for r in rows),
                overdue_position_days=sum(r["overdue_positions"] for r in rows),
                targets_missing_mark=sum(r["targets_missing_mark"] or 0 for r in rows))


def _validate_saved_metric(path, expected):
    values = pl.read_csv(path)["nav"].to_list()
    returns = [after / before - 1 for before, after in zip([INITIAL, *values[:-1]], values)]
    n = len(returns)
    mean = math.fsum(returns) / n
    std = math.sqrt(math.fsum((r - mean) ** 2 for r in returns) / (n - 1))
    sharpe = math.sqrt(252) * mean / std if std else None
    tail = sorted((-r for r in returns), reverse=True)
    k = n / 20
    cvar = math.fsum(loss * min(1, k - i) for i, loss in enumerate(tail) if i < k) / k
    if ((sharpe is None) != (expected["sharpe"] is None)
            or sharpe is not None and abs(sharpe - expected["sharpe"]) > 1e-11
            or abs(cvar - expected["cvar_loss"]) > 1e-11):
        raise ArithmeticError("persisted Sharpe or CVaR did not reproduce")


def _book(market, signals, selection, start, end, folder, *, slots_by_signal=None):
    nav, orders, flows, positions = run_account(market, selection, signals, start, end,
                                                slots_by_signal=slots_by_signal)
    audit = verify_book(nav, orders, flows, positions)
    daily = daily_net_returns(INITIAL, np.asarray([r["nav"] for r in nav]))
    for row, ret in zip(nav, daily):
        row["daily_net_return"] = ret.item()
    by_period = {"full": _metrics(nav, orders, start, end)}
    for year in sorted({r["date"].year for r in nav}):
        by_period[str(year)] = _metrics(nav, orders, date(year, 1, 1), date(year, 12, 31))
    folder.mkdir(parents=True)
    for name, rows in (("nav", nav), ("orders", orders), ("cashflows", flows), ("positions", positions)):
        pl.from_dicts(rows, infer_schema_length=None).write_csv(folder / f"{name}.csv")
    _validate_saved_metric(folder / "nav.csv", by_period["full"])
    _json(folder / "reconciliation.json", dict(audit, persisted_sharpe_cvar_verified=True))
    return by_period


def run(source: Path, output: Path):
    market = load_market(source)
    _json(output / "source.json", dict(source=str(source.resolve()),
                                      sha256=_sha256(source), tables=market.evidence))
    features = build_features(market)
    panel = attach_labels(market, features)
    panel.write_parquet(output / "candidate-panel.parquet")
    coverage = (panel.with_columns(pl.col("signal_date").dt.year().alias("year"))
                .group_by("year", "label_status").len().sort("year", "label_status"))
    coverage.write_csv(output / "label-coverage.csv")
    print(f"candidate rows={panel.height}, label rows={int(panel['label_valid'].sum())}", flush=True)
    development = candidate_sessions(market, DEVELOPMENT_START, date(2023, 12, 31))
    evaluation = candidate_sessions(market, EVALUATION_START, FINAL_DAY)
    scores = _fit_and_score(panel, development + evaluation, market.dates, output)
    scores.write_parquet(output / "model-scores.parquet")
    model_labels = scores.join(panel.select("session", "column", "return_5d"),
                               on=["session", "column"], validate="1:1").drop_nulls("return_5d")
    ic_rows = []
    for (year,), rows in model_labels.group_by("version_year", maintain_order=True):
        for method in OBJECTIVES:
            ic, diag = mean_rank_ic(rows[method].to_numpy(), rows["return_5d"].to_numpy(),
                                    rows["signal_date"].to_numpy())
            ic_rows.append(dict(version_year=year, model=method, rank_ic=ic, diagnostics=diag))
    _json(output / "realized_rank_ic.json", ic_rows)
    comparisons = []
    selections = []
    for method in SELECTIONS:
        selection, rows = _lists(scores, method)
        selections.extend(rows)
        for name, signals, start, end in (
                ("development", development, DEVELOPMENT_START, date(2023, 12, 31)),
                ("evaluation", evaluation, EVALUATION_START, FINAL_DAY)):
            results = _book(market, signals, selection, start, end, output / name / method)
            comparisons.extend(dict(stage=name, model=method, period=period, **stats)
                               for period, stats in results.items())
        print(f"completed accounts {method}", flush=True)
    pl.from_dicts(selections).write_csv(output / "top10.csv")
    pl.from_dicts(comparisons, infer_schema_length=None).write_csv(output / "metrics.csv")
    _json(output / "protocol.json", dict(models=OBJECTIVES, top=TOP, window=WINDOW,
                                        minimum_trade_observations=MIN_TRADE_DAYS,
                                        entry_offset=ENTRY, exit_offset=EXIT,
                                        side_cost=FEE, initial_cash=INITIAL, rebalance_sessions=5,
                                        evaluation_start=EVALUATION_START, evaluation_end=FINAL_DAY,
                                        frozen_oos=True, historical_nonblind=True, gold=False, ppo=False))
    artifacts = {p.relative_to(output).as_posix(): _sha256(p)
                 for p in sorted(output.rglob("*")) if p.is_file()}
    _json(output / "complete.json", dict(status="completed_research_unverified",
                                        evaluation_days=sum(EVALUATION_START <= d <= FINAL_DAY
                                                            for d in market.dates),
                                        evaluation_signals=len(evaluation), fits=12,
                                        artifacts=artifacts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args.source, args.output)
    except Exception as exc:
        _json(args.output / "failed.json", dict(status="failed", error=type(exc).__name__,
                                               detail=str(exc)))
        raise


if __name__ == "__main__":
    main()
