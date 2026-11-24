"""Causal candidate snapshots and separately timed execution-price labels."""

from collections import Counter
from datetime import date

import numpy as np
import polars as pl

from .data import Market, TENORS

FEATURES = ("ytm_pct", "curve_spread_pct", "modified_duration", "convexity",
            "valuation_momentum_20", "valuation_volatility_20", "trade_days_20",
            "sessions_since_trade")
WINDOW = 20
MIN_TRADE_DAYS = 5
ENTRY = 1
EXIT = 6
TOP = 10


def _representatives(market, columns, count, recent):
    ranked = sorted(columns, key=lambda c: (-count[c], -recent[c], market.codes[c]))
    seen = set()
    for c in ranked:
        issue = market.issues[c]
        if issue not in seen:
            seen.add(issue)
            yield c


def _valuation_features(market, i, columns):
    if i < WINDOW + 1:
        return np.full((2, len(columns)), np.nan)
    prices = market.marks[i - WINDOW - 1:i, columns]
    returns = prices[1:] / prices[:-1] - 1
    valid = np.isfinite(returns)
    count = valid.sum(axis=0)
    mean = np.nansum(returns, axis=0) / np.maximum(count, 1)
    squares = np.nansum((returns - mean) ** 2, axis=0)
    volatility = np.sqrt(squares / np.maximum(count - 1, 1))
    volatility[count < 2] = np.nan
    return prices[-1] / prices[0] - 1, volatility


def build_features(market: Market) -> pl.DataFrame:
    rows = []
    days = np.asarray(market.dates, dtype="datetime64[D]")
    n = len(market.codes)
    count = np.zeros(n, dtype=int)
    recent = np.full(n, -1, dtype=int)
    observed = np.isfinite(market.traded)
    matrices = (market.ytm, market.duration, market.convexity)
    previous = np.full((len(matrices), n), -1, dtype=int)
    for i, day in enumerate(days):
        count += observed[i]
        recent[observed[i]] = i
        if i >= WINDOW:
            count -= observed[i - WINDOW]
        if i:
            for j, matrix in enumerate(matrices):
                previous[j, np.isfinite(matrix[i - 1])] = i - 1
        if i < WINDOW - 1:
            continue
        eligible = ((market.listed <= day) & (market.maturity > day)
                    & (np.isnat(market.delisted) | (market.delisted > day))
                    & (count >= MIN_TRADE_DAYS))
        columns = list(_representatives(market, np.flatnonzero(eligible), count, recent))
        if not columns:
            continue
        previous_rows = previous[:, columns]
        lagged = np.array([
            np.where(idx >= 0, matrix[np.maximum(idx, 0), columns], np.nan)
            for matrix, idx in zip(matrices, previous_rows)
        ])
        curve_index = int(np.searchsorted(market.curve_dates, day, side="left")) - 1
        spread = np.full(len(columns), np.nan)
        if curve_index >= 0:
            terms = (market.maturity[columns] - day).astype(int) / 365.25
            spread = lagged[0] - np.interp(
                terms, TENORS, market.curve[curve_index], left=np.nan, right=np.nan)
        momentum, volatility = _valuation_features(market, i, columns)
        for j, c in enumerate(columns):
            ytm_day, duration_day, convexity_day = (
                market.dates[k] if k >= 0 else None for k in previous_rows[:, j])
            rows.append((market.dates[i], market.codes[c], market.issues[c], i, int(c),
                         lagged[0, j], spread[j], lagged[1, j], lagged[2, j],
                         momentum[j], volatility[j], int(count[c]), int(i - recent[c]),
                         ytm_day, duration_day, convexity_day,
                         market.curve_dates[curve_index].item() if curve_index >= 0 else None,
                         market.dates[i - 1] if i else None))
    schema = {
        "signal_date": pl.Date, "ts_code": pl.String, "issue_key": pl.String,
        "session": pl.Int32, "column": pl.Int32,
        **{name: pl.Float64 for name in FEATURES},
        "ytm_source_date": pl.Date, "duration_source_date": pl.Date,
        "convexity_source_date": pl.Date, "curve_source_date": pl.Date,
        "valuation_window_end": pl.Date,
    }
    return pl.DataFrame(rows, schema=schema, orient="row").sort("signal_date", "ts_code")


def attach_labels(market: Market, panel: pl.DataFrame) -> pl.DataFrame:
    """Leave an unexecutable or unsettled 5-day price label missing."""
    rows = []
    for (i,), snapshot in panel.group_by("session", maintain_order=True):
        entry, exit_ = i + ENTRY, i + EXIT
        coupons = Counter()
        redemption = set()
        for j in range(entry + 1, min(exit_ + 1, len(market.dates))):
            for event in market.events.get(j, ()):
                if event.kind == "principal":
                    redemption.add(event.issue)
                else:
                    coupons[event.issue] += event.amount

        for c, issue in snapshot.select("column", "issue_key").iter_rows():
            exit_date = market.dates[exit_] if exit_ < len(market.dates) else None
            label = None
            reason = "right_censored"
            if exit_date is not None:
                buy, sell = market.traded[entry, c], market.traded[exit_, c]
                maturity = market.maturity[c]
                delisted = market.delisted[c]
                if (issue in redemption or maturity <= np.datetime64(exit_date)
                        or (not np.isnat(delisted) and delisted <= np.datetime64(exit_date))):
                    reason = "maturity_or_delisting"
                elif not np.isfinite(buy):
                    reason = "missing_entry_quote"
                elif not np.isfinite(sell):
                    reason = "missing_exit_quote"
                else:
                    label = (sell + coupons[issue]) / buy - 1
                    reason = "valid"
            stamp = f"{exit_date}T23:59:59+08:00" if label is not None else None
            rows.append((i, c, exit_date, stamp, label is not None, label, reason))
    labels = pl.DataFrame(rows, schema={
        "session": pl.Int32, "column": pl.Int32, "exit_date": pl.Date,
        "available_at": pl.String, "label_valid": pl.Boolean,
        "return_5d": pl.Float64, "label_status": pl.String,
    }, orient="row")
    return panel.join(labels, on=["session", "column"], validate="1:1", maintain_order="left")


def candidate_sessions(market: Market, start: date, end: date) -> tuple[int, ...]:
    """Fixed five-session order schedule, anchored to the first evaluation session."""
    positions = tuple(i for i, day in enumerate(market.dates) if start <= day <= end)
    return tuple(i - 1 for i in positions[::5] if i > 0)
