"""Read the named treasury ZIP tables and construct exchange-date arrays."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

FINAL_DAY = date(2026, 9, 30)
MARKETS = ("SH", "SZ")
TENORS = (1, 2, 3, 5, 7, 10, 20, 30)


@dataclass(frozen=True)
class ContractEvent:
    issue: str
    nominal_day: date
    kind: str
    amount: float
    date_status: str
    settlement_verified: bool


@dataclass(frozen=True)
class Market:
    dates: tuple[date, ...]
    codes: tuple[str, ...]
    issues: tuple[str, ...]
    listed: np.ndarray
    maturity: np.ndarray
    delisted: np.ndarray
    traded: np.ndarray
    marks: np.ndarray
    ytm: np.ndarray
    duration: np.ndarray
    convexity: np.ndarray
    curve_dates: np.ndarray
    curve: np.ndarray
    events: dict[int, tuple[ContractEvent, ...]]
    evidence: dict


def _load(archive, name, columns):
    members = [item for item in archive.infolist() if item.filename.endswith("/" + name)]
    if len(members) != 1:
        raise ValueError(f"{name}: expected a unique archive member")
    item = members[0]
    with archive.open(item) as stream:
        frame = pl.read_csv(stream, columns=list(columns), schema_overrides=columns)
    return frame, {"member": item.filename, "crc32": f"{item.CRC:08x}", "rows": frame.height}


def _terms(frame):
    table = frame.filter(pl.col("market").is_in(MARKETS)).sort("security_code")
    if table.select("security_code").n_unique() != table.height:
        raise ValueError("duplicate exchange code in terms")
    if table.select("security_code", "issue_key").null_count().row(0) != (0, 0):
        raise ValueError("missing exchange security or issue identity")
    return table


def _positions(frame, days, codes):
    obs_days = frame["trade_date"].to_numpy().astype("datetime64[D]")
    obs_codes = frame["security_code"].to_numpy().astype(str)
    day_pos = np.searchsorted(days, obs_days)
    code_pos = np.searchsorted(codes, obs_codes)
    if (np.any(day_pos >= len(days)) or np.any(code_pos >= len(codes))
            or not np.array_equal(days[day_pos], obs_days)
            or not np.array_equal(codes[code_pos], obs_codes)):
        raise ValueError("quote key absent from calendar or security master")
    keys = day_pos * len(codes) + code_pos
    if len(np.unique(keys)) != len(keys):
        raise ValueError("duplicate exchange date/code observation")
    return day_pos, code_pos


def _matrix(frame, column, coords, shape, evidence=None):
    values = frame[column].to_numpy()
    if np.isinf(values).any():
        raise ValueError(f"invalid {column}")
    if evidence is not None:
        bad = np.isfinite(values) & (values <= 0)
        evidence[column] = int(bad.sum())
        if bad.any():
            values = np.where(bad, np.nan, values)
    result = np.full(shape, np.nan)
    result[coords] = values
    return result


def contract_events(frame, dates):
    """Coalesce numerically identical source events before calendar alignment."""
    priority = {"issuer_notice_nominal": 0, "vendor_maturity_date": 1,
                "calculated_nominal_unadjusted": 2}
    unique = {}
    for row in frame.iter_rows(named=True):
        day = row["cashflow_date"]
        issue = row["issue_key"]
        kind = row["cashflow_type"]
        amount = row["amount_cny_per_100_face"]
        state = row["date_status"]
        if (not issue or day is None or kind not in {"interest", "principal"}
                or amount is None or not np.isfinite(amount) or amount <= 0
                or state not in priority or row["settlement_verified"] not in {"True", "False"}):
            raise ValueError(f"invalid cash flow: {issue}/{day}/{kind}")
        event = ContractEvent(issue, day, kind, amount, state,
                              row["settlement_verified"] == "True")
        key = (issue, day, kind)
        old = unique.get(key)
        if old is not None and old.amount != amount:
            raise ValueError(f"conflicting amounts for event {key}")
        if old is None or (not event.settlement_verified, priority[state]) < (
                not old.settlement_verified, priority[old.date_status]):
            unique[key] = event

    by_day = defaultdict(list)
    principal = set()
    for event in sorted(unique.values(), key=lambda r: (r.nominal_day, r.kind, r.issue)):
        if event.kind == "principal":
            if event.issue in principal:
                raise ValueError(f"multiple principal events for {event.issue}")
            principal.add(event.issue)
        index = int(np.searchsorted(dates, np.datetime64(event.nominal_day)))
        if index < len(dates):
            by_day[index].append(event)
    counts = {"raw_rows": frame.height, "unique_events": len(unique),
              "duplicate_rows": frame.height - len(unique),
              "settlement_verified": sum(event.settlement_verified for event in unique.values())}
    return {i: tuple(v) for i, v in by_day.items()}, counts


def _curve(frame):
    curve = frame.filter((pl.col("curve_type") == "到期") &
                         (pl.col("curve_id") == "ChinaBond_Government_Bond_Yield"))
    curve = curve.filter(pl.col("curve_date") <= FINAL_DAY).sort("curve_date", "tenor_years")
    groups = curve.group_by("curve_date", maintain_order=True).agg("tenor_years", "yield_pct")
    if groups.is_empty() or any(tuple(x) != TENORS for x in groups["tenor_years"].to_list()):
        raise ValueError("unexpected government curve nodes")
    values = np.asarray(groups["yield_pct"].to_list(), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("invalid government curve values")
    return groups["curve_date"].to_numpy(), values


def load_market(path: Path) -> Market:
    evidence = {}
    with ZipFile(path) as archive:
        def source(name, columns):
            frame, evidence[name] = _load(archive, name, columns)
            return frame

        terms = _terms(source("国债基本信息.csv", {
            "security_code": pl.String, "market": pl.String, "issue_key": pl.String,
            "listed_date": pl.Date, "maturity_date": pl.Date, "delisted_date": pl.Date,
        }))
        mapping = source("国债跨市场证券映射.csv", {
            "security_code": pl.String, "issue_key": pl.String, "market": pl.String,
        }).filter(pl.col("market").is_in(MARKETS)).sort("security_code")
        if not terms.select("security_code", "issue_key", "market").equals(
                mapping.select("security_code", "issue_key", "market")):
            raise ValueError("inconsistent cross-market identity mapping")

        quotes = source("国债日频行情.csv", {
            "security_code": pl.String, "market": pl.String, "issue_key": pl.String,
            "trade_date": pl.Date, "trade_close_dirty": pl.Float64,
            "valuation_dirty": pl.Float64, "valuation_ytm_pct": pl.Float64,
        }).filter(pl.col("market").is_in(MARKETS) & (pl.col("trade_date") <= FINAL_DAY))
        days = quotes["trade_date"].unique().sort().to_numpy()
        codes = terms["security_code"].to_numpy().astype(str)
        issues = tuple(terms["issue_key"])
        shape = (len(days), len(codes))
        coords = _positions(quotes, days, codes)
        if np.any(np.asarray(issues)[coords[1]] != quotes["issue_key"].to_numpy()):
            raise ValueError("quote issue differs from security master")
        price_exclusions = evidence["nonpositive_price_rows_excluded"] = {}
        traded = _matrix(quotes, "trade_close_dirty", coords, shape, price_exclusions)
        marks = _matrix(quotes, "valuation_dirty", coords, shape, price_exclusions)
        ytm = _matrix(quotes, "valuation_ytm_pct", coords, shape)
        del quotes, coords

        risk = source("国债历史风险.csv", {
            "security_code": pl.String, "market": pl.String, "issue_key": pl.String,
            "trade_date": pl.Date, "modified_duration": pl.Float64, "convexity": pl.Float64,
        }).filter(pl.col("market").is_in(MARKETS) & (pl.col("trade_date") <= FINAL_DAY))
        coords = _positions(risk, days, codes)
        if np.any(np.asarray(issues)[coords[1]] != risk["issue_key"].to_numpy()):
            raise ValueError("risk issue differs from security master")
        duration = _matrix(risk, "modified_duration", coords, shape)
        convexity = _matrix(risk, "convexity", coords, shape)
        del risk, coords

        curve_dates, curve = _curve(source("中债国债收益率曲线_到期与即期.csv", {
            "curve_date": pl.Date, "curve_id": pl.String, "curve_type": pl.String,
            "tenor_years": pl.Int64, "yield_pct": pl.Float64,
        }))
        events, evidence["contract_events"] = contract_events(
            source("国债合同现金流_推算与公告.csv", {
                "cashflow_date": pl.Date, "issue_key": pl.String, "cashflow_type": pl.String,
                "amount_cny_per_100_face": pl.Float64, "date_status": pl.String,
                "settlement_verified": pl.String,
            }), days)
    return Market(tuple(days.tolist()), tuple(codes.tolist()), issues,
                  terms["listed_date"].to_numpy(), terms["maturity_date"].to_numpy(),
                  terms["delisted_date"].to_numpy(), traded, marks, ytm, duration, convexity,
                  curve_dates, curve, events, evidence)
