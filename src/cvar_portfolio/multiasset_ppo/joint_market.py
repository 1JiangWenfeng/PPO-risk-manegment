"""Point-in-time quote and scenario views for the joint PPO research accounts."""

import csv
from dataclasses import dataclass, field
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import polars as pl

from cvar_portfolio.etf.models import load_model, predict_model
from cvar_portfolio.etf.preprocessing import transform
from cvar_portfolio.treasury_top10.data import TENORS, load_market
from cvar_portfolio.treasury_top10.panel import FEATURES, TOP
from .data import digest

LOOKBACK = 252
BOND_ETF = "511010.SH"
GOLD_ETF = "518880.SH"
GOLD_SPOT = "Au99.99"


def _market_dates(market):
    return np.asarray([d.year*10000+d.month*100+d.day for d in market.dates])


def read_gold(path, dates):
    with ZipFile(path) as archive:
        picks = [m for m in archive.namelist()
                 if m.endswith("/Au9999_SGE_Daily_20160101_20261120.csv")]
        if len(picks) != 1:
            raise ValueError("expected a single Au99.99 gold input")
        with TextIOWrapper(archive.open(picks[0]), encoding="utf-8-sig") as stream:
            rows = {}
            for item in csv.DictReader(stream):
                day = int(item["trade_date"].replace("-", ""))
                if item["contract_code"] != GOLD_SPOT or day in rows:
                    raise ValueError("unexpected gold identity or duplicate date")
                rows[day] = (float(item["close"]), float(item["volume"]))
    result = np.asarray([rows[int(d)] for d in dates], float)
    if not np.isfinite(result).all() or np.any(result[:, 0] <= 0) or np.any(result[:, 1] < 0):
        raise ValueError("invalid gold price or volume")
    return result[:, 0], result[:, 1] > 0


def _select_bonds(group, selection):
    if selection not in ("top10", "q5"):
        raise ValueError(f"unknown bond selection: {selection}")
    if not group.height or group["issue_key"].n_unique() != group.height:
        raise ValueError("bond candidates must be nonempty and unique by issue")
    if not np.isfinite(group["score"].to_numpy()).all():
        raise ValueError("nonfinite bond ranking score")
    count = TOP if selection == "top10" else (group.height+4)//5
    top = group.sort(["score", "ts_code"], descending=[True, False]).head(count)
    if top.height != count:
        raise ValueError("treasury basket incomplete")
    return top


def _forward_bonds(frozen, dates, selection="top10", evidence=None):
    frozen = Path(frozen)
    manifest = json.loads((frozen / "complete.json").read_text(encoding="utf-8"))
    names = ["training.json", "candidate-panel.parquet", "source.json"]
    for year in range(2020, 2024):
        prefix = f"models/{year}/"
        names.extend(prefix + n for n in ("preprocessing.json", "lambdarank.txt",
                                           "lambdarank.txt.metadata.json"))
    if (manifest["status"] != "completed_research_unverified" or
            any(digest(frozen / p) != manifest["artifacts"][p] for p in names)):
        raise ValueError("treasury model lineage failed verification")
    features = pl.read_parquet(frozen / "candidate-panel.parquet").select(
        "session", "column", "ts_code", "issue_key", *FEATURES)
    sources = json.loads((frozen / "training.json").read_text(encoding="utf-8"))
    bounds = [int(e["cutoff"].replace("-", "")) for e in sources]
    result = {}
    for source, lo, hi in zip(sources, bounds, bounds[1:] + [99999999]):
        year = source["version_year"]
        if int(source["latest_earlystop_exit"].replace("-", "")) >= lo:
            raise ValueError("treasury model includes an immature label")
        signals = np.flatnonzero((dates >= lo) & (dates < hi))
        signals = signals[signals > 0]
        folder = frozen / "models" / str(year)
        model = load_model(folder / "lambdarank.txt")
        process = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
        pool = features.filter(pl.col("session").is_in(signals-1))
        ordered = process["__meta__"]["feature_names"]
        columns = ordered + [f"missing_{f}" for f in ordered]
        prediction = predict_model(model, transform(pool, process).select(columns).to_numpy())
        scores = pool.with_columns(pl.Series("score", prediction))
        for (i,), group in scores.group_by("session"):
            top = _select_bonds(group, selection)
            result[i+1] = tuple(top["column"])
            if evidence is not None:
                evidence[i+1] = dict(signal_date=int(dates[i+1]), cutoff=int(dates[i]),
                    model_year=year, model_cutoff=lo, candidate_count=group.height,
                    selected_count=top.height, selection=selection,
                    codes=top["ts_code"].to_list(), issues=top["issue_key"].to_list())
    return result


def fill_bond_scenarios(observed, curve, elapsed_years, tenors, duration, remaining):
    """Use known duration to replay historical yield moves for missing observations."""
    good = np.isfinite(observed)
    if good.all():
        return observed.copy(), ~good
    if (not np.isfinite(duration).all() or np.any(duration < 0)
            or not np.isfinite(curve).all()):
        raise ValueError("missing duration or curve in risk projection")
    yields = np.array([np.interp(remaining, tenors, row) for row in curve])/100.
    proxy = -np.diff(yields, axis=0)*duration + yields[:-1]*elapsed_years[:, None]
    return np.where(good, observed, proxy), ~good


@dataclass(frozen=True)
class BondHistory:
    market: object
    picks: dict
    observed_return: np.ndarray
    curve: np.ndarray
    selection: str = "top10"
    selection_evidence: dict = field(default_factory=dict)

    @classmethod
    def read(cls, source, frozen, dates, selection="top10"):
        market = load_market(source)
        if not np.array_equal(dates, _market_dates(market)):
            raise ValueError("joint stock and bond dates differ")
        evidence = json.loads((Path(frozen) / "source.json").read_text(encoding="utf-8"))
        if digest(source) != evidence["sha256"]:
            raise ValueError("bond source differs from Top 10 training")
        evidence = {}
        picks = _forward_bonds(frozen, dates, selection, evidence)
        observed = market.marks[1:].copy()
        issue_to_codes = {}
        for j, issue in enumerate(market.issues):
            issue_to_codes.setdefault(issue, []).append(j)
        for i, events in market.events.items():
            if i == 0:
                continue
            for event in events:
                columns = issue_to_codes.get(event.issue, ())
                if event.kind == "interest":
                    observed[i-1, columns] += event.amount
                else:
                    observed[i-1, columns] = np.nan
        observed /= market.marks[:-1]
        observed -= 1
        idx = np.searchsorted(market.curve_dates, np.asarray(market.dates, "datetime64[D]"),
                              side="right")-1
        aligned = np.full((len(idx), len(TENORS)), np.nan)
        aligned[idx >= 0] = market.curve[idx[idx >= 0]]
        return cls(market, picks, observed, aligned, selection, evidence)

    def scenarios(self, cutoff, cols):
        lo = cutoff-LOOKBACK
        source = self.market
        durations = []
        for j in cols:
            history = source.duration[:cutoff+1, j]
            available = np.flatnonzero(np.isfinite(history) & (history >= 0))
            if not len(available):
                raise ValueError(f"no pre-decision duration for {source.codes[j]}")
            durations.append(history[available[-1]])
        end = np.datetime64(source.dates[cutoff])
        remaining = np.maximum(0., (source.maturity[cols]-end).astype(float)/365.25)
        elapsed = np.diff(np.asarray(source.dates[lo:cutoff+1], "datetime64[D]")).astype(float)
        return fill_bond_scenarios(self.observed_return[lo:cutoff, cols],
                                   self.curve[lo:cutoff+1], elapsed/365.25,
                                   TENORS, np.asarray(durations), remaining)


class JointMarket:
    def __init__(self, base, bonds, spot, *, direct_bonds, spot_gold,
                 risk_reference="etf"):
        if risk_reference not in ("etf", "treasury_q5"):
            raise ValueError("unknown risk reference")
        if risk_reference == "treasury_q5" and (not direct_bonds or bonds.selection != "q5"):
            raise ValueError("treasury_q5 reference requires direct Q5 bonds")
        self.base = base
        self.bonds = bonds
        self.spot = spot
        self.direct_bonds = direct_bonds
        self.spot_gold = spot_gold
        self.risk_reference = risk_reference
        self.gold_code = GOLD_SPOT if spot_gold else GOLD_ETF
        self.category_names = ("Q5", f"treasury_{bonds.selection}" if direct_bonds else "511010",
                               self.gold_code)
        self.dates = base.dates
        self.stocks = base.stocks
        self.n = base.n
        self.bond_columns = {c: i for i, c in enumerate(bonds.market.codes)} if direct_bonds else {}
        self.events = bonds.market.events if direct_bonds else {}
        self.probs = np.vstack((np.full(3, np.nan), base.probs[:-1]))
        self._cache = {}
        self._peers = {}
        self._reference = {}

    def reference_returns(self, day):
        """Canonical fresh basket, independent of held codes and unsold old bonds."""
        if day not in self._reference:
            cutoff = day-1
            if self.risk_reference == "treasury_q5":
                selected = list(self.bonds.picks[day])
                if not selected:
                    raise ValueError("empty Q5 risk reference")
                rows, _ = self.bonds.scenarios(cutoff, selected)
                reference = rows.mean(axis=1)
            else:
                prices = self.base.etf[cutoff-LOOKBACK:cutoff+1, 0]
                reference = prices[1:]/prices[:-1]-1
            if reference.shape != (LOOKBACK,) or not np.isfinite(reference).all():
                raise ValueError("invalid reference scenarios")
            self._reference[day] = reference
        return self._reference[day]

    def ready(self, day):
        return (day > 0 and self.base.ready(day-1)
                and (not self.direct_bonds or day in self.bonds.picks))

    def signal(self, day):
        return self.base.signal(day-1)

    def observation_amount(self, day, selected):
        return self.base.raw["amt"][day-1, selected]

    def basket(self, day, units):
        if not self.direct_bonds:
            return [BOND_ETF]
        market = self.bonds.market
        held = {market.issues[self.bond_columns[c]]: c for c, u in units.items()
                if c in self.bond_columns and u > 0}
        return [held.get(market.issues[j], market.codes[j]) for j in self.bonds.picks[day]]

    def scenario_rows(self, day, stocks, bonds):
        cutoff = day-1
        lo = cutoff-LOOKBACK
        raw = self.base.forward[lo:cutoff]
        if cutoff not in self._peers:
            q, _ = self.signal(day)
            eligible = raw[:, q > 0]
            valid = np.isfinite(eligible)
            counts = valid.sum(axis=1)
            if not counts.all():
                raise ValueError("missing historical peers for stock scenario")
            self._peers[cutoff] = np.where(valid, eligible, 0.).sum(axis=1, dtype=float)/counts
        observed = raw[:, stocks]
        stock = np.where(np.isfinite(observed), observed, self._peers[cutoff][:, None])
        reference = self.reference_returns(day)
        prices = (self.spot[0][lo:cutoff+1] if self.spot_gold
                  else self.base.etf[lo:cutoff+1, 1])
        gold = prices[1:]/prices[:-1]-1
        if self.direct_bonds and bonds:
            cols = [self.bond_columns[c] for c in bonds]
            bond, proxy = self.bonds.scenarios(cutoff, cols)
        elif bonds:
            bond = reference[:, None]
            proxy = np.zeros(bond.shape, bool)
        else:
            bond = proxy = np.empty((LOOKBACK, 0))
        return np.column_stack((stock, bond, gold)), reference, proxy

    def risk_context(self, day):
        if day not in self._cache:
            q, _ = self.signal(day)
            ids = np.flatnonzero(q > 0)
            basket = self.basket(day, {})
            returns, reference, _ = self.scenario_rows(day, ids, basket)
            state = self.base.states.iloc[day-1]
            probabilities = self.base.probabilities(day-1)
            stock = returns[:, :len(ids)] @ q[ids]
            bond = returns[:, len(ids):-1].mean(axis=1)
            from .allocation import weighted_cvar
            equity = float(state.hybrid_stock)
            risk = weighted_cvar(-(equity*stock+(1-equity)*reference), probabilities)
            self._cache[day] = (np.column_stack((stock, bond, returns[:, -1])),
                                probabilities, equity, float(state.single_cap), risk)
        return self._cache[day]

    def context(self, day):
        return self.risk_context(day)

    def scenarios(self, day, ids):
        basket = self.basket(day, {})
        rows, _, _ = self.scenario_rows(day, ids, basket)
        return np.column_stack((rows[:, :len(ids)], rows[:, len(ids):-1].mean(axis=1),
                                rows[:, -1]))

    def marks(self, day, codes):
        stocks_and_etf = [c for c in codes if c not in self.bond_columns and c != GOLD_SPOT]
        result = self.base.quotes(day, stocks_and_etf)
        if GOLD_SPOT in codes:
            result[GOLD_SPOT] = float(self.spot[0][day])
        for c in codes:
            if c in self.bond_columns:
                history = self.bonds.market.marks[:day+1, self.bond_columns[c]]
                previous = np.flatnonzero(np.isfinite(history))
                if not len(previous):
                    raise ValueError(f"no permitted bond mark for {c}")
                result[c] = float(history[previous[-1]])
        return result

    def trading(self, day, codes):
        marks = self.marks(day, codes)
        at_close = dict(marks)
        familiar = [c for c in codes if c not in self.bond_columns and c != GOLD_SPOT]
        buy, sell = self.base.flags(day, familiar)
        for c in codes:
            if c == GOLD_SPOT:
                buy[c] = sell[c] = bool(self.spot[1][day])
            elif c in self.bond_columns:
                market = self.bonds.market
                j = self.bond_columns[c]
                d = np.datetime64(market.dates[day])
                price = market.traded[day, j]
                active = market.listed[j] <= d < market.maturity[j]
                active = active and (np.isnat(market.delisted[j]) or d < market.delisted[j])
                buy[c] = sell[c] = bool(active and np.isfinite(price))
                if buy[c]:
                    at_close[c] = float(price)
        return marks, at_close, buy, sell
