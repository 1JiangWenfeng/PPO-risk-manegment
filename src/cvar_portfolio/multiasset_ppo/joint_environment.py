"""Stocks, equal-weight treasury basket, gold and cash in one research account."""

from dataclasses import asdict
import json
import math

import numpy as np

from cvar_portfolio.q5_four_bucket.allocation import freeze_request
from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import execute_order, mark_weights
from .allocation import AllocationError, allocate, weighted_cvar
from .environment import EXECUTION, PortfolioEnv, proposal_from_latent


class JointEnvironment(PortfolioEnv):
    cvar_buffer = 0.
    retain_old_bonds = False
    strict_turnover = False

    def allocation_preference(self, latent):
        return proposal_from_latent(latent)

    def _weights_at(self, quote_day):
        return mark_weights(self.state, self.market.marks(quote_day, self.state.units))

    def _held_categories(self, weights):
        m = self.market
        stock = np.zeros(m.n)
        for c, w in weights.items():
            if c in m.base.stock_positions:
                stock[m.base.stock_positions[c]] = w
        bond = {c: w for c, w in weights.items()
                if c not in m.base.stock_positions and c != m.gold_code}
        gold = weights.get(m.gold_code, 0.)
        return stock, bond, gold, max(0., 1. - math.fsum(weights.values()))

    def _risk(self, day, weights):
        m = self.market
        stock, bond, gold, cash = self._held_categories(weights)
        ids = np.flatnonzero(stock)
        rows, _, proxy = m.scenario_rows(day, ids, list(bond))
        p = m.context(day)[1]
        actual = np.r_[stock[ids], list(bond.values()), gold]
        categories = np.array([stock.sum(), sum(bond.values()), gold, cash])
        return weighted_cvar(-(rows @ actual), p), categories, int(proxy.sum())

    def observation(self):
        day = self.day
        nav, assets = self._weights_at(day-1)
        risk, categories, _ = self._risk(day, assets)
        budget = self.market.context(day)[-1]
        q, ranks = self.market.signal(day)
        stock, _, _, _ = self._held_categories(assets)
        selected = np.flatnonzero(q > 0)
        ordered = selected[np.argsort(-ranks[selected], kind="stable")]
        buckets = [float(stock[ids].sum()) for ids in np.array_split(ordered, 5)]
        # The last completed evaluation row may use this signal day's close.
        previous = self.daily[-2]["maximum_drawdown"] if len(self.daily) > 1 else 0.
        peak = self.daily[-2]["peak_nav"] if len(self.daily) > 1 else 1_000_000.
        dd = max(0., 1-nav/peak)
        account = np.r_[categories, dd, max(dd, previous), risk, risk/(abs(budget)+1e-6),
                        categories-self.last_target, self.unfilled, self.last_relax,
                        buckets, stock[q == 0].sum()]
        result = np.r_[self.exogenous(), account].astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite joint observation")
        return result

    def _target(self, latent):
        m = self.market
        day = self.day
        q, ranks = m.signal(day)
        _, previous = self._weights_at(day-1)
        stock, held, gold, cash = self._held_categories(previous)
        basket = m.basket(day, self.state.units)
        bonds = basket + sorted(set(held)-set(basket))
        ids = np.flatnonzero((q > 0) | (stock > 0))
        rows, reference, proxy = m.scenario_rows(day, ids, bonds)
        p, equity, cap, budget = m.context(day)[1:]
        preference = self.allocation_preference(latent)
        prior = np.r_[stock[ids], [held.get(c, 0.) for c in bonds], gold, cash]
        profile = np.array([1./len(basket) if c in basket else 0. for c in bonds])
        try:
            result = allocate(q[ids], ranks[ids], prior, rows, p, equity, cap,
                              preference, self.controlled, bond_weights=profile,
                              reference_bond=reference, cvar_buffer=self.cvar_buffer,
                              retain_old_bonds=self.retain_old_bonds,
                              allow_turnover_relaxation=not self.strict_turnover)
        except AllocationError as exc:
            raise AllocationError(f"joint signal {m.dates[day]}, decision {self.k+1}: {exc}") from exc
        if abs(budget-result["certificate"]["budget"]) > 1e-10:
            raise ArithmeticError("inconsistent joint CVaR budget")
        codes = [m.stocks[i] for i in ids] + bonds + [m.gold_code]
        raw = np.asarray(result["weights"])
        desired = {c: float(w) for c, w in zip(codes, raw[:-1]) if w > 0}
        order = freeze_request(self.state, desired, m.marks(day-1, codes),
                               int(m.dates[day+1]), float(raw[-1]), EXECUTION)
        return order, result, codes, basket, int(proxy.sum()), preference

    def _cashflows(self, day):
        m = self.market
        events = m.events.get(day, ())
        if not events:
            return self.state, []
        units = dict(self.state.units)
        before = {m.bonds.market.issues[m.bond_columns[c]]: (c, u)
                  for c, u in units.items() if c in m.bond_columns and u > 0}
        flows = []
        for e in sorted(events, key=lambda e: e.kind == "principal"):
            if e.issue not in before:
                continue
            code, quantity = before[e.issue]
            flows.append(dict(issue=e.issue, code=code, units=quantity, amount=e.amount,
                              kind=e.kind, date=str(e.nominal_day), credit=e.amount*quantity,
                              settlement_verified=e.settlement_verified))
            if e.kind == "principal":
                del units[code]
        return AccountState(self.state.date, units,
                            self.state.cash+math.fsum(x["credit"] for x in flows),
                            self.state.previous_nav), flows

    def _write(self, filename, row):
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            with (self.record_dir / filename).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False)+"\n")

    def step(self, latent):
        if self.k >= len(self.signals):
            raise ValueError("episode already terminated")
        m = self.market
        signal = self.day
        prior_nav = self.state.previous_nav
        old_dd = self.mdd
        order, target, target_codes, basket, proxy, preference = self._target(latent)
        certificate = target["certificate"]
        self.last_proposal = preference
        self.last_target = np.asarray(certificate["category_weights"])
        self.last_relax = certificate["turnover_relaxation"]
        last = int(self.signals[self.k+1]) if self.k+1 < len(self.signals) else self.end
        fees = 0.
        max_trade_excess = 0.
        for day in range(signal+1, last+1):
            prior = self.state
            adjusted, flows = self._cashflows(day)
            current_order = order if day == signal+1 else None
            codes = sorted(set(adjusted.units) | (set(order.delta) if current_order else set()))
            marks, at_close, buy, sell = m.trading(day, codes)
            fill = execute_order(adjusted, current_order, marks, buy, sell,
                                 int(m.dates[day]), EXECUTION, execution_prices=at_close)
            check_cash = adjusted.cash + math.fsum(
                (adjusted.units.get(c, 0.)-fill.state.units.get(c, 0.))*at_close[c] for c in codes)
            expected_fee = EXECUTION["cost_per_side"]*math.fsum(
                abs(adjusted.units.get(c, 0.)-fill.state.units.get(c, 0.))*at_close[c] for c in codes)
            if abs(fill.state.cash-(check_cash-expected_fee)) > 1e-6:
                raise ArithmeticError("joint cash and trade audit failed")
            self.state = AccountState(fill.state.date,
                                      {c: u for c, u in fill.state.units.items() if u > 0},
                                      fill.state.cash, fill.state.previous_nav)
            self.day = day
            nav, weights = mark_weights(self.state, marks)
            net = nav/prior.previous_nav-1
            self.peak = max(self.peak, nav)
            self.current_dd = 1-nav/self.peak
            self.mdd = max(self.mdd, self.current_dd)
            risk, categories, used = self._risk(day, weights)
            budget = m.context(day)[-1]
            if current_order:
                post, _, _ = self._risk(signal, weights)
                max_trade_excess = max(0., post-certificate["budget"])
                self.unfilled = sum(abs(r["unfilled_delta"]) > 1e-7 for r in fill.orders)/max(
                    1, len(fill.orders))
            fees += expected_fee
            info = dict(date=int(m.dates[day]), nav=nav, cash=self.state.cash, fee=expected_fee,
                        return_net=net, drawdown=self.current_dd, maximum_drawdown=self.mdd,
                        peak_nav=self.peak, current_cvar=risk, budget=budget,
                        excess=max(0., risk-budget), categories=categories.tolist(),
                        scenario_proxy_cells=used)
            self.daily.append(info)
            self._write("ledger.jsonl", dict(**info, units=self.state.units,
                                             markets=marks, trades=list(fill.orders),
                                             cashflows=flows))
        nav = self.state.previous_nav
        reward = math.log(nav/prior_nav)-.5*(self.mdd-old_dd)
        self.total_fees += fees
        self.k += 1
        done = self.k == len(self.signals)
        decision = dict(signal_date=int(m.dates[signal]), cutoff=int(m.dates[signal-1]),
                        end_date=int(m.dates[self.day]), raw_action=np.asarray(latent).tolist(),
                        proposal=preference.tolist(), target=target, target_codes=target_codes,
                        bond_basket=basket, bond_selection=m.bonds.selection if m.direct_bonds else "etf",
                        scenario_proxy_cells=proxy,
                        execution_excess=max_trade_excess, order=asdict(order),
                        reward=reward, nav=nav, fees=fees)
        self.decisions.append(decision)
        self._write("decisions.jsonl", decision)
        return self.observation(), reward, done, dict(
            signal_date=decision["signal_date"], end_date=decision["end_date"], nav=nav,
            reward=reward, fees=fees, maximum_drawdown=self.mdd, steps=self.k,
            target_cvar=certificate["target_cvar"], budget=certificate["budget"],
            turnover_relaxation=self.last_relax)
