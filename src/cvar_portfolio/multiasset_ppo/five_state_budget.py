"""Isolated five-state risk experiment with complete lagged account snapshots."""
from collections import deque
from contextlib import contextmanager
import numpy as np

from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import mark_weights
from .allocation import weighted_cvar
from .environment import PortfolioEnv
from .five_state_hmm import PROBABILITIES, preference
from .five_state_ppo import replace_probabilities
from .joint_market import JointMarket
from .joint_environment import JointEnvironment
from .report_baselines import FullQ5Environment, hmm_preference


class FiveStateBudgetMarket(JointMarket):
    def __init__(self, *args, five_states, **kwargs):
        super().__init__(*args, **kwargs)
        aligned = five_states.reindex(self.dates)
        self.five = aligned[list(PROBABILITIES)].to_numpy(float)
        self.fit_cutoff = aligned.fit_cutoff.to_numpy(float)
        # Expanding availability only: future listed codes cannot alter past inputs.
        valid = np.isfinite(self.base.raw['close']) & (self.base.raw['close'] > 0)
        self.known_counts = np.maximum.accumulate(valid, axis=0).sum(axis=1)

    def risk_context(self, day):
        if day not in self._cache:
            categories, _, _, cap, _ = super().risk_context(day)
            cutoff = day-1
            sl = slice(cutoff-252, cutoff+1)
            if not (np.isfinite(self.five[sl]).all() and
                    np.all(self.fit_cutoff[sl] < self.dates[sl])):
                raise ValueError('incomplete or noncausal five-state risk history')
            p = self.base.regime.scenario_weights(self.five, cutoff, 252, .5, 4.)
            h = preference(self.five[cutoff], self.base.states.iloc[cutoff].alert == 'red')
            budget = weighted_cvar(-(h*categories[:, 0]+(1-h)*self.reference_returns(day)), p)
            self._cache[day] = categories, p, h, cap, budget
        return self._cache[day]


class LaggedAccountMixin:
    """Freeze holdings, cash, drawdowns and prior fills together at t-1.

    The live t-close account remains intact for t+1 execution. Frozen order
    deltas may be partly unfilled after intervening cashflows/trades; the
    existing execution engine checks actual quantities and cash again.
    """
    initial_capital = 100_000_000.
    strict_turnover = True
    retain_old_bonds = True

    def reset(self):
        self.k, self.day = 0, int(self.signals[0])
        self.state = AccountState(int(self.market.dates[self.day]), {},
                                  self.initial_capital, self.initial_capital)
        self.peak, self.mdd, self.current_dd = self.initial_capital, 0., 0.
        self.total_fees, self.unfilled, self.last_relax = 0., 0., 0.
        self.last_proposal = self.last_target = np.array([0., 0., 0., 1.])
        self.daily, self.decisions = [], []
        self._snapshots = deque(maxlen=3)
        self._initial_snapshot = self._snapshot(int(self.market.dates[self.day-1]))
        self.reset_count += 1
        return self.observation()

    def _snapshot(self, date):
        return dict(date=date, state=AccountState(date, dict(self.state.units), self.state.cash,
                    self.state.previous_nav), peak=self.peak, mdd=self.mdd, unfilled=self.unfilled,
                    relax=self.last_relax, target=self.last_target.copy())

    def _write(self, filename, row):
        if filename == 'ledger.jsonl':
            self._snapshots.append(self._snapshot(row['date']))
        return super()._write(filename, row)

    def lagged_snapshot(self):
        cutoff = int(self.market.dates[self.day-1])
        choices = [self._initial_snapshot, *self._snapshots]
        valid = [s for s in choices if s['date'] <= cutoff]
        if not valid:
            raise ValueError('missing causal account snapshot')
        chosen = max(valid, key=lambda s:s['date'])
        if self.daily and chosen['date'] != cutoff:
            raise ValueError('account snapshot is not the exact information cutoff')
        return chosen

    def exogenous(self):
        original = PortfolioEnv.exogenous(self).copy()
        original[21] = np.count_nonzero(self.market.signal(self.day)[0])/self.market.known_counts[self.day-1]
        result = replace_probabilities(original, self.market.five[self.day-1])
        self.exogenous_names = self.exogenous_names[:36]+list(PROBABILITIES)+[
            'reference_equity', 'single_cap', 'budget']
        return result

    def observation(self):
        s = self.lagged_snapshot()
        nav, assets = mark_weights(s['state'], self.market.marks(self.day-1, s['state'].units))
        risk, categories, _ = self._risk(self.day, assets)
        budget = self.market.context(self.day)[-1]
        q, ranks = self.market.signal(self.day)
        stock, _, _, _ = self._held_categories(assets)
        selected = np.flatnonzero(q > 0)
        ordered = selected[np.argsort(-ranks[selected], kind='stable')]
        buckets = [float(stock[ids].sum()) for ids in np.array_split(ordered, 5)]
        dd = max(0., 1-nav/s['peak'])
        account = np.r_[categories, dd, max(dd,s['mdd']), risk, risk/(abs(budget)+1e-6),
                        categories-s['target'], s['unfilled'], s['relax'], buckets, stock[q==0].sum()]
        result = np.r_[self.exogenous(), account].astype(np.float32)
        if result.shape != (64,) or not np.isfinite(result).all():
            raise ValueError('invalid five-state lagged observation')
        return result

    @contextmanager
    def _use_lagged_state(self):
        actual = self.state
        snap = self.lagged_snapshot()
        # Order date is the signal date; every numerical input belongs to cutoff.
        s = snap['state']
        self.state = AccountState(int(self.market.dates[self.day]), dict(s.units), s.cash, s.previous_nav)
        try:
            yield snap
        finally:
            self.state = actual

    def _target(self, latent):
        with self._use_lagged_state() as snap:
            result = super()._target(latent)
        cert = result[1]['certificate']
        cert.update(budget_reference_bond='treasury_q5', risk_state_count=5,
                    account_cutoff=snap['date'], market_cutoff=int(self.market.dates[self.day-1]))
        return result


class FiveBudgetPPO(LaggedAccountMixin, JointEnvironment):
    pass


class FiveBudgetHMM(FiveBudgetPPO):
    def allocation_preference(self, latent):
        categories, _, h, _, _ = self.market.context(self.day)
        return hmm_preference(h, categories)


class FiveBudgetFull(LaggedAccountMixin, FullQ5Environment):
    pass
