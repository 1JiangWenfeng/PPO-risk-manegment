"""Causal scenario windows and independent-account, frozen-score policies."""
from bisect import bisect_right
from datetime import date
from decimal import Decimal, ROUND_DOWN
import numpy as np
import polars as pl
from .account import simulate_rotation
from .allocation import choose_proxies, capped_inverse_vol
from .risk_overlay import buffered_groups, volatility_budget, project_cvar, tail_loss


class PriceHistory:
    def __init__(self, prices, dates):
        self.dates = sorted(d for d in dates if d <= date(2023,12,31))
        self.codes = sorted(prices['ts_code'].unique().to_list())
        self.code_index = {c:i for i,c in enumerate(self.codes)}
        self.day_index = {d:i for i,d in enumerate(self.dates)}
        P = np.full((len(self.dates),len(self.codes)), np.nan)
        for r in prices.iter_rows(named=True):
            if r['trade_date'] in self.day_index:
                P[self.day_index[r['trade_date']],self.code_index[r['ts_code']]] = r['unit_price']
        self.returns = np.full_like(P, np.nan)
        self.returns[1:] = P[1:]/P[:-1]-1
        self.returns[~np.isfinite(self.returns)] = np.nan

    def window(self, codes, day, length):
        end = bisect_right(self.dates, day)
        if not set(codes) <= self.code_index.keys():
            raise ValueError('unknown scenario asset')
        return self.returns[max(0,end-length):end, [self.code_index[c] for c in codes]]

    def joint(self, codes, day, length, minimum):
        raw = self.window(codes,day,length)
        valid = np.isfinite(raw).all(axis=1)
        if valid.sum() < minimum:
            raise ValueError(f'insufficient_joint_scenarios: {day} {valid.sum()}/{minimum}')
        end = bisect_right(self.dates,day)
        dates = self.dates[max(0,end-length):end]
        return raw[valid], [d for d,v in zip(dates,valid) if v]


def calibrate_budgets(history, industry_returns, schedule, training_schedule, treasury, cfg):
    """Point-in-time reference chain; all annual calibration endpoints < fit date."""
    series = (industry_returns.filter(pl.col('valid') & pl.col('daily_return').is_finite())
              .group_by('date').agg(pl.col('daily_return').mean()))
    lookup = dict(zip(series['date'],series['daily_return']))
    bond = history.returns[:,history.code_index[treasury]]
    reference = np.array([cfg['reference_equity']*lookup.get(d,np.nan)
                          +(1-cfg['reference_equity'])*bond[i] for i,d in enumerate(history.dates)])
    budgets, evidence = {}, []
    for year in [2021,2022,2023]:
        cutoff = schedule.filter(pl.col('execute_date').dt.year()==year)['signal_date'].min()
        points = []
        for day in training_schedule['signal_date'].to_list():
            if not date(2017,1,1) <= day < cutoff:
                continue
            end = bisect_right(history.dates,day)
            r = reference[max(0,end-cfg['risk_window']):end]
            r = r[np.isfinite(r)]
            if len(r) < cfg['min_joint_scenarios']:
                continue
            value = tail_loss(-r,cfg['alpha']); points.append(value)
            evidence.append(dict(year=year,fit_as_of=cutoff,signal_date=day,
                                 reference_cvar=value,scenarios=len(r)))
        if not points or np.median(points) <= 0:
            raise ValueError('invalid training-only risk budget')
        budgets[year] = float(np.median(points))
    return budgets,evidence


def decimal_weights(weights):
    # Cash is implicit. Round down, never borrow because of floating point noise.
    values = {c:Decimal(str(max(0.,float(w)))).quantize(Decimal('1e-15'),rounding=ROUND_DOWN)
              for c,w in weights.items() if c != '__cash__'}
    total = sum(values.values(),Decimal(0))
    if total > 1:
        if total-1 > Decimal('1e-12'):
            raise ValueError('target exceeds capital')
        largest = max(values,key=values.get); values[largest] -= total-1
    return values


class OnlineTargets(dict):
    """On each first access, replay only the past with the unchanged ledger.

    Prefix replay is deliberately bounded at the signal close, with already
    saved earlier targets. It never receives current/future signals or quotes.
    """
    def __init__(self, arm, cfg, scores, eligible, history, treasury, budgets,
                 days, schedule, market, initial, cost, step, next_date, account_id):
        super().__init__()
        self.arm,self.cfg,self.history,self.treasury,self.budgets = arm,cfg,history,treasury,budgets
        self.scores = {k[0]:v for k,v in scores.partition_by('date',as_dict=True).items()}
        self.proxies = {d:choose_proxies(eligible,d) for d in schedule['signal_date'].to_list()}
        self.days,self.schedule,self.market = days,schedule,market
        self.initial,self.cost,self.step,self.next_date,self.account_id = initial,cost,step,next_date,account_id
        self.execution = dict(zip(schedule['signal_date'],schedule['execute_date']))
        self.decisions,self.risks,self.states = [],{},{}

    def __contains__(self, day):
        return day in self.execution

    def __missing__(self, day):
        if day not in self.execution:
            raise KeyError(day)
        past = [d for d in self.days if d <= day]
        positions = []
        if past:
            prefix = simulate_rotation(past,self.schedule.filter(pl.col('signal_date')<day),
                {d:q for d,q in self.market.items() if d<=day},dict(self),self.initial,
                self.cost,self.step,self.next_date,account_id=self.account_id)
            if prefix['failure']:
                raise ValueError('prefix_failed: '+str(prefix['failure']))
            ledger = prefix['ledger'][-1]; nav = float(ledger['nav'])
            positions = [p for p in prefix['positions'] if p['date']==day]
            current = {p['ts_code']:float(p['value'])/nav for p in positions}
            current['__cash__'] = float(ledger['cash'])/nav
            self.states[day] = dict(nav=ledger['nav'],weights=current)
        else:
            current = {'__cash__':1.}; nav = float(self.initial)
            self.states[day] = dict(nav=str(self.initial),weights=current)
        target,detail = self.decide(day,current,positions,nav)
        self[day] = decimal_weights(target)
        self.decisions.append(dict(signal_date=day,execute_date=self.execution[day],
                                   arm=self.arm,**detail))
        return dict.__getitem__(self,day)

    def decide(self, day, current, positions, nav):
        cfg = self.cfg; proxy = {r['group_id']:r for r in self.proxies[day].to_dicts()}
        rows = self.scores[day].filter(pl.col('valid') & (pl.col('return60')>0)
            & pl.col('score').is_finite()).sort(['score','group_id'],descending=[True,False]).to_dicts()
        ranked = [r['group_id'] for r in rows if r['group_id'] in proxy]
        held = {p['group_id'] for p in positions if p['asset_type']=='equity'
                and float(p['value'])/nav > 1e-8}
        selected = buffered_groups(ranked,held,cfg['top_k'],cfg['retain_rank'])
        vols = {proxy[g]['ts_code']:proxy[g]['vol60'] for g in selected}
        equity = len(selected)/cfg['top_k']
        weights = capped_inverse_vol(vols,equity,cfg['group_cap']) if selected else {}
        sigma,vol_status = None,'not_enabled'
        if self.arm in ('B2','B3') and equity:
            codes = list(weights); relative = np.array([weights[c]/equity for c in codes])
            raw = self.history.window(codes,day,cfg['vol_window'])
            reduced,sigma = volatility_budget(equity,relative,raw,cfg['annual_vol_target'])
            weights = {c:w*reduced/equity for c,w in weights.items()}; equity = reduced
            vol_status = 'ok' if sigma is not None else 'incomplete_60_day_window_defensive'
        weights[self.treasury] = max(0.,1-sum(weights.values()))
        detail = dict(selected_groups=selected,held_groups=sorted(held),equity_cap=equity,
                      basket_vol=sigma,vol_status=vol_status)
        if self.arm != 'B3':
            return weights,detail
        codes = sorted(set(weights) | {c for c in current if c!='__cash__'})
        R,dates = self.history.joint(codes,day,cfg['risk_window'],cfg['min_joint_scenarios'])
        codes += ['__cash__']; R = np.column_stack([R,np.zeros(len(R))])
        target = np.array([weights.get(c,0.) for c in codes])
        actual = np.array([current.get(c,0.) for c in codes])
        lo,hi = np.zeros(len(codes)),np.ones(len(codes))
        group_map = {p['ts_code']:p['group_id'] for p in positions if p['asset_type']=='equity'}
        group_map.update({proxy[g]['ts_code']:g for g in selected})
        groups = {}
        for i,c in enumerate(codes):
            if c in group_map: groups.setdefault(group_map[c],[]).append(i)
            if c not in weights and c!='__cash__': hi[i] = actual[i]
            if c!='__cash__':
                quote = self.market.get(day,{}).get(c,{})
                if not (quote.get('observed') and quote.get('valid') and quote.get('tradable')):
                    lo[i] = hi[i] = actual[i]
        for p in positions:
            i = codes.index(p['ts_code'])
            lo[i] = max(lo[i],max(0.,float(p['units'])-float(p['sellable']))*float(p['price'])/nav)
        eq = [int(c in group_map) for c in codes]
        budget = self.budgets[self.execution[day].year]
        w,diagnostic = project_cvar(R,target,actual,lo,hi,eq,equity,groups,budget,
                                    cfg['alpha'],cfg['turnover_penalty'],cfg['tolerance'])
        result = dict(zip(codes,w))
        # Recheck the exact persisted, rounded weights plus implicit cash.
        stored = decimal_weights(result); serialized = np.array([float(stored.get(c,0)) for c in codes])
        serialized[-1] = 1-sum(serialized[:-1])
        if tail_loss(-R@serialized,cfg['alpha']) > budget+cfg['tolerance']:
            raise ValueError('serialized_target_risk_violation')
        self.risks[day] = dict(codes=codes,returns=R,dates=dates,budget=budget,
                              target=serialized,actual=actual,lower=lo,upper=hi,
                              equity_mask=eq,equity_cap=equity,groups=groups)
        detail.update(diagnostic)
        return result,detail
