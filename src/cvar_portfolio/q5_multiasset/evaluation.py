"""Net-return evaluation and predeclared paired circular-block intervals.

No account simulation or producer risk function is used. ``paired_intervals``
requires explicit completion and calendar evidence in each frame's attrs; the
disk report adapter supplies these from persisted statuses/audits/calendar.
"""
import json
import math

import numpy as np
import pandas as pd


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _dates(frame):
    _require('date' in frame and len(frame) > 0, 'nonempty dated ledger required')
    values = np.asarray(frame.date, dtype=float)
    _require(np.isfinite(values).all() and (values == np.floor(values)).all(), 'invalid dates')
    dates = values.astype(np.int64)
    _require(np.all(np.diff(dates) > 0), 'dates must be unique and ascending')
    pd.to_datetime(dates.astype(str), format='%Y%m%d', errors='raise')
    return dates


def summarize_returns(returns: np.ndarray, annualization: int = 252) -> dict:
    """Geometric growth, sample-standard-deviation Sharpe and fractional tail.

    Empirical CVaR averages exactly 5% of the probability mass, including a
    fractional boundary observation. Losses are negatives of actual net returns.
    """
    r = np.asarray(returns, dtype=float)
    _require(r.ndim == 1 and len(r) > 0 and np.isfinite(r).all() and (r > -1).all(),
             'finite one-dimensional returns above -100% required')
    _require(isinstance(annualization, int) and annualization > 0, 'positive annualization required')
    n = len(r)
    scale = float(np.max(np.abs(r)))
    scaled = r/scale if scale else r
    mean = float(scaled.mean()*scale)
    std = float(scaled.std(ddof=1)*scale) if n > 1 else None
    reasons = {}
    if std is None or np.ptp(r) == 0. or std == 0.:
        if std is not None:
            std = 0.
        sharpe = None
        reasons['sharpe'] = 'insufficient_observations' if std is None else 'zero_variance'
    else:
        # Form the ratio in scaled units so a representable variance need not
        # underflow before Sharpe is computed.
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            sharpe = float(scaled.mean() / scaled.std(ddof=1) * np.sqrt(annualization))
        if not np.isfinite(sharpe):
            sharpe = None
            reasons['sharpe'] = 'overflow'
    log_growth = float(np.log1p(r).sum())
    # Very large synthetic growth still produces strict JSON with a reason.
    def growth(log_value, name):
        if log_value > np.log(np.finfo(float).max):
            reasons[name] = 'overflow'
            return None
        return float(np.expm1(log_value))
    log_wealth = np.r_[0., np.cumsum(np.log1p(r))]
    drawdown = np.expm1(log_wealth-np.maximum.accumulate(log_wealth))
    losses = np.sort(-r)[::-1]
    mass = .05 * n
    whole = int(np.floor(mass))
    # Normalize BEFORE summing: two finite 1e308 losses cannot be added first.
    # Scaling also keeps every convex-combination intermediate bounded by one.
    tail_values = losses[:whole + int(mass > whole)]
    tail_scale = float(np.max(np.abs(tail_values)))
    normalized = tail_values/tail_scale if tail_scale else tail_values
    tail = math.fsum(float(v)/mass for v in normalized[:whole])
    if mass > whole:
        tail += float(normalized[whole]) * ((mass-whole)/mass)
    tail = min(1., max(-1., tail))*tail_scale
    annual_vol = None if std is None else std*np.sqrt(annualization) if std <= np.finfo(float).max/np.sqrt(annualization) else None
    if std is not None and annual_vol is None:
        reasons['annualized_volatility'] = 'overflow'
    return dict(days=n, total_return=growth(log_growth, 'total_return'),
                annualized_return=growth(log_growth * annualization / n, 'annualized_return'),
                daily_mean=mean, annualized_volatility=None if annual_vol is None else float(annual_vol),
                sharpe=sharpe, realized_cvar95=tail,
                worst_day_return=float(r.min()),
                max_drawdown=float(drawdown.min()), metric_reasons=reasons)


def target_turnover(targets: list[dict], dates, annualization: int = 252) -> dict:
    """Half L1 of accepted execution-interpreted assets AND explicit cash.

    Use only persisted signal-price actual quantities, including old holdings
    absent from the target. First entry counts; no_next_execution is disclosed
    per signal but excluded from totals. No fee/fill/lock adjustment is applied.
    """
    days = set(map(int, dates))
    _require(bool(days), 'target turnover requires booked dates')
    rows, seen = [], set()
    for target in targets:
        day, state = int(target['signal_date']), target['signal_state']
        _require(day in days and day not in seen and state['date'] == day, 'invalid target signal date')
        seen.add(day)
        units, prices = state['units'], target['signal_prices']
        weights = target['execution_asset_weights']
        _require(all(np.isfinite(u) and u >= 0 for u in units.values()), 'invalid signal holdings')
        codes = sorted(set(weights) | {c for c,u in units.items() if u > 0})
        _require(all(c in prices and np.isfinite(prices[c]) and prices[c] > 0 for c in codes),
                 'missing signal price including old holdings')
        nav = math.fsum([float(state['cash']),
                        *(float(u)*float(prices[c]) for c,u in units.items() if u > 0)])
        _require(np.isfinite(nav) and nav > 0 and np.isfinite(state['cash']) and state['cash'] >= 0,
                 'invalid signal cash/NAV')
        _require(np.isclose(nav,state['nav'],atol=1e-6,rtol=1e-12), 'signal NAV reconstruction differs')
        cash = float(target['semantic_active_cash'])
        _require(all(np.isfinite(w) and w >= 0 for w in weights.values()) and
                 np.isfinite(cash) and 0 <= cash <= 1, 'invalid execution-interpreted target')
        old = {c:float(units.get(c,0.))*prices[c]/nav for c in codes}
        turnover = .5*math.fsum([abs(cash-state['cash']/nav),
            *(abs(weights.get(c,0.)-old[c]) for c in codes)])
        included = target['outcome'] != 'no_next_execution'
        _require(target['outcome'] in ('scheduled','no_trade_needed','no_next_execution') and
                 (target['execution_date'] is None if not included else target['execution_date'] > day),
                 'invalid target execution disposition')
        rows.append(dict(signal_date=day,execution_date=target['execution_date'],included=included,
            outcome=target['outcome'],half_l1=turnover,actual_asset_weights=old,
            target_asset_weights={c:weights.get(c,0.) for c in codes},
            actual_cash_weight=state['cash']/nav,target_cash_weight=cash))
    total = math.fsum(row['half_l1'] for row in rows if row['included'])
    return dict(half_l1_total=total,annualized_half_l1=total*annualization/len(days),
        included_signal_count=sum(row['included'] for row in rows),
        excluded_final_signal_count=sum(not row['included'] for row in rows),
        annualization_observed_days=len(days),signals=rows,
        definition='half L1: execution_asset_weights plus explicit semantic_active_cash versus signal-price actual holdings/cash; all old holdings included; no renormalization; first entry included; no_next_execution excluded from totals but retained; annualized over booked observation days (partial account is diagnostic)')


def _bool_column(series):
    if pd.api.types.is_bool_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        _require(series.isin([0, 1]).all(), 'invalid boolean evidence')
        return series.astype(bool)
    lowered = series.astype(str).str.lower()
    _require(lowered.isin(['true', 'false']).all(), 'invalid boolean evidence')
    return lowered == 'true'


def evaluate(ledger: pd.DataFrame, positions: pd.DataFrame, fills: pd.DataFrame,
             events: pd.DataFrame, cfg: dict) -> dict:
    """Describe a booked period; completion eligibility is a separate decision."""
    dates = _dates(ledger)
    result = summarize_returns(ledger.daily_return.to_numpy(), cfg.get('annualization', 252))
    required = ['nav', 'previous_nav', 'pretrade_nav', 'cash', 'fees']
    _require(all(k in ledger for k in required), 'ledger account fields missing')
    _require(np.isfinite(ledger[required].to_numpy(float)).all(), 'nonfinite account ledger')
    _require((ledger.nav > 0).all() and (ledger.previous_nav > 0).all() and
             (ledger.pretrade_nav > 0).all() and (ledger.fees >= 0).all(), 'invalid account values')
    _require(np.allclose(ledger.nav / ledger.previous_nav - 1, ledger.daily_return, atol=1e-12, rtol=0),
             'net returns differ from NAV')
    _require(len(ledger) < 2 or np.allclose(ledger.previous_nav.iloc[1:], ledger.nav.iloc[:-1],
             atol=1e-7, rtol=1e-12), 'previous NAV continuity')
    result.update(start_date=int(dates[0]), end_date=int(dates[-1]),
                  worst_day_date=int(dates[int(np.argmin(ledger.daily_return.to_numpy()))]),
                  initial_nav=float(ledger.previous_nav.iloc[0]), final_nav=float(ledger.nav.iloc[-1]))
    exposure = pd.DataFrame(0., index=dates, columns=['stock', 'treasury', 'gold', 'cash'])
    exposure['cash'] = ledger.cash.to_numpy() / ledger.nav.to_numpy()
    if len(positions):
        _require(set(positions.date) <= set(dates) and not positions.duplicated(['date', 'code']).any(),
                 'orphan or duplicate position')
        _require(set(positions['class']) <= {'stock', 'treasury', 'gold'}, 'unsupported position class')
        _require(np.isfinite(positions.weight.to_numpy(float)).all() and (positions.weight >= 0).all(),
                 'invalid actual position weights')
        for field in ('units','value'):
            if field in positions:
                _require(np.isfinite(positions[field].to_numpy(float)).all() and (positions[field] >= 0).all(),
                         'invalid actual position '+field)
        if 'value' in positions:
            nav = positions.date.map(ledger.set_index('date').nav)
            _require(np.allclose(positions.value/nav,positions.weight,atol=1e-12,rtol=1e-10),
                     'position values differ from actual weights')
        grouped = positions.groupby(['date', 'class']).weight.sum().unstack(fill_value=0.)
        exposure.loc[grouped.index, grouped.columns] = grouped
    _require(np.isfinite(exposure.to_numpy()).all() and
             (exposure.to_numpy() >= -2e-6).all() and
             np.allclose(exposure.sum(axis=1), 1., atol=2e-6, rtol=0), 'actual exposure must sum to one')
    result['exposure'] = {k:dict(mean=float(v.mean()), minimum=float(v.min()), maximum=float(v.max()),
        p05=float(v.quantile(.05)), median=float(v.median()), p95=float(v.quantile(.95)))
        for k,v in exposure.items()}
    fees = float(ledger.fees.sum())
    daily_notional = pd.Series(0., index=dates)
    if len(fills):
        _require(set(fills.date) <= set(dates), 'orphan fill date')
        _require(np.isfinite(fills[['notional','fee']].to_numpy(float)).all() and
                 (fills.notional >= 0).all() and (fills.fee >= 0).all(), 'invalid fill money')
        _require(np.isclose(fills.fee.sum(), fees, atol=1e-7, rtol=1e-12), 'fill fees differ from ledger')
        daily_notional.update(fills.groupby('date').notional.sum())
    else:
        _require(abs(fees) < 1e-7, 'ledger fees without fills')
    daily_turnover = daily_notional.to_numpy() / ledger.pretrade_nav.to_numpy()
    result['costs'] = dict(fees=fees, fees_over_initial_nav=fees/result['initial_nav'],
        gross_traded_notional=float(daily_notional.sum()), gross_turnover=float(daily_turnover.sum()),
        annualized_gross_turnover=float(daily_turnover.sum()*cfg.get('annualization',252)/len(dates)),
        turnover_definition='sum(abs(filled_delta)*price/pretrade_nav), both sides, first entry included',
        fill_count=len(fills), traded_days=int((daily_notional > 0).sum()))
    event_metrics = dict(trigger_count=0, active_days=0, maximum_duration_days=0,
        resolved_count=0, corrective_order_count=0, current_breach_days=0, frozen_breach_days=0)
    if len(events):
        _require(set(events.date) <= set(dates) and not events.date.duplicated().any(), 'orphan or duplicate event snapshot')
        _require(events.event_id.notna().all(), 'event snapshot missing identity')
        corrections = set()
        for cell in events.corrective_order_ids:
            values = json.loads(cell) if isinstance(cell,str) else cell
            _require(isinstance(values,list), 'corrective IDs must be a JSON array')
            corrections.update(values)
        event_metrics.update(trigger_count=int(events.event_id.nunique()),
            active_days=int(_bool_column(events.active).sum()),
            maximum_duration_days=int(events.duration_days.max()),
            resolved_count=int(events.loc[events.resolved_date.notna(),'event_id'].nunique()) if 'resolved_date' in events else 0,
            corrective_order_count=len(corrections),
            current_breach_days=int((events.current_excess > cfg.get('risk_tolerance',2e-6)).sum()) if 'current_excess' in events else 0,
            frozen_breach_days=int((events.order_excess > cfg.get('risk_tolerance',2e-6)).sum()) if 'order_excess' in events else 0)
    result['events'] = event_metrics
    return result


def interpret_comparison(sharpe: dict, risk: dict) -> str:
    """Delta is a minus b; lower realized tail loss is better."""
    s,c = sharpe.get('estimate'),risk.get('estimate')
    if s is None or c is None or not np.isfinite([s,c]).all():
        return '证据不足'
    if s > 0 and c < 0:
        if sharpe.get('lower') is not None and risk.get('upper') is not None and sharpe['lower'] > 0 and risk['upper'] < 0:
            return '配对区间支持共同改善（非盲描述性证据）'
        return '点估计共同改善，区间未支持显著共同改善'
    if (s > 0 and c > 0) or (s < 0 and c < 0):
        return '收益风险权衡'
    if s < 0 and c > 0:
        return '点估计共同变差'
    return '未见共同改善'


def paired_intervals(a: pd.DataFrame, b: pd.DataFrame, cfg: dict) -> dict:
    """Paired 95% intervals, using one common circular-block draw per replicate.

    attrs: status, execution_completed, risk_coverage_complete, audit_passed,
    expected_dates (full frozen input calendar intersect evaluation bounds),
    evidence_kind. No missing observations or failed prefixes are paired.
    """
    dates = []
    for frame in (a,b):
        d = _dates(frame)
        attrs = frame.attrs
        _require(attrs.get('status') == 'completed' and attrs.get('execution_completed') is True,
                 'account execution must be completed')
        _require(attrs.get('audit_passed') is True and attrs.get('risk_coverage_complete') is True,
                 'complete independent audit and risk coverage required')
        expected = attrs.get('expected_dates')
        _require(expected is not None and np.array_equal(d,np.asarray(expected)), 'full input calendar dates required')
        kind = attrs.get('evidence_kind')
        _require(kind in ('synthetic_engineering','bound_research'), 'explicit evidence kind required')
        start,end = [int(cfg[k].replace('-','')) for k in ('start','end')]
        _require(d[0] >= start and d[-1] <= end, 'dates outside evaluation bounds')
        if kind == 'bound_research':
            _require(d[0] == start and d[-1] == end, 'complete frozen research calendar bounds required')
        dates.append(d)
    _require(a.attrs['evidence_kind'] == b.attrs['evidence_kind'], 'evidence kinds differ')
    _require(np.array_equal(*dates), 'paired dates must match exactly; no inner join')
    n = len(a)
    _require(n >= 2, 'insufficient paired observations')
    settings = cfg.get('bootstrap',{})
    block,repetitions,seed = [settings.get(k,default) for k,default in
        [('block',20),('replicates',1000),('seed',20261121)]]
    _require((block,repetitions,seed) == (20,1000,20261121), 'frozen paired bootstrap protocol changed')
    av,bv = a.daily_return.to_numpy(float),b.daily_return.to_numpy(float)
    annualization = cfg.get('annualization',252)
    sa,sb = summarize_returns(av,annualization),summarize_returns(bv,annualization)
    keys = ('sharpe','realized_cvar95')
    draws = {k:[] for k in keys}
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        starts = rng.integers(0,n,size=(n+block-1)//block)
        idx = ((starts[:,None]+np.arange(block)) % n).ravel()[:n]
        ma,mb = summarize_returns(av[idx],annualization),summarize_returns(bv[idx],annualization)
        for key in keys:
            if ma[key] is not None and mb[key] is not None:
                delta = float(ma[key]-mb[key])
                if np.isfinite(delta):
                    draws[key].append(delta)
    result = dict(days=n,start_date=int(dates[0][0]),end_date=int(dates[0][-1]),
                  block=block,replicates=repetitions,seed=seed,confidence=.95,
                  method='paired circular block percentile; no redraw; per-metric invalid counts',
                  nonblind=True, data_certified=False, promotion_allowed=False)
    for key in keys:
        valid = draws[key]
        # Interpolation itself must not subtract opposite finite extremes.
        quantile_scale = max(map(abs,valid),default=0.)
        lower,upper = (np.quantile(np.asarray(valid)/quantile_scale,[.025,.975])*quantile_scale
                       if quantile_scale else (0.,0.) if valid else (None,None))
        estimate = None if sa[key] is None or sb[key] is None else float(sa[key]-sb[key])
        point_reason = None
        if estimate is None:
            point_reason = 'undefined_input_metric'
        elif not np.isfinite(estimate):
            estimate, point_reason = None, 'nonfinite_difference'
        result[key] = dict(estimate=estimate,lower=None if lower is None else float(lower),
            upper=None if upper is None else float(upper),valid_replicates=len(valid),
            invalid_replicates=repetitions-len(valid),
            estimate_reason=point_reason,
            reason='no_finite_bootstrap_replicates' if not valid else None)
    result['conclusion'] = interpret_comparison(result['sharpe'],result['realized_cvar95'])
    return result
