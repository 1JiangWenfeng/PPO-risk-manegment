"""Lagged treasury factors; original candidates, labels and learners are unchanged."""
from zipfile import ZipFile
import numpy as np
import polars as pl
from .data import TENORS
from .panel import FEATURES

GROUPS = {
    'deviation': ('trade_value_gap', 'gap_mean_5', 'gap_mean_20', 'gap_change_5', 'gap_change_20'),
    'rates': ('ytm_change_5_bp', 'ytm_change_20_bp', 'spread_change_5_bp', 'spread_change_20_bp',
              'curve_change_5_bp', 'curve_change_20_bp', 'duration_curve_5', 'duration_curve_20'),
    'multihorizon': ('valuation_momentum_5', 'valuation_volatility_5',
                     'valuation_momentum_60', 'valuation_volatility_60'),
    'carry': ('remaining_years', 'coupon_carry_5', 'rolldown_5'),
}
EXTRA = tuple(x for names in GROUPS.values() for x in names)
ARMS = {'baseline': FEATURES, **{k: FEATURES + v for k, v in GROUPS.items()}, 'combined': FEATURES + EXTRA}


def coupon_rates(source, codes):
    # Fixed contractual rates, never inferred from future realized cash-flow events.
    with ZipFile(source) as z:
        members = [n for n in z.namelist() if n.endswith('/国债基本信息.csv')]
        if len(members) != 1:
            raise ValueError('ambiguous terms source')
        with z.open(members[0]) as f:
            table = pl.read_csv(f, columns=['security_code', 'interest_type', 'coupon_rate_pct'],
                               schema_overrides={'security_code': pl.String, 'interest_type': pl.String,
                                                 'coupon_rate_pct': pl.Float64})
    rows = {r['security_code']: r for r in table.iter_rows(named=True)}
    values = []
    for code in codes:
        row = rows[code]; rate = row['coupon_rate_pct']
        values.append(rate if row['interest_type'] == '固定利率' and rate is not None
                      and np.isfinite(rate) and rate >= 0 else np.nan)
    return np.asarray(values, float)


def _curve(market, index, terms):
    if index < 0:
        return np.full(len(terms), np.nan)
    day = np.datetime64(market.dates[index])
    k = int(np.searchsorted(market.curve_dates, day, side='right')) - 1
    if k < 0 or (day - market.curve_dates[k]).astype(int) > 7:
        return np.full(len(terms), np.nan)
    return np.interp(terms, TENORS, market.curve[k], left=np.nan, right=np.nan)


def _gap(market, index, columns):
    if index < 0:
        return np.full(len(columns), np.nan)
    # Exact same-date pairing; no stale-price forward fill.
    return market.traded[index, columns] / market.marks[index, columns] - 1


def snapshot(market, signal_index, columns, coupons):
    columns = np.asarray(columns, int)
    j = signal_index - 1
    if j < 0:
        return {x: np.full(len(columns), np.nan) for x in EXTRA}
    terms = (market.maturity[columns] - np.datetime64(market.dates[j])).astype(int) / 365.25
    gap = _gap(market, j, columns)
    result = {'trade_value_gap': gap, 'remaining_years': terms}
    current_curve = _curve(market, j, terms)
    for k in (5, 20):
        window = market.traded[max(0, j-k+1):j+1, columns] / market.marks[max(0, j-k+1):j+1, columns] - 1
        count = np.isfinite(window).sum(axis=0)
        mean = np.nansum(window, axis=0) / np.maximum(count, 1)
        mean[count < (2 if k == 5 else 5)] = np.nan
        result[f'gap_mean_{k}'] = mean
        result[f'gap_change_{k}'] = gap - _gap(market, j-k, columns)
        old_ytm = market.ytm[j-k, columns] if j >= k else np.full(len(columns), np.nan)
        old_terms = ((market.maturity[columns] - np.datetime64(market.dates[j-k])).astype(int) / 365.25
                     if j >= k else terms)
        old_curve = _curve(market, j-k, old_terms)
        fixed_term_old_curve = _curve(market, j-k, terms)
        dy = market.ytm[j, columns] - old_ytm
        dc = current_curve - fixed_term_old_curve
        result[f'ytm_change_{k}_bp'] = dy * 100
        result[f'spread_change_{k}_bp'] = (dy - (current_curve - old_curve)) * 100
        result[f'curve_change_{k}_bp'] = dc * 100
        result[f'duration_curve_{k}'] = -market.duration[j, columns] * dc / 100
    for k in (5, 60):
        prices = market.marks[max(0, j-k):j+1, columns]
        rets = prices[1:] / prices[:-1] - 1
        count = np.isfinite(rets).sum(axis=0)
        mean = np.nansum(rets, axis=0) / np.maximum(count, 1)
        vol = np.sqrt(np.nansum((rets-mean)**2, axis=0) / np.maximum(count-1, 1))
        vol[count < (3 if k == 5 else 40)] = np.nan
        result[f'valuation_volatility_{k}'] = vol
        result[f'valuation_momentum_{k}'] = (prices[-1] / prices[0] - 1 if j >= k
                                            else np.full(len(columns), np.nan))
    horizon = np.minimum(5/252, np.maximum(terms, 0))
    result['coupon_carry_5'] = coupons[columns] / market.marks[j, columns] * horizon
    result['rolldown_5'] = -market.duration[j, columns] * (_curve(market, j, terms-horizon)-current_curve) / 100
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in result.items()}


def extend_panel(market, panel, coupons):
    parts = []
    for (i,), rows in panel.group_by('session', maintain_order=True):
        values = snapshot(market, i, rows['column'].to_numpy(), coupons)
        parts.append(rows.hstack([pl.Series(k, values[k]) for k in EXTRA]))
    return pl.concat(parts).sort('signal_date', 'ts_code')
