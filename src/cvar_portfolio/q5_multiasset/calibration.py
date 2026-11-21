"""2023 weekly fixed equal-third ETF budget; no evaluation-period inputs."""
import numpy as np
import pandas as pd

from cvar_portfolio.etf.artifacts import fingerprint
from .contracts import MarketPanel, ResearchError, validate_config
from .market import window_at
from .regime import conditional_probabilities
from .risk import weighted_cvar


CALIBRATION_CODES = ('510300.SH', '511010.SH', '518880.SH')


def calibrate(panel: MarketPanel, states: pd.DataFrame, cfg: dict, reference) -> tuple[float, pd.DataFrame]:
    """Return budget and ALL scheduled 2023 weekly points (explicit date column).

points columns: date, status (warmup/qualified), reason, cvar, scenario_ref,
scenario_count. Only leading insufficient ETF price history is warmup. Any
internal price gap, or absent state after ETF history is sufficient, fails.
    points.attrs['scenarios'] maps each qualified scenario_ref to a JSON-safe
    dict with schema_version/codes/start_dates/end_dates/returns/probabilities;
T10 must persist each window separately and write points without its attrs.
points.attrs['budget_evidence'] holds method, sources and calculation hashes.
Neither returned evidence nor hashing consumes prices/states after 2023.
"""
    cfg = validate_config(cfg)
    start = int(cfg['calibration_start'].replace('-', ''))
    end = int(cfg['calibration_end'].replace('-', ''))
    if not set(CALIBRATION_CODES) <= set(panel.codes):
        raise ResearchError('CALIBRATION_CODES', 'three fixed calibration ETFs required')
    # Copy only the causal prefix; even source-derived value hashes exclude 2024.
    prefix_rows = np.flatnonzero(panel.dates <= end)
    if not len(prefix_rows):
        raise ResearchError('CALIBRATION_HISTORY', 'no calibration history')
    ds = panel.dates[prefix_rows]
    cols = [panel.codes.index(c) for c in CALIBRATION_CODES]
    prices = panel.prices[np.ix_(prefix_rows, cols)]
    firsts = []
    for column in prices.T:
        valid = np.isfinite(column) & (column > 0)
        if not valid.any():
            raise ResearchError('CALIBRATION_HISTORY', 'missing calibration ETF history')
        first = int(valid.argmax())
        if not valid[first:].all():
            raise ResearchError('CALIBRATION_HISTORY', 'internal calibration price gap; cannot skip missing history')
        firsts.append(first)
    schedule = pd.DataFrame({'date': ds[ds >= start]})
    if schedule.empty:
        raise ResearchError('CALIBRATION_HISTORY', 'no scheduled 2023 dates')
    parsed = pd.to_datetime(schedule.date.astype(str), format='%Y%m%d')
    iso = parsed.dt.isocalendar()
    schedule = schedule.groupby([iso.year, iso.week], sort=False).tail(1)
    records, scenarios = [], {}
    values = []
    earliest = max(firsts) + 252
    for date in schedule.date:
        day = int(np.searchsorted(panel.dates, date))
        if day < earliest:
            records.append(dict(date=int(date), status='warmup', reason='insufficient_leading_etf_history',
                                cvar=np.nan, scenario_ref='', scenario_count=0))
            continue
        p = conditional_probabilities(reference, states, panel.dates, day)
        window = window_at(panel, day, CALIBRATION_CODES, p)
        value = weighted_cvar(-window.returns.mean(axis=1), p, cfg['alpha'])
        scenario_ref = f'calibration/scenarios/{int(date)}.npz'
        scenarios[scenario_ref] = {
            'schema_version': '1.0', 'date': int(date), 'codes': list(window.codes),
            'start_dates': window.start_dates.tolist(), 'end_dates': window.end_dates.tolist(),
            'returns': window.returns.tolist(), 'probabilities': window.probabilities.tolist(),
        }
        values.append(value)
        records.append(dict(date=int(date), status='qualified', reason='complete_252_intervals',
                            cvar=value, scenario_ref=scenario_ref, scenario_count=252))
    if not values:
        raise ResearchError('CALIBRATION_HISTORY', 'no qualified calibration points')
    budget = float(np.quantile(values, .5, method='linear'))
    if not np.isfinite(budget) or budget <= 0:
        raise ResearchError('CALIBRATION_BUDGET', 'fixed calibration budget must be finite and positive')
    points = pd.DataFrame(records)
    scenario_identity = list(scenarios.values())
    points.attrs['budget_evidence'] = {
        'schema_version': '1.0', 'date_start': start, 'date_end': end,
        'codes': list(CALIBRATION_CODES), 'weights': [1 / 3] * 3,
        'statistic': 'median', 'quantile_method': 'linear', 'multiplier': 1.,
        'budget': budget, 'qualified_points': len(values), 'scheduled_points': len(points),
        'alpha': .95, 'risk_window': 252,
        'source_sha256': {k: cfg['sources'][k]['sha256'] for k in
                          ('stocks', 'etf_prices', 'etf_calendar', 'q5_manifest', 'q5_strategy')},
        'scenario_sha256': fingerprint(scenario_identity),
        'points_sha256': fingerprint([{k: None if pd.isna(v) else v for k, v in row.items()}
                                      for row in records]),
    }
    points.attrs['scenarios'] = scenarios
    return budget, points
