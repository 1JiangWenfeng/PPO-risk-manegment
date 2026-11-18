"""Paired stationary bootstrap over one complete evaluation calendar.

All differences are candidate minus benchmark. Calls must describe one continuous
evaluation interval; invoke separately for development, each year, and final.
Runtime ``expected_dates`` (alias ``market_calendar``) is mandatory and must be
the complete certified interval calendar, not derived from the aligned returns.
The caller supplies that calendar; this module cannot certify its provenance.
Statistical settings may be flat or in ``proposed.statistics_rules.values``.
Using proposal values for synthetic diagnostics does not approve real runs.
"""

from datetime import date, datetime

import numpy as np
import polars as pl

from .metrics import cvar_loss, direction, sharpe
from .config import validate_metric_semantics


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def stationary_indices(n: int, mean_block: float, repeats: int, seed: int) -> np.ndarray:
    """Uniform restart with probability 1/mean_block, otherwise circular step."""
    n = _positive_integer(n, 'n')
    repeats = _positive_integer(repeats, 'repeats')
    if isinstance(mean_block, bool) or not np.isfinite(mean_block) or mean_block < 1:
        raise ValueError('mean_block must be finite and at least one')
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    rng = np.random.default_rng(seed)
    indices = np.empty((repeats, n), dtype=int)
    for b in range(repeats):
        indices[b, 0] = rng.integers(n)
        for t in range(1, n):
            indices[b, t] = (rng.integers(n) if rng.random() < 1 / mean_block
                             else (indices[b, t-1] + 1) % n)
    return indices


def _dates(values):
    if isinstance(values, pl.DataFrame):
        if 'date' not in values.columns:
            raise ValueError('market_calendar needs a date column')
        values = values['date']
    if isinstance(values, pl.Series):
        values = values.to_list()
    try:
        result = []
        for value in values:
            if isinstance(value, str):
                value = date.fromisoformat(value)
            if not isinstance(value, date) or isinstance(value, datetime):
                raise ValueError('calendar values must be dates or ISO date strings')
            result.append(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('invalid evaluation calendar dates') from exc
    if not result or len(set(result)) != len(result) or result != sorted(result):
        raise ValueError('calendar dates must be nonempty, unique and sorted')
    return result


def paired_intervals(aligned: pl.DataFrame, pairs: list[tuple[str, str]], config: dict) -> pl.DataFrame:
    """Long table per pair, block (20 main; 10/40 sensitivity), and metric.

    ``status`` is formal, insufficient_sample, degenerate_sharpe, or
    unreliable_intervals. Short-sample status takes precedence; undefined
    values remain null and ``valid_repeats`` always discloses degeneration.
    ``direction`` uses T11 tolerances and is undefined unless both metric
    rows are formal with calculable intervals. It is a per-pair/per-cost point
    direction, never a significance, cross-cost, or model-promotion decision.
    This reporting API fixes 1000 attempts and a valid-repeat floor of 950;
    runtime settings may tighten that floor, never lower it. The standalone
    stationary_indices utility remains general for numerical diagnostics.
    """
    validate_metric_semantics(config.get('metrics',{}))
    settings = config.get('proposed', {}).get('statistics_rules', {}).get('values', {})
    settings = {**settings, **{k: v for k, v in config.items() if k != 'proposed'}}
    minimum_days = _positive_integer(settings.get('minimum_days', 200), 'minimum_days')
    repeats = _positive_integer(settings.get('bootstrap_repetitions', 1000), 'bootstrap_repetitions')
    minimum_valid = _positive_integer(settings.get('minimum_valid_repetitions', 950), 'minimum_valid_repetitions')
    if repeats != 1000:
        raise ValueError('bootstrap_repetitions must be exactly 1000 for paired reports')
    if minimum_days < 200 or not 950 <= minimum_valid <= repeats:
        raise ValueError('minimum_days must be >=200 and minimum_valid_repetitions within [950, 1000]')
    seed = settings.get('bootstrap_seed', 20240101)
    confidence = settings.get('confidence', .95)
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError('confidence must lie strictly between zero and one')
    if settings.get('bootstrap_block', 20) != 20 or list(settings.get('sensitivity_blocks', [10, 40])) != [10, 40]:
        raise ValueError('report all fixed blocks: main 20 and sensitivity 10/40')
    eps_s = settings.get('sharpe_tolerance', 1e-8)
    eps_c = settings.get('cvar_tolerance', 1e-10)
    direction(None, None, eps_s, eps_c)  # validate even with no calculable Sharpe
    expected = settings.get('expected_dates', settings.get('market_calendar'))
    if expected is None:
        raise ValueError('expected_dates or market_calendar is required')
    expected = _dates(expected)
    calendar = config.get('calendar', {})
    final_start = date.fromisoformat(calendar.get('final_start', '2024-01-01'))
    final_end = date.fromisoformat(calendar.get('final_end', '2026-09-30'))
    if expected[0] < final_start <= expected[-1]:
        raise ValueError('cannot bootstrap across development/final evaluation boundary')
    if expected[-1] > final_end:
        raise ValueError('evaluation calendar extends beyond frozen final_end')
    if 'expected_dates' in settings and 'market_calendar' in settings:
        if _dates(settings['market_calendar']) != expected:
            raise ValueError('conflicting expected_dates and market_calendar')
    if 'date' not in aligned.columns or _dates(aligned['date']) != expected:
        raise ValueError('aligned dates must exactly match complete evaluation calendar')
    columns = [c for c in aligned.columns if c != 'date']
    if not columns or not pairs or len(set(pairs)) != len(pairs):
        raise ValueError('nonempty return columns and unique comparison pairs required')
    values = {}
    for name in columns:
        if not aligned[name].dtype.is_numeric() or aligned[name].null_count():
            raise ValueError(f'{name}: complete finite numeric returns required')
        values[name] = aligned[name].to_numpy().astype(float)
        if not np.isfinite(values[name]).all():
            raise ValueError(f'{name}: complete finite numeric returns required')
    if any(len(pair) != 2 or any(name not in values for name in pair) for pair in pairs):
        raise ValueError('pairs must reference return columns')
    n = len(expected)
    observed = {name: {'sharpe': sharpe(v), 'cvar_loss': cvar_loss(v)} for name, v in values.items()}
    rows = []
    for block in (20, 10, 40):
        indices = stationary_indices(n, block, repeats, seed)
        # Compute each arm once per repeat; same dates for every arm/cost.
        bootstrap = {}
        for name, vector in values.items():
            bootstrap[name] = {
                'sharpe': np.array([np.nan if (s := sharpe(vector[idx])) is None else s for idx in indices]),
                'cvar_loss': np.array([cvar_loss(vector[idx]) for idx in indices]),
            }
        for candidate, benchmark in pairs:
            pair_rows = []
            for metric in ('sharpe', 'cvar_loss'):
                a, b = observed[candidate][metric], observed[benchmark][metric]
                delta = None if a is None or b is None else a - b
                differences = bootstrap[candidate][metric] - bootstrap[benchmark][metric]
                valid = differences[np.isfinite(differences)]
                low, high = (np.quantile(valid, [(1-confidence)/2, (1+confidence)/2]).tolist()
                             if len(valid) and delta is not None else (None, None))
                status = ('insufficient_sample' if n < minimum_days else
                          'degenerate_sharpe' if delta is None else
                          'unreliable_intervals' if len(valid) < minimum_valid else 'formal')
                pair_rows.append(dict(period=settings.get('period', 'evaluation'), candidate=candidate,
                                      benchmark=benchmark, mean_block=float(block),
                                      block_role='main' if block == 20 else 'sensitivity', metric=metric,
                                      observed=delta, ci_low=low, ci_high=high,
                                      valid_repeats=len(valid), degenerate_repeats=repeats-len(valid),
                                      n_days=n, tail_weight=.05*n, status=status))
            label = (direction(pair_rows[0]['observed'], pair_rows[1]['observed'], eps_s, eps_c)
                     if all(row['status'] == 'formal' and row['ci_low'] is not None for row in pair_rows)
                     else 'undefined')
            rows.extend({**row, 'direction': label} for row in pair_rows)
    return pl.DataFrame(rows, schema_overrides={
        'observed': pl.Float64, 'ci_low': pl.Float64, 'ci_high': pl.Float64,
        'mean_block': pl.Float64, 'tail_weight': pl.Float64,
        'valid_repeats': pl.Int64, 'degenerate_repeats': pl.Int64, 'n_days': pl.Int64,
    })
