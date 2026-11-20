"""Signal-date common candidates and label-free cross-sectional trend ranks."""
import numpy as np
import polars as pl
from scipy.stats import rankdata

from .allocation import choose_proxies, _validate
from .signals import SCORE_SCHEMA


RAW_FIELDS = ('order_raw', 'gap_raw', 'direction_raw')
RANK_FIELDS = ('order_rank', 'gap_rank', 'direction_rank')


def rank_components(raw_day: pl.DataFrame) -> pl.DataFrame:
    """Average ranks in [-.5,.5]; an empty or singleton cross-section is safe."""
    x = raw_day.select(RAW_FIELDS).to_numpy().astype(float)
    n = len(x)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite_rank_input')
    z = (np.column_stack([rankdata(x[:, j], method='average') for j in range(3)])
         if n else np.empty((0, 3)))
    z = (z - 1) / (n - 1) - .5 if n > 1 else np.zeros((n, 3))
    return raw_day.with_columns(
        [pl.Series(k, z[:, i]) for i, k in enumerate(RANK_FIELDS)]
        + [pl.Series('score', z.mean(axis=1))])


def build_trend_scores(raw, base_scores, eligible, schedule, reference_scores):
    """Replace only score validity; reference contributes valid keys, never values.

    Detail retains every signal-day group seen in base/raw/reference/proxies,
    including explicit exclusions. Positive momentum is applied by allocation.
    """
    _validate(base_scores, SCORE_SCHEMA, ['date', 'group_id'])
    _validate(reference_scores, {'date': pl.Date, 'group_id': pl.String, 'valid': pl.Boolean},
              ['date', 'group_id'])
    _validate(schedule, {'signal_date': pl.Date, 'execute_date': pl.Date}, ['signal_date'])
    if schedule['execute_date'].null_count() or schedule.filter(pl.col('execute_date') <= pl.col('signal_date')).height:
        raise ValueError('execution must follow signal date')
    if any(raw.schema.get(k) != v for k, v in
           {'date': pl.Date, 'group_id': pl.String, 'valid': pl.Boolean,
            **{f: pl.Float64 for f in RAW_FIELDS}}.items()):
        raise ValueError('candidate_drift: invalid raw schema')
    if any(raw[k].null_count() for k in ('date', 'group_id')) or raw.select('date', 'group_id').is_duplicated().any():
        raise ValueError('candidate_drift: invalid or duplicate raw key')
    output, detail, audits = [], [], []
    for signal in schedule.sort('signal_date').to_dicts():
        day = signal['signal_date']
        base = {r['group_id']: r for r in base_scores.filter(pl.col('date') == day).to_dicts()}
        features = {r['group_id']: r for r in raw.filter(pl.col('date') == day).to_dicts()}
        proxies = {r['group_id']: r for r in choose_proxies(eligible, day).to_dicts()}
        reference = set(reference_scores.filter((pl.col('date') == day) & pl.col('valid'))['group_id'])
        expected = {g for g, r in base.items() if r['valid'] is True} & proxies.keys()
        if expected != reference:
            raise ValueError(f'candidate_drift: reference keys at {day}; missing={sorted(expected-reference)}, extra={sorted(reference-expected)}')
        for group in sorted(expected):
            row = features.get(group)
            if row is None or row['valid'] is not True or any(
                    row[f] is None or not np.isfinite(row[f]) for f in RAW_FIELDS):
                raise ValueError(f'candidate_drift: missing/invalid raw at {day}/{group}')
        cross = raw.filter((pl.col('date') == day) & pl.col('group_id').is_in(sorted(expected))).sort('group_id')
        ranked = {r['group_id']: r for r in rank_components(cross).to_dicts()}
        for group, row in sorted(base.items()):
            included = group in expected
            reason = ('valid' if included else 'no_eligible_proxy' if group not in proxies else 'base_invalid')
            output.append(dict(row, score=ranked[group]['score'] if included else None,
                               valid=included, reason=reason))
        groups = set(base) | set(features) | set(proxies) | reference
        for group in sorted(groups):
            included = group in expected
            reason = ('eligible' if included else 'no_eligible_proxy' if group not in proxies
                      else 'missing_base_score' if group not in base else 'base_invalid')
            item = dict(features.get(group, {}))
            item.update(date=day, group_id=group,
                        raw_valid=features.get(group, {}).get('valid'),
                        raw_reason=features.get(group, {}).get('reason'),
                        **{k: ranked[group][k] if included else None for k in (*RANK_FIELDS, 'score')},
                        ts_code=proxies[group]['ts_code'] if group in proxies else None,
                        base_valid=base.get(group, {}).get('valid', False),
                        eligible=included, reason=reason)
            detail.append(item)
        audits.append(dict(signal_date=day.isoformat(), candidate_count=len(expected),
                           reference_count=len(reference), keys_match=True))
    detail_schema = dict(raw.schema)
    detail_schema.update({k: pl.Float64 for k in (*RANK_FIELDS, 'score')})
    detail_schema.update(ts_code=pl.String, raw_valid=pl.Boolean, raw_reason=pl.String,
                         base_valid=pl.Boolean, eligible=pl.Boolean, reason=pl.String)
    return (pl.DataFrame(output, schema=SCORE_SCHEMA),
            pl.DataFrame(detail, schema=detail_schema),
            dict(signals=len(audits), candidate_count=sum(a['candidate_count'] for a in audits),
                 keys_match=True, per_signal=audits))
