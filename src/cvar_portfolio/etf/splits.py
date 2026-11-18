"""Annual expanding-window training and purged early stopping."""
from datetime import date
import math
import polars as pl
from .contracts import InvalidData
from .evidence import _time

def annual_schedule(calendar):
    cal = list(calendar)
    if not cal or cal != sorted(set(cal)) or cal[0] > date(2017,1,1) or cal[-1] < date(2026,9,30): raise InvalidData('calendar lacks required boundaries')
    result = []
    for year in range(2020,2024):
        first = [d for d in cal if d.year == year and d.month >= 7]
        year_days = [d for d in cal if d.year == year]
        next_days = [d for d in cal if d.year == year+1]
        if not first or not year_days or not next_days or first[0].month != 7 or year_days[-1].month != 12 or next_days[0].month != 1: raise InvalidData('calendar lacks annual boundary coverage')
        result.append(dict(version_year=year,cutoff=year_days[-1],earlystop_start=first[0],score_start=next_days[0],score_end=next_days[-1] if year < 2023 else date(2026,9,30),kind='development' if year < 2023 else 'final_frozen'))
    return result

def split_samples(labels, version, as_of, policy):
    try: as_of = _time(as_of)
    except (ValueError,TypeError) as exc: raise InvalidData('as_of requires timezone') from exc
    limits = dict(min_group_size=10,min_fit_days=252,min_fit_rows=2520,min_earlystop_days=60,min_earlystop_rows=600)
    limits.update(policy)
    if any(not isinstance(limits[k],int) or limits[k] < 1 for k in limits): raise InvalidData('invalid sample policy')
    if not {'ts_code','signal_date','exit_date','available_at','label_valid','return_5d'} <= set(labels.columns): raise InvalidData('labels missing fields')
    rows=labels.to_dicts(); seen=set(); fit=[]; early=[]
    diag=dict(invalid_rows=0,immature_rows=0,purged_rows=0,small_group_days=0,constant_group_days=0,small_group_rows=0,constant_group_rows=0)
    cutoff=version['cutoff']; boundary=version['earlystop_start']
    if cutoff >= date(2024,1,1) or boundary >= cutoff: raise InvalidData('invalid training version')
    if as_of.date() > cutoff: raise InvalidData('as_of exceeds training cutoff')
    for r in rows:
        key=(r['signal_date'],r['ts_code'])
        if key in seen: raise InvalidData('duplicate signal and security')
        seen.add(key)
        if not date(2017,1,1) <= r['signal_date'] < cutoff: continue
        if not r['label_valid'] or r['return_5d'] is None or not math.isfinite(r['return_5d']) or r['exit_date'] is None or r['available_at'] is None:
            diag['invalid_rows']+=1; continue
        try: available=_time(r['available_at'])
        except (ValueError,TypeError) as exc: raise InvalidData('availability requires timezone') from exc
        if r['exit_date'] >= cutoff or available > as_of: diag['immature_rows']+=1; continue
        if r['signal_date'] < boundary:
            if r['exit_date'] >= boundary: diag['purged_rows']+=1; continue
            fit.append(r)
        else: early.append(r)
    def clean(part):
        groups={}
        for r in part: groups.setdefault(r['signal_date'],[]).append(r)
        kept=[]
        for group in groups.values():
            if len(group) < limits['min_group_size']: diag['small_group_days']+=1; diag['small_group_rows']+=len(group)
            elif len({r['return_5d'] for r in group}) < 2: diag['constant_group_days']+=1; diag['constant_group_rows']+=len(group)
            else: kept.extend(group)
        return kept
    fit=clean(fit); early=clean(early)
    diag.update(fit_days=len({r['signal_date'] for r in fit}),fit_rows=len(fit),earlystop_days=len({r['signal_date'] for r in early}),earlystop_rows=len(early))
    diag['insufficient_samples']=any(diag[k] < limits['min_'+k] for k in ('fit_days','fit_rows','earlystop_days','earlystop_rows'))
    if diag['insufficient_samples']:
        error = InvalidData(f'insufficient training samples: {diag}')
        error.diagnostics = diag
        raise error
    return {'fit':pl.DataFrame(fit,schema=labels.schema), 'earlystop':pl.DataFrame(early,schema=labels.schema), 'diagnostics':pl.DataFrame([diag])}
