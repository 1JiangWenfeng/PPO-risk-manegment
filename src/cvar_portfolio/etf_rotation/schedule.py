"""已公布周日历调度；只处理日历元数据，不读取后段价格。

三列表是调用方已验证完整、不可变日历的内部契约，不能证明休市覆盖。
修订表另含 revision_id/coverage_start/coverage_end，每版完整列出覆盖期开放日，
known_at为该版公告时点，覆盖期包含休市日；真实入口须另核验公告证据。
"""
from collections import defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import math
import polars as pl
from .data import CALENDAR_SCHEMA


class EvidenceMissing(ValueError):
    """证据缺口带结构化诊断，禁止降级为样本日期调度。"""
    def __init__(self, reason):
        super().__init__(reason)
        self.diagnostics = {'status': 'blocked_evidence', 'reason': reason}


def week_end_dates(known_dates: list[date]) -> set[date]:
    """仅供已验证完整周日历使用；不接受截断样本推断周末。"""
    groups = defaultdict(list)
    for d in known_dates:
        groups[d.isocalendar()[:2]].append(d)
    return {max(group) for group in groups.values()}


def _versions(calendar):
    if any(calendar.schema.get(k) != v for k, v in CALENDAR_SCHEMA.items()):
        raise ValueError('invalid calendar schema')
    if any(calendar[k].null_count() for k in CALENDAR_SCHEMA):
        raise ValueError('null calendar metadata')
    if any(not s.strip() for s in calendar['source_sha256']):
        raise ValueError('empty calendar source')
    extra = {'revision_id': pl.String, 'coverage_start': pl.Date, 'coverage_end': pl.Date}
    versioned = any(k in calendar.columns for k in extra)
    if versioned and any(calendar.schema.get(k) != v for k, v in extra.items()):
        raise ValueError('incomplete calendar revision metadata')
    frames = calendar.partition_by('revision_id') if versioned else [calendar]
    output = []
    for frame in frames:
        if frame['trade_date'].is_duplicated().any():
            raise ValueError('duplicate calendar date within revision')
        rows = frame.sort('trade_date').to_dicts()
        if not rows: continue
        if versioned:
            keys = ['revision_id','known_at','coverage_start','coverage_end']
            if any(frame[k].null_count() or frame[k].n_unique() != 1 for k in keys):
                raise ValueError('inconsistent calendar revision')
            first = rows[0]
            if not first['revision_id'].strip(): raise ValueError('empty calendar revision')
            lo, hi = first['coverage_start'], first['coverage_end']
            if lo > rows[0]['trade_date'] or hi < rows[-1]['trade_date'] or lo > hi:
                raise ValueError('calendar date outside certified coverage')
            output.append((first['known_at'], lo, hi, rows))
        else:
            output.append((None, rows[0]['trade_date'], rows[-1]['trade_date'], rows))
    publications = [v[0] for v in output if v[0] is not None]
    if len(publications) != len(set(publications)):
        raise ValueError('ambiguous calendar revision publication')
    return versioned, output


def weekly_schedule(calendar: pl.DataFrame, start: date, end: date) -> pl.DataFrame:
    """每个18时信号使用当时最新公告，最后按执行日截区间。

    修订不可回写旧信号；已生成订单遇后续休市变更的处置由执行层审计。
    完整日历必须延伸至区间结束后的下一交易日及其周覆盖元数据。
    """
    if start > end: raise ValueError('start after end')
    versioned, versions = _versions(calendar)
    schema = {'signal_date': pl.Date, 'execute_date': pl.Date}
    if not versions: raise EvidenceMissing('calendar_unavailable')
    if versioned:
        scope_dates(calendar, 'development', {'development': [start.isoformat(), end.isoformat()]})
    candidates = sorted({r['trade_date'] for _, _, _, rows in versions for r in rows})
    result = []
    for d in candidates:
        if d >= end: continue
        cutoff = datetime.combine(d, datetime.min.time().replace(hour=18), ZoneInfo('Asia/Shanghai'))
        available = [v for v in versions if v[0] is None or v[0] <= cutoff]
        if not available:
            # An unpublished predecessor may still own the phase's first order.
            # Ignore only snapshots whose next open is provably outside phase.
            successors = [[r['trade_date'] for r in v[3] if r['trade_date'] > d]
                          for v in versions if any(r['trade_date'] == d for r in v[3])]
            if d < start and successors and all(
                    dates and not start <= dates[0] <= end for dates in successors):
                continue
            raise EvidenceMissing('calendar_unavailable')
        chosen = max(available, key=lambda v: v[0]) if versioned else available[0]
        _, lo, hi, rows = chosen
        days = [r['trade_date'] for r in rows]
        if d not in days: continue
        later = [r for r in rows if r['trade_date'] > d]
        # Earlier dates cannot generate an in-phase order when their next open
        # is already outside the phase. Validate the relevant predecessor fully.
        if d < start and later and not start <= later[0]['trade_date'] <= end:
            continue
        week = d.isocalendar()[:2]
        same = [r for r in rows if r['trade_date'].isocalendar()[:2] == week]
        monday = d - timedelta(days=d.weekday())
        complete = ((lo <= monday and hi >= monday + timedelta(days=6)) if versioned
                    else any(x.isocalendar()[:2] > week for x in days))
        if not complete:
            raise EvidenceMissing('calendar_unavailable')
        if any(r['known_at'] > cutoff for r in same):
            raise EvidenceMissing('calendar_unavailable')
        if d != max(r['trade_date'] for r in same): continue
        if not later or later[0]['known_at'] > cutoff:
            raise EvidenceMissing('calendar_unavailable')
        execution = later[0]['trade_date']
        if start <= execution <= end:
            result.append((d, execution))
    return pl.DataFrame(result, schema=schema, orient='row')


def select_treasury(eligible: pl.DataFrame, as_of: date) -> dict:
    """as_of为首段开始前最后已知交易日；只读该日成员准入，后段复用返回值。

    调用方负责从已公布日历确定as_of、将结果绑定冻结清单。evidence_ids仅传递
    上游实际提供的证据ID；T03结构表本身不证明业务证据，缺省空列表。
    """
    required = {'date','ts_code','asset_type','member_eligible','amount20'}
    if not required <= set(eligible.columns): raise ValueError('invalid eligibility table')
    rows = eligible.filter(pl.col('date') == as_of).to_dicts()
    if len({r['ts_code'] for r in rows}) != len(rows): raise ValueError('duplicate eligible code')
    candidates = [r for r in rows if r['asset_type'] == 'treasury' and r['member_eligible'] is True
                  and r['amount20'] is not None and math.isfinite(r['amount20']) and r['amount20'] >= 0]
    if not candidates: raise EvidenceMissing('treasury_unavailable')
    chosen = min(candidates, key=lambda r: (-r['amount20'], r['ts_code']))
    return {'code': chosen['ts_code'], 'selection_date': as_of, 'amount20': chosen['amount20'],
            'evidence_ids': list(chosen.get('evidence_ids') or [])}


def scope_dates(calendar: pl.DataFrame, phase: str, config: dict) -> list[date]:
    """账户范围仅来自日历；修订表按各日18时已公布最新版本确定开放日。"""
    if phase not in ('development','evaluation'): raise ValueError('unknown phase')
    start, end = map(date.fromisoformat, config[phase])
    versioned, versions = _versions(calendar)
    days = ([start + timedelta(days=i) for i in range((end-start).days+1)] if versioned else
            sorted({r['trade_date'] for _, _, _, rows in versions for r in rows}))
    if not versions: raise EvidenceMissing('calendar_unavailable')
    result = []
    for d in days:
        if not start <= d <= end: continue
        cutoff = datetime.combine(d, datetime.min.time().replace(hour=18), ZoneInfo('Asia/Shanghai'))
        available = [v for v in versions if v[0] is None or v[0] <= cutoff]
        if not available: raise EvidenceMissing('calendar_unavailable')
        chosen = max(available, key=lambda v: v[0]) if versioned else available[0]
        if versioned and not chosen[1] <= d <= chosen[2]:
            raise EvidenceMissing('calendar_unavailable')
        if any(r['trade_date'] == d and r['known_at'] <= cutoff for r in chosen[3]): result.append(d)
    return result
