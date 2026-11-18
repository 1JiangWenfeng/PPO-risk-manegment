"""Five-session labels with point-in-time evidence."""
from datetime import date
import math
import polars as pl
from .contracts import InvalidData
from .evidence import _time, validate_evidence

END = date(2026, 9, 30)

def forward_label(calendar, prices, signal):
    cal = list(calendar)
    if cal != sorted(set(cal)) or signal not in cal: raise InvalidData('invalid calendar or signal')
    i = cal.index(signal)
    if i + 6 >= len(cal) or cal[i + 6] > END:
        return dict(entry_date=None, exit_date=None, return_5d=None, label_valid=False, reason='horizon_truncated')
    entry, exit = cal[i + 1], cal[i + 6]
    a, b = prices.get(entry), prices.get(exit)
    if any(x is None or not math.isfinite(x) or x <= 0 for x in (a, b)):
        return dict(entry_date=entry, exit_date=exit, return_5d=None, label_valid=False, reason='invalid_price')
    return dict(entry_date=entry, exit_date=exit, return_5d=b / a - 1, label_valid=True, reason=None)

def build_labels(panel, calendar, evidence):
    cal = list(calendar)
    if cal != sorted(set(cal)): raise InvalidData('invalid calendar')
    if not {'ts_code','trade_date','total_return_close','price_available_at','return_valid'} <= set(panel.columns): raise InvalidData('missing price fields')
    rows = panel.to_dicts(); lookup = {(r['ts_code'], r['trade_date']): r for r in rows}
    if any(r['trade_date'] > END for r in rows): raise InvalidData('out-of-scope price row')
    if len(lookup) != len(rows): raise InvalidData('duplicate price rows')
    records = evidence.to_dicts(); output = []
    for row in rows:
        code, signal = row['ts_code'], row['trade_date']
        prices = {d: lookup[(code,d)]['total_return_close'] for d in cal if (code,d) in lookup and lookup[(code,d)]['return_valid']}
        label = forward_label(cal, prices, signal); available = None
        if label['label_valid']:
            start, stop = cal.index(label['entry_date']), cal.index(label['exit_date'])
            pertinent = [e for e in records if e['ts_code'] == code and e['requirement'] in ('adjustment','corporate_actions')]
            try:
                endpoints = [_time(lookup[(code,d)]['price_available_at']) for d in (label['entry_date'],label['exit_date'])]
                if any((code,d) in lookup and not lookup[(code,d)]['return_valid'] for d in cal[start:stop+1]): raise ValueError('missing event')
                earliest = max(endpoints)
                candidates = sorted({earliest} | {_time(e['known_at']) for e in pertinent if _time(e['known_at']) > earliest})
                for as_of in candidates:
                    req = pl.DataFrame([dict(ts_code=code,date=d,requirement=r,signal_as_of=as_of) for d in cal[start:stop+1] for r in ('adjustment','corporate_actions')])
                    checked = validate_evidence(evidence, req)
                    if not checked.filter(pl.col('status') != 'verified').height:
                        available = as_of
                        break
                if available is None: raise ValueError('missing event')
            except (ValueError, TypeError, KeyError):
                label.update(label_valid=False,return_5d=None,reason='event_coverage_missing')
        output.append(dict(ts_code=code,signal_date=signal,**label,available_at=available))
    return pl.DataFrame(output, infer_schema_length=None) if output else pl.DataFrame(schema={'ts_code':pl.String,'signal_date':pl.Date,'entry_date':pl.Date,'exit_date':pl.Date,'return_5d':pl.Float64,'label_valid':pl.Boolean,'reason':pl.String,'available_at':pl.Datetime('us','UTC')})
