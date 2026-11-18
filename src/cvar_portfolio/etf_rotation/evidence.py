"""历史证据解析；未经核验和事后公告不得支持严格准入。"""
from datetime import date, datetime
import json

REQUIREMENTS = ('identity', 'industry', 'listing', 'termination', 'amount_unit',
                'total_return', 'availability', 'delisted_coverage')
GLOBAL_REQUIREMENTS = ('calendar', 'delisted_coverage')

def time(value):
    out = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if out.tzinfo is None or out.utcoffset() is None:
        raise ValueError('timezone-aware evidence time required')
    return out

def day(value):
    return value if type(value) is date else date.fromisoformat(str(value))

def payload(record):
    value = record['payload']
    value = json.loads(value) if isinstance(value, str) else value
    if not isinstance(value, dict): raise ValueError('evidence payload must be object')
    return value

def evidence_at(records, code, kind, as_of):
    as_of = time(as_of)
    hits = [r for r in records if r['ts_code'] in (code, '*')
            and r['kind'] == kind and r['status'] == 'verified'
            and time(r['published_at']) <= as_of
            and day(r['effective_from']) <= as_of.date() <= day(r['effective_to'])]
    if len(hits) > 1: raise ValueError('conflicting historical evidence')
    return hits[0] if hits else None

def check_admission(panel, exclusions, evidence, phase):
    if phase not in ('development','evaluation'): raise ValueError('unknown phase')
    checks = {}
    for kind in REQUIREMENTS + ('calendar',):
        entries = [r for r in evidence if r['kind'] == kind and r['status'] == 'verified']
        checks[kind] = bool(entries)
    checks['point_in_time_support'] = True
    for row in panel.to_dicts():
        cutoff = time(f"{row['trade_date']}T18:00:00+08:00")
        if any(evidence_at(evidence,row['ts_code'],kind,cutoff) is None
               for kind in REQUIREMENTS + ('calendar',)):
            checks['point_in_time_support'] = False
    checks['valid_observations'] = (panel.height > 0 and
        panel.filter(~panel['tradable'] | panel['unit_price'].is_null()).height == 0)
    checks['nonempty_panel'] = panel.height > 0
    checks['no_unresolved_exclusions'] = (exclusions.height == 0 or all(
        row['reason'] in ('outside_target_identity','unknown_identity','not_active')
        for row in exclusions.to_dicts()))
    return dict(checks=checks, blocked=not all(checks.values()),
                status='admitted' if all(checks.values()) else 'blocked_evidence',
                phase=phase, exclusions=exclusions.to_dicts(),
                source_hashes=sorted({r['sha256'] for r in evidence if r.get('sha256')}))
