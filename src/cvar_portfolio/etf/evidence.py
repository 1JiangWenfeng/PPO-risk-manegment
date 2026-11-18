"""Point-in-time, per-security evidence checks; no implicit certifications."""
from datetime import date, datetime
import polars as pl
from .contracts import InvalidData

TRAINING_REQUIREMENTS = ('classification', 'index_id', 'price_unit', 'amount_unit', 'calendar', 'adjustment', 'corporate_actions')
ACCOUNT_REQUIREMENTS = TRAINING_REQUIREMENTS + ('share_rules', 'trading_status', 'execution_rules', 'cash_events')
ENTRY_COLUMNS = ('ts_code', 'requirement', 'effective_from', 'effective_to', 'known_at', 'status', 'source_ref')
REQUIREMENT_COLUMNS = ('ts_code', 'date', 'requirement', 'signal_as_of')


def _date(value):
    if isinstance(value, datetime): return value.date()
    if isinstance(value, date): return value
    return date.fromisoformat(str(value))


def _time(value):
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('timestamp requires an explicit timezone')
    return parsed


def validate_evidence(entries: pl.DataFrame, requirements: pl.DataFrame) -> pl.DataFrame:
    """Check [effective_from,effective_to), known_at<=signal_as_of for each request.

    Empty entries are valid and produce missing reasons. Optional value/algorithm
    pass through, allowing consumers to interpret certified domain semantics.
    Overlapping records fail closed, including conflicting identity records.
    """
    if not set(REQUIREMENT_COLUMNS) <= set(requirements.columns):
        raise InvalidData('evidence requirements lack required columns')
    if entries.height and not set(ENTRY_COLUMNS) <= set(entries.columns):
        raise InvalidData('evidence entries lack required columns')
    lookup = {}
    for e in entries.to_dicts():
        lookup.setdefault((e['ts_code'], e['requirement']), []).append(e)
    output = []
    for request in requirements.to_dicts():
        result = dict(request, status='missing', reason='no evidence for security and requirement', source_ref=None, value=None, algorithm=None, known_at=None)
        candidates = []
        future_coverage = False
        try:
            day, as_of = _date(request['date']), _time(request['signal_as_of'])
            for e in lookup.get((request['ts_code'], request['requirement']), []):
                known_at = _time(e['known_at'])
                if known_at > as_of:
                    if _date(e['effective_from']) <= day < _date(e['effective_to']):
                        future_coverage = True
                    continue
                if _date(e['effective_from']) <= day < _date(e['effective_to']):
                    candidates.append(e)
            if len(candidates) > 1:
                result.update(status='failed', reason='overlapping effective evidence intervals')
            elif candidates:
                e = candidates[0]
                result.update(source_ref=e['source_ref'], value=e.get('value'), algorithm=e.get('algorithm'), known_at=e['known_at'])
                if e['status'] != 'verified' or not e['source_ref']:
                    result['reason'] = 'evidence is not verified or lacks source_ref'
                else:
                    result.update(status='verified', reason='effective interval and knowledge cutoff verified')
            elif future_coverage:
                result['reason'] = 'evidence published after signal_as_of'
            elif lookup.get((request['ts_code'], request['requirement'])):
                result['reason'] = 'date outside explicit evidence coverage'
        except (ValueError, TypeError, OverflowError) as exc:
            raise InvalidData('invalid evidence date or incompatible time zones') from exc
        output.append(result)
    if not output:
        return requirements.with_columns(pl.lit(None, dtype=pl.String).alias(c) for c in ('status','reason','source_ref','value','algorithm','known_at'))
    return pl.DataFrame(output, infer_schema_length=None)
