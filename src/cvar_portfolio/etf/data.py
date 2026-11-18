"""Read-only adapters for the audited 13-column ETF CSV format."""
from datetime import date, datetime
from pathlib import Path, PureWindowsPath
from zoneinfo import ZoneInfo
import csv
import hashlib
import io
import math
import re
import polars as pl
from .contracts import InvalidData, EvidenceMissing
from .evidence import TRAINING_REQUIREMENTS, validate_evidence, _date, _time

SOURCE_COLUMNS = ('交易日期', 'TS代码', '证券名称（当日记录或已采集历史快照）', '开盘价(元)', '最高价(元)', '最低价(元)', '收盘价(元)', '昨收盘价(元)', '涨跌额(元)', '涨跌幅(%)', '成交量(手)', '成交额(千元)', '复权因子')
QUOTE_COLUMNS = ('trade_date','ts_code','name_snapshot','open','high','low','close','pre_close','change','pct_chg','volume_lots','amount_cny','adj_factor')
COLUMN_MAP = dict(zip(QUOTE_COLUMNS,SOURCE_COLUMNS))
QUOTE_SCHEMA = {c: pl.Date if c=='trade_date' else pl.String if c in ('ts_code','name_snapshot','source_path','source_sha256') else pl.Int64 if c=='source_row' else pl.Float64 for c in QUOTE_COLUMNS + ('source_path','source_sha256','source_row')}


def amount_to_cny(value: float) -> float:
    try: value = float(value)
    except (ValueError, TypeError) as exc: raise InvalidData('invalid amount in thousand CNY') from exc
    if not math.isfinite(value) or value < 0 or not math.isfinite(1000 * value):
        raise InvalidData('invalid amount in thousand CNY')
    return 1000.0 * value


def normalize_quote(row: dict, column_map: dict) -> dict:
    """column_map maps canonical names to source names; amount source is 千元."""
    if set(column_map) != set(QUOTE_COLUMNS) or len(set(column_map.values())) != 13 or any(c not in row for c in column_map.values()):
        raise InvalidData('incomplete or invalid quote column mapping')
    out = {c: row[s] for c,s in column_map.items()}
    try:
        raw_date = str(out['trade_date'])
        out['trade_date'] = datetime.strptime(raw_date,'%Y%m%d').date() if len(raw_date)==8 else _date(out['trade_date'])
        if not re.fullmatch(r'\d{6}\.(SH|SZ)',str(out['ts_code'])): raise ValueError('invalid security code')
        # Display-only metadata may be absent. Never fill it from a future
        # snapshot or use its presence/name as historical identity evidence.
        for c in QUOTE_COLUMNS[3:]:
            out[c]=float(out[c])
            if not math.isfinite(out[c]): raise ValueError('nonfinite quote')
        if any(out[c]<=0 for c in ('open','high','low','close','pre_close','adj_factor')): raise ValueError('nonpositive price or factor')
        if out['volume_lots']<0 or out['amount_cny']<0: raise ValueError('negative volume or amount')
        if not out['low'] <= min(out['open'],out['close']) <= max(out['open'],out['close']) <= out['high']: raise ValueError('inconsistent OHLC')
        out['amount_cny']=amount_to_cny(out['amount_cny'])
    except (ValueError,TypeError,OverflowError) as exc:
        raise InvalidData(f'invalid quote: {exc}') from exc
    return out


def read_quotes(source: Path, manifest: Path, start: date, end: date) -> pl.DataFrame:
    """Read inclusive dates only, verify manifest and source SHA before/after.

    Returns observed rows only: gaps remain absent, and no trading eligibility
    is inferred from zero volume/amount. No output files are written.
    """
    root=Path(source).resolve(); start,end=_date(start),_date(end)
    if end < start: raise InvalidData('end precedes start')
    if end > date(2026,9,30): raise InvalidData('dates after protocol endpoint are isolated')
    with Path(manifest).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'path','bytes','sha256','rows','encoding'} <= set(reader.fieldnames or []): raise InvalidData('invalid source manifest')
        records=list(reader)
    result=[]; seen=set(); selected_paths=set()
    for record in records:
        relative=PureWindowsPath(record['path'])
        if relative.is_absolute() or relative.drive or '..' in relative.parts: raise InvalidData('manifest path escapes source root')
        path=root.joinpath(*relative.parts).resolve()
        if not path.is_relative_to(root): raise InvalidData('manifest path escapes source root')
        try: day=datetime.strptime(path.name[:8],'%Y%m%d').date()
        except ValueError as exc: raise InvalidData('manifest file lacks YYYYMMDD prefix') from exc
        if not start<=day<=end: continue
        if path in selected_paths: raise InvalidData('duplicate manifest source path')
        selected_paths.add(path)
        raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
        if digest!=record['sha256'] or len(raw)!=int(record['bytes']): raise InvalidData('source differs from manifest')
        try: reader=csv.DictReader(io.StringIO(raw.decode(record['encoding'])))
        except (UnicodeError,LookupError) as exc: raise InvalidData('invalid source encoding') from exc
        if tuple(reader.fieldnames or [])!=SOURCE_COLUMNS: raise InvalidData('source header differs from audited 13 columns')
        count=0
        for count,row in enumerate(reader,1):
            if None in row or any(v is None for v in row.values()): raise InvalidData('ragged CSV row')
            out=normalize_quote(row,COLUMN_MAP)
            if out['trade_date']!=day: raise InvalidData('row date differs from filename')
            key=(day,out['ts_code'])
            if key in seen: raise InvalidData('duplicate date and code')
            seen.add(key)
            result.append(dict(out,source_path=record['path'],source_sha256=digest,source_row=count+1))
        if count!=int(record['rows']): raise InvalidData('source row count differs from manifest')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest: raise InvalidData('source changed during reading')
    return pl.DataFrame(result,schema=QUOTE_SCHEMA).sort(['trade_date','ts_code'])


def select_equity_scope(panel: pl.DataFrame, evidence: pl.DataFrame):
    """Select certified historical mainland equity identities before prices.

    This is a scope filter, not training admission. Remaining price, event,
    unit and calendar requirements still pass through build_analysis_prices.
    Unknown identities are excluded by date, never inferred from display names.
    """
    required = {'trade_date', 'ts_code', 'signal_as_of'}
    if not required <= set(panel.columns):
        raise InvalidData('scope selection lacks keys or historical signal cutoff')
    audit_schema = {'trade_date': pl.Date, 'ts_code': pl.String,
                    'in_scope': pl.Boolean, 'reason': pl.String}
    rows = []
    for group in panel.partition_by('ts_code', maintain_order=True):
        code = group['ts_code'][0]
        entries = evidence.filter(pl.col('ts_code') == code) if 'ts_code' in evidence.columns else evidence
        requests = []
        for day, cutoff in group.select('trade_date', 'signal_as_of').iter_rows():
            if cutoff is not None:
                requests.extend(dict(ts_code=code, date=day, requirement=kind, signal_as_of=cutoff)
                                for kind in ('classification', 'index_id'))
        checked = validate_evidence(entries, pl.DataFrame(requests)) if requests else None
        lookup = {(r['date'], r['requirement']): r for r in checked.to_dicts()} if checked is not None else {}
        for day, cutoff in group.select('trade_date', 'signal_as_of').iter_rows():
            reason = 'missing historical signal cutoff'
            admitted = False
            if cutoff is not None:
                identity, index = lookup[(day, 'classification')], lookup[(day, 'index_id')]
                if identity['status'] != 'verified':
                    reason = 'classification: ' + identity['reason']
                elif identity['value'] != 'ETF|equity|CN_A':
                    reason = 'outside mainland equity ETF scope'
                elif index['status'] != 'verified':
                    reason = 'index_id: ' + index['reason']
                elif not isinstance(index['value'], str) or not index['value'].strip():
                    reason = 'index_id: empty certified identifier'
                else:
                    admitted, reason = True, 'historical identity admitted; other evidence still required'
            rows.append(dict(trade_date=day, ts_code=code, in_scope=admitted, reason=reason))
    audit = pl.DataFrame(rows, schema=audit_schema).sort(['trade_date', 'ts_code'])
    keys = audit.filter(pl.col('in_scope')).select('trade_date', 'ts_code')
    return panel.join(keys, on=['trade_date', 'ts_code'], how='semi'), audit


def build_analysis_prices(panel: pl.DataFrame, evidence: pl.DataFrame) -> pl.DataFrame:
    """Materialize certified close*factor only, never choose a proxy algorithm.

    Each quote needs timezone-aware quote_available_at, or a certified
    signal_availability evidence value containing its actual availability.
    Optional event_invalid_reason isolates unresolved event rows for labels.
    """
    if not {'trade_date','ts_code','close','adj_factor'} <= set(panel.columns): raise InvalidData('analysis panel lacks quote fields')
    result=[]
    for row in panel.to_dicts():
        availability_known_at=[]
        day=_date(row['trade_date']); availability=row.get('quote_available_at')
        if availability is None:
            # A supplied historical signal cutoff is required to resolve evidence.
            cutoff=row.get('signal_as_of')
            if cutoff is None: raise EvidenceMissing('quote_available_at or signal_as_of plus signal_availability evidence required')
            req=pl.DataFrame([dict(ts_code=row['ts_code'],date=day,requirement='signal_availability',signal_as_of=cutoff)])
            checked=validate_evidence(evidence,req).row(0,named=True)
            if checked['status']!='verified' or not checked['value']: raise EvidenceMissing('historical price availability is unverified')
            availability=checked['value']
            availability_known_at.append(_time(checked['known_at']))
        try:
            available=_time(availability)
            if available.tzinfo is None: raise ValueError('availability needs timezone')
            if available.astimezone(ZoneInfo('Asia/Shanghai')).date()!=day: raise ValueError('availability must correspond to quote date')
            as_of=_time(row.get('signal_as_of') or available)
            if available>as_of: raise ValueError('quote unavailable at signal cutoff')
        except (ValueError,TypeError) as exc: raise EvidenceMissing(str(exc)) from exc
        # Raw execution prices need their own availability clock. A fallback
        # certificate cannot make a quote usable before the certificate was known;
        # adjustment/identity evidence delays only the analysis price below.
        raw_available=max([available] + availability_known_at)
        req=pl.DataFrame([dict(ts_code=row['ts_code'],date=day,requirement=r,signal_as_of=as_of) for r in TRAINING_REQUIREMENTS])
        checked=validate_evidence(evidence,req)
        failed=checked.filter(pl.col('status')!='verified')
        if failed.height: raise EvidenceMissing('; '.join(f"{r['requirement']}: {r['reason']}" for r in failed.to_dicts()))
        try:
            available=max([available] + availability_known_at + [_time(v) for v in checked['known_at'].to_list()])
        except (ValueError, TypeError) as exc:
            raise EvidenceMissing('certified availability requires compatible time zones') from exc
        adjustment=checked.filter(pl.col('requirement')=='adjustment').row(0,named=True)
        if adjustment['algorithm']!='price_times_factor': raise EvidenceMissing('unknown or uncertified adjustment algorithm')
        for field in ('close','adj_factor'):
            if row[field] is None or not math.isfinite(row[field]) or row[field]<=0: raise InvalidData('invalid certified price input')
        total_return_close=row['close']*row['adj_factor']
        if not math.isfinite(total_return_close): raise InvalidData('nonfinite certified analysis price')
        event_reason=row.get('event_invalid_reason')
        mapping_available=max(_time(v) for v in checked.filter(pl.col('requirement').is_in(['adjustment','corporate_actions']))['known_at'].to_list())
        result.append(dict(row,quote_available_at=raw_available,total_return_close=None if event_reason else total_return_close,price_available_at=available,event_mapping_available_at=None if event_reason else mapping_available,return_valid=not bool(event_reason),return_invalid_reason=event_reason))
    if not result:
        return panel.with_columns(pl.lit(None,dtype=pl.Datetime('us','UTC')).alias('quote_available_at'),pl.lit(None,dtype=pl.Float64).alias('total_return_close'),pl.lit(None,dtype=pl.Datetime('us','UTC')).alias('price_available_at'),pl.lit(None,dtype=pl.Datetime('us','UTC')).alias('event_mapping_available_at'),pl.lit(False).alias('return_valid'),pl.lit(None,dtype=pl.String).alias('return_invalid_reason'))
    return pl.DataFrame(result,infer_schema_length=None)
