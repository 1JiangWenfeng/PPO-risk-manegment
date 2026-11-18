"""只读分段适配器。合成单位锚定首点，不以最终复权价格归一化。"""
from datetime import datetime, date
from pathlib import Path
import hashlib
import json
import math
import polars as pl
from ..etf.data import read_quotes
from .protocol import TABLE_SCHEMAS, validate_protocol, validate_table
from .evidence import REQUIREMENTS, evidence_at, payload, time, day

class EvidenceBlocked(ValueError):
    """读取后的证据缺口保留排除明细，禁止静默缩小真实池。"""
    def __init__(self, exclusions):
        super().__init__('blocked_evidence: unresolved admission exclusions')
        self.exclusions = exclusions


CALENDAR_SCHEMA = {'trade_date': pl.Date, 'known_at': pl.Datetime('us','Asia/Shanghai'), 'source_sha256': pl.String}
EXCLUSION_SCHEMA = {'trade_date': pl.Date, 'ts_code': pl.String, 'reason': pl.String}

def admit_panel(quotes, evidence, calendar, config):
    validate_protocol(config)
    validate_table(quotes, 'quotes')
    if any(calendar.schema.get(k) != v for k,v in CALENDAR_SCHEMA.items()):
        raise ValueError('invalid calendar schema')
    if calendar['trade_date'].is_duplicated().any(): raise ValueError('duplicate calendar date')
    days = sorted(calendar['trade_date'].to_list())
    cal = {r['trade_date']:r for r in calendar.to_dicts()}
    previous = dict(zip(days[1:],days[:-1]))
    admitted=[]; excluded=[]; state={}; poisoned=set()
    for row in quotes.sort(['trade_date','ts_code']).to_dicts():
        d,code=row['trade_date'],row['ts_code']
        cutoff=time(f'{d}T{config["signal_time"]}')
        identity_record=evidence_at(evidence,code,'identity',cutoff)
        if identity_record is None:
            excluded.append(dict(trade_date=d,ts_code=code,reason='unknown_identity')); continue
        asset=payload(identity_record).get('asset_type')
        if asset not in ('industry','treasury'):
            excluded.append(dict(trade_date=d,ts_code=code,reason='outside_target_identity')); continue
        missing=[]; ev={'identity':identity_record}
        for kind in tuple(k for k in REQUIREMENTS if k!='identity') + ('calendar',):
            ev[kind]=evidence_at(evidence,code,kind,cutoff)
            if ev[kind] is None: missing.append(kind)
        if d not in cal or time(cal[d]['known_at'])>cutoff: missing.append('unpublished_calendar')
        if missing:
            excluded.append(dict(trade_date=d,ts_code=code,reason='missing:'+','.join(missing))); continue
        group=payload(ev['industry'])
        if not group.get('group_id'):
            excluded.append(dict(trade_date=d,ts_code=code,reason='missing:group_id')); continue
        if not payload(ev['listing']).get('listed') or payload(ev['termination']).get('terminated') is not False:
            excluded.append(dict(trade_date=d,ts_code=code,reason='not_active')); continue
        if payload(ev['amount_unit']).get('unit') != 'CNY' or payload(ev['total_return']).get('algorithm') != 'close_factor_ratio':
            excluded.append(dict(trade_date=d,ts_code=code,reason='unsupported_certified_mapping')); continue
        available=payload(ev['availability']).get('quote_known_at',{}).get(str(d))
        if available is None or time(available)>cutoff or time(available).date()!=d:
            excluded.append(dict(trade_date=d,ts_code=code,reason='missing_quote_availability')); continue
        valid=all(row[k] is not None and math.isfinite(row[k]) and row[k]>0 for k in ('close','adj_factor'))
        valid=valid and row['amount_cny'] is not None and row['amount_cny']>=0
        old=state.get(code); reason=None; unit=None; recovered=False; daily_return=None
        if not valid:
            reason='invalid_observed_quote'; poisoned.add(code)
        elif code in poisoned: reason='prior_invalid_observed_quote'
        elif old is None: unit=1.0
        elif previous.get(d)!=old[0]:
            certificate=evidence_at(evidence,code,'gap_return',cutoff)
            value=payload(certificate) if certificate else {}
            cumulative=value.get('cumulative_return')
            matches=(value.get('from_date')==str(old[0]) and value.get('to_date')==str(d)
                     and value.get('from_source_sha256')==old[4]
                     and value.get('to_source_sha256')==row['source_sha256'])
            if (matches and type(cumulative) in (int,float) and math.isfinite(cumulative)
                    and cumulative > -1):
                unit=old[1]*(1+cumulative); recovered=True
            else: reason='unverified_gap_return'
        else:
            daily_return=(row['close']/old[2])*(row['adj_factor']/old[3])-1
            unit=old[1]*(1+daily_return)
        if unit is not None and (not math.isfinite(unit) or unit<=0):
            unit=None; reason='invalid_unit_return'; poisoned.add(code)
        if unit is not None:
            state[code]=(d,unit,row['close'],row['adj_factor'],row['source_sha256'])
        admitted.append(dict(trade_date=d,ts_code=code,group_id=group['group_id'],asset_type=asset,
            unit_price=unit,amount_cny=row['amount_cny'],quote_known_at=time(available),
            return_valid=unit is not None and not recovered,observed=True,tradable=unit is not None,
            invalid_reason=reason,gap_recovered=recovered,daily_total_return=daily_return))
    schema=dict(TABLE_SCHEMAS['admitted'],invalid_reason=pl.String,gap_recovered=pl.Boolean,daily_total_return=pl.Float64)
    return pl.DataFrame(admitted,schema=schema),pl.DataFrame(excluded,schema=EXCLUSION_SCHEMA)

def validate_read_freeze(config, evidence_path, freeze):
    """T10之前的严格读闸门：仅接受磁盘清单及其真实绑定，不接受布尔许可。"""
    if not isinstance(freeze,dict) or set(freeze)!={'manifest_path','sha256'}:
        raise ValueError('valid freeze manifest required before evaluation read')
    path=Path(freeze['manifest_path']); raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=freeze['sha256']: raise ValueError('freeze hash mismatch')
    manifest=json.loads(raw)
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if manifest.get('development_completed') is not True or manifest.get('status')!='frozen': raise ValueError('development not frozen')
    if manifest.get('protocol_sha256')!=config_hash: raise ValueError('freeze protocol mismatch')
    if manifest.get('evidence_sha256')!=hashlib.sha256(Path(evidence_path).read_bytes()).hexdigest(): raise ValueError('freeze evidence mismatch')
    files=manifest.get('files')
    if not isinstance(files,dict) or not files: raise ValueError('freeze requires development artifacts')
    for relative,digest in files.items():
        file=(path.parent/relative).resolve()
        if not file.is_relative_to(path.parent.resolve()) or hashlib.sha256(file.read_bytes()).hexdigest()!=digest: raise ValueError('freeze artifact mismatch')

def load_panel(config, evidence_path, phase, freeze=None):
    validate_protocol(config)
    if phase not in ('development','evaluation'): raise ValueError('unknown phase')
    if phase=='evaluation': validate_read_freeze(config,evidence_path,freeze)
    index=json.loads(Path(evidence_path).read_text(encoding='utf-8-sig'))
    records=index['records']
    calendar=pl.DataFrame([dict(trade_date=day(r['trade_date']),known_at=time(r['known_at']),source_sha256=r['source_sha256']) for r in index['calendar']],schema=CALENDAR_SCHEMA)
    # Empty evidence never triggers an expensive raw-data read or a proxy fallback.
    if not records or not calendar.height:
        return pl.DataFrame(schema=dict(TABLE_SCHEMAS['admitted'],invalid_reason=pl.String,gap_recovered=pl.Boolean,daily_total_return=pl.Float64)),calendar
    manifest=Path(config['source_manifest'])
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=config['source_manifest_sha256']: raise ValueError('source manifest hash mismatch')
    end=day(config[phase][1]); start=day(config['warmup_start'])
    quotes=read_quotes(Path(config['source_root']),manifest,start,end)
    panel,exclusions=admit_panel(quotes,records,calendar,config)
    unresolved=exclusions.filter(~pl.col('reason').is_in(['outside_target_identity','unknown_identity','not_active']))
    if unresolved.height: raise EvidenceBlocked(unresolved)
    return panel,calendar.filter(pl.col('trade_date')<=end)
