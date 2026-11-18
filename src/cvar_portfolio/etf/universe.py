"""Point-in-time ETF eligibility and per-index representative selection.

master uses evidence entries from evidence.validate_evidence. classification.value
must be exactly ``ETF|equity|CN_A`` (asset_class ETF, equity exposure, mainland A shares);
index_id.value is the certified nonempty index identifier. Names are never used.
Panel quotes must contain signal_as_of, price_available_at, total_return_close,
return_valid, OHLC, volume_lots and amount_cny. Times are timezone-aware.
"""
from copy import deepcopy
from math import isfinite
import polars as pl
from .contracts import InvalidData
from .evidence import TRAINING_REQUIREMENTS, validate_evidence, _date, _time


def _positive(x):
    return isinstance(x, (int, float)) and isfinite(x) and x > 0


def eligibility(panel: pl.DataFrame, calendar, master: pl.DataFrame, policy: dict) -> pl.DataFrame:
    """Return observed security/date rows with auditable conditions and reasons.

    Input master is the point-in-time evidence table; no inferred certification.
    Calendar is the complete verified market calendar, in increasing order.
    Thresholds default to the confirmed first-study priors; overrides support
    synthetic testing only and must be supplied explicitly by the caller.
    """
    days = [_date(d) for d in calendar]
    if days != sorted(set(days)):
        raise InvalidData('calendar must be strictly increasing and unique')
    required = {'trade_date','ts_code','signal_as_of','price_available_at','total_return_close','return_valid','open','high','low','close','volume_lots','amount_cny'}
    if not required <= set(panel.columns):
        raise InvalidData('eligibility panel lacks required fields')
    positions = {d:i for i,d in enumerate(days)}
    observations = {}
    for row in panel.to_dicts():
        day = _date(row['trade_date']); key = (row['ts_code'], day)
        if day not in positions or key in observations:
            raise InvalidData('panel date outside calendar or duplicate quote')
        observations[key] = row
    def valid(row, cutoff):
        if row is None: return False
        try:
            if _time(row['price_available_at']) > cutoff or not row['return_valid']: return False
            if not all(_positive(row[x]) for x in ('open','high','low','close','total_return_close')): return False
            if not row['low'] <= min(row['open'],row['close']) <= max(row['open'],row['close']) <= row['high']: return False
            return all(isinstance(row[x], (int,float)) and isfinite(row[x]) and row[x] >= 0 for x in ('volume_lots','amount_cny'))
        except (ValueError, TypeError): return False
    # Subset once per security; evidence checks retain their full cutoff semantics.
    evidence_by_code = {code: master.filter(pl.col('ts_code') == code)
                        for code in {key[0] for key in observations}} if 'ts_code' in master.columns else {}
    result = []
    for (code, day), row in sorted(observations.items(), key=lambda item:(item[0][1],item[0][0])):
        try: cutoff = _time(row['signal_as_of'])
        except (ValueError,TypeError) as exc: raise InvalidData('invalid signal cutoff') from exc
        i = positions[day]
        requests = pl.DataFrame([dict(ts_code=code,date=day,requirement=r,signal_as_of=cutoff) for r in TRAINING_REQUIREMENTS])
        checked = validate_evidence(evidence_by_code.get(code, master), requests).to_dicts()
        by_req = {x['requirement']:x for x in checked}
        evidence_ok = all(x['status']=='verified' for x in checked)
        classification = by_req['classification'].get('value')
        index_id = by_req['index_id'].get('value')
        identity_ok = (by_req['classification']['status']=='verified' and classification == 'ETF|equity|CN_A' and by_req['index_id']['status']=='verified' and isinstance(index_id,str) and bool(index_id.strip()))
        history = [observations.get((code,d)) for d in days[:i+1]]
        good = [valid(r,cutoff) for r in history]
        returns = sum(good[j-1] and good[j] for j in range(1,len(good)))
        window = history[max(0,i-19):]; window_good = good[max(0,i-19):]
        count20 = sum(window_good); count5 = sum(good[max(0,i-4):])
        amounts = [r['amount_cny'] for r,g in zip(window,window_good) if g]
        mean = sum(amounts)/len(amounts) if amounts else None
        checks = dict(identity_ok=identity_ok, evidence_ok=evidence_ok,
                      history_ok=returns >= policy.get('min_returns',252),
                      recent20_ok=len(window)==20 and count20 >= policy.get('min_valid_20',18),
                      recent5_ok=len(good[max(0,i-4):])==5 and count5 >= policy.get('min_valid_5',4),
                      liquidity_ok=mean is not None and mean >= policy.get('min_avg_amount',10_000_000),
                      signal_tradable=good[-1] and _positive(row['volume_lots']) and _positive(row['amount_cny']))
        result.append(dict(ts_code=code,trade_date=day,index_id=index_id if identity_ok else None,
                           valid_return_count=returns,valid_days_20=count20,valid_days_5=count5,
                           missing_mask_20=[not x for x in window_good],avg_amt_20=mean,
                           **checks,eligible=all(checks.values()),
                           exclusion_reasons=[k for k,v in checks.items() if not v],
                           evidence_reasons=[f"{x['requirement']}: {x['reason']}" for x in checked if x['status']!='verified']))
    if not result:
        return pl.DataFrame(schema={'ts_code':pl.String,'trade_date':pl.Date,'index_id':pl.String,'eligible':pl.Boolean})
    return pl.DataFrame(result, infer_schema_length=None)


def representative_step(rows: list[dict], state: dict, weekly_check: bool, signal_date, previous_market_date):
    """Update each index; streaks persist only across adjacent market dates."""
    signal_date, previous_market_date = _date(signal_date), _date(previous_market_date)
    if signal_date <= previous_market_date: raise InvalidData('invalid calendar adjacency')
    grouped = {}
    seen = set()
    for row in rows:
        code, idx, amount = row['ts_code'], row['index_id'], row['avg_amt_20']
        if not code or not idx or not _positive(amount) or code in seen: raise InvalidData('invalid representative row')
        seen.add(code); grouped.setdefault(idx, []).append(row)
    updated = deepcopy(state); selected = []
    for idx in sorted(set(updated) | set(grouped)):
        candidates = sorted(grouped.get(idx, []), key=lambda x:(-x['avg_amt_20'],x['ts_code']))
        if not candidates:
            updated.pop(idx, None); continue
        current = updated.get(idx, {}); incumbent = current.get('incumbent')
        lookup = {r['ts_code']:r for r in candidates}
        if incumbent not in lookup:
            incumbent = candidates[0]['ts_code']; streaks = {}
        else:
            previous = current.get('streaks', {}) if current.get('last_date') == previous_market_date else {}
            streaks = {r['ts_code']:previous.get(r['ts_code'],0)+1 for r in candidates if r['ts_code'] != incumbent and r['avg_amt_20'] >= 1.2*lookup[incumbent]['avg_amt_20']}
            winner = next((r['ts_code'] for r in candidates if streaks.get(r['ts_code'],0)>=5), None)
            if weekly_check and winner:
                incumbent = winner; streaks = {}
        challenger = next((r['ts_code'] for r in candidates if r['ts_code'] in streaks), None)
        updated[idx] = dict(incumbent=incumbent,challenger=challenger,streak=streaks.get(challenger,0),last_date=signal_date,streaks=streaks)
        selected.append(incumbent)
    return selected, updated
