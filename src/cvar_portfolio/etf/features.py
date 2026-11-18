"""Point-in-time ETF factor registry; values are raw, never imputed."""
from math import isfinite
import numpy as np
import polars as pl
from .contracts import FEATURE_NAMES, InvalidData
from .config import validate_feature_semantics
from .evidence import _date, _time


def daily_returns(prices: np.ndarray) -> np.ndarray:
    """Adjacent calendar-day price ratios; missing observations never compress time."""
    p = np.asarray(prices, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p[1:]) & np.isfinite(p[:-1]) & (p[1:] > 0) & (p[:-1] > 0)
    out[1:] = np.divide(p[1:], p[:-1], out=np.full(max(len(p)-1, 0), np.nan), where=valid) - 1
    return out


def compute_features(panel: pl.DataFrame, universe: pl.DataFrame, calendar, policy: dict) -> pl.DataFrame:
    """Calculate D06c factors on an explicitly selected representative universe.

    universe contains trade_date, ts_code and optionally index_id, eligible and
    selected. It must already identify at most one representative per index/date;
    optional boolean flags filter rows. Input panel uses trade_date, signal_as_of,
    price_available_at, return_valid, total_return_close, high, low, close and
    amount_cny. Timestamps must be timezone-aware. Prices and amounts must have
    already passed the caller's evidence gate; this function does not certify them.

    ret_n=P_t/P_(t-n)-1; ma_gap_n=P_t/mean(P_n)-1; vol_n is sample
    std(r_n, ddof=1); downside_n=sqrt(mean(min(r_n,0)^2)); mdd_n
    is max(1-P/cumulative_max(P)) over n+1 prices. range_mean_n is
    mean((H-L)/C); close_position=(C-L)/(H-L). log_amt_20 is
    log1p(mean(A_20)/1 yuan); amount ratios are mean(A_5)/mean(A_20),
    mean(A_20)/mean(A_60), and A_t/mean(A_20). illiq_20 is
    mean(abs(r)/(A/1e6 yuan)). Cross-sectional return ranks use average
    ties and (rank-1)/(N-1) within the selected universe, before any S_t filter.
    Means need 4/18/54 observations in 5/20/60 calendar-day windows
    by default; policy.minimum_observations overrides those proposed thresholds.
    Event-invalid observations break endpoint returns. A late quote breaks
    endpoint returns unless event_mapping_available_at explicitly proves the
    event mapping was known by the cutoff. Missing quotes do not break them;
    late endpoints remain unavailable. All outputs retain missing values.
    """
    validate_feature_semantics(policy)
    required = {'trade_date','ts_code','signal_as_of','price_available_at','return_valid','total_return_close','high','low','close','amount_cny'}
    if not required <= set(panel.columns) or not {'trade_date','ts_code'} <= set(universe.columns):
        raise InvalidData('feature inputs lack required fields')
    days = [_date(x) for x in calendar]
    if days != sorted(set(days)): raise InvalidData('calendar must be strictly increasing and unique')
    pos = {d:i for i,d in enumerate(days)}
    quotes = {}
    for row in panel.to_dicts():
        key = (row['ts_code'], _date(row['trade_date']))
        if key in quotes or key[1] not in pos: raise InvalidData('duplicate or off-calendar quote')
        quotes[key] = row
    chosen = []
    seen, indices = set(), set()
    for row in universe.to_dicts():
        if ('eligible' in row and row['eligible'] is not True) or ('selected' in row and row['selected'] is not True): continue
        day = _date(row['trade_date']); key = (row['ts_code'],day)
        if day not in pos or key in seen: raise InvalidData('duplicate or off-calendar representative')
        seen.add(key)
        if 'index_id' in row:
            idx = row['index_id']
            if not idx or (day,idx) in indices: raise InvalidData('representative universe must be unique per index')
            indices.add((day,idx))
        chosen.append(key)
    thresholds = {5:4,10:8,20:18,60:54}
    thresholds.update({int(k):int(v) for k,v in policy.get('minimum_observations', {}).items()})
    if any(n not in thresholds or not 1 <= thresholds[n] <= n for n in (5,20,60)):
        raise InvalidData('invalid window thresholds')
    count_names = [f'{kind}_valid_{n}' for kind in ('price','return','range','amount','illiq') for n in (5,20,60)]
    schema = {'signal_date':pl.Date,'ts_code':pl.String, **{x:pl.Float64 for x in FEATURE_NAMES},
              'valid_count':pl.Int64, **{x:pl.Int64 for x in count_names}}
    results = []
    def number(x, positive=False, nonnegative=False):
        try: v = float(x)
        except (ValueError, TypeError): return np.nan
        return v if isfinite(v) and (not positive or v>0) and (not nonnegative or v>=0) else np.nan
    for code, day in sorted(chosen, key=lambda x:(x[1],x[0])):
        current = quotes.get((code,day))
        if current is None: raise InvalidData('representative lacks signal-day panel row')
        try: cutoff = _time(current['signal_as_of'])
        except (ValueError,TypeError) as e: raise InvalidData('invalid signal cutoff') from e
        i=pos[day]; start=max(0,i-60); length=i-start+1
        p=np.full(length,np.nan); a=p.copy(); rng=p.copy(); closepos=np.nan; barrier=np.zeros(length,dtype=bool)
        for j,d in enumerate(days[start:i+1]):
            q=quotes.get((code,d))
            if q is None: continue
            try: available = _time(q['price_available_at']) <= cutoff
            except (ValueError,TypeError): available = False
            event_invalid = (q['return_valid'] is not True or
                             bool(q.get('event_invalid_reason')) or bool(q.get('return_invalid_reason')))
            barrier[j] = event_invalid
            if not available:
                try: mapping_known = _time(q['event_mapping_available_at']) <= cutoff
                except (KeyError, ValueError, TypeError): mapping_known = False
                barrier[j] = event_invalid or not mapping_known
                continue
            if not event_invalid: p[j]=number(q['total_return_close'],positive=True)
            a[j]=number(q['amount_cny'],nonnegative=True)
            h=number(q['high'],positive=True); l=number(q['low'],positive=True); c=number(q['close'],positive=True)
            if np.isfinite(h+l+c) and l<=c<=h:
                rng[j]=(h-l)/c
                if j==length-1 and h>l: closepos=(c-l)/(h-l)
        ret=daily_returns(p); illiq=np.divide(np.abs(ret),a/1e6,out=np.full(length,np.nan),where=a>0)
        values={name:np.nan for name in FEATURE_NAMES}; counts={}
        arrays={'price':p,'return':ret,'range':rng,'amount':a,'illiq':illiq}
        for kind,arr in arrays.items():
            for n in (5,20,60): counts[f'{kind}_valid_{n}']=int(np.isfinite(arr[-n:]).sum())
        def mean(arr,n):
            window=arr[-n:]; good=window[np.isfinite(window)]
            return float(good.mean()) if len(window)==n and len(good)>=thresholds[n] else np.nan
        for n in (1,5,10,20,60):
            if length>n and np.isfinite(p[-1]) and np.isfinite(p[-n-1]) and not barrier[-n-1:].any(): values[f'ret_{n}']=p[-1]/p[-n-1]-1
        for n in (5,20,60):
            avg=mean(p,n)
            if np.isfinite(p[-1]) and avg>0: values[f'ma_gap_{n}']=p[-1]/avg-1
        for n in (20,60):
            window=ret[-n:]; good=window[np.isfinite(window)]
            if len(window)==n and len(good)>=max(2,thresholds[n]):
                values[f'vol_{n}']=float(np.std(good,ddof=1)); values[f'downside_{n}']=float(np.sqrt(np.mean(np.minimum(good,0)**2)))
            path=p[-n-1:]
            if len(path)==n+1 and np.isfinite(path).all(): values[f'mdd_{n}']=float(np.max(1-path/np.maximum.accumulate(path)))
        for n in (5,20): values[f'range_mean_{n}']=mean(rng,n)
        values['close_position']=closepos
        a5,a20,a60=(mean(a,n) for n in (5,20,60))
        if np.isfinite(a20) and a20>=0: values['log_amt_20']=np.log1p(a20)
        if a20>0: values['amt_ratio_5_20']=a5/a20; values['amt_today_ratio_20']=a[-1]/a20
        if a60>0: values['amt_ratio_20_60']=a20/a60
        values['illiq_20']=mean(illiq,20)
        results.append(dict(signal_date=day,ts_code=code,**values,**counts))
    groups = {}
    for row in results: groups.setdefault(row['signal_date'], []).append(row)
    for group in groups.values():
        for n in (20,60):
            valid=sorted((r for r in group if np.isfinite(r[f'ret_{n}'])),key=lambda r:r[f'ret_{n}'])
            if len(valid)<2: continue
            k=0
            while k<len(valid):
                end=k+1
                while end<len(valid) and valid[end][f'ret_{n}']==valid[k][f'ret_{n}']: end+=1
                for row in valid[k:end]: row[f'ret_rank_{n}']=(k+(end-k-1)/2)/(len(valid)-1)
                k=end
    for row in results:
        row['valid_count']=sum(np.isfinite(row[x]) for x in FEATURE_NAMES)
        for x in FEATURE_NAMES:
            if not np.isfinite(row[x]): row[x]=None
    return pl.DataFrame(results,schema=schema) if results else pl.DataFrame(schema=schema)
