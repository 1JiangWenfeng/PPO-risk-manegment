"""Independent reconstruction of the fixed C1 selection and allocation evidence."""
import math
from pathlib import Path
import numpy as np
import polars as pl
from . import cluster
from .trend_audit import _price_window, _weights, _compare_weights, audit_accounts
from ..etf.artifacts import read_json


def compare(actual, expected, label='evidence'):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys()!=expected.keys(): raise ValueError('cluster_audit:'+label)
        for key in expected: compare(actual[key],expected[key],label+'/'+str(key))
    elif isinstance(expected, list):
        if not isinstance(actual,list) or len(actual)!=len(expected): raise ValueError('cluster_audit:'+label)
        for i,(a,b) in enumerate(zip(actual,expected)): compare(a,b,label+'/'+str(i))
    elif isinstance(expected,float):
        if type(actual) not in (int,float) or not math.isfinite(actual) or not math.isclose(actual,expected,rel_tol=0,abs_tol=1e-12): raise ValueError('cluster_audit:'+label)
    elif actual!=expected: raise ValueError('cluster_audit:'+label)


def rebuild(data,cfg):
    """No production proxy selector, correlation, partition or selection calls."""
    calendar=sorted(data['calendar']['trade_date'].to_list())
    source={(r['date'],r['group_id']):r for r in data['returns'].to_dicts()}
    scores=data['reference_scores'].to_dicts(); masks={}; signals=[]; proxies_by_day={}
    for frame,keys in [(data['returns'],['date','group_id']),(data['reference_scores'],['date','group_id']),
                       (data['base_scores'],['date','group_id']),(data['eligible'],['date','ts_code']),
                       (data['calendar'],['trade_date']),(data['schedule'],['signal_date'])]:
        if frame.select(keys).is_duplicated().any() or any(frame[k].null_count() for k in keys): raise ValueError('cluster_audit:duplicate_keys')
    finite=lambda x:x is not None and math.isfinite(x)
    for day in sorted(data['schedule']['signal_date'].to_list()):
        if day not in calendar: raise ValueError('cluster_audit:signal_calendar')
        candidates=[r for r in data['eligible'].to_dicts() if r['date']==day and r['asset_type']=='industry' and r['group_id'] and r['proxy_eligible'] is True and finite(r['vol60']) and r['vol60']>0 and finite(r['amount20']) and r['amount20']>=0]
        proxies={}
        for r in sorted(candidates,key=lambda r:(r['group_id'],-r['amount20'],r['ts_code'])): proxies.setdefault(r['group_id'],r)
        proxies_by_day[day]=proxies
        rows=sorted([r for r in scores if r['date']==day],key=lambda r:(r['score'] is None,-r['score'] if r['score'] is not None else 0,r['group_id']))
        active={r['group_id'] for r in rows if r['valid'] is True}
        base={r['group_id'] for r in data['base_scores'].to_dicts() if r['date']==day and r['valid'] is True}
        if active!=base: raise ValueError('cluster_audit:candidates')
        groups=sorted(active&proxies.keys()); end=calendar.index(day)+1; window=calendar[max(0,end-60):end]; vectors={}
        for g in groups:
            records=[source.get((d,g),{}) for d in window]
            if len(window)!=60 or any(r.get('valid') is not True or not finite(r.get('daily_return')) or r['daily_return']<=-1 for r in records): raise ValueError('cluster_audit:window')
            x=np.array([r['daily_return'] for r in records]); x=x-np.mean(x)
            if not np.isfinite(x).all() or np.linalg.norm(x)==0 or len(set(r['daily_return'] for r in records))==1: raise ValueError('cluster_audit:variance')
            vectors[g]=x
        correlations=[]; distances={}
        for i,a in enumerate(groups):
            for b in groups[i+1:]:
                corr=float(np.clip(np.dot(vectors[a],vectors[b])/np.sqrt(np.dot(vectors[a],vectors[a])*np.dot(vectors[b],vectors[b])),-1,1))
                correlations.append(dict(left=a,right=b,correlation=corr)); distances[a,b]=1-corr
        parts=[[g] for g in groups]; merges=[]
        while len(parts)>1:
            options=[]
            for i,a in enumerate(parts):
                for b in parts[i+1:]: options.append((max(distances[tuple(sorted((x,y)))] for x in a for y in b),tuple(a),tuple(b)))
            distance,a,b=sorted(options)[0]
            if distance>0.2+1e-12: break
            merged=sorted(a+b); merges.append(dict(left=list(a),right=list(b),distance=distance,merged=merged))
            parts=sorted([p for p in parts if p!=list(a) and p!=list(b)]+[merged])
        membership={g:p[0] for p in parts for g in p}; selected=[]; original=[]; used=set(); reasons={}
        for r in rows:
            g=r['group_id']
            if r['valid'] is not True or not all(finite(r[k]) for k in ['score','return60','vol60']) or r['vol60']<=0: reason='invalid_score:'+(r['reason'] or 'invalid')
            elif g not in proxies: reason='no_eligible_proxy'
            elif r['return60']<=0: reason='non_positive_momentum'
            else:
                if len(original)<3: original.append(g)
                if membership[g] in used: reason='same_cluster'
                elif len(selected)==3: reason='rank_beyond_top3'
                else: reason='selected'; selected.append(g); used.add(membership[g])
            reasons[g]=reason; masks[day,g]=(reason=='selected',reason)
        signals.append(dict(signal_date=day.isoformat(),candidates=[dict(group_id=g,ts_code=proxies[g]['ts_code']) for g in groups],window_dates=[d.isoformat() for d in window],correlations=correlations,merges=merges,clusters=[dict(cluster_id=p[0],members=p) for p in parts],selected=selected,reasons=reasons,original_top3=original,added=sorted(set(selected)-set(original)),removed=sorted(set(original)-set(selected))))
    masked=[dict(r,valid=masks.get((r['date'],r['group_id']),(False,'not_signal_date'))[0],reason=masks.get((r['date'],r['group_id']),(False,'not_signal_date'))[1]) for r in scores]
    raw={}; sized={}; vol=[]
    for s in signals:
        day=next(d for d in proxies_by_day if d.isoformat()==s['signal_date']); proxies=proxies_by_day[day]
        vols={proxies[g]['ts_code']:proxies[g]['vol60'] for g in s['selected']}; remaining=len(vols)/3; active=dict(vols); w={}
        while active:
            denominator=sum(1/v for v in active.values()); proposed={c:remaining/v/denominator for c,v in active.items()}
            saturated=[c for c,v in proposed.items() if v>.5]
            if not saturated: w.update(proposed); break
            for c in saturated: w[c]=.5; remaining-=.5; active.pop(c)
        bond=data['treasury']; w[bond]=max(0.,1-sum(w.values())); raw[s['signal_date']]=w
        codes=sorted(vols); equity=sum(w[c] for c in codes); sigma=None; scale=0.; budget=0.; status='no_equity'
        if equity:
            R,_=_price_window(data,codes,day,60)
            if len(R)==60 and np.isfinite(R).all():
                sigma=float(np.std(R@np.array([w[c]/equity for c in codes]),ddof=1)*np.sqrt(252)); budget=min(equity,.1/sigma) if sigma>0 else equity; status='ok'
            else: status='incomplete_60_day_window_defensive'
            scale=budget/equity
        v={c:w[c]*scale for c in codes}; v[bond]=max(0.,1-sum(v.values())); sized[s['signal_date']]=v
        vol.append(dict(signal_date=s['signal_date'],base_equity=equity,equity_cap=budget,basket_vol=sigma,scale=scale,vol_status=status,codes=codes))
    return masked,dict(completed_fits=0,signals=signals),raw,sized,vol


def audit_cluster_run(out,cfg,root):
    out=Path(out)
    compare(read_json(out/'config.json'),cfg,'config')
    data=cluster.load_inputs(cfg,Path(root)); masked,evidence,raw,sized,vol=rebuild(data,cfg)
    actual=pl.read_parquet(out/'scores-cluster.parquet')
    expected=pl.DataFrame(masked,schema=data['reference_scores'].schema)
    if actual.columns!=expected.columns or actual.schema!=expected.schema: raise ValueError('cluster_audit:score_schema')
    compare(actual.to_dicts(),expected.to_dicts(),'masked_scores')
    compare(read_json(out/'cluster-evidence.json'),evidence,'clusters')
    _compare_weights(_weights(out/'base-targets.json'),raw,'cluster_raw_targets')
    _compare_weights(_weights(out/'vol-targets.json'),sized,'cluster_vol_targets')
    # Allocation diagnostics are evidence too, including the mask rejection reason.
    allocation=[]
    for signal in data['schedule'].sort('signal_date').to_dicts():
        day=signal['signal_date']; selected=next(s['selected'] for s in evidence['signals'] if s['signal_date']==day.isoformat())
        proxies={}
        eligible=[r for r in data['eligible'].to_dicts() if r['date']==day and r['asset_type']=='industry' and r['group_id'] and r['proxy_eligible'] is True and r['vol60'] is not None and np.isfinite(r['vol60']) and r['vol60']>0 and r['amount20'] is not None and np.isfinite(r['amount20']) and r['amount20']>=0]
        for r in sorted(eligible,key=lambda r:(r['group_id'],-r['amount20'],r['ts_code'])): proxies.setdefault(r['group_id'],r)
        denom=sum(1/proxies[g]['vol60'] for g in selected)
        for r in sorted([r for r in masked if r['date']==day],key=lambda r:(r['score'] is None,-r['score'] if r['score'] is not None else 0,r['group_id'])):
            g=r['group_id']; p=proxies.get(g); chosen=g in selected
            allocation.append(dict(signal_date=day,execute_date=signal['execute_date'],arm='rotation',group_id=g,ts_code=p['ts_code'] if p else None,reason='selected' if chosen else 'invalid_score:'+r['reason'],raw_weight=len(selected)/3/proxies[g]['vol60']/denom if chosen else 0.,weight=raw[day.isoformat()][p['ts_code']] if chosen else 0.))
    compare(pl.read_parquet(out/'allocation.parquet').to_dicts(),allocation,'allocation')
    compare(read_json(out/'vol-decisions.json'),vol,'vol_decisions')
    compare(read_json(out/'budgets.json'),{str(k):v for k,v in data['budgets'].items()},'budgets')
    checks=audit_accounts(out,dict(cfg,arms=['T0','T1']),data,sized)
    return dict(status='passed',completed_fits=0,signals_rebuilt=len(evidence['signals']),volatility_targets_rebuilt=len(sized),accounts=checks)
