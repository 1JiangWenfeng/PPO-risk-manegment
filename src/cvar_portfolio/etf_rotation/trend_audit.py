"""Read-only independent reconstruction of persisted trend research evidence."""
from bisect import bisect_right
from datetime import date
from decimal import Decimal
from itertools import combinations
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import linprog
from . import trend_contract
from .audit import audit_run
from ..etf.artifacts import read_json


def empirical_cvar(losses, alpha):
    x = np.sort(np.asarray(losses, dtype=float))[::-1]
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 < alpha < 1:
        raise ValueError('invalid_tail_sample')
    mass = len(x)*(1-alpha); whole = int(np.floor(mass))
    return float((x[:whole].sum()+(mass-whole)*x[min(whole,len(x)-1)])/mass)


def _require(ok, label):
    if not ok:
        raise ValueError('trend_audit:'+label)


def _close(a, b, label, tol=1e-12):
    _require(np.shape(a)==np.shape(b) and np.isfinite(a).all() and np.isfinite(b).all()
             and np.allclose(a,b,rtol=0,atol=tol), label)


def maximum_scale(R, base, bond_index, equity_mask, lower, upper, groups, budget, alpha):
    """Independent dense LP certificate; feasible scales need not start at zero."""
    R=np.asarray(R); base=np.asarray(base); m=len(R)
    delta=base*np.asarray(equity_mask); delta[bond_index]=-delta.sum()
    anchor=base-delta
    rows=[]; rhs=[]
    for j in range(m):
        row=np.zeros(m+2); row[0]=-R[j]@delta; row[1]=-1; row[j+2]=-1
        rows.append(row); rhs.append(R[j]@anchor)
    row=np.r_[0.,1.,np.full(m,1/(m*(1-alpha)))]; rows.append(row); rhs.append(budget)
    for i in range(len(base)):
        row=np.zeros(m+2); row[0]=delta[i]; rows.append(row); rhs.append(upper[i]-anchor[i])
        rows.append(-row); rhs.append(anchor[i]-lower[i])
    for ids in groups.values():
        row=np.zeros(m+2); row[0]=delta[ids].sum(); rows.append(row); rhs.append(.5-anchor[ids].sum())
    fit=linprog(np.r_[-1.,np.zeros(m+1)], A_ub=rows,b_ub=rhs,
                bounds=[(0,1),(None,None)]+[(0,None)]*m,method='highs')
    _require(fit.success,'maximum_scale_infeasible')
    return float(fit.x[0])


def _certify_scale(scale, identity, residual, tolerance, *lp_args):
    """Feasibility is in constraint units; identity has the global s <= 1 bound."""
    _require(0 <= scale <= 1, 'scale_range')
    _require(residual <= tolerance, 'target_constraints')
    if identity:
        _require(scale == 1., 'identity_scale')
        return
    # Projected targets still require the independent strict-budget LP optimum.
    _require(abs(scale-maximum_scale(*lp_args)) <= tolerance, 'maximum_scale')


def _price_window(data, codes, day, length, joint=False):
    dates=sorted(data['calendar']['trade_date'].to_list()); end=bisect_right(dates,day)
    prices={(r['trade_date'],r['ts_code']):r['unit_price'] for r in data['prices'].to_dicts()}
    rows=[]; used=[]
    for i in range(max(0,end-length),end):
        row=[]
        for c in codes:
            p=prices.get((dates[i-1],c)) if i else None; q=prices.get((dates[i],c))
            row.append(q/p-1 if p and q is not None else np.nan)
        if not joint or np.isfinite(row).all(): rows.append(row); used.append(dates[i].isoformat())
    return np.asarray(rows,dtype=float),used


def _weights(path):
    rows=read_json(path); result={r['signal_date']:r['weights'] for r in rows}
    _require(len(result)==len(rows),'duplicate_target_date')
    return result


def _compare_weights(actual, expected, label):
    _require(set(actual)==set(expected),label+'_dates')
    for d,w in expected.items():
        _require(set(actual[d])==set(w),label+'_codes')
        _close([float(actual[d][c]) for c in w],list(map(float,w.values())),label)


def audit_accounts(out, cfg, inputs, base):
    """Audit persisted accounts against source tables and independently sized base."""
    out=Path(out); bond=inputs['treasury']; signals=inputs['schedule'].to_dicts()
    expected={r['signal_date'].isoformat():r['execute_date'].isoformat() for r in signals}
    checks={}; tol=cfg['tolerance']
    for arm in ['T0','T1']:
        dest=out/(arm+'__cost_0.0005'); frozen=read_json(dest/'audit-inputs.json')
        _require(frozen==inputs['frozen'],'frozen_inputs')
        _require(frozen['cost']=='0.0005','cost')
        _require(read_json(dest/'status.json')['status']=='completed','account_status')
        account=read_json(dest/'account.json'); ledger={r['date']:r for r in account['ledger']}
        audit=audit_run(dest); _require(audit.get('metrics_audit')=='passed','account_metrics')
        targets=_weights(dest/'targets.json'); _require(set(targets)==set(expected),'signal_dates')
        if arm=='T0':
            _compare_weights(targets,base,'T0_targets'); checks[arm]=audit; continue
        contracts={r['signal_date']:r for r in read_json(dest/'risk-contracts.json')}
        records={r['signal_date']:r for r in read_json(dest/'risk-audit.json')}
        decisions={r['signal_date']:r for r in read_json(dest/'decisions.json')}
        _require(set(contracts)==set(records)==set(decisions)==set(expected),'risk_dates')
        states=read_json(dest/'states.json'); state_dates=[]
        for state in states:
            day=state['signal_date']; state_dates.append(day)
            if day not in ledger:
                predecessors=[r['date'] for r in frozen['next_date'] if r['next_date']==frozen['days'][0]]
                _require(predecessors==[day] and day==min(expected) and day<frozen['days'][0], 'missing_prefix_ledger')
                _require(Decimal(state['nav'])==Decimal(frozen['initial_cash']), 'initial_prefix_nav')
                _require(state['weights']=={'__cash__':1.}, 'initial_prefix_weights')
                _require(not any(p['date']==day for p in account['positions']), 'initial_prefix_positions')
                continue
            row=ledger[day]; _require(Decimal(state['nav'])==Decimal(row['nav']),'prefix_nav')
            w={p['ts_code']:float(p['value'])/float(row['nav']) for p in account['positions'] if p['date']==day}
            w['__cash__']=float(row['actual_cash'])
            _close([w.get(c,0) for c in set(w)|set(state['weights'])],
                   [state['weights'].get(c,0) for c in set(w)|set(state['weights'])],'prefix_weights')
        _require(set(state_dates)==set(expected) and len(state_dates)==len(expected),'prefix_dates')
        for day,execution in expected.items():
            contract=contracts[day]; record=records[day]; detail=decisions[day]
            with np.load(dest/f'risk-{day}.npz',allow_pickle=False) as z:
                codes=z['codes'].tolist(); _require(codes==contract['codes'] and codes[-1]=='__cash__','risk_codes')
                R,dates=_price_window(inputs,codes[:-1],date.fromisoformat(day),cfg['risk_window'],True)
                R=np.column_stack([R,np.zeros(len(R))])
                _require(len(R)>=cfg['min_joint_scenarios'] and dates==z['dates'].tolist(),'scenario_dates')
                _close(z['returns'],R,'source_scenarios',1e-14)
                t=np.array([float(targets[day].get(c,0)) for c in codes]); t[-1]=float(1-sum(map(Decimal,targets[day].values()),Decimal(0)))
                _close(z['target'],t,'saved_target')
                row=ledger[execution]; actual={p['ts_code']:float(p['value'])/float(row['nav']) for p in account['positions'] if p['date']==execution}
                actual['__cash__']=float(row['actual_cash']); _require(set(actual)<=set(codes),'actual_codes')
                _close(z['actual'],[actual.get(c,0) for c in codes],'actual_weights')
                budget=inputs['budgets'][int(execution[:4])]
                _close([budget],[contract['budget']],'source_budget')
                _close([budget],[record['budget']],'risk_record_budget')
                _require(record['codes']==codes,'risk_record_codes')
                eq=np.array(contract['equity_mask']); b=np.array([float(base[day].get(c,0)) for c in codes]); b[-1]=1-b[:-1].sum()
                # Rebuild the bound contract from source quotes and final prefix holdings.
                quotes=next(r['quotes'] for r in frozen['market'] if r['date']==day)
                positions=[p for p in account['positions'] if p['date']==day]
                state=next(s for s in states if s['signal_date']==day)
                current=state['weights']; nav=float(state['nav'])
                selected={c for c,w in base[day].items() if float(w)>0}
                expected_codes=sorted(selected|{bond}|{c for c,w in current.items() if c!='__cash__' and w>0})+['__cash__']
                _require(codes==expected_codes,'source_risk_codes')
                lo=np.zeros(len(codes)); hi=np.ones(len(codes))
                group_map={p['ts_code']:p['group_id'] for p in positions if p['asset_type']=='equity'}
                for c in selected-{bond}: group_map[c]=quotes[c]['group_id']
                groups={}
                for i,c in enumerate(codes[:-1]):
                    q=quotes.get(c,{})
                    if not all(q.get(k) for k in ['observed','valid','tradable']): lo[i]=hi[i]=current.get(c,0)
                    for p in positions:
                        if p['ts_code']==c: lo[i]=max(lo[i],max(0.,float(p['units'])-float(p['sellable']))*float(p['price'])/nav)
                    if c not in selected and c!=bond: hi[i]=lo[i]
                    if c in group_map: groups.setdefault(group_map[c],[]).append(i)
                _close(z['lower'],lo,'source_lower'); _close(z['upper'],hi,'source_upper')
                _close(eq,[int(c in group_map) for c in codes],'source_equity_mask')
                _require(groups==contract['groups'],'source_groups')
                _close([contract['equity_cap']],[eq@b],'source_equity_cap')
                delta=b*eq; delta[codes.index(bond)]=-delta.sum(); anchor=b-delta
                scale=detail['scale']; _require(0<=scale<=1,'scale_range'); _close(t,anchor+scale*delta,'radial_weights')
                for key,w in [('target',t),('actual',z['actual'])]:
                    value=empirical_cvar(-R@w,cfg['alpha']); _close([value],[record[key+'_cvar']],key+'_cvar')
                    _require(record[key+'_violation']==(value>budget+tol),key+'_violation')
                residual=max(abs(t.sum()-1),float(np.max(z['lower']-t)),float(np.max(t-z['upper'])),float(eq@t-contract['equity_cap']),empirical_cvar(-R@t,cfg['alpha'])-budget,max((t[ids].sum()-.5 for ids in contract['groups'].values()),default=0))
                _require(residual<=tol,'target_constraints'); _close([residual],[record['target_residual']],'target_residual')
                _close([empirical_cvar(-R@b,cfg['alpha'])],[detail['base_cvar']],'base_cvar')
                _close([empirical_cvar(-R@t,cfg['alpha']),budget,float(np.abs(t-b).sum()),eq@b],
                       [detail['cvar'],detail['budget'],detail['target_distance'],detail['equity_cap']],'decision_evidence')
                _require(detail['selected_codes']==sorted(selected-{bond}),'selected_codes')
                _require(detail['identity']==(detail['solver_status']=='identity_feasible'),'identity_status')
                _certify_scale(scale,detail['identity'],residual,tol,
                    R,b,codes.index(bond),eq,z['lower'],z['upper'],contract['groups'],budget,cfg['alpha'])
                _require(record['execute_date']==execution and record['latest_scenario']==dates[-1] and record['scenarios']==len(R),'risk_metadata')
        checks[arm]=dict(account=audit,scenarios_rebuilt=len(expected),maximum_scale_checks=len(expected),prefix_states=len(states))
    return checks


def _signal_rebuild(data):
    """Independent windows/NAV/ranks; NumPy float64 means fix exact sign semantics.

    The frozen environment also binds the reduction implementation. Sequential
    Python sums are not interchangeable at equal SMAs: no epsilon is applied.
    """
    from .signals import SCORE_SCHEMA
    days=sorted(data['calendar']['trade_date'].to_list()); raw=[]; scores=[]; details=[]
    source={(r['date'],r['group_id']):r for r in data['returns'].to_dicts()}
    for group in sorted(data['returns']['group_id'].unique().to_list()):
        first=min(d for d,g in source if g==group)
        first_index=bisect_right(days,first)-1
        for day in days:
            if day<first: continue
            end=bisect_right(days,day); window=days[max(first_index,end-60):end]
            values=[source.get((d,group),{}) for d in window]
            valid=len(window)==60 and all(r.get('valid') is True and r.get('daily_return') is not None and np.isfinite(r['daily_return']) and r['daily_return']>-1 for r in values)
            numeric={k:None for k in ['order_raw','gap_raw','direction_raw',*[f'ma{n}' for n in [5,10,20,60]],*[f'prev_ma{n}' for n in [5,10,20,60]]]}
            reason='insufficient_history' if len(window)<60 else 'invalid_window'
            if valid:
                p=[1.]
                for r in values: p.append(p[-1]*(1+r['daily_return']))
                prices=np.asarray(p,dtype=np.float64)
                now={n:float(prices[len(p)-n:].mean()) for n in [5,10,20,60]}
                prev={n:float(prices[len(p)-n-1:-1].mean()) for n in [5,10,20,60]}
                numeric.update({f'ma{n}':v for n,v in now.items()}); numeric.update({f'prev_ma{n}':v for n,v in prev.items()})
                numeric.update(order_raw=float(sum(np.sign(now[a]-now[b]) for a,b in combinations(now,2))),gap_raw=float(np.asarray([now[a]/now[b]-1 for a,b in [(5,10),(10,20),(20,60)]],dtype=np.float64).mean()),direction_raw=float(sum(np.sign(now[n]-prev[n]) for n in now)))
                valid=all(np.isfinite(v) for v in numeric.values()); reason='valid' if valid else 'nonfinite_feature'
            raw.append(dict(date=day,group_id=group,**numeric,valid=valid,reason=reason))
    features={(r['date'],r['group_id']):r for r in raw}
    for signal in data['schedule'].to_dicts():
        day=signal['signal_date']; proxies={}
        eligible=[r for r in data['eligible'].to_dicts() if r['date']==day and r['asset_type']=='industry' and r['group_id'] and r['proxy_eligible'] is True and r['vol60'] is not None and np.isfinite(r['vol60']) and r['vol60']>0 and r['amount20'] is not None and np.isfinite(r['amount20']) and r['amount20']>=0]
        for r in sorted(eligible,key=lambda r:(r['group_id'],-r['amount20'],r['ts_code'])): proxies.setdefault(r['group_id'],r)
        base={r['group_id']:r for r in data['base_scores'].to_dicts() if r['date']==day}
        candidate={g for g,r in base.items() if r['valid'] is True}&proxies.keys()
        reference={r['group_id'] for r in data['reference_scores'].to_dicts() if r['date']==day and r['valid']}
        _require(candidate==reference,'reference_candidates')
        ranked={}
        for g in candidate:
            row=features.get((day,g)); _require(row is not None and row['valid'],'candidate_feature')
            ranks={}
            for field in ['order','gap','direction']:
                x=row[field+'_raw']; vals=[features[(day,h)][field+'_raw'] for h in candidate]
                rank=1+sum(v<x for v in vals)+.5*(sum(v==x for v in vals)-1)
                ranks[field+'_rank']=(rank-1)/(len(vals)-1)-.5 if len(vals)>1 else 0.
            ranked[g]=dict(ranks,score=float(np.asarray(list(ranks.values()),dtype=np.float64).mean()))
        for g,r in sorted(base.items()):
            scores.append(dict(r,score=ranked[g]['score'] if g in candidate else None,valid=g in candidate,reason='valid' if g in candidate else 'no_eligible_proxy' if g not in proxies else 'base_invalid'))
        for g in set(base)|{g for d,g in features if d==day}|set(proxies)|reference:
            f=features.get((day,g),{})
            details.append(dict(date=day,group_id=g,eligible=g in candidate,
                raw_valid=f.get('valid'),raw_reason=f.get('reason'),base_valid=base.get(g,{}).get('valid',False),
                reason='eligible' if g in candidate else 'no_eligible_proxy' if g not in proxies else 'missing_base_score' if g not in base else 'base_invalid',
                **{k:f.get(k) for k in ['order_raw','gap_raw','direction_raw']},
                ts_code=proxies[g]['ts_code'] if g in proxies else None,**(ranked[g] if g in candidate else dict(order_rank=None,gap_rank=None,direction_rank=None,score=None))))
    return raw,pl.DataFrame(scores,schema=SCORE_SCHEMA),details


def _check_table(path, expected, fields, label):
    actual=pl.read_parquet(path).to_dicts(); key=lambda r:(r['date'],r['group_id'])
    a={key(r):r for r in actual}; e={key(r):r for r in expected}
    _require(len(a)==len(actual) and set(a)==set(e),label+'_keys')
    for k,r in e.items():
        for field in fields:
            x,y=a[k][field],r[field]
            if isinstance(y,float): _close([x],[y],label+'_'+field)
            else: _require(x==y,label+'_'+field)


def audit_trend_run(out: Path, cfg: dict, repo_root: Path) -> dict:
    """Pre-seal audit: final manifest and production day gates belong to T08."""
    out=Path(out); _require(read_json(out/'config.json')==cfg,'config')
    data=trend_contract.load_inputs(cfg,Path(repo_root))
    raw,scores,detail=_signal_rebuild(data)
    _check_table(out/'trend-features.parquet',raw,list(raw[0].keys())[2:],'feature')
    _check_table(out/'scores-trend.parquet',scores.to_dicts(),[c for c in scores.columns if c not in ['date','group_id']],'score')
    _check_table(out/'trend-candidates.parquet',detail,[k for k in detail[0] if k not in ['date','group_id']],'candidate')
    # Allocation is reconstructed here, rather than delegating to the production allocator.
    raw_targets={}; sized={}; bond=data['treasury']
    candidate={(r['date'],r['group_id']):r for r in detail}
    proxy={(r['date'],r['ts_code']):r for r in data['eligible'].to_dicts()}
    for signal in data['schedule'].to_dicts():
        day=signal['signal_date']; chosen=[r for r in scores.to_dicts() if r['date']==day and r['valid'] and r['return60']>0 and np.isfinite(r['vol60']) and r['vol60']>0]
        chosen=sorted(chosen,key=lambda r:(-r['score'],r['group_id']))[:3]
        vols={candidate[(day,r['group_id'])]['ts_code']:proxy[(day,candidate[(day,r['group_id'])]['ts_code'])]['vol60'] for r in chosen}
        equity=len(chosen)/3; active=dict(vols); w={}; remaining=equity
        while active:
            inverse={c:1/v for c,v in active.items()}; total=sum(inverse.values()); proposed={c:remaining*v/total for c,v in inverse.items()}; over=[c for c,v in proposed.items() if v>.5]
            if not over: w.update(proposed); break
            for c in over: w[c]=.5; remaining-=.5; del active[c]
        w[bond]=max(0.,1-sum(w.values())); raw_targets[day.isoformat()]=w
        codes=sorted(vols); E=sum(w[c] for c in codes); scale=0.
        if E:
            R,_=_price_window(data,codes,day,60)
            if len(R)==60 and np.isfinite(R).all():
                sigma=np.std(R@np.array([w[c]/E for c in codes]),ddof=1)*np.sqrt(252)
                scale=min(E,.1/sigma)/E if sigma>0 else 1.
        v={c:w[c]*scale for c in codes}; v[bond]=max(0.,1-sum(v.values())); sized[day.isoformat()]=v
    _compare_weights(_weights(out/'base-targets.json'),raw_targets,'raw_targets')
    _compare_weights(_weights(out/'vol-targets.json'),sized,'vol_targets')
    checks=audit_accounts(out,cfg,data,sized)
    return dict(status='passed',features_rebuilt=len(raw),candidates_rebuilt=len(detail),rank_checks=sum(r['eligible'] for r in detail)*3,volatility_targets_rebuilt=len(sized),accounts=checks)
