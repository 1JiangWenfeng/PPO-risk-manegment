"""Independent Decimal replay. Does not import the production account/executor.

Disk convention v1: account.json is the entire simulate_rotation result;
audit-inputs.json contains initial_cash/cost/unit_step strings, schedule rows,
market [{date: ISO, quotes: {code: quote}}], next_date [{date, next_date}],
and days [ISO,...] (complete causal phase open-day sequence).
Dates are ISO strings, Decimal amounts strings; booleans stay JSON booleans.
Full audit additionally reads metrics.parquet, the exact report input.
No original market files are opened. Low-level replay proves only the ledger.
"""
from datetime import date
from decimal import Decimal, localcontext
import json
import math
import statistics
from pathlib import Path
import numpy as np
import polars as pl

D=Decimal
ZERO=D(0)
TOL=D('0.000001')


def _decimal(v):
    try:
        result=D(str(v))
    except Exception as exc:
        raise ValueError('invalid decimal') from exc
    if not result.is_finite():
        raise ValueError('nonfinite amount')
    return result


def _same(actual, expected, label, tolerance=ZERO):
    if abs(_decimal(actual)-expected)>tolerance:
        raise ValueError('incorrect '+label)


def _priority(o):
    return (o['side']=='buy', -_decimal(o.get('target_weight',0)) if o['side']=='buy' else ZERO, o['ts_code'],o['order_id'])


def replay_account(orders: pl.DataFrame, fills: pl.DataFrame, positions: pl.DataFrame,
                   ledger: pl.DataFrame, initial_cash: D, cost: D,
                   market: dict, schedule: pl.DataFrame, *, diagnostics=None,
                   next_date=None, unit_step=D('.00000001'), days=None,
                   metrics: pl.DataFrame | None=None) -> dict:
    """Every order has exactly one receipt, except explicitly canceled holidays.

    next_date is mandatory for a real execution, including terminal buys. It is
    calendar evidence, never inferred from later prices or account rows.
    """
    if days is not None and ledger.get_column('date').to_list() != days:
        raise ValueError('incomplete account day sequence')
    with localcontext() as ctx:
        ctx.prec=80
        return _replay(orders.to_dicts(),fills.to_dicts(),positions.to_dicts(),ledger.to_dicts(),
                       _decimal(initial_cash),_decimal(cost),market,schedule.to_dicts(),
                       [] if diagnostics is None else diagnostics.to_dicts(),next_date or {},_decimal(unit_step),metrics)


def _replay(orders,fills,positions,ledger,cash,cost,market,schedule,diagnostics,next_date,step,metrics):
    if cash<=0 or not ZERO<=cost<1 or step<=0:
        raise ValueError('invalid account parameters')
    initial=cash
    if not ledger: raise ValueError('incomplete account')
    days=[r['date'] for r in ledger]
    if any(type(d) is not date for d in days) or days!=sorted(set(days)):
        raise ValueError('invalid ledger dates')
    pairs={(r['signal_date'],r['execute_date']) for r in schedule}
    if len(pairs)!=len(schedule) or any(s>=e for s,e in pairs): raise ValueError('invalid schedule')
    ids=[o['order_id'] for o in orders]
    if len(set(ids))!=len(ids): raise ValueError('duplicate orders')
    if any(f['order_id'] not in ids for f in fills): raise ValueError('unmatched fill')
    if len({f['order_id'] for f in fills})!=len(fills): raise ValueError('duplicate fills')
    receipts={f['order_id']:f for f in fills}
    cancelled={}
    for d in diagnostics:
        if d.get('reason')=='calendar_execution_cancelled':
            e=d.get('execute_date')
            if e in days or d.get('date')!=e or e in cancelled or e not in {ex for _,ex in pairs} or not days[0]<=e<=days[-1]:
                raise ValueError('invalid holiday cancellation')
            cancelled[e]=d.get('order_ids',[])
    batches={}
    for o in orders:
        s,e=o['signal_date'],o['execute_date']
        if (s,e) not in pairs or not days[0]<=e<=days[-1]: raise ValueError('order outside schedule')
        if o['side'] not in ('buy','sell') or _decimal(o['quantity'])<=0: raise ValueError('invalid order')
        signal_quote=market.get(s,{}).get(o['ts_code'],{})
        if not _tradable(signal_quote): raise ValueError('order uses unavailable signal quote')
        if _decimal(o['quantity'])%step: raise ValueError('nonfixed order units')
        batches.setdefault(e,[]).append(o)
        if e not in days:
            if o['order_id'] not in cancelled.get(e,[]) or o['order_id'] in receipts:
                raise ValueError('missing holiday cancellation')
        elif o['order_id'] not in receipts: raise ValueError('missing order receipt')
    for e,ids_cancelled in cancelled.items():
        if set(ids_cancelled)!={o['order_id'] for o in batches.get(e,[])} or len(ids_cancelled)!=len(set(ids_cancelled)):
            raise ValueError('incorrect cancellation membership')
    # Receipt sequence is observable: rejecting an unaffordable later order must
    # not become a different first order through a silent sort in this auditor.
    expected=[o['order_id'] for e in sorted(batches) if e in days for o in sorted(batches[e],key=_priority)]
    if [f['order_id'] for f in fills]!=expected: raise ValueError('incorrect execution priority')
    pos_by_day={}
    for p in positions:
        key=(p['date'],p['ts_code'])
        if p['date'] not in days or key in pos_by_day: raise ValueError('duplicate/outside position')
        pos_by_day[key]=p
    held={}; sellable={}; pending=[]; marks={}; classifications={}; max_error=ZERO
    nav_path=[]
    # Seed caches only from the initial predecessor signal, as T08 does.
    predecessor={s for s,e in pairs if s<days[0]<=e<=days[-1]}
    for day in sorted(set(days)|predecessor):
        index=days.index(day) if day in days else -1
        observations=market.get(day,{})
        for code,q in observations.items():
            if q.get('asset_type') is not None: classifications[code]=(q['asset_type'],q.get('group_id'))
            if q.get('observed',False) and _valid(q): marks[code]=(_decimal(q['price']),day,index)
        for code,q in held.items():
            observed=observations.get(code,{})
            if q>0 and (observed.get('terminated_unsettled',False) or (observed.get('observed',False) and not _valid(observed))):
                raise ValueError('invalid held market observation')
        remaining=[]
        for settle,code,q in pending:
            if settle<=day: sellable[code]=sellable.get(code,ZERO)+q
            else: remaining.append((settle,code,q))
        pending=remaining
        for o in sorted(batches.get(day,[]),key=_priority):
            if day not in days: continue
            settle=next_date.get(day)
            if type(settle) is not date or settle<=day: raise ValueError('missing next settlement date')
            f=receipts[o['order_id']]
            for key in ('signal_date','execute_date','ts_code','side'):
                if f.get(key)!=o[key]: raise ValueError('receipt changed '+key)
            if f.get('date')!=day: raise ValueError('incorrect execution date')
            quantity=_decimal(o['quantity']); _same(f['quantity'],quantity,'frozen quantity')
            if 'target_weight' in f: _same(f['target_weight'],_decimal(o['target_weight']),'receipt weight')
            quote=observations.get(o['ts_code'],{}); code=o['ts_code']; side=o['side']
            reason=None; price=None
            if not _tradable(quote): reason='trading_disabled'
            else:
                price=_decimal(quote['price'])
                if side=='buy' and quantity%step: reason='invalid_lot'
                elif side=='buy' and quantity*price*(1+cost)>cash: reason='insufficient_cash'
                elif side=='sell' and (quantity>held.get(code,ZERO) or quantity>sellable.get(code,ZERO)): reason='insufficient_sellable'
            if f.get('status')!=('rejected' if reason else 'filled') or f.get('reason')!=reason:
                raise ValueError('incorrect execution/rejection decision')
            if price is None:
                if f.get('price') is not None: raise ValueError('unavailable execution price')
            else: _same(f['price'],price,'execution price')
            if reason:
                _same(f['fee'],ZERO,'rejected fee'); _same(f['notional'],ZERO,'rejected notional')
                continue
            notional=quantity*price; fee=notional*cost
            _same(f['notional'],notional,'notional',TOL); _same(f['fee'],fee,'fee',TOL)
            if side=='buy':
                cash-=notional+fee; held[code]=held.get(code,ZERO)+quantity
                pending.append((settle,code,quantity))
            else:
                cash+=notional-fee; held[code]-=quantity; sellable[code]-=quantity
            if cash<0 or held[code]<0: raise ValueError('borrowing/shorting')
        if day not in days: continue
        expected_codes={c for c,q in held.items() if q>0}
        if {c for d,c in pos_by_day if d==day}!=expected_codes: raise ValueError('missing/extra held position')
        values={'equity':ZERO,'treasury':ZERO,'unclassified':ZERO}; groups={}; nav=cash
        for code in expected_codes:
            if code not in marks: raise ValueError('missing mark')
            p=pos_by_day[day,code]; price,asof,observed_index=marks[code]
            if p['price_as_of']!=asof or asof>day: raise ValueError('incorrect valuation time')
            if p['stale_days']!=max(0,index-observed_index): raise ValueError('incorrect stale age')
            for key,amount in [('units',held[code]),('sellable',sellable.get(code,ZERO)),('price',price),('value',held[code]*price)]:
                _same(p[key],amount,'position '+key,TOL if key=='value' else ZERO)
            kind,group=classifications.get(code,('unclassified',None))
            if p.get('asset_type')!=kind or p.get('group_id')!=group: raise ValueError('incorrect retained classification')
            bucket=kind if kind in values else 'unclassified'; value=held[code]*price
            values[bucket]+=value; nav+=value
            if group is not None: groups[group]=groups.get(group,ZERO)+value
        row=ledger[days.index(day)]
        for key,v in [('cash',cash),('nav',nav)]:
            max_error=max(max_error,abs(_decimal(row[key])-v)); _same(row[key],v,'daily '+key,TOL)
        for kind,v in values.items():
            if 'actual_'+kind in row: _same(row['actual_'+kind],v/nav,'actual '+kind,D('1e-10'))
        if 'actual_cash' in row: _same(row['actual_cash'],cash/nav,'cash exposure',D('1e-10'))
        if 'actual_groups' in row:
            actual={g:v for g,v in (row['actual_groups'] or {}).items() if v is not None}
            if set(actual)!=set(groups): raise ValueError('incorrect held groups')
            for g,v in groups.items(): _same(actual[g],v/nav,'group exposure',D('1e-10'))
        nav_path.append(float(nav))
    result=dict(status='passed',days=len(days),orders=len(orders),fills=len(fills),
                max_ledger_error=str(max_error),cash=str(cash),units={c:str(q) for c,q in held.items() if q>0},
                audit_scope='ledger_only', metrics_audit='not_performed')
    if metrics is not None:
        # Use reconstructed NAV rather than the persisted value accepted within
        # ledger tolerance. No production return/metric function is an oracle.
        reconstructed=[dict(r,nav=v) for r,v in zip(ledger,nav_path)]
        result.update(audit_metrics(metrics,reconstructed,fills,positions,diagnostics,initial))
    return result


def audit_metrics(metrics: pl.DataFrame, ledger, fills, positions, diagnostics, initial_cash):
    """Independent arithmetic on replay-verified records, never production metrics.

    The complete period set and every persisted column are checked. Returns use
    continuous prior-day NAV even across years; annual wealth restarts at one.
    Scaled variance preserves tiny-denominator Sharpe rather than discarding it.
    """
    days=[r['date'] for r in ledger]
    periods=['all']+[str(y) for y in sorted({d.year for d in days})]
    if 'period' not in metrics.columns or sorted(metrics['period'].to_list()) != sorted(periods):
        raise ValueError('metrics period set must be unique and complete')
    nav={r['date']:float(r['nav']) for r in ledger}
    previous=float(initial_cash); returns=[]
    for d in days:
        returns.append(nav[d]/previous-1); previous=nav[d]
    # Count verified rejection receipts, and require the diagnostic index agrees.
    rejects={(f['date'], f['order_id'], f['reason']) for f in fills if f['status']=='rejected'}
    recorded=[(d['date'],d.get('order_id'),d.get('detail')) for d in diagnostics if d.get('reason')=='execution_rejected']
    if len(recorded)!=len(rejects) or set(recorded)!=rejects:
        raise ValueError('incorrect execution rejection diagnostics')
    switches={d:0 for d in days}; previous_groups={}
    for d in days:
        groups={}
        for p in positions:
            if p['date']==d and p.get('asset_type')=='equity' and p.get('group_id') is not None:
                groups.setdefault(p['group_id'],set()).add(p['ts_code'])
        for group,codes in groups.items():
            if group in previous_groups and codes!=previous_groups[group]: switches[d]+=1
            previous_groups[group]=codes
    unstable=[]
    for actual in metrics.to_dicts():
        period=actual['period']; ids=[i for i,d in enumerate(days) if period=='all' or str(d.year)==period]
        selected={days[i] for i in ids}; n=len(ids); x=[returns[i] for i in ids]
        scale=max(abs(v) for v in x)
        scaled=[v/scale for v in x] if scale else [0.]*n
        sd=statistics.stdev(scaled) if n>1 else 0.
        sharp=math.sqrt(252)*statistics.mean(scaled)/sd if sd else None
        if scale and sd and scale*sd<1e-14: unstable.append(period)
        # Positive audited NAV rules out ruin/negative wealth. Annual growth can
        # still overflow on a short, finite path; other fields remain auditable.
        log_path=[0.]; peak=0.; drawdown=0.
        for value in x:
            log_path.append(log_path[-1]+math.log1p(value))
            peak=max(peak,log_path[-1]); drawdown=min(drawdown,math.expm1(log_path[-1]-peak))
        annual_log=log_path[-1]*252/n
        overflow=annual_log>math.log(np.finfo(float).max)
        losses=sorted((-v for v in x),reverse=True); mass=n/20
        whole=int(mass); fraction=mass-whole
        tail=losses[0] if mass<1 else math.fsum(v/mass for v in losses[:whole])
        if mass>=1 and fraction: tail+=fraction/mass*losses[whole]
        fs=[f for f in fills if f['date'] in selected and f['status']=='filled']
        ps=[p for p in positions if p['date'] in selected]
        expected=dict(period=period,status='complete',ranking_eligible=True,days=n,
            start_date=days[ids[0]],end_date=days[ids[-1]],total_return=math.prod(1+v for v in x)-1,
            annualized_volatility=scale*sd*math.sqrt(252) if n>1 else None,
            sharpe=sharp,cvar_loss=tail,annualized_return=None if overflow else math.expm1(annual_log),
            max_drawdown=drawdown,geometric_status='overflow' if overflow else 'ok',
            fees=math.fsum(float(f['fee']) for f in fs),
            annualized_turnover=math.fsum(float(f['notional'])/nav[f['date']] for f in fs)*252/n,
            mean_industry_count=math.fsum(len({p['group_id'] for p in ps if p['date']==days[i] and p.get('asset_type')=='equity' and p.get('group_id') is not None}) for i in ids)/n,
            mean_stale_exposure=math.fsum(float(p['value'])/nav[p['date']] for p in ps if p['price_as_of']<p['date'])/n,
            proxy_switches=sum(switches[d] for d in selected),
            execution_rejections=sum(d in selected for d,_,_ in rejects))
        for kind in ('equity','treasury','unclassified','cash'):
            key='actual_'+kind; target='target_'+kind
            expected['mean_'+kind+'_exposure']=math.fsum(float(ledger[i][key]) for i in ids)/n if key in ledger[0] else None
            deviations=[]
            for i in ids:
                r=ledger[i]
                t=1-sum(float(r['target_'+k]) for k in ('equity','treasury','unclassified')) if kind=='cash' and all('target_'+k in r for k in ('equity','treasury','unclassified')) else float(r[target]) if target in r else None
                if key in r and t is not None: deviations.append(abs(float(r[key])-t))
            expected['mean_abs_'+kind+'_deviation']=math.fsum(deviations)/n if len(deviations)==n else None
        if set(actual)!=set(expected): raise ValueError('metrics column set mismatch')
        for key,want in expected.items():
            got=actual[key]
            if isinstance(want,float):
                if got is None or isinstance(got,bool) or not math.isfinite(got) or not math.isclose(got,want,rel_tol=1e-10,abs_tol=1e-10):
                    raise ValueError('persisted metric mismatch: '+key)
            elif type(got) is not type(want) or got!=want:
                raise ValueError('persisted metric mismatch: '+key)
    return dict(metrics_audit='passed',audit_scope='full_persisted_metrics',
                metrics_periods=periods, unstable_sharpe_periods=unstable)


def _valid(q):
    if q.get('valid') is not True: return False
    try: return _decimal(q.get('price'))>0
    except ValueError: return False


def _tradable(q):
    return q.get('observed') is True and _valid(q) and q.get('tradable') is True and not q.get('terminated_unsettled',False)


def _dates(row):
    return {k:date.fromisoformat(v) if k in ('date','signal_date','execute_date','price_as_of','next_date') and isinstance(v,str) else v for k,v in row.items()}


def audit_run(run_root: Path) -> dict:
    """Full report audit: replay JSON pair and verify persisted metrics.parquet."""
    root=Path(run_root)
    account=json.loads((root/'account.json').read_text(encoding='utf-8'))
    frozen=json.loads((root/'audit-inputs.json').read_text(encoding='utf-8'))
    if account.get('failure') is not None: raise ValueError('incomplete account cannot pass audit')
    market={date.fromisoformat(r['date']):{c:dict(q,price=_decimal(q['price']) if q.get('price') is not None else None) for c,q in r['quotes'].items()} for r in frozen['market']}
    tables={k:[_dates(r) for r in account[k]] for k in ('orders','fills','positions','ledger','diagnostics')}
    # Dynamic nested group/target keys may first occur after row 100. A sampled
    # schema silently drops those keys, so infer across the complete account.
    result=replay_account(*(pl.DataFrame(tables[k],infer_schema_length=None) for k in ('orders','fills','positions','ledger')),
        _decimal(frozen['initial_cash']),_decimal(frozen['cost']),market,
        pl.DataFrame([_dates(r) for r in frozen['schedule']]),
        diagnostics=pl.DataFrame([_dates(r) for r in account['diagnostics']],infer_schema_length=None),
        next_date={date.fromisoformat(r['date']):date.fromisoformat(r['next_date']) for r in frozen['next_date']},
        unit_step=_decimal(frozen['unit_step']),days=[date.fromisoformat(d) for d in frozen['days']],
        metrics=pl.read_parquet(root/'metrics.parquet'))
    return result
