"""Independent Decimal replay. Does not import the production account/executor.

Disk convention v1: account.json is the entire simulate_rotation result;
audit-inputs.json contains initial_cash/cost/unit_step strings, schedule rows,
market [{date: ISO, quotes: {code: quote}}], next_date [{date, next_date}],
and days [ISO,...] (complete causal phase open-day sequence).
Dates are ISO strings, Decimal amounts strings; booleans stay JSON booleans.
Only these named files are read. No original market files are opened.
"""
from datetime import date
from decimal import Decimal, localcontext
import json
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
                   next_date=None, unit_step=D('.00000001'), days=None) -> dict:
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
                       [] if diagnostics is None else diagnostics.to_dicts(),next_date or {},_decimal(unit_step))


def _replay(orders,fills,positions,ledger,cash,cost,market,schedule,diagnostics,next_date,step):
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
    # Independent float identities, including first-day fees. Production metrics
    # are compared without using the production account as an oracle.
    from .evaluation import evaluate_account
    metrics=evaluate_account(pl.DataFrame(ledger),float(initial)).to_dicts()
    ret=np.array(nav_path)/np.r_[float(initial),nav_path[:-1]]-1
    unstable=[]
    for r in metrics:
        mask=np.array([r['period']=='all' or str(d.year)==r['period'] for d in days]); x=ret[mask]; n=len(x)
        losses=sorted(-x,reverse=True); mass=.05*n; whole=int(mass); frac=mass-whole
        tail=losses[0] if mass<1 else (sum(losses[:whole])+frac*losses[min(whole,n-1)])/mass
        wealth=np.r_[1.,np.cumprod(1+x)]
        checks={'total_return':wealth[-1]-1,'annualized_return':float(np.expm1(np.cumsum(np.log1p(x))[-1]*252/n)),
                'max_drawdown':np.min(wealth/np.maximum.accumulate(wealth)-1),'cvar_loss':tail}
        std=float(np.std(x,ddof=1)) if n>1 else 0
        if n>1: checks['annualized_volatility']=std*np.sqrt(252)
        if std>1e-14: checks['sharpe']=np.mean(x)/std*np.sqrt(252)
        elif std>0: unstable.append(r['period'])
        elif r['sharpe'] is not None: raise ValueError('undefined zero volatility Sharpe')
        for key,v in checks.items():
            if not np.isfinite(v) or r[key] is None or abs(r[key]-v)>1e-10: raise ValueError('float metric mismatch: '+key)
    return dict(status='passed',days=len(days),orders=len(orders),fills=len(fills),
                max_ledger_error=str(max_error),cash=str(cash),units={c:str(q) for c,q in held.items() if q>0},
                unstable_sharpe_periods=unstable)


def _valid(q):
    if q.get('valid') is not True: return False
    try: return _decimal(q.get('price'))>0
    except ValueError: return False


def _tradable(q):
    return q.get('observed') is True and _valid(q) and q.get('tradable') is True and not q.get('terminated_unsettled',False)


def _dates(row):
    return {k:date.fromisoformat(v) if k in ('date','signal_date','execute_date','price_as_of','next_date') and isinstance(v,str) else v for k,v in row.items()}


def audit_run(run_root: Path) -> dict:
    """Read the v1 frozen JSON pair; reject partial accounts explicitly."""
    root=Path(run_root)
    account=json.loads((root/'account.json').read_text(encoding='utf-8'))
    frozen=json.loads((root/'audit-inputs.json').read_text(encoding='utf-8'))
    if account.get('failure') is not None: raise ValueError('incomplete account cannot pass audit')
    market={date.fromisoformat(r['date']):{c:dict(q,price=_decimal(q['price']) if q.get('price') is not None else None) for c,q in r['quotes'].items()} for r in frozen['market']}
    return replay_account(*(pl.DataFrame([_dates(r) for r in account[k]]) for k in ('orders','fills','positions','ledger')),
        _decimal(frozen['initial_cash']),_decimal(frozen['cost']),market,
        pl.DataFrame([_dates(r) for r in frozen['schedule']]),
        diagnostics=pl.DataFrame([_dates(r) for r in account['diagnostics']]),
        next_date={date.fromisoformat(r['date']):date.fromisoformat(r['next_date']) for r in frozen['next_date']},
        unit_step=_decimal(frozen['unit_step']),days=[date.fromisoformat(d) for d in frozen['days']])
