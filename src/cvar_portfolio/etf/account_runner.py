"""Continuous daily account integration and durable exactly-once checkpoints."""
from dataclasses import asdict
from datetime import date, datetime
from decimal import Decimal as D
from pathlib import Path

import polars as pl

from .artifacts import atomic_json, fingerprint, jsonable, read_json
from .contracts import EvidenceMissing, InvalidData
from .evidence import _time
from .execution import Order, execute_orders, plan_orders_with_diagnostics
from .ledger import Book, apply_events, mark_nav
from .metrics import daily_net_returns, summarize_returns


def save_checkpoint(path, payload):
    plain = jsonable(payload)
    atomic_json(path, {'payload':plain, 'sha256':fingerprint(plain)})


def load_checkpoint(path):
    envelope = read_json(path)
    if fingerprint(envelope['payload']) != envelope['sha256']:
        raise InvalidData('checkpoint hash mismatch')
    return envelope['payload']


def _book(value):
    args = dict(value, date=date.fromisoformat(value['date']))
    for field in ('shares','sellable','receivables','entitlements'):
        args[field] = {k:D(v) for k,v in value[field].items()}
    args['cash'] = D(value['cash'])
    args['applied_events'] = tuple(value['applied_events'])
    args['unsettled'] = tuple(dict(r,quantity=D(r['quantity']),
        settlement_date=date.fromisoformat(r['settlement_date'])) for r in value['unsettled'])
    return Book(**args)


def _order(value):
    return Order(**dict(value, signal_date=date.fromisoformat(value['signal_date']),
        execute_date=date.fromisoformat(value['execute_date']),quantity=D(value['quantity'])))


def event_record(value):
    out = dict(value)
    out['effective_date'] = date.fromisoformat(out['effective_date'])
    for field in ('known_at','application_as_of'):
        out[field] = datetime.fromisoformat(out[field])
    for field in ('amount_per_share','ratio'):
        if field in out: out[field] = D(out[field])
    return out


def rules_for(records, day, phase):
    """Explicit per-action rule rows; no inferred real settlement or time."""
    result = {}
    for row in records:
        if row['date'] != day.isoformat() or row['phase'] != phase: continue
        code = row['ts_code']
        if code in result: raise InvalidData('duplicate per-action rule')
        rule = {k:v for k,v in row.items() if k not in ('date','phase','ts_code')}
        for field in ('settlement_date','effective_from','effective_to'):
            if field in rule: rule[field] = date.fromisoformat(rule[field])
        for field in ('known_at','signal_as_of','execution_as_of'):
            if field in rule: rule[field] = datetime.fromisoformat(rule[field])
        required_time = 'signal_as_of' if phase=='signal' else 'execution_as_of'
        if required_time not in rule: raise EvidenceMissing('exact action timestamp required')
        rule['buy_lot'] = D(rule['buy_lot'])
        result[code] = rule
    return result


def _checkpoint_hook(stage, index):
    """No-op fault-injection seam, called only after durable daily publication."""


def run_accounts(panel, candidates, accounts, periods, rules, events, out: Path, identity):
    """One daily checkpoint contains every book, pending order and consumed ID.

    Candidate rows already have full-calendar rebalance flags. Periods define
    independent account lives; year changes inside a period never reset state.
    """
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out/'checkpoint.json'
    state = load_checkpoint(checkpoint) if checkpoint.exists() else dict(
        identity=identity, completed_days=[], books={}, pending={}, consumed=[],
        accounts=[], positions=[], orders=[], fills=[], diagnostics=[], failures=[])
    if state['identity'] != identity: raise InvalidData('account checkpoint identity mismatch')
    def reject_events(code,reason,offending):
        atomic_json(out/'event-preflight-failure.json',dict(status='failed',identity=identity,
            code=code,reason=reason,periods=periods,events=offending))
        failure=dict(account_id='*',scope='event_preflight',code=code,error=reason,
                     event_ids=[event.get('event_id') for event in offending])
        if failure not in state['failures']: state['failures'].append(failure)
        save_checkpoint(checkpoint,state)
        raise InvalidData(reason)
    event_ids={}
    for event in events:
        key=event.get('event_id')
        if not isinstance(key,str) or not key.strip():
            reject_events('invalid_event_id','event_id must be a nonempty string',[event])
        if key in event_ids:
            reject_events('duplicate_event_id','duplicate event_id across the complete event table',
                          [event_ids[key],event])
        event_ids[key]=event
    # Event effective dates are not automatically market dates. Until an
    # independently verified non-trading-day application contract exists, do
    # not silently discard or shift such actions to the next market close.
    off_calendar=[]; unsupported_boundary=[]
    for period, stamps in periods.items():
        dates=[date.fromisoformat(stamp) for stamp in stamps]
        if not dates or dates!=sorted(set(dates)):
            raise InvalidData('account period requires a nonempty ordered unique calendar')
        for event in events:
            effective=date.fromisoformat(event['effective_date'])
            if dates[0]<=effective<=dates[-1] and effective not in dates:
                off_calendar.append(dict(event,period=period))
            if dates[0]<=effective<=dates[-1] and event['type'] in ('dividend_ex','dividend_pay'):
                history=[previous for previous in events if previous['type'] in ('dividend_record','dividend_ex')
                    and previous.get('distribution_id')==event.get('distribution_id')
                    and date.fromisoformat(previous['effective_date'])<dates[0]]
                if history:
                    unsupported_boundary.append(dict(event,period=period,prior_events=history))
    if off_calendar:
        reject_events('off_calendar_event','off-calendar corporate event requires an explicit application contract',off_calendar)
    if unsupported_boundary:
        reject_events('unsupported_start_boundary',
            'unsupported_start_boundary: pre-period entitlement history requires an explicit initialization contract',
            unsupported_boundary)
    quote_rows = {(r['trade_date'],r['ts_code']):r for r in panel.to_dicts()}
    daily_candidates = {(r['period'],r['signal_date'],r['strategy']):r for r in candidates}
    actions = [event_record(r) for r in events]
    for period, dates in periods.items():
        for index, stamp in enumerate(dates):
            day = date.fromisoformat(stamp); day_key = period+'/'+stamp
            if day_key in state['completed_days']: continue
            before = [e for e in actions if e['effective_date']==day and e['type']!='dividend_record']
            after = [e for e in actions if e['effective_date']==day and e['type']=='dividend_record']
            for spec in accounts:
                account_id = period+'/'+spec['account_id']
                if any(f['account_id']==account_id for f in state['failures']): continue
                try:
                    book = _book(state['books'][account_id]) if account_id in state['books'] else Book(
                        day,D('1000000'),{},{},{},(),{},())
                    pending = tuple(_order(o) for o in state['pending'].get(account_id,[]))
                    book = apply_events(book, [], day)
                    book = apply_events(book, before, day)
                    execution_rules = rules_for(rules,day,'execution')
                    signal_rules = rules_for(rules,day,'signal')
                    for event in before+after:
                        code=event['ts_code']
                        close=execution_rules.get(code,{}).get('execution_as_of')
                        signal=signal_rules.get(code,{}).get('signal_as_of')
                        applied=event['application_as_of']
                        if close is None or signal is None or (event in before and applied>close) or (event in after and not close<=applied<=signal):
                            raise EvidenceMissing('event application time conflicts with execution/signal ordering')
                    for code,rule in execution_rules.items():
                        rule['corporate_actions'] = [e for e in before if e['ts_code']==code]
                    quotes = {}
                    for (quote_day,code),row in quote_rows.items():
                        if quote_day != day: continue
                        as_of = execution_rules.get(code,{}).get('execution_as_of')
                        try:
                            available=_time(row.get('quote_available_at'))
                        except (ValueError,TypeError) as exc:
                            raise EvidenceMissing('raw quote unavailable at execution close') from exc
                        if as_of is None or available > as_of:
                            raise EvidenceMissing('raw quote unavailable at execution close')
                        quotes[code] = D(str(row['close']))
                    if any(account_id+'/'+o.order_id in state['consumed'] for o in pending):
                        raise InvalidData('duplicate consumed order')
                    book, fills = execute_orders(book,pending,quotes,execution_rules,D(str(spec['cost'])),day)
                    state['consumed'].extend(account_id+'/'+o.order_id for o in pending)
                    state['fills'].extend(jsonable(dict(r,account_id=account_id,period=period)) for r in fills)
                    book = apply_events(book,after,day)
                    nav = mark_nav(book,quotes)
                    row = dict(period=period,account_id=account_id,strategy=spec['strategy'],cost=spec['cost'],
                        date=stamp,nav=str(nav),cash=str(book.cash),receivables=str(sum(book.receivables.values(),D('0'))),
                        fee=str(sum((r['fee'] for r in fills),D('0'))),
                        notional=str(sum((r['notional'] for r in fills),D('0'))),
                        rejected=sum(r['status']!='filled' for r in fills))
                    state['accounts'].append(row)
                    state['positions'].extend(dict(period=period,account_id=account_id,date=stamp,
                        ts_code=code,quantity=str(quantity),sellable=str(book.sellable.get(code,D('0'))),
                        price=str(quotes[code])) for code,quantity in sorted(book.shares.items()))
                    next_orders = ()
                    candidate = daily_candidates[(period,stamp,spec['strategy'])]
                    if candidate['rebalance'] and candidate['valid'] and index+1<len(dates):
                        planned = plan_orders_with_diagnostics(book,tuple(candidate['selected']),quotes,
                            signal_rules,D(str(spec['cost'])),day,date.fromisoformat(dates[index+1]))
                        next_orders = planned.orders
                        state['diagnostics'].extend(jsonable(dict(r,account_id=account_id,date=stamp)) for r in planned.diagnostics)
                        state['orders'].extend(jsonable(dict(asdict(o),account_id=account_id,period=period)) for o in next_orders)
                    state['books'][account_id] = jsonable(asdict(book))
                    state['pending'][account_id] = jsonable([asdict(o) for o in next_orders])
                except Exception as exc:
                    state['failures'].append(dict(account_id=account_id,date=stamp,error=repr(exc)))
            state['completed_days'].append(day_key)
            save_checkpoint(checkpoint,state)
            _checkpoint_hook('backtest',len(state['completed_days']))
    metrics = []
    for period,dates in periods.items():
        for spec in accounts:
            account_id = period+'/'+spec['account_id']
            rows = [r for r in state['accounts'] if r['account_id']==account_id]
            if len(rows)!=len(dates): continue
            returns = daily_net_returns(1_000_000,[float(r['nav']) for r in rows])
            for row,ret in zip(rows,returns): row['net_return']=float(ret)
            metrics.append(dict(account_id=account_id,period=period,**summarize_returns(returns,1_000_000)))
    atomic_json(out/'daily-events.json',{k:state[k] for k in ('orders','fills','positions','diagnostics','failures')})
    atomic_json(out/'metrics.json',{'input_kind':'synthetic' if identity.startswith('synthetic:') else 'real','metrics':metrics})
    if state['accounts']:
        table=pl.DataFrame(state['accounts'],infer_schema_length=None)
        table.select(sorted(table.columns)).write_parquet(out/'accounts.parquet')
    if state['failures']: raise InvalidData('incomplete account branches; see checkpoint failures')
    return state
