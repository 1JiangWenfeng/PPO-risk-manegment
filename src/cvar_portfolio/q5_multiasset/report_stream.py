"""Bounded persisted report calculations; dense public functions stay references.

Only daily cross-sections, three class exposures per day and scalar cash-flow
series survive each iteration. Large JSON records are spooled outside evidence.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .audit_inputs import read_json, require
from .audit_stream import AccountDayCursor, JsonRecords
from .evaluation import _bool_column, _dates, evaluate, target_turnover


def _cursor(path, days, schema=None):
    if schema is None:
        columns = (pq.ParquetFile(path).schema_arrow.names if path.suffix == '.parquet'
                   else pd.read_csv(path, nrows=0).columns.tolist())
        schema = dict(columns=columns, sort_keys=['date', 'code'])
    return AccountDayCursor(path, schema, days)


def _source_at(cursor, day):
    # Source panels include warmup dates before the first account observation.
    while cursor.current is not None and cursor.current[0] < day:
        cursor.at(cursor.current[0])
    return cursor.at(day)


def stream_target_turnover(targets, dates, annualization, path):
    """Use the unchanged per-signal formula; retain only scalar totals in RAM."""
    days = list(map(int, dates)); seen = set(); values = []; included = excluded = 0
    result = target_turnover([], days, annualization)
    with Path(path).open('w', encoding='utf-8') as stream:
        for target in targets:
            day = int(target['signal_date'])
            require(day not in seen, 'invalid target signal date'); seen.add(day)
            row = target_turnover([target], days, annualization)['signals'][0]
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            if row['included']:
                values.append(row['half_l1']); included += 1
            else:
                excluded += 1
    total = math.fsum(values)
    result.update(half_l1_total=total, annualized_half_l1=total*annualization/len(set(days)),
                  included_signal_count=included, excluded_final_signal_count=excluded,
                  signals=JsonRecords(path))
    return result


def stream_account(run, folder, ledger, events, cfg, targets, scratch):
    """Evaluate all positions/fills without retaining full account tables.

    Evaluation checks every original weight/value/unit before class reduction;
    the original evaluator then computes all financial statistics unchanged.
    Attribution/quote errors are deferred so valid cutoff metrics remain visible.
    """
    dates = _dates(ledger)
    schema_path = folder/'schema.json'
    tables = read_json(schema_path)['tables'] if schema_path.is_file() else {}
    cursors = {name:_cursor(folder/name, dates, tables.get(name)) for name in
               ('positions.parquet', 'fills.csv', 'orders.csv')}
    initial = read_json(folder/'initial_state.json')
    source_dates = pd.read_csv(run/'inputs/calendar.csv').date.astype(int).tolist()
    source_dates = sorted(set(source_dates) | {int(initial['date'])})
    prices = _cursor(run/'inputs/prices.parquet', source_dates)
    quote_path = run/'inputs/quote_status.parquet'
    quotes = _cursor(quote_path, source_dates) if quote_path.is_file() else None
    previous = {c:float(q) for c,q in initial['units'].items() if q > 0}
    previous_day = int(initial['date'])
    prior_prices = _source_at(prices, previous_day).set_index('code').research_price
    correction_ids = {t['order_id'] for t in targets if t.get('reason') in ('risk','weekly_and_risk')
                      and t.get('outcome') == 'scheduled'}
    diagnostics = dict(order_request_rows=0, unfilled_absolute_units=0.,
        note='unfilled units aggregate different instruments; not money or risk exposure',
        corrective_order_ids=sorted(correction_ids), executed_corrective_order_count=0,
        filled_corrective_order_count=0, corrective_fees=0.,
        corrective_signal_count=sum(t.get('reason') in ('risk','weekly_and_risk') and
            t.get('outcome') == 'scheduled' for t in targets),
        sell_locked_order_rows=0, sell_locked_order_days=0, held_sell_locks=None)
    executed, filled = set(), set()
    compact_positions, compact_fills, corrective_fees = [], [], []
    lock_weights, lock_rows, lock_days, position_rows, fill_count = [], 0, 0, 0, 0
    totals = {}; contribution_error = execution_error = None
    contribution_path = Path(scratch)/'contributions.jsonl'
    with contribution_path.open('w', encoding='utf-8') as stream:
        for row in ledger.itertuples(index=False):
            day = int(row.date)
            p, f, o = [cursors[name].at(day) for name in ('positions.parquet','fills.csv','orders.csv')]
            position_rows += len(p); fill_count += len(f)
            if len(p):
                require(set(p['class']) <= {'stock','treasury','gold'}, 'unsupported position class')
                for field, message in [('weight','weights'),('units','units'),('value','value')]:
                    require(np.isfinite(p[field].to_numpy(float)).all() and (p[field] >= 0).all(),
                            'invalid actual position '+message)
                require(np.allclose(p.value/row.nav,p.weight,atol=1e-12,rtol=1e-10),
                        'position values differ from actual weights')
                for kind, weight in p.groupby('class').weight.sum().items():
                    compact_positions.append(dict(date=day, code=kind, **{'class':kind}, weight=weight))
            if len(f):
                require(np.isfinite(f[['notional','fee']].to_numpy(float)).all() and
                        (f.notional >= 0).all() and (f.fee >= 0).all(), 'invalid fill money')
                # Groupby preserves the dense evaluator's compensated daily sum.
                sums = f.groupby('date')[['notional','fee']].sum().iloc[0]
                compact_fills.append(dict(date=day, notional=sums.notional, fee=sums.fee))
            cf = f.loc[f.order_id.isin(correction_ids)]
            co = o.loc[o.order_id.isin(correction_ids)]
            corrective_fees.append(float(cf.fee.sum()))
            filled.update(cf.order_id); executed.update(co.order_id)
            diagnostics['order_request_rows'] += len(o)
            diagnostics['unfilled_absolute_units'] += float(o.unfilled_delta.abs().sum())
            if len(o):
                blocked = (~_bool_column(o.can_sell)) & (o.units_before > 0)
                diagnostics['sell_locked_order_rows'] += int(blocked.sum())
                diagnostics['sell_locked_order_days'] += int(blocked.any())
            if quotes is not None:
                q = _source_at(quotes, day)
                if len(p) and execution_error is None:
                    try:
                        joined = p.merge(q[['code','can_sell']],on='code',how='left',validate='one_to_one')
                        require(joined.can_sell.notna().all(), 'missing held quote-status evidence')
                        locked = joined.loc[~_bool_column(joined.can_sell)]
                        lock_rows += len(locked); lock_days += int(len(locked)>0)
                        lock_weights.append(float(locked.weight.sum()))
                    except (ValueError,KeyError,TypeError,ArithmeticError) as error:
                        execution_error = error
                else:
                    lock_weights.append(0.)
            current_prices = _source_at(prices, day).set_index('code').research_price
            if contribution_error is None:
                try:
                    gross = 0.; asset_day = {}
                    for code, units in previous.items():
                        require(np.isfinite(units) and units > 0, 'invalid preceding units')
                        try:
                            p0,p1 = float(prior_prices.loc[code]),float(current_prices.loc[code])
                        except KeyError as error:
                            raise ValueError(f'missing price endpoint {code} {previous_day}/{day}') from error
                        require(np.isfinite([p0,p1]).all() and p0 > 0 and p1 > 0, 'invalid price endpoint')
                        contribution = units*(p1-p0)
                        asset_day[code] = contribution
                        totals[code] = totals.get(code,0.)+contribution
                        gross += contribution
                    net = float(row.nav-row.previous_nav)
                    error = gross-float(row.fees)-net
                    require(abs(error) <= 1e-6+abs(row.nav)*1e-12, 'asset contribution PnL conservation')
                    stream.write(json.dumps(dict(date=day,gross_by_asset=asset_day,gross_pnl=gross,
                        fees=float(row.fees),net_pnl=net,reconciliation_error=error),allow_nan=False)+'\n')
                except (ValueError,KeyError,TypeError,ArithmeticError) as error:
                    contribution_error = error
            previous = dict(zip(p.code,p.units)); previous_day = day; prior_prices = current_prices
    for cursor in cursors.values(): cursor.finish()
    compact = pd.DataFrame(compact_positions,columns=['date','code','class','weight'])
    reduced_fills = pd.DataFrame(compact_fills,columns=['date','notional','fee'])
    result = evaluate(ledger,compact,reduced_fills,events,cfg)
    result['costs']['fill_count'] = fill_count
    diagnostics.update(executed_corrective_order_count=len(executed),filled_corrective_order_count=len(filled),
                       corrective_fees=float(pd.Series(corrective_fees,dtype=float).sum()))
    if not position_rows:
        diagnostics['held_sell_locks'] = dict(position_days=0,dates=0,mean_weight=0.,maximum_weight=0.)
    elif quotes is not None and execution_error is None:
        diagnostics['held_sell_locks'] = dict(position_days=lock_rows,dates=lock_days,
            mean_weight=float(pd.Series(lock_weights).mean()),maximum_weight=float(max(lock_weights)))
    elif quotes is None:
        diagnostics['held_sell_locks_reason'] = 'missing quote-status evidence; unknown, not zero'
    fees = float(ledger.fees.sum()); net = float(ledger.nav.iloc[-1]-ledger.previous_nav.iloc[0])
    contributions = dict(method='actual preceding units * price change; zero-yield cash; fees separate',
        gross_by_asset=totals,fees=fees,net_pnl=net,
        reconciliation_error=float(sum(totals.values())-fees-net),daily=JsonRecords(contribution_path))
    return dict(metrics=result,positions=compact,execution=diagnostics,contributions=contributions,
                execution_error=execution_error,contribution_error=contribution_error,
                corrective_fees=pd.Series(corrective_fees,index=ledger.date,dtype=float))
