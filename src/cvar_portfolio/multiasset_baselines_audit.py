"""Independent persisted-data, time and ledger reconstruction; no simulator calls."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ['510300.SH','511010.SH','518880.SH']


def close(a,b,label,atol=1e-6):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite '+label)
    if not np.allclose(a,b,rtol=1e-12,atol=atol):
        raise ValueError('Audit mismatch: '+label)


def read(path):
    return pd.read_csv(path,float_precision='round_trip')


def audit(output, verify_manifest=False):
    out=Path(output)
    c=json.loads((out/'config.json').read_text(encoding='utf-8'))
    if c['data_certified'] or c['promotion_allowed']:
        raise ValueError('Incorrect certification')
    if verify_manifest:
        manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        for group in ('implementation','outputs'):
            for name,digest in manifest[group].items():
                path=Path(name) if group=='implementation' else out/name
                if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                    raise ValueError('Manifest mismatch: '+name)
    raw=read(out/'source_observations.csv').set_index(['date','code'])
    panel=pd.read_parquet(out/'unified_panel.parquet').set_index(['date','code'])
    days=read(out/'calendar.csv').date.tolist()
    expected=pd.MultiIndex.from_product([days,ASSETS],names=['date','code'])
    if len(raw)!=len(expected) or raw.index.duplicated().any() or set(raw.index)!=set(expected):
        raise ValueError('Missing/duplicate/unexpected raw keys')
    if len(panel)!=len(expected) or panel.index.duplicated().any() or set(panel.index)!=set(expected):
        raise ValueError('Missing/duplicate/unexpected aligned keys')
    raw=raw.reindex(expected);panel=panel.reindex(expected)
    raw_value=raw.raw_close*raw.adj_factor
    close(panel.analysis_price,raw_value,'analysis prices',1e-10)
    anchors=raw_value.loc[days[0]].to_dict()
    independent=np.array([raw_value.loc[(d,k)]/anchors[k] for d,k in expected]).reshape(-1,3)
    wide=read(out/'unit_prices.csv').set_index('date').reindex(index=days,columns=ASSETS)
    close(wide,independent,'normalized units',1e-12)
    close(panel.unit_price,independent.ravel(),'panel units',1e-12)
    if panel.availability_verified.any():
        raise ValueError('Assumed timestamp cannot be certified')
    if list(panel.available_at)!=[d+'T18:00:00+08:00' for d,k in expected]:
        raise ValueError('Information cutoff mismatch')
    for file in ['daily_returns','weekly_returns']:
        returns=read(out/(file+'.csv'))
        if file=='daily_returns' and (returns.start_date.tolist()!=days[:-1] or returns.end_date.tolist()!=days[1:]):
            raise ValueError('Return endpoints mismatch')
        if file=='weekly_returns':
            endpoints=[]
            for day in days:
                period=pd.Timestamp(day).to_period('W-FRI')
                if not endpoints or pd.Timestamp(endpoints[-1]).to_period('W-FRI')!=period:
                    endpoints.append(day)
                else:
                    endpoints[-1]=day
            if returns.start_date.tolist()!=endpoints[:-1] or returns.end_date.tolist()!=endpoints[1:]:
                raise ValueError('Weekly endpoints mismatch')
        for row in returns.to_dict('records'):
            start,end=row['start_date'],row['end_date']
            close([row[k] for k in ASSETS],wide.loc[end]/wide.loc[start]-1,file,1e-12)
    schedule=read(out/'schedule.csv')
    expected_signals=[days[i] for i in range(len(days)-1) if i==0 or pd.Timestamp(days[i]).to_period('W-FRI')!=pd.Timestamp(days[i+1]).to_period('W-FRI')]
    if schedule.signal_date.tolist()!=expected_signals:
        raise ValueError('Schedule changed')
    for r in schedule.to_dict('records'):
        if (days.index(r['execution_date'])!=days.index(r['signal_date'])+1
            or pd.Timestamp(r['execution_at'])<=pd.Timestamp(r['signal_at'])
            or r['signal_at']!=r['signal_date']+'T18:00:00+08:00'
            or r['execution_at']!=r['execution_date']+'T15:00:00+08:00'):
            raise ValueError('Information/execution timing mismatch')
    lookup=dict(zip(schedule.execution_date,schedule.signal_date))
    all_metrics=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
    results={}
    for name,weights in c['accounts'].items():
        dest=out/name
        ledger=read(dest/'ledger.csv').set_index('date')
        trades=read(dest/'trades.csv')
        orders=read(dest/'orders.csv')
        if ledger.index.tolist()!=days or trades.duplicated(['date','code']).any():
            raise ValueError('Ledger or trade identity mismatch')
        if orders.duplicated(['execution_date','code']).any() or len(orders)!=len(schedule)*3:
            raise ValueError('Order identity mismatch')
        if not set(trades.date)<=set(lookup) or not set(trades.code)<=set(ASSETS):
            raise ValueError('Off-schedule trades')
        if set(zip(orders.execution_date,orders.code))!=set((d,k) for d in lookup for k in ASSETS):
            raise ValueError('Off-schedule orders')
        q=np.zeros(3);cash=c['initial_cash'];prev=c['initial_cash'];max_residual=0.0
        for day in days:
            prices=wide.loc[day].to_numpy()
            before=cash+q@prices
            receipt=trades[trades.date==day]
            fee_sum=0.0;turnover=0.0;actual=np.zeros(3)
            for r in receipt.to_dict('records'):
                j=ASSETS.index(r['code'])
                if r['signal_date']!=lookup[day] or not panel.loc[(day,r['code']),'tradable']:
                    raise ValueError('Ineligible fill')
                close(r['price'],prices[j],'fill price',1e-12)
                close(r['notional'],abs(r['quantity'])*prices[j],'notional')
                close(r['fee'],r['notional']*c['cost_per_side'],'fee',1e-8)
                actual[j]=r['quantity'];fee_sum+=r['fee'];turnover+=r['notional']/before
            if day in lookup:
                signal=lookup[day];signal_nav=ledger.loc[signal,'nav']
                desired=np.floor(signal_nav*np.array(weights)/(1+c['cost_per_side'])/wide.loc[signal].to_numpy()/c['unit_step'])*c['unit_step']
                submitted=orders[orders.execution_date==day].set_index('code').loc[ASSETS]
                if set(submitted.signal_date)!={signal}:
                    raise ValueError('Wrong order signal')
                close(submitted.desired_quantity,desired,'frozen signal units',1e-8)
                delta=desired-q
                close(submitted.requested_delta,delta,'order delta',1e-8)
                ok=panel.loc[[(day,k) for k in ASSETS],'tradable'].to_numpy(bool)
                if submitted.tradable.tolist()!=ok.tolist():
                    raise ValueError('Tradability mismatch')
                expected_sell=np.minimum(delta,0)*ok
                after_sell=cash-np.sum(expected_sell*prices)*(1-c['cost_per_side'])
                requested_buy=np.maximum(delta,0)*ok
                required=np.dot(requested_buy,prices)*(1+c['cost_per_side'])
                scale=min(1,after_sell/required) if required else 1
                expected_buy=np.floor(requested_buy*scale/c['unit_step'])*c['unit_step']
                close(actual,expected_sell+expected_buy,'cash-capped fills',2e-8)
                close(submitted.filled_delta,actual,'order/fill link',1e-8)
                close(submitted.unfilled_delta,delta-actual,'expired remainder',2e-8)
                close(submitted.buy_cash_scale,scale,'funding scale',1e-12)
            cash-=actual@prices+fee_sum;q+=actual
            nav=cash+q@prices
            row=ledger.loc[day]
            max_residual=max(max_residual,abs(row.nav-nav),abs(row.cash-cash))
            close(row[[f'quantity_{k}' for k in ASSETS]],q,'cross-day quantities')
            close([row.cash,row.nav,row.pretrade_nav],[cash,nav,before],'daily balances')
            close([row.fees,row.two_way_turnover],[fee_sum,turnover],'daily costs/turnover',1e-8)
            close(row.daily_return,nav/prev-1,'net return',1e-12)
            close(row[[f'weight_{k}' for k in ASSETS]],q*prices/nav,'exposure',1e-12)
            if cash < -1e-7 or q.min() < -1e-9:
                raise ValueError('Negative account balance')
            close(before-fee_sum,nav,'self financing')
            prev=nav
        # Independent RU objective at an empirical minimizer, including fractional tail mass.
        r=ledger.daily_return.to_numpy();loss=-r
        threshold=np.quantile(loss,c['cvar_confidence'],method='inverted_cdf')
        tail=threshold+np.maximum(loss-threshold,0).mean()/(1-c['cvar_confidence'])
        m=all_metrics[name];ann=c['annualization']
        close(m['daily_cvar95'],tail,'RU CVaR',1e-12)
        close(m['annual_return'],(prev/c['initial_cash'])**(ann/len(days))-1,'annual return',1e-12)
        close(m['sharpe'],r.mean()/r.std(ddof=1)*np.sqrt(ann),'Sharpe',1e-12)
        close(m['max_drawdown'],(ledger.nav/np.maximum.accumulate(np.r_[c['initial_cash'],ledger.nav])[1:]-1).min(),'drawdown',1e-12)
        results[name]=dict(passed=True, ledger_rows=len(ledger),trades=len(trades),orders=len(orders),
            max_cash_nav_residual=float(max_residual),
            unfilled_order_rows=int((orders.unfilled_delta.abs()>c['unit_step']*2).sum()))
    return dict(engineering_passed=True, synchronous_daily_returns=len(days)-1,
        signal_execution_checks=len(schedule), accounts=results,
        timestamp_status='assumed_18h_not_supplier_certified',
        account_status='adjusted_research_units_not_exchange_share_ledger',
        strict_data_admission=False, live_execution_admission=False,
        excluded_macro_reason='monthly_release_dates_missing; fixed baselines use no macro',
        unresolved=['historical_availability_and_revisions','adjustment_and_corporate_actions',
            'official_calendar_and_historical_identity','actual_share_execution_and_cost_evidence'])
