"""Independent reconstruction of frozen requests, fills, cash and every NAV."""
import math
import json
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

import numpy as np
import pandas as pd

from .audit_inputs import (require,close,read_json,lines,manifest,read_inputs,
                           checked_call,fingerprint,evidence_kind)
from .audit_stream import JsonRecords, JsonByKey, RebuiltHoldings, AccountDayCursor


def trunc(value,step):
    quantum=Decimal(str(step))
    ticks=(Decimal(str(value))/quantum).to_integral_value(rounding=ROUND_DOWN)
    result=float(ticks*quantum)
    return float(max(Decimal(0),ticks-1)*quantum) if result>value else result


def capped(requests,prices,cash,fee,step):
    need=math.fsum(q*prices[c]*(1+fee) for c,q in requests.items())
    scale=min(1.,max(0.,cash)/need) if need else 1.
    units={c:trunc(q*scale,step) for c,q in requests.items()}
    costs={c:q*prices[c]*(1+fee) for c,q in units.items()}
    total=math.fsum(costs.values())
    for c in reversed(sorted(units)):
        if total<=max(0.,cash):break
        if units[c]<=0:continue
        ticks=max(1,math.ceil((total-max(0.,cash))/(step*prices[c]*(1+fee))))
        units[c]=trunc(max(0.,units[c]-ticks*step),step)
        costs[c]=units[c]*prices[c]*(1+fee);total=math.fsum(costs.values())
    require(total<=max(0.,cash),'independent funding precheck')
    return units,scale


def scalar_text(value):
    return None if pd.isna(value) else value


def verify_dict(actual,expected,label,atol=1e-10):
    require(set(actual)==set(expected),label+' keys')
    close([actual[k] for k in sorted(expected)],[expected[k] for k in sorted(expected)],label,atol=atol)


def frozen_delta(target,units,cash,prices,flags,cfg):
    fee,step=cfg['cost_per_side'],cfg['unit_step']
    nav=math.fsum([cash,*(u*prices[c] for c,u in units.items() if u>0)])
    raw=target['raw_asset_weights']
    require(all(np.isfinite(v) and v>=-2e-6 for v in raw.values()),'invalid raw targets')
    interpreted={c:max(0.,w) for c,w in raw.items()}
    verify_dict(target['execution_asset_weights'],interpreted,'execution targets')
    changes={c:interpreted[c]-w for c,w in raw.items()}
    verify_dict(target['interpreted_minus_raw_weight'],changes,'target interpretation')
    verify_dict(target['interpreted_minus_raw_ideal_units'],{c:nav*w/prices[c] for c,w in changes.items()},'ideal-unit interpretation')
    close(target['semantic_active_cash'],min(1.,max(0.,target['active_cash'])),'semantic cash')
    delta={}
    for c in sorted(set(raw)|{c for c,u in units.items() if u>0}):
        diff=nav*interpreted.get(c,0.)/prices[c]-units.get(c,0.)
        if diff<0:delta[c]=-trunc(-diff,step) if bool(flags.loc[c,'can_sell']) else 0.
        elif diff>0:delta[c]=trunc(diff,step) if bool(flags.loc[c,'can_buy']) else 0.
    funding=math.fsum([cash,*(-q*prices[c]*(1-fee) for c,q in delta.items() if q<0)])
    buys,_=capped({c:q for c,q in delta.items() if q>0},prices,funding,fee,step)
    delta.update(buys)
    return {c:q for c,q in delta.items() if q!=0}


def reconstruct(account,inputs,cfg):
    """Return independently rebuilt dated holdings for the risk auditor as well."""
    account=Path(account);data=read_inputs(inputs,cfg);dates=data['dates']
    expected_files={'schema.json','initial_state.json','last_state.json','status.json','ledger.csv',
                    'orders.csv','fills.csv','positions.parquet','targets.jsonl','solver.jsonl','monitor.csv','events.csv'}
    require({p.name for p in account.iterdir() if p.is_file()}==expected_files,'account file inventory')
    status=read_json(account/'status.json');arm=status['arm']
    require(arm==account.name,'account arm directory')
    require(not any(status[k] for k in ('data_certified','promotion_allowed','live_execution')),'research status flags')
    schema=read_json(account/'schema.json')
    frames={}
    for name in ('ledger',):
        file=name+('.parquet' if name=='positions' else '.csv')
        f=pd.read_parquet(account/file) if name=='positions' else pd.read_csv(account/file,float_precision='round_trip')
        fields=schema['tables'][file];keys=fields['sort_keys']
        require(list(f.columns)==fields['columns'],'account schema '+name)
        require(not f.duplicated(keys).any(),'duplicate '+name)
        require(f[keys].reset_index(drop=True).equals(f.sort_values(keys)[keys].reset_index(drop=True)),'unsorted '+name)
        frames[name]=f
    start,end=(int(cfg[k].replace('-','')) for k in ('start','end'))
    planned=dates[(dates>=start)&(dates<=end)]
    require(len(planned)>0,'no evaluation dates')
    require(status['first_evaluation_date']==int(planned[0]) and
            status['last_evaluation_date']==int(planned[-1]) and status['planned_days']==len(planned),'account planned span')
    ledger=frames['ledger']
    require(status['status'] in ('completed','failed'),'account not terminal')
    expected=planned if status['status']=='completed' else planned[planned<=status['last_ledger_date']]
    close(ledger.date,expected,'ledger complete observed calendar')
    require(len(ledger)>0 and int(ledger.date.iloc[-1])==status['last_ledger_date'],'last ledger status')
    initial=read_json(account/'initial_state.json')
    require(initial['date']==int(dates[np.searchsorted(dates,planned[0])-1]) and not initial['units'],'initial date/holdings')
    close([initial['cash'],initial['previous_nav']],[cfg['initial_cash']]*2,'initial cash')
    cash=initial['cash'];units={};previous=initial['previous_nav'];fee=cfg['cost_per_side'];step=cfg['unit_step']
    targets=JsonRecords(account/'targets.jsonl')
    require([t['signal_date'] for t in targets]==sorted(set(t['signal_date'] for t in targets)),'target date order')
    byday=JsonByKey(targets,'signal_date');pending=None
    rebuilt=RebuiltHoldings(directory=account.resolve().parent.parent.parent)
    cursors={name:AccountDayCursor(account/file,schema['tables'][file],ledger.date)
             for name,file in [('orders','orders.csv'),('fills','fills.csv'),('positions','positions.parquet')]}
    require(set(byday)<=set(ledger.date),'target outside ledger')
    for row in ledger.itertuples(index=False):
        day=int(row.date);idx=int(np.searchsorted(dates,day))
        prices=dict(zip(data['codes'],data['prices'][idx]));flags=data['quotes'].loc[day]
        old=dict(units);before_cash=cash
        pre=math.fsum([cash,*(u*prices[c] for c,u in old.items() if u>0)])
        require(np.isfinite(pre) and pre>0,'missing positive-held valuation')
        request={} if pending is None else pending['delta']
        oid=None if pending is None else fingerprint(pending)
        require(scalar_text(row.order_id)==oid,'ledger order ID')
        require(scalar_text(row.signal_date)==(None if pending is None else pending['signal_date']),'ledger signal date')
        require(row.execution_date==day,'ledger execution date')
        require(row.origin==('no_order' if pending is None else pending['origin']),'ledger origin')
        require(scalar_text(row.risk_ref)==(None if pending is None else pending['risk_ref']),'ledger risk reference')
        if pending is not None:
            require(pending['execution_date']==day and pending['signal_date']==int(dates[idx-1]),'execution not next observation')
        actual={c:0. for c in request};reasons={c:[] for c in request}
        for c,q in request.items():
            require(np.isfinite(prices[c]) and prices[c]>0,'invalid execution price')
            if q<0:
                if not flags.loc[c,'can_sell']:reasons[c].append('sell_proxy_blocked');continue
                available=old.get(c,0.)
                if -q>available:reasons[c].append('insufficient_units')
                actual[c]=-trunc(min(-q,available),step)
                if -actual[c]<min(-q,available):reasons[c].append('unit_step')
            elif not flags.loc[c,'can_buy']:reasons[c].append('buy_proxy_blocked')
        funding=math.fsum([cash,*(-q*prices[c]*(1-fee) for c,q in actual.items() if q<0)])
        buys={c:q for c,q in request.items() if q>0 and flags.loc[c,'can_buy']}
        bought,scale=capped(buys,prices,funding,fee,step)
        for c,q in bought.items():
            actual[c]=q
            if scale<1:reasons[c].append('cash_shortfall')
            if q<buys[c]*scale:reasons[c].append('unit_step')
        fees=math.fsum(abs(q)*prices[c]*fee for c,q in actual.items())
        cash=math.fsum([cash,*(-q*prices[c] for c,q in actual.items()),-fees])
        require(cash>=-1e-8,'negative actual cash')
        for c,q in actual.items():
            if q!=0:units[c]=math.fsum([units.get(c,0.),q])
        require(all(u>=0 for u in units.values()),'negative actual units')
        nav=math.fsum([cash,*(u*prices[c] for c,u in units.items() if u>0)])
        # Currency tolerances are separate from weight/CVaR tolerances.
        close([row.previous_nav,row.pretrade_nav,row.nav,row.cash,row.fees],
              [previous,pre,nav,cash,fees],'independent ledger '+str(day),atol=1e-6)
        close([row.daily_return,row.buy_scale],[nav/previous-1,scale],'daily return/funding scale')
        close(nav,pre-fees,'cash/NAV conservation',atol=1e-6)
        orders=cursors['orders'].at(day);fills=cursors['fills'].at(day);positions=cursors['positions'].at(day)
        dayorders=orders.set_index('code')
        require(set(dayorders.index)==set(request),'request coverage')
        for c,q in request.items():
            r=dayorders.loc[c];filled=actual[c];why=reasons[c] or ['full_fill']
            require(r.order_id==oid and r.signal_date==pending['signal_date'] and r.execution_date==day,'request identity')
            require(r.origin==pending['origin'] and r.risk_ref==pending['risk_ref'],'request provenance')
            close([r.requested_delta,r.filled_delta,r.unfilled_delta,r.units_before,r.units_after],
                  [q,filled,q-filled,old.get(c,0),units.get(c,0)],'frozen/fill quantities',atol=1e-10)
            close([r.price,r.notional,r.gross_cash_flow,r.fee],
                  [prices[c],abs(filled)*prices[c],-filled*prices[c],abs(filled)*prices[c]*fee],'execution money',atol=1e-7)
            expected_scale=(0. if 'buy_proxy_blocked' in why else scale) if q>0 else 1.
            close(r.buy_scale,expected_scale,'order scale')
            require(r.can_buy==flags.loc[c,'can_buy'] and r.can_sell==flags.loc[c,'can_sell'],'execution flags')
            require(r.reason==why[0] and json.loads(r.reasons)==why,'execution reason')
            require(r.side==('buy' if q>0 else 'sell'),'execution side')
        actual_fills=fills.reset_index(drop=True)
        expected_fills=orders[orders.filled_delta!=0].reset_index(drop=True)
        require((actual_fills.empty and expected_fills.empty) or actual_fills.equals(expected_fills),'fills not exact nonzero request subset')
        pos=positions.set_index('code')
        positive={c:u for c,u in units.items() if u>0}
        require(set(pos.index)==set(positive),'positions dropped/added held asset')
        for c,u in positive.items():
            r=pos.loc[c]
            close([r.units,r.price,r.value,r.weight],[u,prices[c],u*prices[c],u*prices[c]/nav],'position '+c,atol=1e-8)
            require(r['class']==data['classes'][c],'position class')
        rebuilt[day]=dict(units=dict(units),cash=cash,nav=nav,previous_nav=previous,
                          weights={c:u*prices[c]/nav for c,u in positive.items()},order=pending)
        previous=nav;pending=None
        if day in byday:
            t=byday[day];signal=t['signal_state']
            require(signal['date']==day,'signal state date')
            verify_dict(signal['units'],units,'signal actual units')
            close([signal['cash'],signal['previous_nav'],signal['nav']],[cash,nav,nav],'signal actual cash/NAV',atol=1e-6)
            require(t['is_initial_signal']==(day==int(planned[0])) and t['is_weekly_signal']==(day in data['weekly']),'signal schedule tags')
            verify_dict(t['signal_prices'],{c:prices[c] for c in t['signal_prices']},'signal price evidence')
            for key in ('can_buy','can_sell'):
                require(t['signal_'+key]=={c:bool(flags.loc[c,key]) for c in t['signal_prices']},'signal direction evidence')
            delta=frozen_delta(t,units,cash,prices,flags,cfg)
            if day==int(planned[-1]):
                require(t['frozen_order'] is None and t['execution_date'] is None and t['order_id'] is None
                        and t['outcome']=='no_next_execution','last observation cannot execute')
            else:
                expected_order=dict(signal_date=day,execution_date=int(dates[idx+1]),delta=delta,
                    origin=t['reason'],risk_ref=t['risk_ref'],active_cash_target=t['semantic_active_cash'])
                require(t['frozen_order']==expected_order,'independent signal frozen order')
                require(t['execution_date']==int(dates[idx+1]) and t['order_id']==fingerprint(expected_order),'target ID/date')
                require(t['outcome']==('scheduled' if delta else 'no_trade_needed'),'target outcome')
                pending=expected_order
    for cursor in cursors.values():cursor.finish()
    last=read_json(account/'last_state.json')
    require(last['date']==int(ledger.date.iloc[-1]),'last state date')
    verify_dict(last['units'],units,'last actual units')
    close([last['cash'],last['previous_nav']],[cash,previous],'last cash/NAV',atol=1e-6)
    return data,rebuilt,targets,status


def audit_account(account: Path, inputs: Path, cfg: dict) -> dict:
    def check():
        manifest(Path(inputs).parent)
        require(read_json(Path(inputs).parent/'config.json')==cfg,'audit supplied config differs')
        _,days,_,status=reconstruct(account,inputs,cfg)
        return dict(days_reconstructed=len(days),execution_completed=status['status']=='completed',
                    financial_constraints_always_satisfied=None)
    return checked_call('account',check,evidence_kind(inputs))
