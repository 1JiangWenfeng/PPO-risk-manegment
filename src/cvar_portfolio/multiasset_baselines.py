"""Finite, unverified three-ETF research baselines; no training or live orders."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import traceback
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CODES = ["510300.SH", "511010.SH", "518880.SH"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def validate_config(c):
    if c['mode'] != 'local_research_unverified' or c['data_certified'] or c['promotion_allowed']:
        raise ValueError('Unverified research only')
    if list(c['assets']) != CODES or c['local_codes'] != CODES[:2]:
        raise ValueError('Explicit three-asset identities required')
    if not (pd.Timestamp(c['start']) < pd.Timestamp(c['end'])):
        raise ValueError('Invalid date range')
    for w in c['accounts'].values():
        if len(w) != 3 or not np.isfinite(w).all() or min(w) < 0 or abs(sum(w)-1) > 1e-12:
            raise ValueError('Invalid weights')
    if not 0 <= c['cost_per_side'] < 1 or c['initial_cash'] <= 0 or c['unit_step'] <= 0:
        raise ValueError('Invalid account parameters')
    if c['cash_return'] != 0 or c['quote_available_at_assumption'] != '18:00:00+08:00':
        raise ValueError('Unsupported cash/time convention')
    return c


def read_sources(c):
    """Read the two explicit local codes; no candidate selection by future coverage."""
    root = Path(c['source_root'])
    rows, sources, days = [], [], []
    start, end = c['start'].replace('-', ''), c['end'].replace('-', '')
    paths = sorted(p for p in root.glob('*/*.csv') if start <= p.name[:8] <= end)
    if not paths:
        raise ValueError('No local daily files')
    for path in paths:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        day = pd.to_datetime(path.name[:8], format='%Y%m%d').strftime('%Y-%m-%d')
        days.append(day)
        found = set()
        for line, r in enumerate(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))), 2):
            code = r['TS代码']
            if code not in c['local_codes']:
                continue
            if code in found or str(r['交易日期']) != path.name[:8]:
                raise ValueError(f'Duplicate or date mismatch: {path}:{line}')
            found.add(code)
            price, factor = float(r['收盘价(元)']), float(r['复权因子'])
            rows.append(dict(date=day, code=code, asset_class=c['assets'][code],
                name=r['证券名称（当日记录或已采集历史快照）'], raw_close=price,
                adj_factor=factor, analysis_price=price*factor,
                volume_lots=float(r['成交量(手)']), amount_cny=float(r['成交额(千元)'])*1000,
                available_at=f'{day}T18:00:00+08:00', availability_verified=False,
                price_basis='local_close_times_factor_unverified', source=str(path), source_row=line,
                source_sha256=digest))
        if sha(path) != digest:
            raise ValueError('Source changed while reading')
        sources.append(dict(path=str(path), sha256=digest, selected_rows=len(found)))
    if len(days) != len(set(days)):
        raise ValueError('Duplicate daily files')
    zip_path = Path(c['gold_zip'])
    raw_zip = zip_path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as z:
        members = [n for n in z.namelist() if Path(n).name == c['gold_member_basename']]
        if len(members) != 1:
            raise ValueError('Ambiguous gold source')
        member = members[0]
        raw = z.read(member)
        gold = pd.read_csv(io.BytesIO(raw), encoding='utf-8-sig')
    gold['日期'] = pd.to_datetime(gold['日期']).dt.strftime('%Y-%m-%d')
    if gold['日期'].duplicated().any():
        raise ValueError('Duplicate gold dates')
    for i, r in gold.iterrows():
        day = r['日期']
        if not c['start'] <= day <= c['end']:
            continue
        rows.append(dict(date=day, code=CODES[2], asset_class='gold', name='华安黄金ETF',
            raw_close=float(r['收盘']), adj_factor=1.0, analysis_price=float(r['收盘']),
            volume_lots=float(r['成交量']), amount_cny=float(r['成交额']),
            available_at=f'{day}T18:00:00+08:00', availability_verified=False,
            price_basis='package_qfq_close_unverified_no_extra_factor',
            source=f'{zip_path}!{member}', source_row=int(i)+2,
            source_sha256=hashlib.sha256(raw).hexdigest()))
    sources.append(dict(path=str(zip_path), sha256=hashlib.sha256(raw_zip).hexdigest(),
                        member=member, member_sha256=hashlib.sha256(raw).hexdigest()))
    if sha(zip_path) != sources[-1]['sha256']:
        raise ValueError('ZIP changed while reading')
    return pd.DataFrame(rows).sort_values(['date','code']), days, sources


def align_panel(panel, days):
    """Never intersect away a missing session or fabricate a zero return."""
    if panel.duplicated(['date','code']).any() or len(days) != len(set(days)):
        raise ValueError('Duplicate keys')
    if days != sorted(days) or any(pd.Timestamp(d).weekday() > 4 for d in days):
        raise ValueError('Invalid observed trading calendar')
    expected = pd.MultiIndex.from_product([days, CODES], names=['date','code'])
    frame = panel.set_index(['date','code'])
    missing = expected.difference(frame.index)
    if len(missing):
        raise ValueError(f'Missing observed prices, cannot drop sessions: {list(missing[:20])}')
    extra = frame.index.difference(expected)
    if len(extra):
        raise ValueError(f'Unexpected asset/calendar observations: {list(extra[:20])}')
    frame = frame.reindex(expected).reset_index()
    nums = frame[['raw_close','adj_factor','analysis_price','volume_lots','amount_cny']].to_numpy(float)
    if not np.isfinite(nums).all() or (nums[:,:3] <= 0).any() or (nums[:,3:] < 0).any():
        raise ValueError('Invalid price or liquidity')
    anchors = frame[frame.date == days[0]].set_index('code')['analysis_price']
    frame['unit_price'] = frame.analysis_price / frame.code.map(anchors)
    frame['tradable'] = (frame.volume_lots > 0) & (frame.amount_cny > 0)
    wide = frame.pivot(index='date', columns='code', values='unit_price').reindex(index=days, columns=CODES)
    daily = wide.pct_change(fill_method=None).iloc[1:].reset_index().rename(columns={'date':'end_date'})
    daily.insert(0, 'start_date', days[:-1])
    daily['available_at'] = daily.end_date + 'T18:00:00+08:00'
    weekly_dates = pd.Series(days, index=pd.to_datetime(days).to_period('W-FRI')).groupby(level=0).last().tolist()
    weekly = wide.loc[weekly_dates].pct_change(fill_method=None).iloc[1:].reset_index().rename(columns={'date':'end_date'})
    weekly.insert(0,'start_date', weekly_dates[:-1])
    weekly['right_boundary_week_incomplete'] = weekly.end_date.eq(days[-1]) & (pd.Timestamp(days[-1]).weekday() != 4)
    return frame, wide, daily, weekly


def signal_indices(days):
    # Schedule is exogenous observed-session metadata, never based on returns.
    weeks = pd.to_datetime(days).to_period('W-FRI')
    return sorted({0} | {i for i in range(len(days)-1) if weeks[i] != weeks[i+1]}) if len(days)>1 else []


def simulate(prices, tradable, weights, c):
    """Fixed signal-close quantity; next close fills cannot resize the target."""
    days = list(prices.index)
    p, valid = prices.to_numpy(float), tradable.to_numpy(bool)
    n = len(days); signal_set = set(signal_indices(days))
    q = np.zeros(3); cash = float(c['initial_cash']); pending = None
    fee_rate, step = c['cost_per_side'], c['unit_step']
    ledger, trades, orders = [], [], []
    prev_nav = c['initial_cash']
    for i, day in enumerate(days):
        before_nav = cash + q @ p[i]
        day_fee = day_turnover = 0.0
        if pending is not None:
            signal_day, desired = pending
            delta = desired-q
            fills = np.zeros(3)
            # Untradable orders expire; no hypothetical fill or rolling forward.
            sells = np.where(valid[i], np.minimum(delta,0),0)
            for j in range(3):
                if sells[j] < 0:
                    qty = sells[j]; amount = -qty*p[i,j]; fee = amount*fee_rate
                    q[j] += qty; cash += amount-fee; fills[j] = qty
                    day_fee += fee; day_turnover += amount/before_nav
                    trades.append(dict(date=day, signal_date=signal_day, code=CODES[j],
                        quantity=qty, price=p[i,j], notional=amount, fee=fee))
            buys = np.where(valid[i],np.maximum(delta,0),0)
            needed = (buys*p[i]).sum()*(1+fee_rate)
            scale = min(1.0, cash/needed) if needed > 0 else 1.0
            buys = np.floor(buys*scale/step)*step
            for j in range(3):
                if buys[j] > 0:
                    qty = buys[j]; amount = qty*p[i,j]; fee = amount*fee_rate
                    q[j] += qty; cash -= amount+fee; fills[j] = qty
                    day_fee += fee; day_turnover += amount/before_nav
                    trades.append(dict(date=day, signal_date=signal_day, code=CODES[j],
                        quantity=qty, price=p[i,j], notional=amount, fee=fee))
                orders.append(dict(signal_date=signal_day, execution_date=day, code=CODES[j],
                    desired_quantity=desired[j], requested_delta=delta[j], filled_delta=fills[j],
                    unfilled_delta=delta[j]-fills[j], tradable=bool(valid[i,j]), buy_cash_scale=scale))
            pending = None
        nav = cash+q @ p[i]
        if cash < -1e-7 or min(q) < -1e-9 or abs(before_nav-day_fee-nav) > 1e-6:
            raise ValueError('Account conservation failure')
        row = dict(date=day, nav=nav, cash=cash, daily_return=nav/prev_nav-1,
            fees=day_fee, two_way_turnover=day_turnover, pretrade_nav=before_nav)
        row.update({f'quantity_{k}':q[j] for j,k in enumerate(CODES)})
        row.update({f'weight_{k}':q[j]*p[i,j]/nav for j,k in enumerate(CODES)})
        ledger.append(row)
        if i in signal_set:
            desired = np.floor((nav*np.asarray(weights)/(1+fee_rate)/p[i])/step)*step
            pending = (day, desired)
        prev_nav = nav
    return pd.DataFrame(ledger), pd.DataFrame(trades, columns=['date','signal_date','code','quantity','price','notional','fee']), pd.DataFrame(orders)


def metrics(ledger, c, initial=None):
    r = ledger.daily_return.to_numpy(float)
    n = len(r); ann = c['annualization']; alpha = c['cvar_confidence']
    losses = np.sort(-r)[::-1]; mass = n*(1-alpha)
    full = int(np.floor(mass)); frac = mass-full
    cvar = (losses[:full].sum() + (losses[full]*frac if full<n else 0))/mass
    nav = ledger.nav.to_numpy(float)
    initial = c['initial_cash'] if initial is None else initial
    peaks = np.maximum.accumulate(np.r_[initial,nav])[1:]
    std = float(r.std(ddof=1)) if n>1 else 0
    result = dict(days=n, start=str(ledger.date.iloc[0]), end=str(ledger.date.iloc[-1]),
        total_return=float(nav[-1]/initial-1), annual_return=float((nav[-1]/initial)**(ann/n)-1),
        sharpe=float(r.mean()/std*np.sqrt(ann)) if std>0 else None,
        annual_volatility=float(std*np.sqrt(ann)), daily_cvar95=float(cvar),
        max_drawdown=float(np.min(nav/peaks-1)), fees=float(ledger.fees.sum()),
        annual_two_way_turnover=float(ledger.two_way_turnover.sum()*ann/n),
        average_cash_weight=float((ledger.cash/ledger.nav).mean()))
    result['average_weights'] = {k:float(ledger[f'weight_{k}'].mean()) for k in CODES}
    return result


def run(config, output):
    c = validate_config(json.loads(Path(config).read_text(encoding='utf-8')))
    out = Path(output).resolve(); allowed = (ROOT/'artifacts/multiasset-baselines').resolve()
    if not out.is_relative_to(allowed) or out == allowed or out.exists():
        raise ValueError('Use a new child of artifacts/multiasset-baselines; preserve failures')
    out.mkdir(parents=True)
    save_json(out/'config.json',c)
    status = dict(status='running', data_certified=False, promotion_allowed=False, blinded=False)
    save_json(out/'status.json',status)
    try:
        print('Read and hash two local ETFs and packaged gold',flush=True)
        panel, days, sources = read_sources(c)
        save_json(out/'source_manifest.json',sources)
        panel.to_csv(out/'source_observations.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame({'date':days}).to_csv(out/'calendar.csv',index=False)
        print(f'Align {len(days)} observed sessions',flush=True)
        panel, prices, daily, weekly = align_panel(panel,days)
        panel.to_parquet(out/'unified_panel.parquet',index=False)
        prices.to_csv(out/'unit_prices.csv')
        daily.to_csv(out/'daily_returns.csv',index=False)
        weekly.to_csv(out/'weekly_returns.csv',index=False)
        tradable = panel.pivot(index='date',columns='code',values='tradable').reindex(index=days,columns=CODES)
        schedules = [dict(signal_date=days[i], signal_at=days[i]+'T18:00:00+08:00',
                         execution_date=days[i+1], execution_at=days[i+1]+'T15:00:00+08:00') for i in signal_indices(days)]
        pd.DataFrame(schedules).to_csv(out/'schedule.csv',index=False)
        summaries, annual = {}, {}
        for name, weights in c['accounts'].items():
            print('Run '+name,flush=True)
            dest = out/name;dest.mkdir()
            ledger,trades,orders = simulate(prices,tradable,weights,c)
            for key,table in [('ledger',ledger),('trades',trades),('orders',orders)]:
                table.to_csv(dest/f'{key}.csv',index=False,float_format='%.17g')
            summaries[name] = metrics(ledger,c)
            annual[name] = {}
            for year, group in ledger.groupby(ledger.date.str[:4]):
                initial = group.nav.iloc[0]/(1+group.daily_return.iloc[0])
                annual[name][year] = metrics(group,c,initial)
        save_json(out/'metrics.json',summaries)
        save_json(out/'annual_metrics.json',annual)
        # Audit reads persisted files and reconstructs without calling simulate.
        from .multiasset_baselines_audit import audit
        accepted = audit(out)
        save_json(out/'acceptance.json',accepted)
        for item in sources:
            if sha(item['path']) != item['sha256']:
                raise ValueError('Source changed after run')
        status.update(status='completed', completed_accounts=len(summaries), rows=len(panel),
            daily_return_rows=len(daily), weekly_return_rows=len(weekly), signals=len(schedules),
            source_unchanged=True, engineering_accepted=True, strict_admission=False)
        save_json(out/'status.json',status)
        implementation = [Path(__file__), ROOT/'src/cvar_portfolio/multiasset_baselines_audit.py',
            ROOT/'scripts/run_multiasset_baselines.py', Path(config),
            ROOT/'docs/多资产统一数据与基准组合实施协议.md']
        save_json(out/'manifest.json',dict(implementation={str(p.resolve()):sha(p) for p in implementation},
            outputs={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}))
        print(json.dumps(status,ensure_ascii=False),flush=True)
    except Exception as e:
        status.update(status='failed',error=str(e))
        save_json(out/'status.json',status)
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    return out
