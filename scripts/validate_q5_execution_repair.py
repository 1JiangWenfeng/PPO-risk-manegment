"""Q5四阶段独立工程验收；不读真实行情、不训练alpha、不改冻结包。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from q5_execution.engine import Book, Market, Risk, plan_orders, execute, TOL
from q5_execution.calibration import Observation, calibrate, CalibrationUnavailable
from q5_execution.controller import RepairController


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def peak_memory():
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize',
            'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    kernel=ctypes.WinDLL('kernel32')
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    psapi=ctypes.WinDLL('psapi')
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    c=Counters();c.cb=ctypes.sizeof(c)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb):
        raise OSError('cannot query process peak memory')
    return c.PeakWorkingSetSize/2**20


def market(cfg,session=0,prices=(10.,100.),can_sell=(True,True)):
    return Market(session,np.array(prices),np.array([True,True]),np.array(can_sell),
        np.array([cfg['stock_fee'],cfg['bond_fee']]),np.zeros(2),np.array([True,False]),np.array([True,False]))


def risk(cfg,asof=0,buffer=0.):
    size=cfg['scenario_count']
    return Risk(asof,np.tile([-.05,-.001],(size,1)),np.full(size,1/size),.03,buffer,cfg['alpha'])


def plan(cfg,book,known,contract,session,initial=False):
    return plan_orders(book,known,np.array([.6,.4]),contract,.6,1.,session,
        initial=initial,turnover_cap=cfg['turnover_cap'],trade_penalty=cfg['trade_penalty'])


def independent_executions(cfg,seed,count,start,buffer=0.):
    """独立合成订单，不能累乘为组合收益；价格扰动在生成订单之后才交给成交端。"""
    rng=np.random.default_rng(seed)
    observations=[];rows=[]
    for i in range(count):
        session=start+2*i
        b=Book(session,np.zeros(2),100000.,np.zeros(2))
        p=plan(cfg,b,market(cfg,session),risk(cfg,session,buffer),session+1,True)
        ratios=np.exp(rng.normal(0.,[.035,.004]))
        out=execute(b,p,market(cfg,session+1,prices=np.array([10.,100.])*ratios))
        assert p.status=='feasible' and out.book.cash>=0 and abs(out.accounting_error)<1e-7
        observations.append(Observation(session,session+1,-1,p.predicted_risk,out.risk,'synthetic'))
        rows.append(dict(session=session,prices_ratio=ratios.tolist(),predicted_risk=p.predicted_risk,
            actual_risk=out.risk,budget=.03,buffer=buffer,stock_weight=float(out.weights[0]),
            bond_weight=float(out.weights[1]),cash_weight=out.book.cash/out.nav,fee=out.fee,
            accounting_error=out.accounting_error,status=out.status))
    return observations,rows


def stats(rows):
    excess=np.maximum(np.array([r['actual_risk']-r['budget'] for r in rows]),0.)
    return dict(count=len(rows),breaches=int(np.sum(excess>TOL)),
        mean_excess_bps=float(excess.mean()*10000),p95_excess_bps=float(np.quantile(excess,.95)*10000),
        max_excess_bps=float(excess.max()*10000),mean_stock_weight=float(np.mean([r['stock_weight'] for r in rows])),
        mean_bond_weight=float(np.mean([r['bond_weight'] for r in rows])),
        mean_cash_weight=float(np.mean([r['cash_weight'] for r in rows])),
        mean_fee=float(np.mean([r['fee'] for r in rows])),
        max_accounting_error=float(max(abs(r['accounting_error']) for r in rows)))


def daily_loop(cfg,repair):
    """预设压力路径：首笔跳价、后续漂移、一次冻结与恢复，时点不回写。"""
    b=Book(0,np.zeros(2),100000.,np.zeros(2))
    contract=risk(cfg)
    pending=plan(cfg,b,market(cfg),contract,1,True)
    controller=RepairController((1,6,11,16),cfg['risk_tolerance'])
    ledger=[];plans=[];old_nav=100000.
    for session in range(1,19):
        price=12. if session<9 else 14.
        known=market(cfg,session,(price,100.),(session not in (10,11),True))
        pre_nav=float(b.cash+b.units @ known.prices)
        gain=pre_nav-old_nav
        fee=turnover=0.;exec_status='hold'
        if pending is not None and pending.execution_session==session:
            if pending.status=='constraints_infeasible':
                controller.mark_blocked(session,pending.reason)
                exec_status='constraints_infeasible'
            else:
                old_cash=b.cash
                filled=execute(b,pending,known)
                fee=filled.fee
                turnover=.5*(filled.buy_value+filled.sell_value+abs(filled.book.cash-old_cash))/pre_nav
                assert pending.initial or turnover<=cfg['turnover_cap']+1e-8
                b=filled.book;exec_status=filled.status
            pending=None
        b=b.advance(session)
        nav=float(b.cash+b.units @ known.prices)
        assert abs(nav-(old_nav+gain-fee))<1e-7
        weights=b.units*known.prices/nav
        cv=contract.measure(weights)
        controller.observe(session,cv,contract.budget)
        ledger.append(dict(session=session,nav=nav,cash=b.cash,units=b.units.tolist(),
            stock_weight=float(weights[0]),cvar=cv,budget=contract.budget,fee=fee,
            turnover=turnover,valuation_gain=gain,execution=exec_status,state=controller.state,
            next_correction=controller.due,accounting_error=nav-(old_nav+gain-fee)))
        # 仅在允许成交日前一交易日生成订单，避免借用下一收盘价/状态。
        if repair and controller.due==session+1 and controller.state in ('pending','blocked'):
            pending=controller.prepare(b,known,np.array([.6,.4]),contract,.6,1.,turnover_cap=cfg['turnover_cap'])
            plans.append(dict(signal=session,execution=pending.execution_session,status=pending.status,
                predicted_risk=pending.predicted_risk,orders=pending.orders.tolist(),reason=pending.reason))
        old_nav=nav
    return dict(ledger=ledger,plans=plans,events=controller.events,
        breach_days=sum(r['cvar']>.03+TOL for r in ledger),
        total_fee=sum(r['fee'] for r in ledger),final_state=controller.state,
        blocked_execution_count=sum(r['execution']=='constraints_infeasible' for r in ledger))


def resource_check(cfg):
    rng=np.random.default_rng(43)
    n,s=1000,cfg['scenario_count']
    returns=rng.normal(0.,.01,(s,1))*rng.uniform(.8,1.2,(1,n))+rng.normal(0.,.002,(s,n))
    returns[:,-1]=rng.normal(0.,.001,s)
    equity=np.ones(n,dtype=bool);equity[-1]=False
    prices=rng.uniform(20,80,n);prices[-1]=100.
    m=Market(0,prices,np.ones(n,dtype=bool),np.ones(n,dtype=bool),
        np.where(equity,cfg['stock_fee'],cfg['bond_fee']),np.zeros(n),equity,equity)
    b=Book(0,np.zeros(n),1000000.,np.zeros(n))
    target=np.r_[np.full(n-1,.6/(n-1)),.4]
    probabilities=rng.uniform(.5,1.5,s);probabilities/=probabilities.sum()
    r=Risk(0,returns,probabilities,.008,alpha=cfg['alpha'])
    t=time.perf_counter()
    p=plan_orders(b,m,target,r,.6,.05,1,initial=True,trade_penalty=cfg['trade_penalty'])
    elapsed=time.perf_counter()-t
    assert p.status=='feasible' and p.predicted_risk<=r.budget+TOL
    assert p.weights[:-1].sum()<=.6+TOL and p.weights[:-1].max()<=.05+TOL
    return dict(assets=n,scenarios=s,solver='scipy-highs-sparse-lp',seconds=elapsed,
        process_peak_mib=peak_memory(),status=p.status,predicted_risk=p.predicted_risk,
        budget=r.budget,stock_weight=float(p.weights[:-1].sum()),cash_weight=float(1-p.weights.sum()))


def run(cfg,out):
    if cfg['real_data_enabled'] or cfg['calibration_evidence'] is not None:
        raise ValueError('此入口仅做合成验收，真实协议须独立实现并审计')
    if (cfg['risk_tolerance']!=TOL or cfg['tracking_l1']!=1. or not cfg['initial_deployment_exempt'] or
        cfg['correction']!={'execution':'next_regular_rebalance_close','same_close_retrade':False,'turnover_override':False}):
        raise ValueError('unsupported execution contract')
    started=time.perf_counter()
    obs,cal_rows=independent_executions(cfg,7,80,0)
    estimate=calibrate(obs,asof=200,quantile=cfg['buffer']['quantile'],min_observations=cfg['buffer']['min_observations'])
    dump(out/'calibration.json',dict(estimate=asdict(estimate),records=[asdict(x) for x in obs],executions=cal_rows))
    try:
        estimate.require_real()
    except CalibrationUnavailable:
        real_gate='blocked_synthetic_not_financial_calibration'
    else:
        raise AssertionError('synthetic evidence incorrectly accepted')
    dump(out/'progress.json',dict(stage='evaluation',calibration_count=len(obs)))
    _,base=independent_executions(cfg,19,60,200,0.)
    _,buffered=independent_executions(cfg,19,60,200,estimate.value)
    dump(out/'paired_executions.json',dict(no_buffer=base,buffered=buffered))
    monitor=daily_loop(cfg,False);repair=daily_loop(cfg,True)
    dump(out/'daily_ledger.json',dict(monitor_only=monitor,with_correction=repair))
    assert repair['final_state']=='resolved' and repair['blocked_execution_count']==1
    assert all(p['execution']>p['signal'] for p in repair['plans'])
    dump(out/'progress.json',dict(stage='resource_check',assets=1000,scenarios=cfg['scenario_count']))
    resource=resource_check(cfg)
    result=dict(completed=True,scope='synthetic_engineering_only',real_data_gate=real_gate,
        buffer=asdict(estimate),paired_execution=dict(no_buffer=stats(base),buffered=stats(buffered)),
        daily=dict(monitor_breach_days=monitor['breach_days'],repair_breach_days=repair['breach_days'],
            repair_total_fee=repair['total_fee'],monitor_total_fee=monitor['total_fee'],
            blocked_executions=repair['blocked_execution_count'],final_state=repair['final_state'],
            recovery_events=[e for e in repair['events'] if e.get('recovered_now')]),
        resource=resource,seconds=time.perf_counter()-started,peak_mib=peak_memory(),
        limitations=['没有真实行情回放或收益结果','独立执行样本不是连续策略',
            '合成缓冲不是金融最优值或任意跳价保证','日路径使用固定情景和预算，未接入动态HMM',
            '下一常规周度调仓纠偏，换手无豁免','尚需真实价格/数量/状态证据与时间前向开发记录'])
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    base=(ROOT/'artifacts/q5-execution-repair').resolve()
    out=(args.output or base/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    if not out.is_relative_to(base):
        parser.error('output must stay under artifacts/q5-execution-repair')
    out.mkdir(parents=True,exist_ok=False)
    try:
        config=ROOT/'configs/q5-execution-repair.json'
        cfg=json.loads(config.read_text(encoding='utf-8'))
        bundle=ROOT/'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'
        registry=json.loads((bundle/'configs/files.sha256.json').read_text(encoding='utf-8'))
        for name,expected in registry.items():
            assert digest(bundle/name)==expected, name
        protected=[ROOT/'configs/main.yaml',bundle/'configs/files.sha256.json',
            *[bundle/name for name in registry]]
        originals={str(p.relative_to(ROOT)):digest(p) for p in protected}
        source=[Path(__file__),config,*sorted((ROOT/'src/q5_execution').glob('*.py')),
            ROOT/'tests/unit/test_q5_execution_repair.py']
        dump(out/'protocol.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            config=cfg,calibration_seed=7,evaluation_seed=19,resource_seed=43,
            calibration_count=80,evaluation_count=60,synthetic_asof=200,
            source_hashes={str(p.relative_to(ROOT)):digest(p) for p in source},protected_hashes=originals))
        result=run(cfg,out)
        assert originals=={str(p.relative_to(ROOT)):digest(p) for p in protected}
        result['protected_files_unchanged']=len(protected)
        result['bundle_registered_files_verified']=len(registry)
        dump(out/'summary.json',result)
        dump(out/'progress.json',dict(stage='completed',completed=True))
        dump(out/'manifest.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
        print(json.dumps(dict(output=str(out),**result),ensure_ascii=False,indent=2))
    except Exception:
        dump(out/'failure.json',dict(completed=False,traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
