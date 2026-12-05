"""Diagnose budget/turnover conflict without changing approved constraints."""
from pathlib import Path
import math
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from run_five_state_budget import (ROOT, PRIOR, HMM, BONDS, joint, jm, forward_bonds,
    FiveStateBudgetMarket, FiveBudgetHMM, FiveBudgetPPO, evaluate, equal_replay,
    write_results, compare, INITIAL, EXECUTION, read, save_json, digest, status)
from cvar_portfolio.multiasset_ppo.allocation import AllocationError, allocate, _profile, weighted_cvar
from cvar_portfolio.multiasset_ppo.training import PPOConfig, seed_everything, collect_rollout
from cvar_portfolio.multiasset_ppo.policy import ActorCritic, ObservationNormalizer
import torch
from openpyxl import load_workbook
from datetime import datetime

OUT=ROOT/'artifacts/joint-ppo/five-state-budget-diagnosis-v1'


def minimum_risk(q,ranks,prior,returns,p,cap,bond):
    profile,limits,_=_profile(q,ranks,prior,cap,bond,True)
    n,m=profile.shape
    # Independent per-security absolute turnover epigraph, not bucket cuts.
    zero=sparse.csc_matrix((n,253))
    A1=sparse.hstack((sparse.csc_matrix(profile),-sparse.eye(n),zero))
    A2=sparse.hstack((-sparse.csc_matrix(profile),-sparse.eye(n),zero))
    loss=-returns@profile[:-1]
    A3=sparse.hstack((sparse.csc_matrix(loss),sparse.csc_matrix((252,n)),
                      -np.ones((252,1)),-sparse.eye(252)))
    turn=sparse.csc_matrix(np.r_[np.zeros(m),np.ones(n)*.5,np.zeros(253)][None,:])
    A=sparse.vstack((A1,A2,A3,turn),format='csc');b=np.r_[prior,-prior,np.zeros(252),.5]
    objective=np.r_[np.zeros(m+n),1.,p/.05]
    bounds=[(0,float(v)) for v in limits]+[(0,None)]*n+[(None,None)]+[(0,None)]*252
    E=sparse.csc_matrix(np.r_[np.ones(m),np.zeros(n+253)][None,:])
    result=linprog(objective,A_ub=A,b_ub=b,A_eq=E,b_eq=[1.],bounds=bounds,method='highs')
    if not result.success:return dict(status=result.status,message=result.message)
    weights=profile@result.x[:m];risk=weighted_cvar(-(returns@weights[:-1]),p)
    np.testing.assert_allclose(risk,result.fun,atol=1e-8,rtol=0)
    assert abs(weights.sum()-1)<1e-8 and np.abs(weights-prior).sum()/2<=.5+1e-8
    return dict(status=0,minimum_cvar=float(risk),turnover=float(np.abs(weights-prior).sum()/2))


def diagnose(env,error):
    m,day=env.market,env.day
    with env._use_lagged_state():
        _,prev=env._weights_at(day-1)
        stock,held,gold,cash=env._held_categories(prev)
        q,ranks=m.signal(day);basket=m.basket(day,env.state.units)
        bonds=basket+sorted(set(held)-set(basket));ids=np.flatnonzero((q>0)|(stock>0))
        rows,ref,_=m.scenario_rows(day,ids,bonds)
        _,p,h,cap,budget=m.context(day)
        prior=np.r_[stock[ids],[held.get(c,0.) for c in bonds],gold,cash]
        bond=np.array([1/len(basket) if c in basket else 0 for c in bonds])
        pref=env.allocation_preference(np.zeros(3))
        result=allocate(q[ids],ranks[ids],prior,rows,p,h,cap,pref,True,bond_weights=bond,
            reference_bond=ref,retain_old_bonds=True,allow_turnover_relaxation=True)
        minrisk=minimum_risk(q[ids],ranks[ids],prior,rows,p,cap,bond)
        snapshot=dict(cutoff=int(m.dates[day-1]),state=env.state.__dict__,previous_weights=prior.tolist(),
            codes=[m.stocks[i] for i in ids]+bonds+[m.gold_code,'cash'])
    name=f'{env.__class__.__name__}-{int(m.dates[env.signals[0]])}-{int(m.dates[day])}'
    np.savez_compressed(OUT/f'{name}-problem.npz',q=q[ids],ranks=ranks[ids],prior=prior,returns=rows,
                       probabilities=p,bond_profile=bond,reference_bond=ref,single_cap=cap,equity=h)
    evidence=dict(error=str(error),signal=int(m.dates[day]),decision=env.k+1,
        budget=budget,stock=float(stock.sum()),bond=float(sum(held.values())),gold=gold,cash=cash,
        five_probabilities=m.five[day-1].tolist(),equity_reference=h,
        hypothetical_minimum_turnover=result['certificate']['minimum_turnover'],
        minimum_risk_under_50pct=minrisk,diagnostic_only_no_relaxed_trade=True,snapshot=snapshot)
    save_json(OUT/f'{name}.json',evidence)
    return {k:v for k,v in evidence.items() if k!='snapshot'}


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    EXECUTION['cost_per_side']=.001;jm._forward_bonds=forward_bonds;joint.BOND=BONDS
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    states=pd.read_csv(ROOT/'artifacts/joint-ppo/five-state-budget-v1/five_states.csv',float_precision='round_trip').set_index('date')
    m=FiveStateBudgetMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5',five_states=states)
    periods=np.flatnonzero((m.dates>=joint.BEGIN)&(m.dates<=joint.END));dates=m.dates[periods]
    navs=pd.DataFrame({'date':np.r_[20231229,dates]});results={}
    book=load_workbook(compare.INDEX,read_only=True,data_only=True)
    index={int(r[0].strftime('%Y%m%d')):float(r[5]) for r in book['A500_Index_Daily'].values if isinstance(r[0],datetime)};book.close()
    prices=np.array([index.get(int(d),np.nan) for d in m.dates]);p=np.array([index[int(d)] for d in navs.date])
    navs['a500']=p/p[0];results['a500']=compare.summary(compare.benchmark_rows(dates,p[1:]/p[0]*INITIAL))
    for v in [results['a500']['full'],*results['a500']['annual'].values()]:v['risk_breach_days']=None
    results['equal25'],v=equal_replay(m,OUT,prices);navs['equal25']=[1.,*v];write_results(OUT,results,navs)
    results['full_q5'],v=evaluate(m,OUT,'full_q5');navs['full_q5']=[1.,*v];write_results(OUT,results,navs)
    evidence={}
    # Real OOS start and training-origin paths are distinct initial conditions.
    for label,cls,begin,end in [('hmm_test',FiveBudgetHMM,joint.BEGIN,joint.END),
        ('hmm_long',FiveBudgetHMM,20210104,joint.END),('equal_preference_long',FiveBudgetPPO,20210104,joint.END)]:
        env=cls(m,begin,end,True);env.reset()
        try:
            for n,_ in enumerate(env.signals,1):
                env.step(np.zeros(3))
                if n%40==0:status(OUT,'diagnostic_path',path=label,completed=n,total=len(env.signals))
            evidence[label]=dict(status='passed',decisions=len(env.signals))
        except AllocationError as error:
            evidence[label]=dict(status='infeasible',**diagnose(env,error))
        save_json(OUT/'diagnosis.json',evidence)
    # Verify the actual first stochastic rollout of each annual training problem.
    cfg=PPOConfig(**read(PRIOR/'protocol.json')['ppo'])
    bounds=read(PRIOR/'annual-boundaries.json')
    for year in (2024,2025,2026):
        seed_everything(cfg.seed,cfg.cpu_threads)
        env=FiveBudgetPPO(m,20210104,bounds[str(year)]['last_training_date'],True)
        obs=env.reset();policy=ActorCritic(len(obs),hidden_width_1=cfg.hidden_width_1,hidden_width_2=cfg.hidden_width_2)
        norm=ObservationNormalizer(len(obs))
        try:
            with torch.no_grad():rollout=collect_rollout(env,policy,norm)
            evidence[str(year)]=dict(status='first_stochastic_rollout_passed',decisions=len(env.signals))
        except AllocationError as error:
            evidence[str(year)]=dict(status='infeasible',**diagnose(env,error))
        save_json(OUT/'diagnosis.json',evidence);status(OUT,'initial_stochastic_path',year=year,result=evidence[str(year)]['status'])
    save_json(OUT/'complete.json',dict(status='diagnosis_only_no_policy_update',files={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))


if __name__=='__main__':main()
