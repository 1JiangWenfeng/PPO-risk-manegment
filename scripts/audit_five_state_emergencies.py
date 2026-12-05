"""Rebuild emergency LPs from frozen t-1 holdings and original market sources."""
import argparse
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from run_five_state_budget import ROOT, BONDS, joint, jm, forward_bonds, FiveStateBudgetMarket, read, save_json, digest
from cvar_portfolio.multiasset_ppo.allocation import _profile, weighted_cvar
from cvar_portfolio.q5_multiasset.execution import mark_weights
from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.multiasset_ppo.environment import calendar


def minimum_turnover(profile,limits,previous,returns,p,budget):
    n,m=profile.shape
    A1=sparse.hstack((sparse.csc_matrix(profile),-sparse.eye(n),sparse.csc_matrix((n,253))))
    A2=sparse.hstack((-sparse.csc_matrix(profile),-sparse.eye(n),sparse.csc_matrix((n,253))))
    A3=sparse.hstack((sparse.csc_matrix(-returns@profile[:-1]),sparse.csc_matrix((252,n)),-np.ones((252,1)),-sparse.eye(252)))
    cvar=sparse.csc_matrix(np.r_[np.zeros(m+n),1.,p/.05][None,:])
    A=sparse.vstack((A1,A2,A3,cvar),format='csc');b=np.r_[previous,-previous,np.zeros(252),budget]
    objective=np.r_[np.zeros(m),np.full(n,.5),np.zeros(253)]
    equality=sparse.csc_matrix(np.r_[np.ones(m),np.zeros(n+253)][None,:])
    bounds=[(0,float(v)) for v in limits]+[(0,None)]*n+[(None,None)]+[(0,None)]*252
    r=linprog(objective,A_ub=A,b_ub=b,A_eq=equality,b_eq=[1.],bounds=bounds,method='highs',
              options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not r.success:raise ValueError(r.message)
    actual=profile@r.x[:m]
    turnover=float(np.abs(actual-previous).sum()/2)
    risk=weighted_cvar(-(returns@actual[:-1]),p)
    np.testing.assert_allclose(turnover,r.fun,atol=2e-8,rtol=0)
    assert risk<=budget+2e-8
    return turnover


def audit_contract_cashflows(rows,market):
    previous={};duplicates=0;max_error=0.
    positions={int(d):i for i,d in enumerate(market.dates)}
    for row in rows:
        day=positions[row['date']]
        by_issue=defaultdict(list)
        for code,units in previous.items():
            if code in market.bond_columns:
                issue=market.bonds.market.issues[market.bond_columns[code]]
                by_issue[issue].append((code,units))
        duplicates+=sum(len(v)>1 for v in by_issue.values())
        expected=defaultdict(float);actual=defaultdict(float)
        for event in market.events.get(day,()):
            for code,units in by_issue.get(event.issue,[]):
                expected[(code,event.kind)]+=units*event.amount
        for event in row['cashflows']:actual[(event['code'],event['kind'])]+=event['credit']
        assert set(expected)==set(actual),(row['date'],'contract event coverage')
        error=max((abs(actual[k]-v) for k,v in expected.items()),default=0.)
        assert error<1e-4,(row['date'],'contract cashflow',error)
        max_error=max(max_error,error);previous=row['units']
    return dict(duplicate_issue_holding_days=duplicates,max_contract_cashflow_error=max_error)


def audit(run):
    output=run.parent/(run.name+'-independent-audit');output.mkdir(exist_ok=False)
    for name,sha in read(run/'complete.json')['files'].items():
        assert digest(run/name)==sha,name
    for name,sha in read(run/'code.json').items():assert digest(ROOT/name)==sha,name
    index_path=ROOT.parent/'数据/01_A500_Index_Daily.xlsx'
    index_sha=digest(index_path)
    expected=read(ROOT/'artifacts/joint-ppo/equal25-a500-all-bonds-v1/source.json')['inputs'][str(index_path)]
    assert index_sha==expected,'A500 source changed'
    jm._forward_bonds=forward_bonds;joint.BOND=BONDS
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(run/'inputs.json')
    states=pd.read_csv(run/'five_states.csv',float_precision='round_trip').set_index('date')
    m=FiveStateBudgetMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5',five_states=states)
    boundaries=read(run/'annual-boundaries.json')
    rollout_count=0
    for year,bound in boundaries.items():
        signals,_=calendar(m.dates,20210104,bound['last_training_date'],m.ready)
        assert len(signals)==bound['decisions']
        expected_p=m.five[signals-1].astype(np.float32)
        expected_budget=np.array([m.context(int(day))[-1] for day in signals],np.float32)
        expected_fraction=np.array([np.count_nonzero(m.signal(int(day))[0])/m.known_counts[day-1] for day in signals],np.float32)
        for episode in range(1,21):
            with np.load(run/f'policy-{year}/rollout-{episode:02d}.npz') as z:
                observations=z['observations']
                assert observations.shape==(len(signals),64)
                np.testing.assert_array_equal(observations[:,36:41],expected_p)
                np.testing.assert_array_equal(observations[:,43],expected_budget)
                np.testing.assert_array_equal(observations[:,21],expected_fraction)
                assert np.isfinite(z['inputs']).all()
            rollout_count+=1
    records=[]
    for file in sorted(run.rglob('emergency-decisions.jsonl')):
        for event in map(json.loads,file.open(encoding='utf-8')):
            day=int(np.searchsorted(m.dates,event['signal']));cutoff=day-1
            assert int(m.dates[cutoff])==event['cutoff']
            state=AccountState(**event['previous_state'])
            _,prev=mark_weights(state,m.marks(cutoff,state.units))
            q,ranks=m.signal(day);ids=[m.base.stock_positions[c] for c in event['target_codes'] if c in m.base.stock_positions]
            codes=event['target_codes'];bond_codes=[c for c in codes if c in m.bond_columns]
            basket=m.basket(day,state.units);bond=np.array([1/len(basket) if c in basket else 0 for c in bond_codes])
            prior=np.r_[[prev.get(c,0.) for c in codes],max(0.,1-sum(prev.values()))]
            rows,_,_=m.scenario_rows(day,ids,bond_codes)
            _,p,_,cap,budget=m.context(day)
            profile,limits,_=_profile(q[ids],ranks[ids],prior,cap,bond,True)
            minimum=minimum_turnover(profile,limits,prior,rows,p,budget)
            cert=event['target']['certificate'];w=np.array(event['target']['weights'])
            np.testing.assert_allclose(minimum,cert['minimum_turnover'],atol=2e-7,rtol=0)
            np.testing.assert_allclose(budget,cert['budget'],atol=1e-10,rtol=0)
            target_risk=weighted_cvar(-(rows@w[:-1]),p)
            np.testing.assert_allclose(target_risk,cert['target_cvar'],atol=1e-9,rtol=0)
            assert minimum>.5 and abs(cert['turnover_cap']-minimum)<2e-7
            assert target_risk<=budget+2e-6
            records.append(dict(source=file.relative_to(run).as_posix(),reset_count=event['reset_count'],
                signal=event['signal'],minimum_turnover=minimum,target_turnover=cert['target_turnover'],
                budget=budget,target_cvar=target_risk))
    pd.DataFrame(records).to_csv(output/'verified-emergencies.csv',index=False,encoding='utf-8-sig')
    common=None;cashflow_audits={}
    navs=pd.read_csv(run/'normalized-nav.csv')
    assert len(navs)==667 and int(navs.date.iloc[0])==20231229
    for label in ('full_q5','hmm_cvar','ppo_cvar'):
        rows=[json.loads(s) for s in (run/label/'ledger.jsonl').open(encoding='utf-8')]
        budgets=[(r['date'],r['budget']) for r in rows]
        if common is None:common=budgets
        else:assert common==budgets
        assert len(rows)==666
        cashflow_audits[label]=audit_contract_cashflows(rows,m)
        assert navs.date.iloc[1:].tolist()==[r['date'] for r in rows]
        np.testing.assert_allclose(navs[label].iloc[1:],np.cumprod([1+r['return_net'] for r in rows]),rtol=1e-10)
        np.testing.assert_allclose(navs[label].iloc[1:],[r['nav']/1e8 for r in rows],rtol=1e-12)
    equal=[json.loads(s) for s in (run/'equal25/ledger.jsonl').open(encoding='utf-8')]
    cashflow_audits['equal25']=audit_contract_cashflows(equal,m)
    assert navs.date.iloc[1:].tolist()==[r['date'] for r in equal]
    np.testing.assert_allclose(navs.equal25.iloc[1:],np.cumprod([1+r['return_net'] for r in equal]),rtol=1e-10)
    save_json(output/'complete.json',dict(status='passed',independently_verified_emergency_events=len(records),
        common_daily_budgets=True,days=666,run_manifest_sha256=digest(run/'complete.json'),
        nav_return_consistency=True,a500_source_sha256=index_sha,verified_training_rollouts=rollout_count,
        contract_cashflows=cashflow_audits,
        evidence_sha256=digest(output/'verified-emergencies.csv')))
    print(json.dumps(read(output/'complete.json'),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
