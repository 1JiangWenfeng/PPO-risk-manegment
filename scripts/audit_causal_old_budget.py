"""Independent input, target risk, timing and cashflow checks for repaired run."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from run_causal_old_budget import ROOT,PRIOR,BONDS,joint,jm,forward_bonds,CausalOldMarket,read,save_json,digest
from cvar_portfolio.multiasset_ppo.environment import calendar
from cvar_portfolio.multiasset_ppo.allocation import weighted_cvar
from audit_five_state_emergencies import audit_contract_cashflows


def audit(run):
    out=run.parent/(run.name+'-independent-audit');out.mkdir(exist_ok=False)
    for path,sha in read(run/'complete.json')['files'].items():assert digest(run/path)==sha,path
    for path,sha in read(run/'code.json').items():assert digest(ROOT/path)==sha,path
    jm._forward_bonds=forward_bonds;joint.BOND=BONDS
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(run/'inputs.json')
    m=CausalOldMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    boundaries=read(run/'annual-boundaries.json');count=0
    for year,bound in boundaries.items():
        signals,_=calendar(m.dates,20210104,bound['last_training_date'],m.ready)
        expected_p=m.probs[signals].astype(np.float32)
        expected_budget=np.array([m.context(int(d))[-1] for d in signals],np.float32)
        expected_fraction=np.array([np.count_nonzero(m.signal(int(d))[0])/m.known_counts[d-1] for d in signals],np.float32)
        for episode in range(1,21):
            with np.load(run/f'policy-{year}/rollout-{episode:02d}.npz') as z:
                obs=z['observations'];assert obs.shape==(len(signals),62)
                np.testing.assert_array_equal(obs[:,36:39],expected_p)
                np.testing.assert_array_equal(obs[:,41],expected_budget)
                np.testing.assert_array_equal(obs[:,21],expected_fraction)
                assert np.isfinite(z['inputs']).all()
            count+=1
    target_count=0;checks={}
    for arm in ('corrected_full_period','post_launch_fresh'):
        common=None
        for label in ('full_q5','hmm_cvar','ppo_cvar','frozen_ppo'):
            folder=run/arm/label
            if not folder.exists():continue
            rows=[json.loads(s) for s in (folder/'ledger.jsonl').open(encoding='utf-8')]
            dates=[r['date'] for r in rows]
            assert dates[0]==(20240102 if arm=='corrected_full_period' else 20241021)
            budgets=[r['budget'] for r in rows]
            if common is None:common=budgets
            else:np.testing.assert_array_equal(common,budgets)
            np.testing.assert_allclose(np.cumprod([1+r['return_net'] for r in rows]),[r['nav']/1e8 for r in rows],rtol=1e-10)
            flows=audit_contract_cashflows(rows,m)
            max_error=0.
            for step in map(json.loads,(folder/'decisions.jsonl').open(encoding='utf-8')):
                c=step['target']['certificate'];codes=step['target_codes'];w=np.array(step['target']['weights'])
                assert c['account_cutoff']==c['market_cutoff']==step['cutoff']<step['signal_date']<step['order']['execution_date']
                assert c['risk_state_count']==3 and c['turnover_cap']==.5 and not c['turnover_relaxed']
                day=int(np.searchsorted(m.dates,step['signal_date']))
                ids=[m.base.stock_positions[code] for code in codes if code in m.base.stock_positions]
                bond=[code for code in codes if code in m.bond_columns]
                returns,_,_=m.scenario_rows(day,ids,bond)
                p=m.context(day)[1];budget=m.context(day)[-1]
                # Full-stock targets omit the zero gold position in their codes.
                weights=np.r_[w[:-1],0.] if label=='full_q5' else w[:-1]
                risk=weighted_cvar(-(returns@weights),p)
                error=abs(risk-c['target_cvar']);max_error=max(max_error,error)
                assert error<1e-9 and abs(budget-c['budget'])<1e-12
                if label!='full_q5':assert risk<=budget+2e-6
                target_count+=1
            checks[f'{arm}/{label}']=dict(days=len(rows),target_cvar_max_error=max_error,cashflows=flows)
    equal=[json.loads(s) for s in (run/'post_launch_fresh/equal25/ledger.jsonl').open(encoding='utf-8')]
    flows=audit_contract_cashflows(equal,m)
    navs=pd.read_csv(run/'post_launch_fresh/normalized-nav.csv')
    np.testing.assert_allclose(navs.equal25.iloc[1:],[r['nav']/1e8 for r in equal],rtol=1e-12)
    assert navs.a500.iloc[0]==navs.a500.iloc[1]==1.
    save_json(out/'complete.json',dict(status='passed',run_manifest_sha256=digest(run/'complete.json'),
        verified_rollouts=count,independently_recomputed_targets=target_count,checks=checks,equal_cashflows=flows,
        post_launch_independent_start=True,original_three_state_budget=True))
    print(json.dumps(read(out/'complete.json'),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
