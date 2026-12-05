"""Restore the failed second rollout; probe old-bond transition without updating PPO."""
from pathlib import Path
import json
import numpy as np
from run_joint_bond28 import ROOT,joint,jm,forward_bonds,TrainingEnvironment,read,save_json,digest
from cvar_portfolio.multiasset_ppo.training import load_checkpoint,collect_rollout,seed_everything
from cvar_portfolio.multiasset_ppo.allocation import AllocationError

RUN=ROOT/'artifacts/joint-ppo/bond28-v1'
OUT=ROOT/'artifacts/joint-ppo/bond28-turnover-diagnostic-v1'

class Probe(TrainingEnvironment):
    def _target(self,latent):
        try:return super()._target(latent)
        except AllocationError as exc:
            day=self.day;m=self.market
            nav,previous=self._weights_at(day-1)
            stock,held,gold,cash=self._held_categories(previous)
            basket=m.basket(day,self.state.units)
            old=set(held)-set(basket)
            evidence=dict(error=repr(exc),signal=int(m.dates[day]),decision=self.k+1,nav=nav,
                checkpoint_sha256=digest(RUN/'retrained_ppo_new_bonds/policy-2024/checkpoint-01.pt'),
                stock_weight=float(stock.sum()),gold_weight=gold,cash_weight=cash,
                total_bond_weight=sum(held.values()),old_bond_weight=sum(held[c] for c in old),
                old_bond_count=len(old),fresh_bond_count=len(basket),latent=np.asarray(latent).tolist(),
                held_bond_weights=held,new_basket=basket,budget=float(m.context(day)[-1]),
                snapshot=dict(day=day,k=self.k,units=self.state.units,cash=self.state.cash))
            self.retain_old_bonds=True
            try:
                _,target,_,_,_,_=super()._target(latent)
                cert=target['certificate']
                assert not cert['turnover_relaxed'] and cert['target_turnover']<=.5+2e-6
                assert cert['target_cvar']<=cert['budget']+2e-6
                evidence['transition_probe']=dict(status='feasible',certificate=cert)
            except Exception as transition_error:
                evidence['transition_probe']=dict(status='failed',error=repr(transition_error))
            finally:self.retain_old_bonds=False
            save_json(OUT/'diagnosis.json',evidence)
            raise


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    seed_everything(42,2)
    joint.BOND=RUN/'bond-input';jm._forward_bonds=forward_bonds
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(RUN/'inputs.json')
    market=jm.JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    env=Probe(market,20210104,20231228,True)
    checkpoint=RUN/'retrained_ppo_new_bonds/policy-2024/checkpoint-01.pt'
    policy,norm,_,_=load_checkpoint(checkpoint,restore_rng=True)
    with np.load(checkpoint.parent/'rollout-01.npz') as previous:norm.update(previous['observations'])
    policy.train()
    try:collect_rollout(env,policy,norm)
    except AllocationError:
        result=read(OUT/'diagnosis.json')
        assert result['signal']==20220121 and result['decision']==56
        print(json.dumps({k:v for k,v in result.items() if k not in ('snapshot','held_bond_weights','new_basket','transition_probe')},ensure_ascii=False))
        print(json.dumps(result['transition_probe'],ensure_ascii=False))
    else:raise AssertionError('expected failure not reproduced')
    save_json(OUT/'complete.json',dict(status='diagnosis_only_no_policy_update',
        files={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))

if __name__=='__main__':main()
