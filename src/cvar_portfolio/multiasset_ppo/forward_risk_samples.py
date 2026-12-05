"""Forward-policy state collection and paired continuation/holding labels."""
import copy
import numpy as np
import torch
from .causal_old_budget import CausalOldPPO
from .expert_mixture_environment import MixtureEnvironment
from .safety_critic import branch_from,loss_label,HoldingBranch


def pressure_flags(state):
    """Only t-1 observation channels; never receive future returns or labels."""
    state=np.asarray(state,float)
    if state.shape!=(62,) or not np.isfinite(state).all():raise ValueError('invalid causal state')
    return dict(hmm_stress=bool(state[38]>=.5),stock_drawdown=bool(state[5]>=.10),
        gold_drawdown=bool(state[17]>=.10),account_drawdown=bool(state[46]>=.05))


class InitialPreferenceMixin:
    first_preference=None
    observation_dimension=62
    def allocation_preference(self,latent):
        original=super().allocation_preference(latent)
        if self.k==0 and self.first_preference is not None:
            return self.first_preference.copy()
        return original
    def observation(self):
        if self.k>=len(self.signals):return np.zeros(self.observation_dimension,dtype=np.float32)
        return super().observation()


class ForwardSingle(InitialPreferenceMixin,CausalOldPPO):pass


class ForwardMixture(InitialPreferenceMixin,MixtureEnvironment):
    observation_dimension=77


class ExactHolding(InitialPreferenceMixin,HoldingBranch):pass


def clone_window(env,horizon=20,preference=None):
    end=int(env.day+horizon)
    if end>env.end:raise ValueError('incomplete continuation horizon')
    result=object.__new__(type(env));result.__dict__=env.__dict__.copy()
    for key in ('state','_snapshots','_initial_snapshot','last_target','last_proposal',
                'last_mixing','_mixture_evidence'):
        if hasattr(env,key):setattr(result,key,copy.deepcopy(getattr(env,key)))
    result._exogenous=dict(env._exogenous)
    result.signals=np.asarray(env.signals)[(env.signals>=env.day)&(env.signals<end)].copy()
    if not len(result.signals) or result.signals[0]!=env.day:raise ValueError('anchor is not a policy signal')
    result.end=end;result.k=0;result.daily=[];result.decisions=[];result.record_dir=None
    result.first_preference=None if preference is None else np.asarray(preference,float).copy()
    return result


class ForwardDriver:
    def __init__(self,policies,boundaries):
        self.policies=policies;self.boundaries=boundaries
    def action(self,env):
        execution=int(env.market.dates[env.day+1]);cutoff=int(env.market.dates[env.day-1]);year=execution//10000
        trained_until=self.boundaries[str(year)]['last_training_date']
        if not trained_until<=cutoff<execution:raise ValueError('future policy version requested')
        p,n=self.policies[year]
        with torch.inference_mode():z=p.act(torch.from_numpy(n.transform(env.observation())),deterministic=True)[0].numpy()
        return z,dict(year=year,trained_until=trained_until,cutoff=cutoff,execution=execution)


def paired_outcomes(seed,preference,driver,threshold=.03):
    origin=seed.state.previous_nav
    p=np.asarray(preference,float)
    if p.shape!=(4,) or np.any(p<=0) or abs(p.sum()-1)>1e-8:raise ValueError('invalid preference')
    base=branch_from(seed)
    holding=object.__new__(ExactHolding);holding.__dict__=base.__dict__
    holding.first_preference=p.copy()
    holding.step(np.zeros(3))
    dynamic=clone_window(seed,preference=p)
    versions=[]
    while dynamic.k<len(dynamic.signals):
        action,version=driver.action(dynamic);versions.append(version);dynamic.step(action)
    # Exact proposal injection avoids a softmax/log round trip that can change
    # degenerate optimizer solutions even with sub-ulp preference perturbations.
    np.testing.assert_array_equal(holding.decisions[0]['target']['weights'],dynamic.decisions[0]['target']['weights'])
    np.testing.assert_allclose(holding.daily[0]['nav'],dynamic.daily[0]['nav'],rtol=0,atol=.02)
    dates_h=[r['date'] for r in holding.daily];dates_d=[r['date'] for r in dynamic.daily]
    if dates_h!=dates_d or len(dates_d)!=20:raise ValueError('label calendars disagree')
    hnav=np.array([r['nav'] for r in holding.daily]);dnav=np.array([r['nav'] for r in dynamic.daily])
    yh,lh=loss_label(hnav,origin,threshold);yd,ld=loss_label(dnav,origin,threshold)
    for env in (holding,dynamic):
        for decision in env.decisions:
            c=decision['target']['certificate']
            if c['target_turnover']>.5+2e-6 or c['target_cvar']>c['budget']+2e-6 or c['turnover_relaxed']:
                raise ValueError('risk/turnover constraints changed in label simulation')
    return dict(hold_label=yh,hold_loss=lh,dynamic_label=yd,dynamic_loss=ld,
        hold_nav=hnav,dynamic_nav=dnav,origin_nav=origin,label_dates=dates_d,
        continuation_versions=versions,dynamic_decisions=len(dynamic.decisions),
        hold_fees=sum(r['fee'] for r in holding.daily),dynamic_fees=sum(r['fee'] for r in dynamic.daily))
