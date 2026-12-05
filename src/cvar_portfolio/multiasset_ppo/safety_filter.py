"""Temporal probability calibration and an isolated candidate filter."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from .expert_mixture_environment import MixtureEnvironment
from .causal_old_budget import CausalOldPPO
from .safety_critic import probabilities
from .allocation import AllocationError


def split_three(execution,cutoff,exit,year,last):
    execution,cutoff,exit=map(np.asarray,(execution,cutoff,exit))
    cal=(execution>=(year-1)*10000+701)&(execution<year*10000)&(exit<=last)
    if not cal.any():raise ValueError('no calibration period')
    val=(execution>=(year-1)*10000+101)&(execution<(year-1)*10000+701)&(exit<cutoff[cal].min())
    if not val.any():raise ValueError('no purged model-selection period')
    train=(execution<(year-1)*10000)&(exit<cutoff[val].min())
    return train,val,cal


def calibrate(p,y,signals):
    p=np.clip(np.asarray(p,float),1e-6,1-1e-6);y=np.asarray(y,float)
    distinct=len(set(np.asarray(signals)[y==1]))
    eligible=min(y.sum(),len(y)-y.sum())>=5 and distinct>=3
    if not eligible:
        prior=(y.sum()+1)/(len(y)+2)
        return dict(slope=0.,intercept=float(logit(prior)),filter_enabled=False,
            reason='insufficient calibration event coverage',positive_dates=distinct)
    z=logit(p)
    def objective(v):
        q=v[0]*z+v[1]
        loss=np.mean(np.logaddexp(0,q)-y*q)+.01*((v[0]-1)**2+v[1]**2)
        e=expit(q)-y
        grad=np.array([np.mean(e*z)+.02*(v[0]-1),np.mean(e)+.02*v[1]])
        return loss,grad
    opt=minimize(objective,[1.,0.],jac=True,bounds=[(0.,5.),(-6.,6.)],method='L-BFGS-B')
    if not opt.success:raise ValueError('calibration failed: '+opt.message)
    return dict(slope=float(opt.x[0]),intercept=float(opt.x[1]),filter_enabled=True,
        positive_dates=distinct,reason='monotone regularized Platt calibration')


def apply_calibration(p,cal):
    return expit(cal['slope']*logit(np.clip(p,1e-6,1-1e-6))+cal['intercept'])


def choose_order(original,candidates,scores,threshold=.5):
    safe=[i for i,p in enumerate(scores) if p<threshold]
    return sorted(safe,key=lambda i:(float(np.abs(candidates[i]-original).sum()),i))


class NoSafeCandidate(RuntimeError):pass


class SafetyFilterEnvironment(MixtureEnvironment):
    def __init__(self,*args,critics,candidates,filtering=False,**kwargs):
        self.critics=critics;self.candidates=np.asarray(candidates,float)
        self.filtering=filtering;self._forced=None;self.safety_records=[]
        super().__init__(*args,**kwargs)

    def allocation_preference(self,latent):
        return self._forced if self._forced is not None else super().allocation_preference(latent)

    def _target(self,latent):
        raw=CausalOldPPO.observation(self)
        original=MixtureEnvironment.allocation_preference(self,latent)
        year=int(self.market.dates[self.day+1])//10000
        model,meta,cal=self.critics[year]
        candidates=np.vstack([original,self.candidates])
        x=np.column_stack([np.tile(raw,(len(candidates),1)),candidates]).astype(np.float32)
        p=probabilities(model,x,meta);q=apply_calibration(p,cal)
        triggered=bool(q[0]>=.5)
        active=self.filtering and cal['filter_enabled'] and triggered
        order=choose_order(original,candidates,q) if active else [0]
        evidence=dict(signal=int(self.market.dates[self.day]),cutoff=int(self.market.dates[self.day-1]),
            year=year,raw_state=raw.tolist(),original=original.tolist(),
            candidate_preferences=candidates.tolist(),raw_probabilities=p.tolist(),probabilities=q.tolist(),
            triggered=triggered,filter_enabled=cal['filter_enabled'],filtering=self.filtering,
            selection_order=order,infeasible_candidates=[])
        self.last_safety=evidence
        for i in order:
            self._forced=candidates[i]
            try:
                result=super()._target(latent)
            except AllocationError as exc:
                evidence['infeasible_candidates'].append(dict(index=i,error=str(exc)))
                if not active:raise
                continue
            finally:
                self._forced=None
            evidence.update(selected=i,changed=bool(i!=0),selected_probability=float(q[i]))
            return result
        self._write('unsafe-decision.jsonl',evidence)
        raise NoSafeCandidate(f'no feasible below-threshold candidate at {evidence["signal"]}')

    def _write(self,filename,row):
        if filename=='decisions.jsonl':
            row['safety']=self.last_safety
            self.safety_records.append(self.last_safety.copy())
        return super()._write(filename,row)
