"""Read-only Q5 formula reuse with explicit ETF cross-section adaptation."""
from pathlib import Path
import importlib
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata

EXCLUDED = ('CAL_C23-205','CAL_C26-248')


def load_reference(bundle):
    bundle=Path(bundle).resolve()
    if str(bundle) not in sys.path: sys.path.insert(0,str(bundle))
    f=importlib.import_module('q5risk.factors_45')
    e=importlib.import_module('q5risk.factors_91')
    v=importlib.import_module('q5risk.model_views91')
    if Path(f.__file__).resolve().parent.parent!=bundle: raise ValueError('wrong Q5 reference package')
    return f,e,v


def cross_percentile(row, eligible):
    out=np.full_like(row,np.nan,dtype=float); good=np.isfinite(row)&eligible
    if good.sum()>1: out[good]=(rankdata(row[good])-1)/(good.sum()-1)
    return out


def cross_z(x, eligible, ddof=1):
    x=np.where(eligible,x,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mean=np.nanmean(x,axis=1,keepdims=True); sd=np.nanstd(x,axis=1,ddof=ddof,keepdims=True)
        return np.divide(x-mean,sd,out=np.full_like(x,np.nan),where=sd>0)


def factor_panel(full,vwap,benchmark,eligible,bundle):
    """Return date x code x 89; no labels, no future eligibility imputation."""
    f,e,_=load_reference(bundle)
    ids=tuple(x for x in e.IDS91 if x not in EXCLUDED)
    C,O,H,L,V,A=[full[k] for k in ('close','open','high','low','volume','amt')]
    R=f.divide(C,f.lag(C))-1
    if eligible.shape!=C.shape: raise ValueError('eligibility axis mismatch')
    def P(x):return np.stack([cross_percentile(row,ok) for row,ok in zip(x,eligible)])
    class ETFEngine(f.Factor45Engine):
        def _prepare(self):
            super()._prepare()
            rr=np.full(C.shape,np.nan,np.float32)
            for t,row in enumerate(R):
                good=eligible[t]&np.isfinite(row); n=good.sum()
                if n>1:rr[t,good]=(rankdata(row[good])-(n+1)/2)/np.sqrt((n*n-1)/12)
            self.pre['CAL_C24-251']=f.lag(f.original_stat(rr,231),21)
            za=f.divide(np.log1p(A)-f.lag(f.original_stat(np.log1p(A),20)),f.lag(f.original_stat(np.log1p(A),20,'std')),eps=1e-12)
            m=f.divide(C,f.lag(C,5))-1;amp=f.divide(H-L,f.lag(C));cl=f.divide(2*C-H-L,H-L,eps=1e-12)
            gate=np.where(np.isfinite(m)&np.isfinite(za),(m>0)&(za>0),np.nan)
            self.pre['OLD129_026']=-gate*(.40*P(amp)+.34*P(cl)+.16*P(m)+.10*P(za))
            br=f.divide(benchmark,f.lag(benchmark))-1
            sf=f.divide(abs(R-br[:,None]),abs(R)+abs(br[:,None])+.1)*R
            self.pre['CAL_C26-135']=.5*cross_z(f.original_stat(sf,20),eligible)+.5*cross_z(f.original_stat(sf,20,'std'),eligible)
        def at(self,t):
            descriptor=np.column_stack([pd.Series(np.where(eligible[t],x[t],np.nan)).rank(pct=True).to_numpy() for x in self.descriptors])
            neighbors,_=f.find_neighbors(descriptor)
            returns=np.where(neighbors>=0,R[t,np.maximum(neighbors,0)],np.nan)
            count=np.isfinite(returns).sum(1)
            mean=f.divide(np.nansum(returns,axis=1),count)
            variance=f.divide(np.nansum((returns-mean[:,None])**2,axis=1),count-1,positive=True)
            neighbor_std=np.where(count>=10,np.sqrt(variance),np.nan).astype(np.float32).astype(float)
            return np.array([neighbor_std if key=='OLD129_037' else self.pre[key][t] for key in self.ids])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        engine=ETFEngine(full,np.arange(C.shape[1]),vwap,np.full(C.shape,np.nan),benchmark,prepared=True)
        output=np.full((*C.shape,len(ids)),np.nan,np.float32)
        shared={k:i for i,k in enumerate(f.FROZEN_IDS)}
        for t in range(len(C)):
            if not eligible[t].any():continue
            day=engine.at(t)
            for j,k in enumerate(ids):
                if k in shared:output[t,:,j]=day[shared[k]]
        del engine
        extras=e.Factor91Extra(full,np.full(C.shape,np.nan))
        for j,k in enumerate(ids):
            if k not in shared:
                if k in ('OLD129_023','OLD129_025','OLD129_027','CAL_C26-042'):continue
                output[:,:,j]=extras.factor(k)
        z=cross_z(R,eligible)
        inv=f.divide(1,f.lag(f.extension_roll(z*z,20)),positive=True)
        current=np.where(eligible,inv,np.nan)
        output[:,:,ids.index('CAL_C26-042')]=f.divide(current,np.nanmean(current,axis=1)[:,None])
        # Exact source expressions with percentile restricted to today's C pool.
        za=f.divide(np.log1p(A)-f.lag(f.original_stat(np.log1p(A),20)),f.lag(f.original_stat(np.log1p(A),20,'std')),eps=1e-12)
        gap=f.divide(O,f.lag(C))-1;intraday=f.divide(C,O)-1
        output[:,:,ids.index('OLD129_023')]=-.55*(2*P(gap)-1)+.30*(2*P(intraday)-1)-.15*P(abs(gap))*P(za)
        ill=f.divide(abs(R),A,positive=True);cl=f.divide(2*C-H-L,H-L,eps=1e-12)
        mean=lambda x,n:f.original_stat(x,n)
        total=lambda x,n:f.original_stat(x,n,'sum')
        amp=f.divide(H-L,f.lag(C));d5=f.divide(C,f.divide(total(C*V,5),total(V,5)))-1
        hhi=f.divide(total(A*A,20),total(A,20)**2)
        output[:,:,ids.index('OLD129_025')]=-(.38*P(mean(ill,20))+.30*P(amp)+.20*P(abs(d5))+.12*P(hhi))
        def delta(x):
            return f.divide(total(x*V,5),total(V,5))-f.divide(f.lag(total(x*V,15),5),f.lag(total(V,15),5))
        J=1-f.divide(mean(ill,5),f.lag(mean(ill,15),5),positive=True)
        output[:,:,ids.index('OLD129_027')]=.34*(2*P(delta(cl))-1)+.22*(2*P(delta(np.sign(R)))-1)+.20*(2*P(J)-1)+.14*(2*P(cl)-1)-.10*P(abs(R))*P(za)
    output[~np.isfinite(output)]=np.nan
    return ids,output


def make_views(factors,eligible,bundle):
    _,_,v=load_reference(bundle)
    trees=[];mlps=[];indices=[]
    for t in range(len(factors)):
        chosen=np.flatnonzero(eligible[t])
        if not len(chosen):continue
        tree,linear,mask=v.transform_day(factors[t].T,eligible[t])
        trees.append(tree[:,chosen].T)
        mlps.append(np.concatenate([linear[:,chosen].T,mask[:,chosen].T.astype(np.float32)],axis=1))
        indices.extend((t,int(c)) for c in chosen)
    return np.concatenate(trees),np.concatenate(mlps),np.asarray(indices,dtype=np.int32)
