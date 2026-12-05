"""Action-conditional loss prediction; this module cannot execute or relax risk limits."""
import copy
import numpy as np
import torch
from torch import nn
from .causal_old_budget import CausalOldPPO


def loss_label(nav, origin, threshold=.03, horizon=20):
    nav=np.asarray(nav,float)
    if nav.shape!=(horizon,) or not np.isfinite(nav).all() or origin<=0 or np.any(nav<=0):
        raise ValueError('a complete, positive holding-period NAV path is required')
    loss=float(max(0.,1-nav.min()/origin))
    return int(loss>threshold),loss


def training_masks(executions,cutoffs,exits,year,annual_cutoff):
    executions,cutoffs,exits=map(np.asarray,(executions,cutoffs,exits))
    validation=(executions//10000==year-1)&(exits<=annual_cutoff)
    if not validation.any():raise ValueError('no fully matured validation labels')
    first_cutoff=int(cutoffs[validation].min())
    train=(executions//10000<year-1)&(exits<first_cutoff)
    if np.any(exits[train]>=first_cutoff):raise ValueError('overlapping train/validation labels')
    return train,validation


class HoldingBranch(CausalOldPPO):
    def observation(self):
        if self.k>=len(self.signals):return np.zeros(62,dtype=np.float32)
        return super().observation()


def branch_from(env,horizon=20):
    branch=object.__new__(HoldingBranch)
    branch.__dict__=env.__dict__.copy()
    for name in ('state','_snapshots','_initial_snapshot','last_target','last_proposal'):
        setattr(branch,name,copy.deepcopy(getattr(env,name)))
    branch.signals=np.array([env.day]);branch.k=0;branch.end=env.day+horizon
    if branch.end>=len(env.market.dates):raise ValueError('unmatured horizon')
    branch.daily=[];branch.decisions=[];branch.record_dir=None
    return branch


class SafetyCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(66,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
    def forward(self,x):return self.network(x).squeeze(-1)


def fit(x,y,train,validation,config):
    torch.set_num_threads(2);torch.manual_seed(config['seed'])
    rng=np.random.default_rng(config['seed'])
    x=np.asarray(x,np.float32);y=np.asarray(y,np.float32)
    xt=x[train];yt=y[train]
    if min(np.count_nonzero(yt),len(yt)-np.count_nonzero(yt))<config['minimum_class_samples']:
        raise ValueError('insufficient positive/negative training coverage; threshold will not be changed automatically')
    mean=xt.mean(0);scale=np.maximum(xt.std(0),1e-6)
    z=torch.from_numpy(np.clip((x-mean)/scale,-10,10))
    labels=torch.from_numpy(y)
    model=SafetyCritic();optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    criterion=nn.BCEWithLogitsLoss();best=float('inf');weights=None;history=[];ids=np.flatnonzero(train)
    for epoch in range(config['epochs']):
        model.train()
        order=rng.permutation(ids)
        for offset in range(0,len(order),config['batch_size']):
            batch=order[offset:offset+config['batch_size']]
            loss=criterion(model(z[batch]),labels[batch]);optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        model.eval()
        with torch.no_grad():score=float(criterion(model(z[validation]),labels[validation]))
        history.append(dict(epoch=epoch+1,validation_bce=score))
        if score<best:
            best=score;weights=copy.deepcopy(model.state_dict());selected=epoch+1
    model.load_state_dict(weights)
    return model,dict(mean=mean,scale=scale,selected_epoch=selected,history=history,
        training_prevalence=float(yt.mean()),parameters=sum(p.numel() for p in model.parameters()))


def probabilities(model,x,metadata):
    x=np.clip((np.asarray(x,np.float32)-metadata['mean'])/metadata['scale'],-10,10)
    model.eval()
    with torch.no_grad():return torch.sigmoid(model(torch.from_numpy(x))).numpy()


def assessment(y,p,prior):
    from sklearn.metrics import roc_auc_score,average_precision_score
    y=np.asarray(y,int);p=np.asarray(p,float);alert=p>=.5
    positive=y==1;negative=~positive
    return dict(samples=len(y),positives=int(positive.sum()),prevalence=float(y.mean()),
        brier=float(np.mean((p-y)**2)),constant_brier=float(np.mean((prior-y)**2)),
        roc_auc=float(roc_auc_score(y,p)) if positive.any() and negative.any() else None,
        average_precision=float(average_precision_score(y,p)) if positive.any() else None,
        recall=float(alert[positive].mean()) if positive.any() else None,
        false_positive_rate=float(alert[negative].mean()) if negative.any() else None,
        mean_probability=float(p.mean()),alerts=int(alert.sum()),
        calibration=[dict(count=int(((p>=a)&(p<b)).sum()),
            predicted=float(p[(p>=a)&(p<b)].mean()),observed=float(y[(p>=a)&(p<b)].mean()))
            for a,b in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.000001]) if ((p>=a)&(p<b)).any()])
