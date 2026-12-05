"""Small fixed prediction comparison; never changes the portfolio policy."""
import copy
import numpy as np
import torch
from torch import nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score


def date_weights(signals):
    _,inverse,counts=np.unique(signals,return_inverse=True,return_counts=True)
    w=1/counts[inverse];return w/w.sum()


def fit(x,losses,signals,train,selection,kind,config):
    x=np.asarray(x,np.float64);losses=np.asarray(losses,float)
    if not train.any() or not selection.any():raise ValueError('empty split')
    w=date_weights(np.asarray(signals)[train]);xt=x[train]
    mean=w@xt;scale=np.maximum(np.sqrt(w@((xt-mean)**2)),1e-6)
    z=np.clip((x-mean)/scale,-10,10)
    meta=dict(mean=mean,scale=scale,kind=kind,train_mean_loss=float(w@losses[train]),
        train_prevalence=float(w@(losses[train]>.03)),history=[])
    if kind=='linear':
        a=np.c_[np.ones(train.sum()),z[train]];penalty=np.eye(a.shape[1])*config['ridge_alpha'];penalty[0,0]=0
        coef=np.linalg.solve(a.T@(w[:,None]*a)+penalty,a.T@(w*(100*losses[train])))
        meta.update(coef=coef,parameters=len(coef),selected_epoch=None)
        return None,meta
    if kind not in ('mlp','binary'):raise ValueError('unknown model')
    torch.set_num_threads(2);torch.manual_seed(config['seed'])
    model=nn.Sequential(nn.Linear(66,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    y=(losses>.03).astype(float) if kind=='binary' else 100*losses
    if kind=='binary' and min(np.sum(y[train]),np.sum(1-y[train]))<5:raise ValueError('insufficient training events')
    z=torch.tensor(z,dtype=torch.float32);y=torch.tensor(y,dtype=torch.float32)
    weight=torch.tensor(w,dtype=torch.float32)
    criterion=nn.BCEWithLogitsLoss(reduction='none') if kind=='binary' else nn.HuberLoss(delta=config['huber_delta_pp'],reduction='none')
    best=float('inf');selected=None
    for epoch in range(config['epochs']):
        model.train();optimizer.zero_grad()
        objective=(weight*criterion(model(z[train]).flatten(),y[train])).sum()
        objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        model.eval()
        with torch.no_grad():value=float(criterion(model(z[selection]).flatten(),y[selection]).mean())
        meta['history'].append(dict(epoch=epoch+1,selection_loss=value))
        if value<best:best=value;selected=copy.deepcopy(model.state_dict());meta['selected_epoch']=epoch+1
    model.load_state_dict(selected);model.eval();model.requires_grad_(False)
    meta['parameters']=sum(p.numel() for p in model.parameters())
    return model,meta


def predict(model,meta,x):
    z=np.clip((np.asarray(x,float)-meta['mean'])/meta['scale'],-10,10)
    if meta['kind']=='linear':raw=np.c_[np.ones(len(z)),z]@meta['coef']/100
    else:
        with torch.inference_mode():v=model(torch.tensor(z,dtype=torch.float32)).flatten()
        raw=(torch.sigmoid(v).numpy() if meta['kind']=='binary' else v.numpy()/100).astype(float)
    return np.clip(raw,0,1),raw


def evaluate(losses,scores,kind,meta,threshold):
    losses=np.asarray(losses,float);scores=np.asarray(scores,float);y=losses>.03
    alarm=scores>=threshold
    out=dict(samples=len(y),positives=int(y.sum()),mean_score=float(scores.mean()),
        roc_auc=float(roc_auc_score(y,scores)) if y.any() and (~y).any() else None,
        average_precision=float(average_precision_score(y,scores)) if y.any() else None,
        spearman=float(spearmanr(losses,scores).statistic) if np.ptp(losses)>0 and np.ptp(scores)>0 else None,
        selection_frozen_threshold=float(threshold),alerts=int(alarm.sum()),
        recall=float(alarm[y].mean()) if y.any() else None,
        false_positive_rate=float(alarm[~y].mean()) if (~y).any() else None)
    if kind=='binary':
        out.update(brier=float(np.mean((scores-y)**2)),constant_brier=float(np.mean((meta['train_prevalence']-y)**2)))
    else:
        out.update(mae_pp=float(np.mean(abs(scores-losses))*100),rmse_pp=float(np.sqrt(np.mean((scores-losses)**2))*100),
            tail_mae_pp=float(np.mean(abs(scores[y]-losses[y]))*100) if y.any() else None,
            constant_mae_pp=float(np.mean(abs(meta['train_mean_loss']-losses))*100),
            constant_rmse_pp=float(np.sqrt(np.mean((meta['train_mean_loss']-losses)**2))*100))
    return out
