"""Industry factors, executable holding-period labels and strictly matured fits."""
from datetime import date
import numpy as np
import polars as pl
from scipy.stats import rankdata
from .allocation import choose_proxies

FEATURES = ('momentum5','momentum20','momentum60','volatility20','volatility60',
            'downside20','drawdown60','trend20','trend60')


def factor_window(history):
    x=np.asarray(history[-60:],dtype=float)
    if len(x)!=60 or not np.isfinite(x).all() or np.any(x<=-1):
        return None
    p=np.r_[1.,np.cumprod(1+x)]
    values=[np.prod(1+x[-n:])-1 for n in (5,20,60)]
    values += [np.std(x[-n:],ddof=1) for n in (20,60)]
    values += [np.sqrt(np.mean(np.minimum(x[-20:],0)**2)),
               np.min(p/np.maximum.accumulate(p)-1)]
    values += [p[-1]/np.mean(p[-n:])-1 for n in (20,60)]
    return dict(zip(FEATURES,map(float,values))) if np.isfinite(values).all() else None


def build_factors(returns,calendar):
    days=sorted(calendar['trade_date'].to_list()); output=[]
    for (group,),frame in returns.partition_by('group_id',as_dict=True).items():
        rows={r['date']:r for r in frame.to_dicts()}; history=[]
        for d in days:
            row=rows.get(d)
            history.append(row['daily_return'] if row and row['valid'] else None)
            factors=factor_window(history)
            if factors is not None:
                output.append(dict(date=d,group_id=group,**factors))
    return pl.DataFrame(output,schema={'date':pl.Date,'group_id':pl.String,**{f:pl.Float64 for f in FEATURES}}).sort(['date','group_id'])


def samples_and_labels(factors,eligible,scores,schedule,prices):
    """Keep unlabeled live candidates; labels never filter prediction rows."""
    f={(r['date'],r['group_id']):r for r in factors.to_dicts()}
    valid={(r['date'],r['group_id']) for r in scores.to_dicts() if r['valid']}
    quotes={(r['trade_date'],r['ts_code']):r for r in prices.to_dicts()}
    by_day={k[0]:v for k,v in eligible.partition_by('date',as_dict=True).items()}
    steps=schedule.sort('signal_date').to_dicts(); result=[]
    for i,step in enumerate(steps):
        d,entry=step['signal_date'],step['execute_date']
        if d not in by_day: continue
        proxies=choose_proxies(by_day[d],d).to_dicts()
        current=[]
        for proxy in proxies:
            key=(d,proxy['group_id'])
            if key not in valid: continue
            if key not in f: raise ValueError('baseline candidate lacks finite factors')
            current.append((proxy,f[key]))
        if not current: continue
        matrix=np.array([[row[name] for name in FEATURES] for _,row in current])
        ranked=np.column_stack([rankdata(matrix[:,j],method='average') for j in range(len(FEATURES))])
        ranked=(ranked-1)/(len(current)-1)-.5 if len(current)>1 else np.zeros_like(matrix)
        exit_day=steps[i+1]['execute_date'] if i+1<len(steps) else None
        for j,(proxy,row) in enumerate(current):
            code=proxy['ts_code']; q0=quotes.get((entry,code)); q1=quotes.get((exit_day,code))
            valid_label=bool(q0 and q1 and q0['tradable'] and q1['tradable'])
            target=q1['unit_price']/q0['unit_price']-1 if valid_label else None
            result.append(dict(signal_date=d,execute_date=entry,label_exit=exit_day,group_id=proxy['group_id'],
                ts_code=code,label=target,label_status='valid' if valid_label else 'missing_or_untradable_endpoint',
                **{name:float(ranked[j,k]) for k,name in enumerate(FEATURES)}))
    return pl.DataFrame(result,schema={'signal_date':pl.Date,'execute_date':pl.Date,'label_exit':pl.Date,
        'group_id':pl.String,'ts_code':pl.String,'label':pl.Float64,'label_status':pl.String,
        **{f:pl.Float64 for f in FEATURES}}).sort(['signal_date','group_id'])


def training_rows(samples,as_of,start):
    return samples.filter((pl.col('signal_date')>=start)&(pl.col('signal_date')<as_of)
        & (pl.col('label_exit')<as_of)&pl.col('label').is_not_null())


def fit_predict(train,predict,kind,config):
    from sklearn.linear_model import Ridge
    from lightgbm import LGBMRegressor
    if train.height<50 or train['signal_date'].n_unique()<12:
        raise ValueError('insufficient matured training history')
    counts=train.group_by('signal_date').len()
    weight=train.select('signal_date').join(counts,on='signal_date',how='left',maintain_order='left')['len'].to_numpy()
    weight=1/weight; weight/=weight.mean()
    x=train.select(FEATURES).to_numpy(); y=train['label'].to_numpy()
    model=Ridge(**config['ridge']) if kind=='ridge' else LGBMRegressor(**config['lightgbm']) if kind=='lightgbm' else None
    if model is None: raise ValueError('unknown model')
    # Named DataFrames keep LightGBM feature identities explicit on fit/predict.
    import pandas as pd
    model.fit(pd.DataFrame(x,columns=FEATURES),y,sample_weight=weight)
    output=model.predict(pd.DataFrame(predict.select(FEATURES).to_numpy(),columns=FEATURES))
    if not np.isfinite(output).all(): raise ValueError('nonfinite model prediction')
    return model,output
