"""Independent twelve-feature/model/target reconstruction without fitting."""
from datetime import date
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import polars as pl
from ..etf.artifacts import read_json, sha256
from . import trend_ml
from .trend_audit import (_require, _close, _signal_rebuild, _check_table,
                          _price_window, _weights, _compare_weights, audit_accounts)


def rebuild_samples(samples, raw):
    """Independent pairwise average ranks on the exact original sample keys."""
    source={(r['date'],r['group_id']):r for r in raw}
    rows=samples.to_dicts()
    enriched=[]
    for row in rows:
        day=row['signal_date']; group=row['group_id']
        current=source.get((day,group))
        _require(current is not None,'raw_missing')
        peers=[source.get((day,r['group_id'])) for r in rows if r['signal_date']==day]
        ranks={}
        for name in ['order','gap','direction']:
            _require(all(p and p[name+'_raw'] is not None and np.isfinite(p[name+'_raw']) for p in peers),'raw_nonfinite')
            x=current[name+'_raw']; values=[p[name+'_raw'] for p in peers]
            rank=1+sum(v<x for v in values)+.5*(sum(v==x for v in values)-1)
            ranks[name+'_rank']=(rank-1)/(len(values)-1)-.5 if len(values)>1 else 0.
        enriched.append(dict(row,**ranks))
    result=pl.DataFrame(enriched,schema_overrides={k:samples.schema[k] for k in samples.columns})
    _require(result.select(samples.columns).equals(samples),'original_rows_changed')
    return result


def audit_training(out, cfg, samples):
    folder=Path(out)/'training'; fits=read_json(folder/'fits.json')
    _require(len(fits)==3,'fit_count')
    actual=pl.read_parquet(folder/'forward-predictions.parquet'); expected=[]
    for i,year in enumerate(cfg['prediction_years']):
        live=samples.filter(pl.col('execute_date').dt.year()==year)
        asof=live['signal_date'].min()
        # Independent row-wise frozen predicates, preserving original ordered rows.
        start=date.fromisoformat(cfg['training_start'])
        expected_indices=[i for i,r in enumerate(samples.to_dicts()) if r['signal_date']>=start
                  and r['signal_date']<asof and r['label_exit'] is not None
                  and r['label_exit']<asof and r['label'] is not None]
        train=samples[expected_indices]
        persisted=pl.read_parquet(folder/f'train-{year}.parquet')
        _require(persisted.select(trend_ml.KEYS).equals(train.select(trend_ml.KEYS)), 'train_ordered_keys')
        _require(train['label_exit'].max()<asof,'matured_boundary')
        _require(pl.read_parquet(folder/f'train-{year}.parquet').equals(train),'train_slice')
        _require(pl.read_parquet(folder/f'predict-{year}.parquet').equals(live),'prediction_keys')
        fit=fits[i]; path=folder/f'lightgbm-{year}.joblib'
        _require(fit['prediction_year']==year and fit['features']==list(trend_ml.FEATURES)
                 and fit['fit_as_of']==asof.isoformat() and fit['training_rows']==train.height
                 and fit['prediction_rows']==live.height and fit['method']=='lightgbm'
                 and fit['last_label_exit']==train['label_exit'].max().isoformat()
                 and fit['training_last_signal']==train['signal_date'].max().isoformat()
                 and fit['training_start']==train['signal_date'].min().isoformat()
                 and fit['training_dates']==train['signal_date'].n_unique()
                 and fit['first_prediction_signal']==live['signal_date'].min().isoformat()
                 and fit['last_prediction_signal']==live['signal_date'].max().isoformat()
                 and fit['restored_predictions_equal'] is True,'fit_metadata')
        _require(fit['checkpoint']==path.name and sha256(path)==fit['checkpoint_sha256']
                 and sha256(folder/f'train-{year}.parquet')==fit['training_sha256'],'checkpoint_sha')
        counts={k[0]:v.height for k,v in train.partition_by('signal_date',as_dict=True).items()}
        weights=np.array([1/counts[d] for d in train['signal_date']]); weights/=weights.mean()
        _close(pl.read_parquet(folder/f'weights-{year}.parquet')['sample_weight'].to_numpy(),weights,'training_weights')
        model=joblib.load(path)
        _require(list(model.feature_name_)==list(trend_ml.FEATURES),'model_feature_order')
        parameters=model.get_params()
        _require(all(parameters[k]==v for k,v in cfg['lightgbm'].items()),'model_parameters')
        values=model.predict(pd.DataFrame(live.select(trend_ml.FEATURES).to_numpy(),columns=trend_ml.FEATURES))
        expected.append(live.with_columns(pl.Series('prediction',values),pl.lit('lightgbm').alias('method'),pl.lit(asof).alias('fit_as_of'),pl.lit(year).alias('prediction_year')))
    _require(actual.equals(pl.concat(expected)),'restored_predictions')
    return actual


def audit_ml_run(out, cfg, repo_root):
    out=Path(out)
    _require(read_json(out/'config.json')==cfg,'config')
    _require(cfg['execution_slots']=={'T0':'M0','T1':'M1'},'execution_slots')
    data=trend_ml.load_data(cfg,Path(repo_root))
    raw,_,_=_signal_rebuild(data)
    _check_table(out/'trend-features.parquet',raw,list(raw[0])[2:],'raw_feature')
    samples=rebuild_samples(data['samples'],raw)
    _require(pl.read_parquet(out/'samples-augmented.parquet').equals(samples),'augmented_samples')
    predictions=audit_training(out,cfg,samples)
    mapping={(r['signal_date'],r['group_id']):r['prediction'] for r in predictions.to_dicts()}
    rows=[]
    for r in data['base_scores'].to_dicts():
        key=(r['date'],r['group_id']); has=key in mapping
        rows.append(dict(r,score=mapping.get(key),valid=r['valid'] and has,reason='multifactor_prediction' if has else 'not_live_candidate'))
    scores=pl.DataFrame(rows,schema=data['base_scores'].schema)
    _require(pl.read_parquet(out/'scores-ml.parquet').equals(scores),'scores')
    detail=[dict(date=r['signal_date'],group_id=r['group_id'],ts_code=r['ts_code']) for r in predictions.to_dicts()]
    # Allocation is reconstructed here, rather than delegating to the production allocator.
    raw_targets={}; sized={}; bond=data['treasury']
    candidate={(r['date'],r['group_id']):r for r in detail}
    proxy={(r['date'],r['ts_code']):r for r in data['eligible'].to_dicts()}
    for signal in data['schedule'].to_dicts():
        day=signal['signal_date']; chosen=[r for r in scores.to_dicts() if r['date']==day and r['valid'] and r['return60']>0 and np.isfinite(r['vol60']) and r['vol60']>0]
        chosen=sorted(chosen,key=lambda r:(-r['score'],r['group_id']))[:3]
        vols={candidate[(day,r['group_id'])]['ts_code']:proxy[(day,candidate[(day,r['group_id'])]['ts_code'])]['vol60'] for r in chosen}
        equity=len(chosen)/3; active=dict(vols); w={}; remaining=equity
        while active:
            inverse={c:1/v for c,v in active.items()}; total=sum(inverse.values()); proposed={c:remaining*v/total for c,v in inverse.items()}; over=[c for c,v in proposed.items() if v>.5]
            if not over: w.update(proposed); break
            for c in over: w[c]=.5; remaining-=.5; del active[c]
        w[bond]=max(0.,1-sum(w.values())); raw_targets[day.isoformat()]=w
        codes=sorted(vols); E=sum(w[c] for c in codes); scale=0.
        if E:
            R,_=_price_window(data,codes,day,60)
            if len(R)==60 and np.isfinite(R).all():
                sigma=np.std(R@np.array([w[c]/E for c in codes]),ddof=1)*np.sqrt(252)
                scale=min(E,.1/sigma)/E if sigma>0 else 1.
        v={c:w[c]*scale for c in codes}; v[bond]=max(0.,1-sum(v.values())); sized[day.isoformat()]=v
    _compare_weights(_weights(out/'base-targets.json'),raw_targets,'raw_targets')
    _compare_weights(_weights(out/'vol-targets.json'),sized,'vol_targets')
    checks=audit_accounts(out,dict(cfg,arms=['T0','T1']),data,sized)
    return dict(status='passed',completed_fits=3,execution_slots=cfg['execution_slots'],features_rebuilt=len(raw),rank_checks=samples.height*3,volatility_targets_rebuilt=len(sized),accounts=checks)
