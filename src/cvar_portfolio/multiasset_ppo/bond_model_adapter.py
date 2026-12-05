"""Metadata-driven bond inference for isolated joint experiments."""
from pathlib import Path
import json
import numpy as np
import polars as pl
from cvar_portfolio.etf.models import load_model, predict_model
from cvar_portfolio.etf.preprocessing import transform
from .data import digest
from .joint_market import _select_bonds


def input_columns(model, processor):
    numeric = tuple(processor['__meta__']['feature_names'])
    forbidden = {'return_5d','label_valid','exit_date','entry_date','available_at','y_ret_1d'}
    if not numeric or len(set(numeric)) != len(numeric) or forbidden.intersection(numeric):
        raise ValueError('invalid predictor schema')
    actual = tuple(model.feature_name())
    allowed = (numeric, numeric + tuple('missing_'+x for x in numeric))
    if actual not in allowed or model.num_feature() != len(actual):
        raise ValueError('model feature schema differs from preprocessing')
    return numeric, actual


def forward_bonds(frozen, dates, selection='q5', evidence=None):
    frozen=Path(frozen)
    manifest=json.loads((frozen/'complete.json').read_text(encoding='utf-8'))
    if manifest['status']!='completed_research_unverified':
        raise ValueError('incomplete bond input')
    for name,sha in manifest['artifacts'].items():
        if digest(frozen/name)!=sha:raise ValueError(f'changed bond input: {name}')
    panel=pl.read_parquet(frozen/'candidate-panel.parquet')
    sources=json.loads((frozen/'training.json').read_text(encoding='utf-8'))
    bounds=[int(s['cutoff'].replace('-','')) for s in sources]
    if bounds!=sorted(set(bounds)):raise ValueError('unordered annual cutoffs')
    result={}
    for source,lo,hi in zip(sources,bounds,bounds[1:]+[99999999]):
        if int(source['latest_earlystop_exit'].replace('-',''))>=lo:
            raise ValueError('immature training labels')
        folder=frozen/'models'/str(source['version_year'])
        model=load_model(folder/'lambdarank.txt')
        processor=json.loads((folder/'preprocessing.json').read_text(encoding='utf-8'))
        numeric,columns=input_columns(model,processor)
        if len(numeric)!=28 or columns!=numeric:raise ValueError('expected selected 28-column model')
        signals=np.flatnonzero((dates>=lo)&(dates<hi));signals=signals[signals>0]
        pool=panel.filter(pl.col('session').is_in(signals-1))
        # Preserve the original joint one-session lag on candidate snapshots.
        preds=predict_model(model,transform(pool,processor).select(columns).to_numpy())
        pool=pool.with_columns(pl.Series('score',preds))
        for (i,),group in pool.group_by('session'):
            if group['issue_key'].n_unique()!=group.height:raise ValueError('duplicate issue')
            top=_select_bonds(group,selection)
            result[i+1]=tuple(top['column'])
            if evidence is not None:
                evidence[i+1]=dict(signal_date=int(dates[i+1]),cutoff=int(dates[i]),
                    model_year=source['version_year'],model_cutoff=lo,
                    latest_training_label=int(source['latest_earlystop_exit'].replace('-','')),
                    candidate_count=group.height,selected_count=top.height,selection=selection,
                    codes=top['ts_code'].to_list(),issues=top['issue_key'].to_list(),
                    input_columns=len(columns),extra_factor_latest_quote=int(dates[i-1]) if i else None,
                    original_activity_cutoff=int(dates[i]))
    return result
