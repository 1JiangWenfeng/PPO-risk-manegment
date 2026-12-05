"""Remove explicit missing indicators only; keep frozen imputation and samples."""
import argparse
from datetime import date
import json
from pathlib import Path
import sys
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import lightgbm as lgb
import numpy as np
import polars as pl
import psutil
from cvar_portfolio.etf.models import fit_ranker,predict_model,save_model
from cvar_portfolio.etf.preprocessing import transform
from cvar_portfolio.etf.splits import annual_schedule
from cvar_portfolio.etf.ranking import mean_rank_ic
from cvar_portfolio.treasury_top10.extended_factors import ARMS
from cvar_portfolio.treasury_top10.data import load_market,FINAL_DAY
from cvar_portfolio.treasury_top10.panel import candidate_sessions
from cvar_portfolio.treasury_top10.run import _book,_lists,_json,_sha256,DEVELOPMENT_START,EVALUATION_START

SOURCE=ROOT/'artifacts/treasury-factor-experiment/four-groups-v1'
OLD=ROOT/'artifacts/treasury-top10/research-v2'


def run(output):
    memory=psutil.virtual_memory().available/2**30
    disk=psutil.disk_usage(str(ROOT)).free/2**30
    _json(output/'resources.json',dict(available_memory_gib=memory,free_disk_gib=disk))
    if memory<5 or disk<1:
        raise RuntimeError('RESOURCE_BLOCKED: 5 GiB available memory and 1 GiB disk required')
    manifest=json.loads((SOURCE/'complete.json').read_text(encoding='utf-8'))
    for name,sha in manifest['files'].items():assert _sha256(SOURCE/name)==sha,name
    code=json.loads((SOURCE/'code.json').read_text(encoding='utf-8'))
    for name,sha in code.items():assert _sha256(ROOT/name)==sha,name
    code[str(Path(__file__).relative_to(ROOT))]=_sha256(Path(__file__))
    _json(output/'code.json',code)
    info=json.loads((SOURCE/'inputs.json').read_text(encoding='utf-8'))
    for name,sha in info['frozen_files'].items():assert _sha256(OLD/name)==sha,name
    raw=Path(info['source']['source']);assert _sha256(raw)==info['source']['sha256']
    names=ARMS['combined']
    _json(output/'protocol.json',dict(factors=names,explicit_missing_indicators=False,
        imputation='unchanged frozen training median, clipping and IQR scaling',
        prior_run=str(SOURCE),prior_manifest_sha256=_sha256(SOURCE/'complete.json'),
        objective='lambdarank',max_rounds=500,earlystop_rounds=50,side_fee=.0005,
        selection='ceil(N/5) equal weight',initial_cash=1000000,
        evaluation=['2024-01-02','2026-09-30'],historical_nonblind=True,ppo=False))
    panel=pl.read_parquet(SOURCE/'extended-panel.parquet')
    prior_scores=pl.read_parquet(SOURCE/'combined/scores.parquet')
    market=load_market(raw)
    parts=[];training=[]
    for version in annual_schedule(market.dates):
        year=version['version_year']
        print(f'train without_masks year={year} inputs={len(names)}',flush=True)
        _json(output/'status.json',dict(stage='train',year=year))
        processor=json.loads((SOURCE/f'combined/models/{year}/preprocessing.json').read_text(encoding='utf-8'))
        assert tuple(processor['__meta__']['feature_names'])==names
        rows=[]
        for key in ('fit','earlystop'):
            keys=pl.read_parquet(OLD/f'models/{year}/{key}_keys.parquet')
            frame=panel.join(keys,on=['signal_date','ts_code','exit_date'],how='inner',validate='1:1').sort('signal_date','ts_code')
            assert frame.height==keys.height
            transformed=transform(frame,processor)
            # Delete indicator columns, not missing observations or imputed values.
            numeric=transformed.drop([f'missing_{name}' for name in names])
            np.testing.assert_array_equal(numeric.select(names).to_numpy(),transformed.select(names).to_numpy())
            rows.append(numeric)
        fit,valid=rows
        assert fit['exit_date'].max()<version['earlystop_start']
        assert valid['exit_date'].max()<version['cutoff']
        curve={};native_train=lgb.train
        def traced(*a,**kw):
            kw['callbacks']=list(kw.get('callbacks',[]))+[lgb.record_evaluation(curve)]
            return native_train(*a,**kw)
        lgb.train=traced
        try:model=fit_ranker(fit,valid,names,'lambdarank',{},required_dimensions=len(names))
        finally:lgb.train=native_train
        assert model.num_feature()==28 and not any(n.startswith('missing_') for n in model.feature_name())
        dst=output/f'models/{year}';dst.mkdir(parents=True)
        save_model(model,dst/'lambdarank.txt');_json(dst/'preprocessing.json',processor)
        _json(dst/'earlystop_curve.json',curve)
        prior=prior_scores.filter(pl.col('version_year')==year).sort('session','ts_code')
        pool=panel.join(prior.select('session','column'),on=['session','column'],how='inner',validate='1:1').sort('session','ts_code')
        assert pool.height==prior.height
        pred=predict_model(model,transform(pool,processor).select(names).to_numpy())
        scores=prior.with_columns(pl.Series('lambdarank',pred));parts.append(scores)
        training.append(dict(year=year,trees=model.best_iteration,fit_rows=fit.height,earlystop_rows=valid.height,
                             rank_ic=model.etf_metadata['validation_rank_ic']['zero_contribution_mean_rank_ic']))
        _json(output/'training-summary.json',training)
    scores=pl.concat(parts);scores.write_parquet(output/'scores.parquet')
    selection,selected=_lists(scores,'lambdarank',quintile=True)
    pl.from_dicts(selected).write_csv(output/'selected.csv')
    slots={i:len(x) for i,x in selection.items()}
    metrics=[];ics=[]
    for stage,start,end in [('development',DEVELOPMENT_START,date(2023,12,31)),('evaluation',EVALUATION_START,FINAL_DAY)]:
        print(f'backtest {stage}',flush=True)
        _json(output/'status.json',dict(stage='backtest',period=stage))
        signals=candidate_sessions(market,start,end)
        result=_book(market,signals,selection,start,end,output/stage,slots_by_signal=slots)
        metrics.extend(dict(arm='no_masks',stage=stage,period=p,**v) for p,v in result.items())
        labelled=scores.filter(pl.col('session').is_in(signals)).join(panel.select('session','column','return_5d'),on=['session','column'],validate='1:1').drop_nulls('return_5d')
        ic,diag=mean_rank_ic(labelled['lambdarank'].to_numpy(),labelled['return_5d'].to_numpy(),labelled['signal_date'].to_numpy())
        ics.append(dict(stage=stage,rank_ic=ic,diagnostics=diag))
    frame=pl.from_dicts(metrics,infer_schema_length=None);frame.write_csv(output/'metrics.csv')
    _json(output/'rank-ic.json',ics)
    reference=pl.read_csv(SOURCE/'metrics.csv').filter(pl.col('arm')=='combined')
    comparison=pl.concat([reference,frame],how='vertical_relaxed');comparison.write_csv(output/'comparison.csv')
    for name,sha in code.items():assert _sha256(ROOT/name)==sha,name
    for name,sha in manifest['files'].items():assert _sha256(SOURCE/name)==sha,name
    assert _sha256(raw)==info['source']['sha256']
    _json(output/'status.json',dict(stage='completed',models=4,accounts=2))
    _json(output/'complete.json',dict(status='completed_research_unverified',models=4,accounts=2,
         files={p.relative_to(output).as_posix():_sha256(p) for p in output.rglob('*') if p.is_file()}))
    print(comparison.filter(pl.col('period')=='full').select('arm','stage','sharpe','cvar_loss','annualized_return','max_drawdown'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    try:run(args.output)
    except Exception as e:
        _json(args.output/'failed.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
