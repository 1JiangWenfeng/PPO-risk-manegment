"""Frozen six-arm factor experiment; standalone Q5 bonds, no PPO changes."""
import argparse
from datetime import date
import json
from pathlib import Path
import sys
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import lightgbm as lgb
import numpy as np
import polars as pl
import psutil
from cvar_portfolio.treasury_top10.data import load_market, FINAL_DAY
from cvar_portfolio.treasury_top10.extended_factors import ARMS, GROUPS, EXTRA, coupon_rates, extend_panel
from cvar_portfolio.treasury_top10.panel import candidate_sessions
from cvar_portfolio.treasury_top10.run import _book, _lists, _json, _sha256, DEVELOPMENT_START, EVALUATION_START
from cvar_portfolio.etf.models import fit_ranker, predict_model, save_model, load_model
from cvar_portfolio.etf.preprocessing import fit_processor, transform
from cvar_portfolio.etf.splits import annual_schedule
from cvar_portfolio.etf.ranking import mean_rank_ic

OLD = ROOT/'artifacts/treasury-top10/research-v2'


def status(output, **values):
    _json(output/'status.json', values); print(json.dumps(values, ensure_ascii=False), flush=True)


def run(output):
    resources = {'available_memory_gib': psutil.virtual_memory().available/2**30,
                 'free_disk_gib': psutil.disk_usage(str(ROOT)).free/2**30}
    _json(output/'resources.json', resources)
    if resources['available_memory_gib'] < 5 or resources['free_disk_gib'] < 3:
        raise RuntimeError('RESOURCE_BLOCKED: need 5 GiB memory after imports and 3 GiB disk')
    source_info = json.loads((OLD/'source.json').read_text(encoding='utf-8'))
    source = Path(source_info['source'])
    assert _sha256(source) == source_info['sha256']
    frozen = json.loads((OLD/'complete.json').read_text(encoding='utf-8'))['artifacts']
    used = ['candidate-panel.parquet', 'model-scores.parquet'] + [p.relative_to(OLD).as_posix() for p in (OLD/'models').rglob('*') if p.is_file()]
    for name in used:
        assert _sha256(OLD/name) == frozen[name], name
    _json(output/'inputs.json', dict(source=source_info, frozen_files={k:frozen[k] for k in used}))
    _json(output/'protocol.json', dict(arms=ARMS, extra_groups=GROUPS, objective='lambdarank',
        max_rounds=500, earlystop_rounds=50, side_fee=.0005, selection='ceil(N/5), equal weight',
        evaluation=['2024-01-02','2026-09-30'], development=['2021-01-01','2023-12-31'],
        initial_cash=1000000, signal_cutoff='new factors <= t-1', ppo=False, historical_nonblind=True,
        coupon='fixed contractual rate only; historical vendor revision not certified',
        carry='annual coupon per100 / lagged valuation dirty * min(5/252, remaining years)',
        rolldown='first-order -duration * yield shift as maturity shortens on unchanged curve'))
    source_paths = [Path(__file__), ROOT/'src/cvar_portfolio/treasury_top10/extended_factors.py',
                    *list((ROOT/'src/cvar_portfolio/treasury_top10').glob('*.py')),
                    *list((ROOT/'src/cvar_portfolio/etf').glob('*.py'))]
    code = {str(p.relative_to(ROOT)):_sha256(p) for p in source_paths}
    _json(output/'code.json',code)
    status(output, stage='features')
    market = load_market(source)
    panel0 = pl.read_parquet(OLD/'candidate-panel.parquet')
    coupons = coupon_rates(source, market.codes)
    panel = extend_panel(market, panel0, coupons)
    assert panel.select(panel0.columns).equals(panel0.sort('signal_date','ts_code'))
    panel.write_parquet(output/'extended-panel.parquet')
    coverage = []
    for year in range(2017,2027):
        part = panel.filter(pl.col('signal_date').dt.year()==year)
        for name in EXTRA:
            x = part[name].to_numpy(); coverage.append(dict(year=year, factor=name, rows=len(x),
                        valid=int(np.isfinite(x).sum()), missing_rate=float(np.mean(~np.isfinite(x)))))
    pl.from_dicts(coverage).write_csv(output/'coverage.csv')
    development = candidate_sessions(market, DEVELOPMENT_START, date(2023,12,31))
    evaluation = candidate_sessions(market, EVALUATION_START, FINAL_DAY)
    original_scores = pl.read_parquet(OLD/'model-scores.parquet')
    audits=[]; metrics=[]; ic_records=[]
    for arm, features in ARMS.items():
        folder=output/arm; folder.mkdir()
        cols=features+tuple('missing_'+f for f in features)
        score_parts=[]
        for version in annual_schedule(market.dates):
            year=version['version_year']; status(output,stage='train',arm=arm,year=year,inputs=len(cols))
            oldfolder=OLD/'models'/str(year)
            fit,early=[panel.join(pl.read_parquet(oldfolder/f'{key}_keys.parquet'),
                         on=['signal_date','ts_code','exit_date'],how='inner',validate='1:1')
                         .sort('signal_date','ts_code') for key in ('fit','earlystop')]
            for key, rows in [('fit',fit),('earlystop',early)]:
                assert rows.height == pl.read_parquet(oldfolder/f'{key}_keys.parquet').height
            assert fit['exit_date'].max()<version['earlystop_start']
            assert early['exit_date'].max()<version['cutoff']
            processor=fit_processor(fit,features,())
            train=transform(fit,processor); valid=transform(early,processor)
            recorded={}; native_train=lgb.train
            def trace(*args,**kwargs):
                kwargs['callbacks']=list(kwargs.get('callbacks',[]))+[lgb.record_evaluation(recorded)]
                return native_train(*args,**kwargs)
            lgb.train=trace
            try:
                model=fit_ranker(train,valid,cols,'lambdarank',{},required_dimensions=len(cols))
            finally:
                lgb.train=native_train
            target=folder/'models'/str(year);target.mkdir(parents=True)
            save_model(model,target/'lambdarank.txt');_json(target/'preprocessing.json',processor)
            _json(target/'earlystop_curve.json',recorded)
            oldpool=original_scores.filter(pl.col('version_year')==year)
            pool=panel.join(oldpool.select('session','column'),on=['session','column'],how='inner',validate='1:1').sort('session','ts_code')
            assert pool.height==oldpool.height
            pred=predict_model(model,transform(pool,processor).select(cols).to_numpy())
            if arm=='baseline':
                expected=oldpool.sort('session','ts_code')['lambdarank'].to_numpy()
                np.testing.assert_array_equal(pred,expected)
            scores=pool.select('signal_date','ts_code','issue_key','session','column','trade_days_20','sessions_since_trade').with_columns(
                pl.Series('lambdarank',pred),pl.lit(year).alias('version_year'))
            score_parts.append(scores)
            aud=dict(arm=arm,year=year,factors=len(features),input_columns=len(cols),
                     best_iteration=model.best_iteration,train_rows=fit.height,earlystop_rows=early.height,
                     earlystop_ic=model.etf_metadata['validation_rank_ic']['zero_contribution_mean_rank_ic'])
            audits.append(aud);_json(output/'training-summary.json',audits)
        scores=pl.concat(score_parts).sort('session','ts_code');scores.write_parquet(folder/'scores.parquet')
        selection,selected=_lists(scores,'lambdarank',quintile=True)
        pl.from_dicts(selected).write_csv(folder/'selected.csv')
        slots={i:len(v) for i,v in selection.items()}
        for stage,signals,start,end in [('development',development,DEVELOPMENT_START,date(2023,12,31)),
                                       ('evaluation',evaluation,EVALUATION_START,FINAL_DAY)]:
            status(output,stage='backtest',arm=arm,period=stage)
            result=_book(market,signals,selection,start,end,folder/stage,slots_by_signal=slots)
            metrics.extend(dict(arm=arm,stage=stage,period=p,**v) for p,v in result.items())
            labelled=scores.filter(pl.col('session').is_in(signals)).join(panel.select('session','column','return_5d'),on=['session','column'],validate='1:1').drop_nulls('return_5d')
            ic,diag=mean_rank_ic(labelled['lambdarank'].to_numpy(),labelled['return_5d'].to_numpy(),labelled['signal_date'].to_numpy())
            ic_records.append(dict(arm=arm,stage=stage,rank_ic=ic,diagnostics=diag))
        pl.from_dicts(metrics,infer_schema_length=None).write_csv(output/'metrics.csv')
        _json(output/'rank-ic.json',ic_records)
    for path,sha in code.items():
        assert _sha256(ROOT/path)==sha,path
    assert _sha256(source)==source_info['sha256']
    status(output,stage='completed',models=len(audits),accounts=12)
    _json(output/'complete.json',dict(status='completed_research_unverified',models=len(audits),accounts=12,
        files={p.relative_to(output).as_posix():_sha256(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        run(args.output)
    except Exception as e:
        _json(args.output/'failed.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
