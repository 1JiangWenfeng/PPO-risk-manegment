"""Paired PPO history experiment, with causal early bonds and rebuilt HMM."""
import argparse
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from shutil import copy2, copytree
from types import FunctionType
import gc
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import polars as pl
import psutil
from cvar_portfolio.multiasset_ppo import joint_run as joint
from cvar_portfolio.multiasset_ppo.data import CACHE, original_modules, validate_market_sources
from cvar_portfolio.multiasset_ppo.training import PPOConfig, train_ppo, load_checkpoint
from cvar_portfolio.multiasset_ppo.joint_market import JointMarket
from cvar_portfolio.multiasset_ppo.joint_environment import JointEnvironment
from cvar_portfolio.multiasset_ppo.environment import calendar
from cvar_portfolio.etf.splits import split_samples
from cvar_portfolio.etf.preprocessing import fit_processor, transform
from cvar_portfolio.etf.models import fit_ranker, predict_model, save_model
from cvar_portfolio.treasury_top10.panel import FEATURES
from run_treasury_reference import read, save_json, digest, status
import run_report_capital_comparison as capital

OLD_BONDS = ROOT/'artifacts/treasury-top10/research-v2'
FIELDS = ('open', 'high', 'low', 'close', 'volume', 'amt')
PROBS = ('p_low', 'p_normal', 'p_stress')


def gate(output):
    values = dict(available_memory_gib=psutil.virtual_memory().available/2**30,
                  free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save_json(output/'resources.json', values)
    if values['available_memory_gib'] < 5 or values['free_disk_gib'] < 6:
        raise RuntimeError('RESOURCE_BLOCKED: require 5 GiB available RAM and 6 GiB disk')
    return values


def early_versions(dates):
    cal = [date(int(d)//10000, int(d)//100%100, int(d)%100) for d in dates]
    return [dict(version_year=y, cutoff=max(d for d in cal if d.year==y),
                 earlystop_start=min(d for d in cal if d.year==y and d.month>=7),
                 score_start=min(d for d in cal if d.year==y+1),
                 score_end=max(d for d in cal if d.year==y+1), kind='early_forward')
            for y in (2018, 2019)]


def market_features(dates, maps):
    rows = []
    for i in range(1, len(dates)):
        valid = np.ones(maps['close'].shape[1], bool)
        for field in FIELDS:
            a=maps[field][i]; valid &= np.isfinite(a)&(a>0)
        prev, now = maps['close'][i-1], maps['close'][i]
        returns=np.divide(now, prev, out=np.full(len(prev),np.nan),
                          where=np.isfinite(prev)&(prev>0))-1
        valid &= np.isfinite(returns)
        count=int(valid.sum())
        rows.append((int(dates[i]),float(returns[valid].mean()) if count else np.nan,
                     float((returns[valid]<0).mean()) if count else np.nan,count))
    f=pd.DataFrame(rows,columns=['date','market_return','breadth','valid_stocks'])
    f['market_wealth']=(1+f.market_return).cumprod()
    f['volatility_20']=f.market_return.rolling(20).std()*np.sqrt(252)
    f['drawdown_60']=1-f.market_wealth/f.market_wealth.rolling(60).max()
    f['down_breadth_5']=f.breadth.rolling(5).mean()
    valid=np.isfinite(f[['volatility_20','drawdown_60','down_breadth_5']]).all(axis=1)
    first=int(np.flatnonzero(valid)[0]); assert valid.iloc[first:].all()
    return f.iloc[first:].reset_index(drop=True)


def prepare(output):
    schema=read(CACHE/'inputs/schema.json'); dates=np.asarray(schema['dates'])
    folder=output/'bonds';folder.mkdir()
    old=read(OLD_BONDS/'complete.json')
    names=['candidate-panel.parquet','source.json','training.json']
    names += [p.relative_to(OLD_BONDS).as_posix() for p in (OLD_BONDS/'models').rglob('*') if p.is_file()]
    for name in names:
        assert digest(OLD_BONDS/name)==old['artifacts'][name],name
    for name in names:
        if name=='training.json':continue
        dst=folder/name;dst.parent.mkdir(parents=True,exist_ok=True);copy2(OLD_BONDS/name,dst)
    panel=pl.read_parquet(folder/'candidate-panel.parquet')
    audits=[]; scores=[]
    columns=FEATURES+tuple('missing_'+x for x in FEATURES)
    for version in early_versions(dates):
        year=version['version_year'];status(output,'train_early_bond',year=year)
        split=split_samples(panel,version,f"{version['cutoff']}T23:59:59+08:00",{})
        fit,early=(split[k].sort('signal_date','ts_code') for k in ('fit','earlystop'))
        assert fit['exit_date'].max()<version['earlystop_start']
        assert early['exit_date'].max()<version['cutoff']
        processor=fit_processor(fit,FEATURES,())
        target=folder/f'models/{year}';target.mkdir(parents=True)
        save_json(target/'preprocessing.json',processor)
        for name,frame in [('fit',fit),('earlystop',early)]:
            frame.select('signal_date','ts_code','exit_date').write_parquet(target/f'{name}_keys.parquet')
        model=fit_ranker(transform(fit,processor),transform(early,processor),columns,
                         'lambdarank',{},required_dimensions=len(columns))
        save_model(model,target/'lambdarank.txt')
        # Include only information dates before next year's model becomes available.
        pool=panel.filter((pl.col('signal_date')>=version['cutoff']) &
                          (pl.col('signal_date')<date(year+1,12,31)))
        pred=predict_model(model,transform(pool,processor).select(columns).to_numpy())
        assert np.isfinite(pred).all()
        scores.append(pool.select('signal_date','ts_code','issue_key','session','column').with_columns(
            pl.Series('score',pred),pl.lit(year).alias('version_year')))
        audits.append(dict(**version,first_signal=pool['signal_date'].min(),
            latest_fit_exit=fit['exit_date'].max(),latest_earlystop_exit=early['exit_date'].max(),
            split=split['diagnostics'].row(0,named=True),models={'lambdarank':model.etf_metadata}))
        del model
    def serial(obj):
        return json.loads(json.dumps(obj,default=str,allow_nan=False))
    save_json(folder/'training.json',serial(audits)+read(OLD_BONDS/'training.json'))
    pl.concat(scores).write_parquet(folder/'early-model-scores.parquet')
    save_json(folder/'complete.json',dict(status='completed_research_unverified',
        artifacts={p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}))
    del panel,fit,early,scores;gc.collect()
    status(output,'rebuild_hmm_features')
    maps={k:np.load(CACHE/f'market-cache/raw/{k}.npy',mmap_mode='r') for k in FIELDS}
    f=market_features(dates,maps);del maps
    oldf=pd.read_csv(CACHE/'inputs/market_features.csv')
    # Daily aggregation is unchanged on the existing post-warmup history.
    overlap=f.merge(oldf,on='date',suffixes=('_new','_old'))
    overlap=overlap.loc[overlap.date>=20170101]
    for name in ['market_return','breadth']:
        np.testing.assert_allclose(overlap[name+'_new'],overlap[name+'_old'],atol=1e-12,rtol=0)
    ref,_=original_modules();calls=[]
    def fit_capture(values):
        status(output,'fit_hmm',fit_index=len(calls)+1,observations=len(values))
        model=ref._fit(values);calls.append(len(values));return model
    original=ref.rolling_probabilities
    rolling=FunctionType(original.__code__,dict(original.__globals__,_fit=fit_capture),
                         original.__name__,original.__defaults__,original.__closure__)
    probabilities,fits=rolling(f)
    assert (fits.attempted_cutoff<fits.refit_date).all()
    assert fits.observations.between(504,756).all()
    assert (probabilities.fit_cutoff<probabilities.date).all()
    np.testing.assert_allclose(probabilities[list(PROBS)].sum(axis=1),1,rtol=0,atol=1e-12)
    f['rule_score']=ref.rule_percentiles(f)
    states=f.merge(probabilities,on='date',how='left',validate='one_to_one')
    active=states.fit_cutoff.notna();subset=states.loc[active].set_index('date')
    alerts=ref.alert_path(subset,confirm=3,cap=.75)
    for name in ['alert','reason','hmm_stock','hybrid_stock','hybrid_bond']:
        states[name]=states.date.map(alerts[name])
    states['single_cap']=np.nan
    states.loc[active,'single_cap']=subset[list(PROBS)].to_numpy()@np.array([.05,.04,.03])
    states['warmup_only']=~active
    states.to_parquet(output/'states.parquet',index=False)
    fits.to_json(output/'hmm-fits.json',orient='records',indent=2)
    f.to_csv(output/'market-features.csv',index=False)
    save_json(output/'prepared.json',dict(status='passed',hmm_fits=len(fits),
        first_state=int(probabilities.date.iloc[0]),early_bond_years=[2018,2019],
        files={p.relative_to(output).as_posix():digest(p) for p in sorted(output.rglob('*'))
               if p.is_file() and p.name not in ['status.json','resources.json']}))


class StrictJoint(JointEnvironment):
    strict_turnover=True


class CapitalEnvironment(capital.CapitalMixin,StrictJoint):
    initial_capital=100_000_000.


def run(output,config):
    resources=gate(output);status(output,'resources_passed',**resources)
    save_json(output/'protocol.json',config)
    save_json(output/'market-source-check.json',validate_market_sources())
    save_json(output/'extra-raw-source-check.json',{'open.npy':digest(CACHE/'market-cache/raw/open.npy')})
    prepare(output)
    status(output,'load_joint_inputs')
    joint.BOND=output/'bonds' # Process-local routing; frozen code and cache untouched.
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',
                                      ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    states=pd.read_parquet(output/'states.parquet').set_index('date').reindex(base.dates)
    base.states=states;base.probs=states[list(PROBS)].to_numpy(float)
    market=JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    save_json(output/'inputs.json',dict(**inputs,extended_hmm=digest(output/'states.parquet')))
    save_json(output/'bond-selection.json',bonds.selection_evidence)
    evaluation,_=calendar(base.dates,joint.BEGIN,joint.END,market.ready)
    expected,_=calendar(base.dates,joint.BEGIN,joint.END,lambda _:True)
    np.testing.assert_array_equal(evaluation,expected);assert len(evaluation)==142
    all_signals,_=calendar(base.dates,20190101,joint.END,market.ready)
    first=int(all_signals[0]);start=int(base.dates[first+1]);assert start//10000==2019
    continuous,_=calendar(base.dates,start,joint.END,lambda _:True)
    np.testing.assert_array_equal(all_signals,continuous)
    bindings={}
    for year in joint.YEARS:
        s=next(i for i in evaluation if base.dates[i+1]//10000==year)
        bindings[year]=dict(first_signal=int(base.dates[s]),last_training_date=int(base.dates[s-1]))
    save_json(output/'annual-boundaries.json',bindings)
    probe=CapitalEnvironment(market,start,joint.END,True)
    checks=[]
    for n,day in enumerate(probe.signals):
        probe.reset();probe.day=int(day)
        _,target,_,_,_,_=probe._target(np.zeros(3));cert=target['certificate']
        assert not cert['turnover_relaxed'] and cert['target_turnover']<=.5+2e-6
        assert cert['target_cvar']<=cert['budget']+2e-6
        checks.append(dict(signal=int(base.dates[day]),budget=cert['budget'],cvar=cert['target_cvar']))
        if n%25==0:status(output,'preflight',completed=n+1,total=len(probe.signals))
    save_json(output/'preflight.json',dict(status='passed',first_execution=start,checks=checks,
        scope='all signal dates, independent cash starts and equal preferences; not all policy paths'))
    del probe
    cfg=PPOConfig(**config['ppo']);results={};comparisons={}
    for arm,begin in [('short_2021',20210104),('long_2019',start)]:
        armroot=output/arm;armroot.mkdir();policies={};initial={}
        for year in joint.YEARS:
            env=CapitalEnvironment(market,begin,bindings[year]['last_training_date'],True)
            assert env.reset().shape==(62,)
            status(output,'train_ppo',arm=arm,year=year,decisions=len(env.signals),episodes=cfg.episodes)
            folder=armroot/f'policy-{year}'
            train_ppo(env,folder,config=cfg)
            policy,norm,optimizer,payload=load_checkpoint(folder/'checkpoint-20.pt',restore_rng=False)
            assert sum(p.numel() for p in policy.parameters())==32903
            initial[year]=read(folder/'config.json')['initial_parameter_sha256']
            save_json(folder/'complete.json',dict(**bindings[year],training_start=begin,
                decisions=len(env.signals),checkpoint_sha256=digest(folder/'checkpoint-20.pt')))
            policies[year]=(policy.eval(),norm)
            del env,optimizer,payload;gc.collect()
        if arm=='short_2021':control_initial=initial
        else:assert initial==control_initial
        capital.JointEnvironment=StrictJoint
        report,rows,steps=capital.evaluate(market,armroot,'ppo_cvar',100_000_000.,None,policies)
        results[arm]=report
        comparisons[arm]=[(r['date'],r['budget']) for r in rows]
        save_json(output/'metrics.json',results)
        del policies,rows,steps;gc.collect()
    assert comparisons['short_2021']==comparisons['long_2019']
    status(output,'complete')
    save_json(output/'complete.json',dict(status='completed_research_unverified',
        common_evaluation_dates_and_budgets=True,results=results,
        files={p.relative_to(output).as_posix():digest(p) for p in sorted(output.rglob('*')) if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    config=read(ROOT/'configs/ppo-history-extension-2019.json')
    try:
        save_json(args.output/'code.json',{p.relative_to(ROOT).as_posix():digest(p) for p in
            [Path(__file__),ROOT/'configs/ppo-history-extension-2019.json',
             *sorted((ROOT/'src/cvar_portfolio/multiasset_ppo').glob('*.py'))]})
        run(args.output,config)
    except Exception as exc:
        status(args.output,'failed',reason=repr(exc))
        save_json(args.output/'failed.json',dict(reason=repr(exc),time=datetime.now().isoformat()))
        raise
