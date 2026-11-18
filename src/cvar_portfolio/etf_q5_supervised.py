"""Finite, auditable Q5 supervised migration; existing ETF samples/accounts retained."""
from pathlib import Path
from datetime import date,datetime
from decimal import Decimal as D
import json, time, sys, copy, platform, importlib.metadata
import numpy as np
import polars as pl
from .etf.artifacts import sha256,atomic_json
from .etf.data import read_quotes
from .etf.candidates import select_candidates
from .etf.metrics import summarize_returns
from .etf_q5_features import factor_panel,make_views,load_reference
from .research_etf_backtest import simulate,_frame


def verify(path,digest):
    if sha256(path)!=digest:raise ValueError('changed dependency: '+str(path))


def benchmark_prefix(path,days):
    import openpyxl
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    wanted=set(days); values={}
    try:
        for row in book['A500_Index_Daily'].iter_rows(min_row=5,values_only=True):
            raw=row[0]
            if raw is None:continue
            if isinstance(raw,datetime):day=raw.date()
            elif isinstance(raw,date):day=raw
            else:
                s=str(raw).strip();day=datetime.strptime(s[:10],'%Y-%m-%d').date() if '-' in s else datetime.strptime(s[:8],'%Y%m%d').date()
            if day>days[-1]:continue
            if day in wanted:
                if day in values:raise ValueError('duplicate benchmark date')
                values[day]=float(row[5])
    finally:book.close()
    return np.array([values.get(d,np.nan) for d in days])


def mlp_model(width):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(width,64),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(64,32),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(32,1))


def prepare(root,spec,out,receipt):
    train=root/spec['training_run'];bundle=root/spec['bundle']
    def old(name):
        p=train/name;verify(p,receipt['files'][name]);return pl.read_parquet(p)
    features=old('features.parquet').filter((pl.col('valid_count')>=22)&pl.col('ret_20').is_finite())
    universe=old('universe-proxy.parquet');labels=old('labels.parquet')
    print('Reading bounded 2016-2023 ETF sources',flush=True)
    quotes=read_quotes(Path(spec['source_root']),root/spec['source_manifest'],date(2016,1,1),date(2023,12,31))
    days=quotes['trade_date'].unique().sort().to_list();codes=features['ts_code'].unique().sort().to_list()
    ti={d:i for i,d in enumerate(days)};ci={c:i for i,c in enumerate(codes)};shape=(len(days),len(codes))
    quotes=quotes.filter(pl.col('ts_code').is_in(codes)).join(universe.select('trade_date','ts_code','event_isolated'),on=['trade_date','ts_code'],how='left',validate='1:1')
    full={k:np.full(shape,np.nan) for k in ('open','high','low','close','volume','amt')};vwap=np.full(shape,np.nan);eligible=np.zeros(shape,bool)
    for d,c in features.select('signal_date','ts_code').iter_rows():eligible[ti[d],ci[c]]=True
    audit={'vwap_valid':0,'vwap_outside_ohlc':0,'vwap_no_volume':0,'isolated_rows':0};market={d:{} for d in days if d.year>=2021}
    for row in quotes.iter_rows(named=True):
        day,c=row['trade_date'],row['ts_code'];t,n=ti[day],ci[c];valid=not row['event_isolated']
        if day in market:market[day][c]=dict(price=D(str(row['close']))*D(str(row['adj_factor'])),valid=valid,tradable=bool(valid and row['volume_lots']>0 and row['amount_cny']>0))
        if not valid:audit['isolated_rows']+=1;continue
        for k in ('open','high','low','close'):full[k][t,n]=row[k]*row['adj_factor']
        full['volume'][t,n]=row['volume_lots']*100;full['amt'][t,n]=row['amount_cny']
        if row['volume_lots']<=0:audit['vwap_no_volume']+=1;continue
        vw=row['amount_cny']/(100*row['volume_lots'])
        if row['low']-1e-5<=vw<=row['high']+1e-5:vwap[t,n]=vw*row['adj_factor'];audit['vwap_valid']+=1
        else:audit['vwap_outside_ohlc']+=1
    del quotes,universe
    benchmark=benchmark_prefix(Path(spec['benchmark']),days);audit['benchmark_missing_days']=int(np.isnan(benchmark).sum())
    print('Computing 89 Q5 factors on the causal ETF cross-section',flush=True)
    ids,factors=factor_panel(full,vwap,benchmark,eligible,bundle)
    tree,mlp,ix=make_views(factors,eligible,bundle)
    keys=pl.DataFrame({'signal_date':[days[t] for t,n in ix],'ts_code':[codes[n] for t,n in ix],'row_id':np.arange(len(ix))})
    keys=keys.join(labels.select('signal_date','ts_code','return_5d','label_valid','entry_date','exit_date'),on=['signal_date','ts_code'],how='left',validate='1:1')
    coverage=[]
    for year in range(2017,2024):
        at=np.array([days[t].year==year for t,n in ix]);finite=np.isfinite(tree[at]).sum(0)
        coverage.extend(dict(year=year,factor=k,rows=int(at.sum()),finite=int(finite[j]),coverage=float(finite[j]/max(1,at.sum()))) for j,k in enumerate(ids))
    pl.DataFrame(coverage).write_csv(out/'factor-coverage.csv')
    np.save(out/'tree.npy',tree);np.save(out/'mlp.npy',mlp);keys.write_parquet(out/'sample-keys.parquet')
    atomic_json(out/'factor-registry.json',dict(ids=ids,excluded=spec['excluded_factors'],audit=audit,shape=list(factors.shape),common_pool_rows=len(ix),codes=len(codes)))
    # Prefix recomputation catches accidental dependence on future dates.
    cutoff=ti[next(d for d in days if d>=date(2020,12,1))]+1
    _,prefix=factor_panel({k:x[:cutoff] for k,x in full.items()},vwap[:cutoff],benchmark[:cutoff],eligible[:cutoff],bundle)
    if not np.allclose(prefix,factors[:cutoff],equal_nan=True,rtol=1e-6,atol=1e-7):raise ValueError('factor prefix causality failed')
    atomic_json(out/'feature-checks.json',dict(prefix_equal=True,prefix_end=days[cutoff-1].isoformat(),raw_sources_verified=True))
    return ids,tree,mlp,keys,days,market


def train_versions(root,spec,out,receipt,ids,tree,mlp,keys):
    import lightgbm as lgb,xgboost as xgb,torch
    bundle=root/spec['bundle'];_,source,_=load_reference(bundle)
    strategy=json.loads((bundle/'configs/strategy.json').read_text(encoding='utf-8'))
    provenance=json.loads((bundle/'configs/training_provenance.json').read_text(encoding='utf-8'))
    selected=[source.IDS91[i] for i in strategy['lightgbm_columns'] if source.IDS91[i] in ids];columns=[ids.index(k) for k in selected]
    torch.set_num_threads(spec['threads']);torch.use_deterministic_algorithms(True)
    atomic_json(out/'model-inputs.json',dict(lgb_factor_ids=selected,xgb_factor_ids=ids,mlp_width=mlp.shape[1]))
    scores=[];summaries=[]
    for year in spec['annual_versions']:
        folder=out/f'version-{year}';folder.mkdir();parts=[]
        for part in ('fit','earlystop'):
            name=f'version-{year}/{part}.ipc';path=root/spec['training_run']/name;verify(path,receipt['files'][name])
            old=pl.read_ipc(path).select('signal_date','ts_code','return_5d')
            aligned=old.join(keys.select('signal_date','ts_code','row_id','return_5d','exit_date'),on=['signal_date','ts_code'],how='left',suffix='_new',validate='1:1')
            if aligned['row_id'].null_count() or not np.allclose(aligned['return_5d'],aligned['return_5d_new'],rtol=0,atol=0):raise ValueError('old split/labels mismatch')
            parts.append((aligned['row_id'].to_numpy(),aligned['return_5d'].to_numpy().astype(np.float32),aligned))
        fit,yf,fit_rows=parts[0];val,yv,val_rows=parts[1]
        if max(fit_rows['exit_date'])>=min(val_rows['signal_date']) or max(val_rows['exit_date'])>=date(year,12,31):raise ValueError('purge/maturity failed')
        forward=keys.filter(pl.col('signal_date').dt.year()==year+1).sort('signal_date','ts_code') if year<2023 else keys.head(0)
        idx=forward['row_id'].to_numpy();check=idx if len(idx) else val[:1000];preds={}
        print(f'Training annual {year}: fit={len(fit)}, earlystop={len(val)}, forward={len(idx)}',flush=True)
        common=dict(version=year,fit_rows=len(fit),earlystop_rows=len(val),forward_rows=len(idx),fit_max_exit=str(max(fit_rows['exit_date'])),earlystop_min_signal=str(min(val_rows['signal_date'])),earlystop_max_exit=str(max(val_rows['exit_date'])))
        atomic_json(folder/'split.json',common)
        lp=dict(provenance['LightGBM']['params'],num_threads=spec['threads'])
        model=lgb.train(lp,lgb.Dataset(tree[fit][:,columns],label=yf),num_boost_round=spec['max_boost_rounds'],valid_sets=[lgb.Dataset(tree[val][:,columns],label=yv)],callbacks=[lgb.early_stopping(spec['early_stopping_rounds'],verbose=False)])
        (folder/'lgb.txt').write_text(model.model_to_string(),encoding='utf-8');reload=lgb.Booster(model_str=(folder/'lgb.txt').read_text(encoding='utf-8'))
        p=model.predict(tree[check][:,columns],num_threads=spec['threads']);q=reload.predict(tree[check][:,columns],num_threads=spec['threads']);assert np.array_equal(p,q)
        preds['lgb']=p[:len(idx)];summaries.append(dict(common,model='lgb',best_round=model.best_iteration,validation_mse=float(np.mean((model.predict(tree[val][:,columns],num_threads=spec['threads'])-yv)**2)),reload_max_error=0.))
        xp=dict(provenance['XGBoost']['params'],nthread=spec['threads']);train=xgb.DMatrix(tree[fit],label=yf);valid=xgb.DMatrix(tree[val],label=yv)
        model=xgb.train(xp,train,num_boost_round=spec['max_boost_rounds'],evals=[(valid,'validation')],early_stopping_rounds=spec['early_stopping_rounds'],verbose_eval=False)
        best=model.best_iteration+1;(folder/'xgb.ubj').write_bytes(model.save_raw(raw_format='ubj'));reload=xgb.Booster();reload.load_model(bytearray((folder/'xgb.ubj').read_bytes()));batch=xgb.DMatrix(tree[check]);p=model.predict(batch,iteration_range=(0,best));q=reload.predict(batch,iteration_range=(0,best));assert np.array_equal(p,q)
        preds['xgb']=p[:len(idx)];summaries.append(dict(common,model='xgb',best_round=best,validation_mse=float(np.mean((model.predict(valid,iteration_range=(0,best))-yv)**2)),reload_max_error=0.))
        del train,valid,model,reload
        torch.manual_seed(spec['seed']);rng=np.random.default_rng(spec['seed']);net=mlp_model(mlp.shape[1]);optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=spec['mlp_weight_decay']);best_loss=float('inf');best_state=None;history=[]
        xv=torch.from_numpy(mlp[val]);yt=torch.from_numpy(yv)
        for epoch in range(spec['mlp_epochs']):
            net.train();order=rng.permutation(fit);by_id=dict(zip(fit,yf));total=0.
            for g in optimizer.param_groups:g['lr']=.001 if epoch<8 else .0005
            for start in range(0,len(order),spec['mlp_batch_size']):
                batch=order[start:start+spec['mlp_batch_size']];x=torch.from_numpy(mlp[batch]);y=torch.tensor([by_id[i] for i in batch],dtype=torch.float32)
                optimizer.zero_grad();loss=((net(x).squeeze(-1)-y)**2).mean();loss.backward();optimizer.step();total+=loss.item()*len(batch)
            net.eval()
            with torch.no_grad():vl=float(((net(xv).squeeze(-1)-yt)**2).mean())
            history.append(dict(epoch=epoch+1,train_mse=total/len(fit),validation_mse=vl))
            if vl<best_loss:best_loss=vl;best_state=copy.deepcopy(net.state_dict());best_epoch=epoch+1
        net.load_state_dict(best_state);net.eval();torch.save(best_state,folder/'mlp.pt');reload=mlp_model(mlp.shape[1]);reload.load_state_dict(torch.load(folder/'mlp.pt',weights_only=True));reload.eval()
        with torch.no_grad():p=net(torch.from_numpy(mlp[check])).squeeze(-1).numpy();q=reload(torch.from_numpy(mlp[check])).squeeze(-1).numpy()
        assert np.array_equal(p,q);preds['mlp']=p[:len(idx)];summaries.append(dict(common,model='mlp',best_round=best_epoch,validation_mse=best_loss,reload_max_error=0.));atomic_json(folder/'mlp-history.json',history)
        if len(idx):
            preds['ensemble']=sum(spec['ensemble_weights'][m]*preds[m].astype(float) for m in spec['ensemble_weights'])
            for m,p in preds.items():
                if not np.isfinite(p).all():raise ValueError('nonfinite prediction')
                scores.append(forward.select('signal_date','ts_code').with_columns(pl.Series('raw_score',p.astype(float)),pl.lit(m).alias('model_id'),pl.lit(year).alias('model_version')))
        atomic_json(folder/'summary.json',[r for r in summaries if r['version']==year]);print(f'Completed {year}: 3 models, reload identical',flush=True)
    result=pl.concat(scores);result.write_parquet(out/'forward-scores.parquet');pl.DataFrame(summaries).write_csv(out/'training-summary.csv')
    return result


def backtest(spec,out,scores,days,market):
    active=[d for d in days if d.year>=2021];next_date=dict(zip(days[:-1],days[1:]));next_date[days[-1]]=date(2024,1,2)
    metrics=[];candidate_rows=[];returns=[]
    for model in ('lgb','xgb','mlp','ensemble'):
        groups={k[0]:g for k,g in scores.filter(pl.col('model_id')==model).partition_by('signal_date',as_dict=True).items()}
        for rule in spec['signal_rules']:
            candidates={};prior=()
            for day in active:
                pick=select_candidates(list(groups[day].select('ts_code','raw_score').iter_rows()),prior,rule,10)
                if pick['valid']:prior=pick['selected']
                candidates[day]=list(pick['selected']) if pick['valid'] else []
                candidate_rows.append(dict(date=day,strategy=f'{model}_{rule}',selected=candidates[day],valid=pick['valid'],reason=pick['reason']))
            for cost in spec['costs']:
                name=f'{model}_{rule}_{round(cost*10000)}bp';folder=out/'backtest'/name;folder.mkdir(parents=True)
                result=simulate(active,next_date,market,candidates,D(str(cost)),D(str(spec['initial_cash'])),D(spec['unit_lot']),spec['rebalance_days'],spec['missing_policy'])
                for key in ('ledger','positions','orders','fills','diagnostics','stale_valuations'):_frame(result[key]).write_parquet(folder/(key+'.parquet'))
                atomic_json(folder/'status.json',{k:result[k] for k in ('failure','max_reconciliation_error')})
                if result['failure']:raise ValueError(name+': '+str(result['failure']))
                ledger=pl.DataFrame(result['ledger']);nav=ledger['nav'].to_numpy();r=nav/np.r_[spec['initial_cash'],nav[:-1]]-1
                returns.append(pl.DataFrame(dict(date=active,account=[name]*len(active),net_return=r)))
                for period in ('all',2021,2022,2023):
                    take=np.array([period=='all' or d.year==period for d in active]);rr=r[take];metrics.append(dict(account=name,period=str(period),days=len(rr),**summarize_returns(rr,spec['initial_cash']),annualized_turnover=float((ledger['traded_notional'].to_numpy()[take]/np.r_[spec['initial_cash'],nav[:-1]][take]).sum()*252/len(rr))))
                print('Backtest complete '+name,flush=True)
    pl.DataFrame(metrics).write_csv(out/'backtest-metrics.csv');pl.DataFrame(candidate_rows).write_parquet(out/'candidates.parquet');pl.concat(returns).write_parquet(out/'daily-returns.parquet')


def run(root,config,out):
    start=time.perf_counter();spec=json.loads(config.read_text(encoding='utf-8'))
    if spec['data_certified'] or spec['promotion_allowed'] or spec['final_evaluation'] or spec['end']!='2023-12-31':raise ValueError('research boundary')
    for p,h in ((root/spec['training_run']/'delivery-manifest.json',spec['training_manifest_sha256']),(root/spec['source_manifest'],spec['source_manifest_sha256']),(Path(spec['benchmark']),spec['benchmark_sha256'])):verify(p,h)
    bundle=root/spec['bundle'];manifest=json.loads((bundle/'configs/files.sha256.json').read_text(encoding='utf-8'))
    for p,h in manifest.items():verify(bundle/p,h)
    out=out.resolve()
    if out.exists() or not out.is_relative_to((root/'artifacts/etf-ranking').resolve()):raise ValueError('fresh run required')
    out.mkdir(parents=True);code=[Path(__file__),root/'src/cvar_portfolio/etf_q5_features.py',root/'src/cvar_portfolio/research_etf_backtest.py',root/'scripts/run_etf_q5_supervised.py']+list((root/'src/cvar_portfolio/etf').glob('*.py'))
    atomic_json(out/'run.json',dict(spec=spec,config_sha256=sha256(config),implementation={str(p.relative_to(root)):sha256(p) for p in code},reference_files=manifest,python=platform.python_version(),dependencies={n:importlib.metadata.version(n) for n in ('numpy','polars','lightgbm','xgboost','torch','scipy','pandas','openpyxl')}))
    receipt=json.loads((root/spec['training_run']/'delivery-manifest.json').read_text(encoding='utf-8'))
    try:
        ids,tree,mlp,keys,days,market=prepare(root,spec,out,receipt)
        scores=train_versions(root,spec,out,receipt,ids,tree,mlp,keys)
        backtest(spec,out,scores,days,market)
        for p,h in manifest.items():verify(bundle/p,h)
        verify(Path(spec['benchmark']),spec['benchmark_sha256'])
        atomic_json(out/'status.json',dict(completed=True,models=12,accounts=16,forward_score_rows=scores.height,elapsed_seconds=time.perf_counter()-start,data_certified=False,promotion_allowed=False))
    except Exception as exc:
        atomic_json(out/'status.json',dict(completed=False,error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.perf_counter()-start));raise
    atomic_json(out/'delivery-manifest.json',dict(files={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()}))
