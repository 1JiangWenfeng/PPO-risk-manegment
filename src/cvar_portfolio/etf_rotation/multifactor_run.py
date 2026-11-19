"""Bound, finite annual multifactor experiment; archived A remains immutable."""
from datetime import date
from decimal import Decimal
from pathlib import Path
import json
import time
import traceback
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from ..etf.artifacts import atomic_json,sha256,fingerprint,contained
from .protocol import load_protocol
from .schedule import weekly_schedule
from .allocation import build_targets
from .account import simulate_rotation
from .audit import audit_run
from .evaluation import evaluate_account
from .local_research import ROOT,MODE,decimal_targets,_typed
from .multifactor import FEATURES,build_factors,samples_and_labels,training_rows,fit_predict


def verify_source(source):
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='completed' or manifest['completed_accounts']!=6 or manifest['data_certified'] is not False:
        raise ValueError('six completed unverified source accounts required')
    for relative,digest in manifest['outputs'].items():
        if sha256(contained(source,relative))!=digest: raise ValueError('source output changed: '+relative)
    for relative,digest in manifest['identity']['implementation'].items():
        if sha256(contained(ROOT,relative))!=digest: raise ValueError('baseline implementation changed: '+relative)
    return manifest


def annual_predictions(samples,config,out):
    """Split by execution year, with fits before that year's first signal."""
    predictions=[]; fits=[]
    for year in config['prediction_years']:
        live=samples.filter(pl.col('execute_date').dt.year()==year)
        if live.is_empty(): raise ValueError('empty prediction year')
        as_of=live['signal_date'].min()
        train=training_rows(samples,as_of,date.fromisoformat(config['training_start']))
        assert train['label_exit'].max()<as_of
        train.write_parquet(out/f'train-{year}.parquet')
        factors=live.select(FEATURES).to_numpy()
        equal=(factors*np.array(config['equal_factor_directions'])).mean(axis=1)
        predictions.append(live.with_columns(pl.lit('factor_equal').alias('method'),pl.Series('prediction',equal),
                                            pl.lit(as_of).alias('fit_as_of')))
        for kind in ('ridge','lightgbm'):
            model,values=fit_predict(train,live,kind,config)
            checkpoint=out/f'{kind}-{year}.joblib'; joblib.dump(model,checkpoint)
            recovered=joblib.load(checkpoint).predict(pd.DataFrame(factors,columns=FEATURES))
            np.testing.assert_array_equal(recovered,values)
            predictions.append(live.with_columns(pl.lit(kind).alias('method'),pl.Series('prediction',values),
                                                pl.lit(as_of).alias('fit_as_of')))
            fits.append(dict(method=kind,prediction_year=year,fit_as_of=as_of,
                training_rows=train.height,training_dates=train['signal_date'].n_unique(),
                training_start=train['signal_date'].min(),training_last_signal=train['signal_date'].max(),
                last_label_exit=train['label_exit'].max(),prediction_rows=live.height,
                first_prediction_signal=live['signal_date'].min(),last_prediction_signal=live['signal_date'].max(),
                checkpoint=checkpoint.name,checkpoint_sha256=sha256(checkpoint),restored_predictions_equal=True,
                feature_importance=list(map(float,model.coef_ if kind=='ridge' else model.feature_importances_))))
    result=pl.concat(predictions).sort(['method','signal_date','group_id'])
    result.write_parquet(out/'forward-predictions.parquet')
    atomic_json(out/'fits.json',fits)
    return result,fits


def score_table(base,predictions,method):
    mapping={(r['signal_date'],r['group_id']):r['prediction'] for r in predictions.filter(pl.col('method')==method).to_dicts()}
    rows=[]
    for row in base.to_dicts():
        key=(row['date'],row['group_id']); has=key in mapping
        rows.append(dict(row,score=mapping.get(key),valid=row['valid'] and has,
                         reason='multifactor_prediction' if has else 'not_live_candidate'))
    return pl.DataFrame(rows,schema=base.schema)


def run(config_path,out):
    path=Path(config_path).resolve(); config=json.loads(path.read_text(encoding='utf-8'))
    if (config['models']!=['factor_equal','ridge','lightgbm'] or config['prediction_years']!=[2021,2022,2023]
        or config['features']!=list(FEATURES) or any(config[k] is not False for k in
            ['search','data_certified','evaluation_allowed','promotion_allowed'])):
        raise ValueError('fixed unverified first matrix required')
    source=contained(ROOT,config['source_run']); original=verify_source(source)
    protocol=load_protocol(ROOT/config['protocol'])
    if sha256(ROOT/config['protocol'])!=original['identity']['protocol_sha256']:
        raise ValueError('source protocol differs')
    out=Path(out).resolve(); parent=(ROOT/'artifacts/etf-industry-rotation').resolve()
    if not out.is_relative_to(parent) or out==parent or out.exists():
        raise ValueError('new isolated ETF output directory required')
    out.mkdir(parents=True); started=time.perf_counter()
    implementation={str(p.relative_to(ROOT)):sha256(p) for directory in ('etf_rotation','etf')
                    for p in (ROOT/'src/cvar_portfolio'/directory).glob('*.py')}
    implementation['scripts/run_etf_rotation_multifactor.py']=sha256(ROOT/'scripts/run_etf_rotation_multifactor.py')
    identity=dict(config_sha256=sha256(path),source_manifest_sha256=sha256(source/'manifest.json'),
        implementation=implementation,versions={k:importlib.metadata.version(k) for k in
            ['numpy','polars','scikit-learn','lightgbm','joblib']})
    status=dict(status='running',mode=MODE,data_certified=False,promotion_allowed=False,identity=identity,
                identity_sha256=fingerprint(identity),completed_accounts=0,completed_fits=0)
    atomic_json(out/'manifest.json',status); atomic_json(out/'config.json',config)
    def log(message):
        print(message,flush=True)
        with (out/'progress.log').open('a',encoding='utf-8') as stream:
            stream.write(f'{time.perf_counter()-started:.2f}s {message}\n')
    try:
        log('verify source hashes; reuse bound local research data, no raw/evaluation price read')
        panel=pl.read_parquet(source/'prices.parquet')
        if panel['trade_date'].max()>date(2023,12,31): raise ValueError('evaluation price forbidden')
        calendar=pl.read_parquet(source/'calendar.parquet')
        daily=calendar.filter(pl.col('trade_date')<=date(2023,12,31))
        returns=pl.read_parquet(source/'returns.parquet')
        eligible=pl.read_parquet(source/'eligible.parquet'); base=pl.read_parquet(source/'scores.parquet')
        development_schedule=pl.read_parquet(source/'schedule.parquet')
        training_schedule=weekly_schedule(calendar,date(2017,1,1),date(2023,12,29))
        log('build causal nine-factor samples and executable weekly labels')
        factors=build_factors(returns,daily); factors.write_parquet(out/'factors.parquet')
        weekly_eligible=eligible.filter(pl.col('date').is_in(training_schedule['signal_date'].implode()))
        samples=samples_and_labels(factors,weekly_eligible,base,training_schedule,panel)
        samples.write_parquet(out/'samples-with-labels.parquet')
        # Assert the labels/learning layer has not silently dropped baseline candidates.
        from .allocation import choose_proxies
        candidates=set()
        for (d,),frame in weekly_eligible.partition_by('date',as_dict=True).items():
            valid=set(base.filter((pl.col('date')==d)&pl.col('valid'))['group_id'].to_list())
            candidates.update((d,g) for g in choose_proxies(frame,d)['group_id'].to_list() if g in valid)
        assert candidates==set(zip(samples['signal_date'],samples['group_id']))
        log(f'annual fixed fits; {samples.height} candidate samples (including unlabeled)')
        predictions,fits=annual_predictions(samples,config,out); status['completed_fits']=len(fits)
        # All live years, including the year-boundary predecessor signal, must be covered.
        expected=set(development_schedule['signal_date'].to_list())
        for method in config['models']:
            assert set(predictions.filter(pl.col('method')==method)['signal_date'].to_list())==expected
        treasury=json.loads((source/'treasury.json').read_text(encoding='utf-8'))
        tables={}
        for method in config['models']:
            scores=score_table(base,predictions,method)
            target,diag=build_targets(scores,weekly_eligible.filter(pl.col('date').is_in(development_schedule['signal_date'].implode())),
                                      development_schedule,treasury['code'],'rotation')
            scores.write_parquet(out/f'scores-{method}.parquet'); target.write_parquet(out/f'targets-{method}.parquet')
            diag.write_parquet(out/f'allocation-{method}.parquet'); tables[method]=target
        traded=sorted({c for t in tables.values() for c in t['ts_code'].to_list()})
        dates=calendar['trade_date'].sort().to_list(); next_date=dict(zip(dates[:-1],dates[1:]))
        days=[d for d in dates if date(2021,1,1)<=d<=date(2023,12,31)]
        first=development_schedule['signal_date'].min(); market={}
        for r in panel.filter(pl.col('ts_code').is_in(traded)&(pl.col('trade_date')>=first)).to_dicts():
            market.setdefault(r['trade_date'],{})[r['ts_code']]=dict(price=Decimal(str(r['unit_price'])),
                observed=True,valid=True,tradable=r['tradable'],
                asset_type='equity' if r['asset_type']=='industry' else r['asset_type'],group_id=r['group_id'])
        frozen=dict(initial_cash=protocol['initial_cash'],unit_step=protocol['unit_step'],days=days,
            schedule=development_schedule.to_dicts(),market=[dict(date=d,quotes=q) for d,q in sorted(market.items())],
            next_date=[dict(date=d,next_date=n) for d,n in sorted(next_date.items())],mode=MODE,data_certified=False)
        metrics=[]; audits={}
        for method,target in tables.items():
            weights=decimal_targets(target)
            for cost in config['costs']:
                name=f'{method}__cost_{cost}'; dest=out/name;dest.mkdir();log('backtest and audit '+name)
                result=simulate_rotation(days,development_schedule,market,weights,Decimal(protocol['initial_cash']),
                    Decimal(cost),Decimal(protocol['unit_step']),next_date,arm='rotation',account_id='multifactor:'+name)
                atomic_json(dest/'account.json',result);atomic_json(dest/'audit-inputs.json',dict(frozen,cost=cost))
                if result['failure']: raise ValueError(str(result['failure']))
                calculated=evaluate_account(_typed(result['ledger']),float(protocol['initial_cash']),
                    fills=_typed(result['fills']),positions=_typed(result['positions']),diagnostics=_typed(result['diagnostics']))
                calculated.write_parquet(dest/'metrics.parquet');a=audit_run(dest)
                if a.get('metrics_audit')!='passed': raise ValueError('full persisted audit required')
                atomic_json(dest/'audit.json',a);audits[name]=a
                metrics.append(calculated.with_columns(pl.lit(name).alias('account'),pl.lit(MODE).alias('evidence_status')))
                status['completed_accounts']+=1;atomic_json(out/'manifest.json',status)
        fresh=pl.concat(metrics);fresh.write_parquet(out/'metrics.parquet');fresh.write_csv(out/'metrics.csv')
        combined=pl.concat([fresh,pl.read_parquet(source/'metrics.parquet')],how='diagonal')
        combined.write_csv(out/'comparison.csv');atomic_json(out/'audits.json',audits)
        ic=[]
        for (method,d),frame in predictions.filter(pl.col('label').is_not_null()).partition_by(['method','signal_date'],as_dict=True).items():
            if frame.height>=3 and frame['label'].n_unique()>1 and frame['prediction'].n_unique()>1:
                ic.append(dict(method=method,signal_date=d,rank_ic=float(spearmanr(frame['prediction'].to_numpy(),frame['label'].to_numpy()).statistic),n=frame.height))
        pl.DataFrame(ic).write_csv(out/'rank-ic.csv')
        summary=dict(data_certified=False,promotion_allowed=False,source_run=config['source_run'],sample_rows=samples.height,
            prediction_rows=predictions.height,account_days=len(days),completed_fits=len(fits),completed_accounts=len(audits),
            treasury=treasury,metrics=combined.filter(pl.col('period')=='all').to_dicts(),
            rank_ic=pl.DataFrame(ic).group_by('method').agg(pl.col('rank_ic').mean().alias('mean_rank_ic'),pl.len().alias('dates')).to_dicts())
        atomic_json(out/'summary.json',summary)
        from .multifactor_report import report
        report(out,source,summary)
        status.update(status='completed',elapsed_seconds=time.perf_counter()-started);log('completed fixed six-account multifactor matrix')
    except Exception as exc:
        status.update(status='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        status['outputs']={str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
        atomic_json(out/'manifest.json',status)
    return status
