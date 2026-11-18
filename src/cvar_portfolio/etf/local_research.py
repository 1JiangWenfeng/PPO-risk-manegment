"""Explicitly authorized local research, with no business certification.

This separate runner reuses pure factors/learners/splits. It never creates
verified evidence or feeds its models to the certified training/scoring gates.
"""
from __future__ import annotations

import csv
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import re
import time as clock
import traceback
from importlib.metadata import version as library_version
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from .artifacts import atomic_json, sha256, fingerprint
from .config import REPOSITORY_ROOT, load_protocol
from .contracts import FEATURE_NAMES, InvalidData
from .data import read_quotes
from .features import compute_features
from .models import huber_delta, load_model, predict_model
from .preprocessing import fit_processor, transform
from .ranking import mean_rank_ic
from .splits import annual_schedule, split_samples
from .universe import representative_step
from .walkforward import INPUT_NAMES, BOUNDED, KEYS, _run_model, _model_params

TZ = ZoneInfo('Asia/Shanghai')
STATUS = 'local_research_unverified'
EXCLUDE = ('债','货币','快线','快钱','日利','添益','保证金','黄金','原油','豆粕','期货',
           '能源化工','港','恒生','纳指','纳斯达克','标普','日经','德国','法国','美国','沙特',
           '东南亚','亚太','全球','海外','国际','QDII','日股','德国','道琼斯')
INCLUDE = ('沪深','上证','中证','深证','深成','创业','科创','中小','300','500','1000','2000',
           '50','100','180','380','红利','价值','成长','低波','消费','医','药','银行','证券','券商',
           '金融','军工','国防','科技','半导体','芯片','电子','计算机','通信','传媒','软件','互联网',
           '新能源','光伏','电池','汽车','电力','环保','碳','有色','煤炭','钢铁','化工','材料',
           '农业','畜牧','食品','饮料','酒','家电','家居','房地产','地产','基建','建材','机械',
           '制造','工业','运输','物流','旅游','教育','国企','央企','改革','ESG','人工智能','机器人')
ISSUERS = ('易方达','汇添富','华泰柏瑞','国泰君安','中银证券','华宝','华夏','南方','嘉实','广发',
           '国泰','博时','富国','招商','天弘','华安','平安','鹏华','银华','建信','景顺长城','工银',
           '交银','大成','中银','国联安','国投瑞银','海富通','申万菱信','中金','华泰','富安达')


def classify_name(name):
    """Observable row text heuristic only; never returns a verified identity."""
    if not isinstance(name, str) or not name.strip():
        return None, 'missing_name'
    text = name.upper().replace('退市', '').strip()
    if any(token in text for token in EXCLUDE):
        return None, 'excluded_asset_or_foreign_name'
    if not any(token in text for token in INCLUDE):
        return None, 'unknown_name'
    for issuer in ISSUERS:
        text = text.replace(issuer, '')
    text = re.sub(r'ETF|交易型开放式|指数基金|基金|[\s（）()\-]', '', text)
    return 'name_proxy:' + text, 'name_proxy_only'


def _stamp(day):
    return datetime.combine(day, time(18), TZ)


def prepare_panel(raw, calendar):
    """Causal proxy eligibility and event isolation without future name joins."""
    positions = {d: i for i, d in enumerate(calendar)}
    n = len(calendar)
    panels, audit = [], []
    for k, frame in enumerate(raw.partition_by('ts_code', maintain_order=True)):
        records = frame.sort('trade_date').to_dicts()
        prices = np.full(n, np.nan)
        amounts = np.zeros(n)
        valid = np.zeros(n, dtype=bool)
        previous = None
        for row in records:
            day = row['trade_date']; i = positions[day]
            proxy = row['close'] * row['adj_factor']
            event = bool(previous and positions[previous['trade_date']] == i-1 and
                         abs(proxy/(previous['close']*previous['adj_factor'])-1-row['pct_chg']/100) > .005)
            previous = row
            reason = 'unexplained_adjusted_return_discrepancy' if event else None
            prices[i], amounts[i], valid[i] = proxy, row['amount_cny'], not event
            row.update(total_return_close=None if event else proxy, return_valid=not event,
                       return_invalid_reason=reason, assumed_available_at=_stamp(day),
                       signal_as_of=_stamp(day), price_available_at=_stamp(day),
                       event_mapping_available_at=None, data_certified=False,
                       evidence_status=STATUS)
        valid_return = valid & np.r_[False, valid[:-1]]
        histories = np.cumsum(valid_return)
        counts20 = np.convolve(valid.astype(int), np.ones(20, dtype=int), mode='full')[:n]
        counts5 = np.convolve(valid.astype(int), np.ones(5, dtype=int), mode='full')[:n]
        sums = np.convolve(amounts*valid, np.ones(20), mode='full')[:n]
        for row in records:
            day = row['trade_date']; i = positions[day]
            index, reason = classify_name(row['name_snapshot'])
            avg = sums[i]/counts20[i] if counts20[i] else 0.
            checks = dict(identity_proxy=index is not None, history=histories[i]>=252,
                          recent20=i>=19 and counts20[i]>=18, recent5=i>=4 and counts5[i]>=4,
                          liquidity=avg>=10_000_000,
                          signal_quote=valid[i] and row['volume_lots']>0 and row['amount_cny']>0)
            audit.append(dict(trade_date=day, ts_code=row['ts_code'], index_id=index,
                              identity_reason=reason, avg_amt_20=float(avg), eligible=bool(all(checks.values())),
                              exclusion_reasons=','.join(k for k,v in checks.items() if not v),
                              event_isolated=not bool(valid[i]), data_certified=False))
        panels.extend(records)
        if k % 100 == 0:
            print(f'proxy eligibility: {k+1} codes', flush=True)
    panel = pl.DataFrame(panels, infer_schema_length=None).sort(['trade_date','ts_code'])
    universe = pl.DataFrame(audit, infer_schema_length=None).sort(['trade_date','ts_code'])
    candidates = {}
    for row in universe.filter(pl.col('eligible')).to_dicts():
        candidates.setdefault(row['trade_date'], []).append(row)
    state, selected = {}, []
    for i, day in enumerate(calendar):
        weekly = i==len(calendar)-1 or calendar[i+1].isocalendar()[:2] != day.isocalendar()[:2]
        chosen, state = representative_step(candidates.get(day,[]), state, weekly, day,
                                             calendar[i-1] if i else day-timedelta(days=1))
        selected.extend(dict(trade_date=day,ts_code=code) for code in chosen)
    keys = pl.DataFrame(selected, schema={'trade_date':pl.Date,'ts_code':pl.String})
    universe = universe.join(keys.with_columns(pl.lit(True).alias('selected')), on=['trade_date','ts_code'], how='left')
    universe = universe.with_columns(pl.col('selected').fill_null(False))
    return panel, universe


def research_labels(panel, calendar):
    """t+1 to t+6 on full market calendar; event or missing row breaks label."""
    lookup = {(r['ts_code'], r['trade_date']): r for r in panel.select('ts_code','trade_date','total_return_close','return_valid').to_dicts()}
    pos = {d:i for i,d in enumerate(calendar)}
    output = []
    for code, day in lookup:
        i = pos[day]
        if i+6 >= len(calendar):
            continue
        interval = [lookup.get((code,d)) for d in calendar[i+1:i+7]]
        valid = all(r and r['return_valid'] and r['total_return_close'] for r in interval)
        output.append(dict(ts_code=code,signal_date=day,entry_date=calendar[i+1],exit_date=calendar[i+6],
                           return_5d=interval[-1]['total_return_close']/interval[0]['total_return_close']-1 if valid else None,
                           label_valid=bool(valid), available_at=_stamp(calendar[i+6]) if valid else None,
                           evidence_status=STATUS))
    return pl.DataFrame(output, infer_schema_length=None)


def _persist(path, value):
    atomic_json(path, value)


def run(config_path, output):
    root = Path(output).resolve()
    allowed = (REPOSITORY_ROOT/'artifacts/etf-ranking').resolve()
    if root == allowed or not root.is_relative_to(allowed):
        raise InvalidData('research output must be a new run directory under artifacts/etf-ranking')
    spec = json.loads(Path(config_path).read_text(encoding='utf-8'))
    if spec['mode'] != STATUS or spec['data_certified'] is not False or not spec['authorization']:
        raise InvalidData('explicit unverified research authorization required')
    if spec['read_price_end']!='2023-12-31' or spec['fit_versions']!=[2020,2021,2022,2023] or spec['score_years']!=[2021,2022,2023]:
        raise InvalidData('research temporal scope changed')
    if spec['final_evaluation'] or spec['account_backtest'] or spec['promotion_allowed']:
        raise InvalidData('this research runner only fits and scores development data')
    base = REPOSITORY_ROOT/spec['base_protocol']; manifest = REPOSITORY_ROOT/spec['source_manifest']
    if sha256(base)!=spec['base_protocol_sha256'] or sha256(manifest)!=spec['source_manifest_sha256']:
        raise InvalidData('research inputs differ from frozen references')
    cfg = load_protocol(base,'audit')
    identity = fingerprint(dict(spec=spec,sources={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},
                                dependencies={name:library_version(name) for name in ('numpy','polars','lightgbm','scipy','psutil')}))
    root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists():
        if json.loads((root/'run.json').read_text(encoding='utf-8'))['identity']!=identity:
            raise InvalidData('research run identity changed; preserve old run and use new directory')
    else:
        _persist(root/'run.json',dict(identity=identity,kind=STATUS,data_certified=False,spec=spec,
                                     actual_started_at=datetime.now(timezone.utc).isoformat()))
    _persist(root/'status.json',dict(status='preparing',data_certified=False))
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        full_calendar = sorted({datetime.strptime(Path(r['path'].replace('\\','/')).name[:8],'%Y%m%d').date()
                                for r in csv.DictReader(f)})
    full_calendar = [d for d in full_calendar if d <= date(2026,9,30)]
    calendar = [d for d in full_calendar if d.year <= 2023]
    # Always verify current selected source bytes, even on cache reuse.
    raw = read_quotes(Path(cfg['source_root']),manifest,date(2016,1,1),date(2023,12,31))
    print(f'read local development quotes: {raw.height}',flush=True)
    prepared = root/'prepared.json'
    if prepared.exists():
        files = json.loads(prepared.read_text(encoding='utf-8'))['files']
        if any(sha256(root/name)!=digest for name,digest in files.items()):
            raise InvalidData('prepared research cache changed')
        features = pl.read_parquet(root/'features.parquet'); labels = pl.read_parquet(root/'labels.parquet')
    else:
        panel, universe = prepare_panel(raw,calendar)
        universe.write_parquet(root/'universe-proxy.parquet')
        codes = universe.filter(pl.col('selected'))['ts_code'].unique()
        active = panel.filter(pl.col('ts_code').is_in(codes.implode()))
        print(f'compute 24 factors: {universe.filter(pl.col("selected")).height} representative rows',flush=True)
        features = compute_features(active,universe,calendar,cfg['proposed']['feature_edges']['values'])
        features = features.join(panel.select(pl.col('trade_date').alias('signal_date'),'ts_code','signal_as_of','assumed_available_at','evidence_status'),on=KEYS)
        features.write_parquet(root/'features.parquet')
        labels = research_labels(active,calendar); labels.write_parquet(root/'labels.parquet')
        summary = dict(raw_rows=raw.height,raw_codes=raw['ts_code'].n_unique(),raw_dates=raw['trade_date'].n_unique(),
                       selected_rows=universe.filter(pl.col('selected')).height,selected_codes=len(codes),
                       feature_rows=features.height,event_isolated_rows=universe['event_isolated'].sum(),
                       scoreable_rows=features.filter(pl.col('valid_count')>=22).height,data_certified=False,
                       files={n:sha256(root/n) for n in ('universe-proxy.parquet','features.parquet','labels.parquet')})
        _persist(prepared,summary)
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    del raw
    limits = cfg['proposed']['resource_limits']['values']
    used = sum(json.loads(p.read_text(encoding='utf-8'))['wall_seconds'] for p in root.glob('version-*/*.resources.json'))
    results = []
    for version in annual_schedule(full_calendar):
        year = version['version_year']; stage=root/f'version-{year}'; stage.mkdir(exist_ok=True)
        raw_features = features.filter((pl.col('valid_count')>=22)&pl.col('ret_20').is_not_null()&(pl.col('signal_date')<version['cutoff']))
        mature = labels.filter((pl.col('signal_date')<version['cutoff'])&(pl.col('exit_date')<version['cutoff']))
        mature = mature.join(raw_features.select(KEYS),on=KEYS,how='semi')
        edge = cfg['proposed']['split_edges']['values']
        policy = {f'min_{k}':edge[f'minimum_{k}'] for k in ('fit_days','fit_rows','earlystop_days','earlystop_rows')}
        policy['min_group_size']=10
        splits=split_samples(mature,version,_stamp(version['cutoff']),policy)
        train_raw=raw_features.join(splits['fit'].select(KEYS),on=KEYS,how='semi').sort(KEYS)
        processor=fit_processor(train_raw,FEATURE_NAMES,BOUNDED)
        _persist(stage/'processor.json',processor)
        train=transform(train_raw,processor).join(splits['fit'].select(KEYS+['return_5d']),on=KEYS).sort(KEYS)
        valid=transform(raw_features.join(splits['earlystop'].select(KEYS),on=KEYS,how='semi').sort(KEYS),processor).join(splits['earlystop'].select(KEYS+['return_5d']),on=KEYS).sort(KEYS)
        train.write_ipc(stage/'fit.ipc'); valid.write_ipc(stage/'earlystop.ipc')
        diag=splits['diagnostics'].row(0,named=True); _persist(stage/'split.json',dict(version=version,diagnostics=diag))
        print(f'annual {year}: {diag}',flush=True)
        delta=huber_delta(train['return_5d'].to_numpy())
        models={}
        for arm in ('huber','mse','lambdarank'):
            marker=stage/f'{arm}.complete.json'
            if marker.exists():
                info=json.loads(marker.read_text(encoding='utf-8'))
                if info['identity']!=identity or any(sha256(stage/n)!=h for n,h in info['files'].items()):
                    raise InvalidData('completed research model cache changed')
            else:
                if (stage/f'{arm}.resources.json').exists():
                    raise InvalidData('previous failed attempt preserved; explicit repair required before retry')
                remaining=limits['total_seconds']-used
                if remaining<=0: raise InvalidData('total training budget exhausted')
                _persist(root/'status.json',dict(status='training',version=year,model=arm,completed_models=len(results),data_certified=False))
                print(f'train {year}/{arm}',flush=True)
                resource=_run_model(stage,arm,_model_params(cfg,False),delta,limits,remaining)
                used+=resource['wall_seconds']
                booster=load_model(stage/f'{arm}.txt')
                info=dict(identity=identity,year=year,arm=arm,data_certified=False,status=STATUS,
                          best_iteration=booster.best_iteration,fit_rows=train.height,earlystop_rows=valid.height,
                          fit_days=diag['fit_days'],earlystop_days=diag['earlystop_days'],
                          earlystop_rank_ic=booster.etf_metadata['validation_rank_ic']['standard_mean_rank_ic'],
                          wall_seconds=resource['wall_seconds'],peak_rss_bytes=resource['peak_process_tree_rss_bytes'],
                          files={n:sha256(stage/n) for n in (f'{arm}.txt',f'{arm}.txt.metadata.json','processor.json','fit.ipc','earlystop.ipc')})
                _persist(marker,info)
            models[arm]=info; results.append(info)
            print(f'completed {year}/{arm}: best iteration {info["best_iteration"]}',flush=True)
        _persist(stage/'research-registry.json',dict(kind=STATUS,data_certified=False,identity=identity,
                                                   version=version,models=models,assumptions=spec['assumptions']))
        if year<2023:
            forward=features.filter(pl.col('signal_date').is_between(version['score_start'],version['score_end'])&(pl.col('valid_count')>=22)).sort(KEYS)
            transformed=transform(forward,processor)
            outputs=[]; evaluations=[]
            for arm in models:
                prediction=predict_model(load_model(stage/f'{arm}.txt'),transformed.select(INPUT_NAMES).to_numpy())
                scores=forward.select(KEYS+['signal_as_of','assumed_available_at']).with_columns(pl.Series('raw_score',prediction),
                    pl.lit(arm).alias('model_id'),pl.lit(year).alias('model_version'),pl.lit(STATUS).alias('evidence_status'),pl.lit(False).alias('data_certified'))
                outputs.append(scores)
                diagnostic=scores.join(labels.filter(pl.col('label_valid')).select(KEYS+['return_5d']),on=KEYS)
                _,ic=mean_rank_ic(diagnostic['raw_score'].to_numpy(),diagnostic['return_5d'].to_numpy(),diagnostic['signal_date'].to_numpy())
                evaluations.append(dict(model_id=arm,score_year=year+1,rows=diagnostic.height,**ic))
            pl.concat(outputs).write_parquet(stage/'forward-scores.parquet')
            _persist(stage/'forward-diagnostics.json',dict(kind=STATUS,data_certified=False,metrics=evaluations))
    summary=dict(status='completed',kind=STATUS,data_certified=False,models=results,
                 total_fit_wall_seconds=used,final_price_rows_read=0,account_backtest=False,promotion_allowed=False)
    _persist(root/'summary.json',summary)
    _persist(root/'status.json',dict(status='completed',models=len(results),data_certified=False))
    return summary


def cli():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=REPOSITORY_ROOT/'configs/etf-local-research.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        result=run(args.config,args.output)
        print(json.dumps(dict(status=result['status'],models=len(result['models']),data_certified=False)),flush=True)
    except Exception as exc:
        root=args.output.resolve(); allowed=(REPOSITORY_ROOT/'artifacts/etf-ranking').resolve()
        if root.is_relative_to(allowed) and root!=allowed and root.exists():
            _persist(root/'failure.json',dict(status='failed',reason=str(exc),traceback=traceback.format_exc(),data_certified=False))
            _persist(root/'status.json',dict(status='failed',reason=str(exc),data_certified=False))
        raise
