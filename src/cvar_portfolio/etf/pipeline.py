"""Finite, evidence-gated ETF research stages with content-verified recovery.

Synthetic execution generates its own bounded fixture and accepts NO input paths.
Real inputs are explicit files; no stage discovers or scans original data itself.
"""
from copy import deepcopy
from datetime import date, datetime, time, timezone, timedelta
import importlib.metadata
import json
from pathlib import Path
import platform
import time as clock

import polars as pl
import psutil

from .artifacts import atomic_json, contained, fingerprint, jsonable, read_json, sha256, validate_manifest
from .config import (MODE_DECISION_GROUPS, MODES, REPOSITORY_ROOT, require_decisions,
                     research_semantics, _validate)
from .contracts import EvidenceMissing, InvalidData, ProtocolPending
from .candidates import common_pool, select_candidates
from .data import read_quotes, build_analysis_prices, select_equity_scope
from .evidence import TRAINING_REQUIREMENTS, ACCOUNT_REQUIREMENTS, validate_evidence
from .features import compute_features
from .labels import build_labels
from .splits import annual_schedule
from .universe import eligibility, representative_step
from .walkforward import fit_annual, frame_hash, score_frozen, _evidence_hash, require_registry_semantics
from .account_runner import run_accounts, save_checkpoint, load_checkpoint
from . import synthetic

STAGES = ('audit','data','features','train','candidates','backtest','report')
MODE_SWITCH = {'real_train':'real_training_enabled','real_backtest':'real_backtest_enabled',
               'final_score':'final_evaluation_enabled'}


def build_fit_tasks(schedule: list[dict], models: tuple[str,...]) -> list[dict]:
    if len({v['version_year'] for v in schedule}) != len(schedule) or len(set(models))!=len(models):
        raise InvalidData('duplicate fit identity')
    return [dict(v,model_id=model,task_id=f"{v['version_year']}/{model}") for v in schedule for model in models]


def build_accounts() -> list[dict]:
    strategies = [(model,rule,f'{model}_{rule}') for model in ('huber','mse','lambdarank') for rule in ('raw','buffered')]
    strategies += [(None,None,name) for name in ('all_pool','momentum20')]
    return [dict(account_id=f'{strategy}_{int(cost*10000)}bp',strategy=strategy,
                 model_id=model,rule=rule,cost=cost) for model,rule,strategy in strategies for cost in (.0005,.001)]


def _gate(stage, config, mode, inputs):
    _validate(config)
    if stage not in STAGES or mode not in MODES: raise InvalidData('unknown stage or mode')
    if mode=='synthetic':
        if inputs: raise InvalidData('synthetic generates its own fixtures; external inputs forbidden')
        if config.get('input_kind')!='synthetic': raise InvalidData('synthetic input identity required')
    elif mode=='audit':
        if stage!='audit': raise InvalidData('audit mode cannot execute research stages')
    else:
        require_decisions(config,MODE_DECISION_GROUPS[mode])
        if not config.get(MODE_SWITCH[mode]): raise ProtocolPending(MODE_SWITCH[mode])
        if config.get('input_kind')!='real' or config.get('mode')!=mode:
            raise InvalidData('real API mode must match approved protocol identity')
        allowed={'source_manifest','calendar','entries','timing','rules','events','account_receipt','frozen_registry'}
        if mode=='final_score': allowed={'source_manifest','calendar','entries','timing','frozen_registry'}
        if not set(inputs)<=allowed: raise InvalidData('unknown runtime input; label inputs are never accepted')
        if mode=='final_score' and (stage=='train' or any('label' in key.lower() for key in inputs)):
            raise InvalidData('final_score cannot fit or accept labels')
        if stage=='train' and mode!='real_train': raise InvalidData('training requires real_train')
        if stage in ('backtest','report') and mode!='real_backtest':
            raise InvalidData('account evaluation requires real_backtest')
    invariants = {'initial_cash':1000000,'costs':[.0005,.001],'cash_return':0.,
        'q5_fraction':.2,'buffer_fraction':.3,'rebalance_days':5,
        'candidate_rules':['raw_q5','buffered_q5'],'benchmarks':['equal_weight','momentum_20_q5']}
    if any(config['portfolio'].get(k)!=v for k,v in invariants.items()):
        raise InvalidData('portfolio differs from implemented fixed protocol')


def _root(out):
    root = Path(out).resolve(); allowed = (REPOSITORY_ROOT/'artifacts/etf-ranking').resolve()
    if root==allowed or not root.is_relative_to(allowed):
        raise InvalidData('output must be a run directory inside artifacts/etf-ranking')
    return root


def _implementation():
    names = ('artifacts','pipeline','synthetic','account_runner','config','contracts','data','evidence',
             'universe','features','preprocessing','labels','splits','models','ranking','walkforward',
             'candidates','ledger','execution','metrics','statistics')
    source = {n:sha256(Path(__file__).with_name(n+'.py')) for n in names if Path(__file__).with_name(n+'.py').exists()}
    versions = {n:importlib.metadata.version(n) for n in ('numpy','polars','lightgbm','psutil','scipy')}
    return dict(source=source, dependencies=versions, python=platform.python_version())


def _dependencies(stage, mode):
    return {'audit':(), 'data':(), 'features':('data',), 'train':('features',),
            'candidates':('features',) if mode=='final_score' else ('features','train'),
            'backtest':('data','candidates'), 'report':('backtest',)}[stage]


def _inputs_hash(paths):
    return {key:sha256(Path(value)) for key,value in sorted(paths.items())}


def _require_real_registry(registry):
    """Admit stored real provenance using metadata only, never training labels."""
    evidence=registry.get('evidence',{})
    if (evidence.get('input_kind')!='real' or evidence.get('provenance',{}).get('kind')=='generated_fixture'
            or evidence.get('stage')!='data_evidence' or evidence.get('status')!='verified'
            or evidence.get('schema_version')!=1):
        raise EvidenceMissing('real model evidence required; generated fixtures cannot enter real scoring')
    for key in ('feature_hash','label_hash','calendar_hash','entries_hash','requirements_hash',
                'manifest_sha256','required_coverage_hash'):
        value=evidence.get(key)
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise EvidenceMissing('real model evidence has incomplete content binding')
    identity=registry.get('identity',{})
    if (identity.get('evidence_hash')!=_evidence_hash(evidence)
            or not evidence.get('source_hashes') or evidence['source_hashes']!=registry.get('source_hashes')
            or any(identity.get(key)!=evidence[key] for key in ('feature_hash','label_hash','calendar_hash'))):
        raise EvidenceMissing('real model evidence does not match its registry identity')


def _require_real_dependencies(root,manifest,stack=()):
    """Reject a synthetic stage anywhere in a real dependency graph, pre-read."""
    if (manifest.get('mode') not in MODE_DECISION_GROUPS
            or manifest.get('business',{}).get('config',{}).get('input_kind')!='real'):
        raise EvidenceMissing('real stage cannot consume synthetic dependency manifests')
    for name in manifest.get('dependencies',{}):
        if name in stack: raise InvalidData('cyclic stage dependency')
        _require_real_dependencies(root,read_json(contained(root,name)),stack+(name,))
    if manifest.get('stage')=='train':
        for record in read_json(root/'train/registries.json')['registries']:
            _require_real_registry(_registry(contained(root/'train',record['path'])))


def _require_dependency_semantics(root, manifest, config, stack=()):
    """Check the entire dependency closure before artifact reads or cache return."""
    stage=manifest.get('stage')
    expected=research_semantics(config,stage)
    actual=research_semantics(manifest.get('business',{}).get('config',{}),stage)
    if actual!=expected:
        raise InvalidData(f'{stage}: incompatible research semantics')
    for name in manifest.get('dependencies',{}):
        if name in stack: raise InvalidData('cyclic stage dependency')
        _require_dependency_semantics(root,read_json(contained(root,name)),config,stack+(name,))
    if stage=='train' and config.get('input_kind')=='real':
        for record in read_json(root/'train/registries.json')['registries']:
            require_registry_semantics(_registry(contained(root/'train',record['path'])),config)
    if stage=='candidates' and manifest.get('mode')=='final_score':
        # Preserve external model admission when a later backtest/report walks
        # through a frozen-scoring manifest, including legacy cached stages.
        models=manifest.get('model_registries',{})
        if len(models)!=1: raise InvalidData('frozen dependency lacks bound model registry')
        for name,digest in models.items():
            if (manifest.get('external_files',{}).get(name)!=digest
                    or manifest.get('input_hashes',{}).get('frozen_registry')!=digest
                    or sha256(Path(name))!=digest):
                raise InvalidData('frozen dependency model registry binding changed')
            registry=_registry(Path(name))
            _require_real_registry(registry)
            require_registry_semantics(registry,config)


def _external_files(inputs, mode, config=None):
    files={str(path.resolve()):sha256(path) for path in inputs.values()}
    if mode=='final_score' and 'frozen_registry' in inputs:
        path=inputs['frozen_registry']; registry=_registry(path)
        if registry.get('version_year')!=2023 or registry.get('kind')!='final_frozen':
            raise InvalidData('only frozen 2023 inference artifacts allowed')
        _require_real_registry(registry)
        if config is None: raise InvalidData('frozen scoring requires current protocol semantics')
        require_registry_semantics(registry,config)
        # The dedicated inference set deliberately excludes fit/earlystop,
        # workers, split diagnostics and training runtime files.
        names=['processor.json']+[name for arm in ('huber','mse','lambdarank')
            for name in (arm+'.txt',arm+'.txt.metadata.json')]
        for name in names:
            file=contained(path.parent,name)
            expected=registry['files'].get(name)
            if expected is None or sha256(file)!=expected: raise InvalidData('frozen inference file mismatch')
            files[str(file.resolve())]=expected
    return files


def _read_frame(root, stage, name): return pl.read_parquet(root/stage/name)


def _calendar(root): return [date.fromisoformat(d) for d in read_json(root/'data/calendar.json')['dates']]


def _config(root, config):
    if config['input_kind']=='synthetic': return read_json(root/'data/runtime-config.json')
    return config


def _requirements(panel, kinds):
    return pl.DataFrame([dict(ts_code=r['ts_code'],date=r['trade_date'],requirement=kind,
        signal_as_of=min(r['signal_as_of'],r.get('price_available_at',r['signal_as_of'])))
        for r in panel.to_dicts() for kind in kinds])


def _data(config, inputs, work, mode):
    if mode=='synthetic':
        cfg,cal,panel,entries,provenance = synthetic.fixture(config)
        source_hashes = {'generator':fingerprint(provenance),'generated_panel':frame_hash(panel),
                         'generated_evidence':frame_hash(entries)}
        atomic_json(work/'runtime-config.json',cfg)
    else:
        needed={'source_manifest','calendar','entries','timing'}
        if not needed<=set(inputs): raise EvidenceMissing('data needs source_manifest/calendar/entries/timing')
        calendar_doc = read_json(inputs['calendar'])
        cal=[date.fromisoformat(d) for d in calendar_doc['dates']]
        if not cal or cal!=sorted(set(cal)) or cal[-1]>date(2026,9,30): raise InvalidData('invalid market calendar')
        entries=pl.read_parquet(inputs['entries'])
        # Final observations are read only through explicit final_score admission.
        read_end=cal[-1] if mode=='final_score' else min(cal[-1],date(2023,12,31))
        panel=read_quotes(Path(config['source_root']),inputs['source_manifest'],cal[0],read_end)
        timing=pl.read_parquet(inputs['timing'])
        if set(timing.columns)!={'trade_date','ts_code','quote_available_at','signal_as_of'}:
            raise InvalidData('timing input must contain only keys and availability timestamps')
        if timing.select(pl.struct(['trade_date','ts_code']).is_duplicated().any()).item():
            raise InvalidData('duplicate quote timing')
        panel=panel.join(timing,on=['trade_date','ts_code'],how='left',validate='1:1')
        panel,scope=select_equity_scope(panel,entries)
        scope.write_parquet(work/'scope-audit.parquet')
        if not panel.height:
            raise EvidenceMissing('no certified historical mainland equity identities; see scope-audit.parquet')
        provenance={'kind':'real','source_hashes':_inputs_hash(inputs)}
        source_hashes=_inputs_hash(inputs)
        cfg=config
    analysis=build_analysis_prices(panel,entries)
    requirements=_requirements(analysis,TRAINING_REQUIREMENTS)
    checked=validate_evidence(entries,requirements)
    checked.write_parquet(work/'evidence-checks.parquet')
    if checked.filter(pl.col('status')!='verified').height: raise EvidenceMissing('training data evidence is incomplete')
    universe=eligibility(analysis,cal,entries,provenance.get('universe_overrides',{}))
    state={}; selected=[]; pos={d:i for i,d in enumerate(cal)}
    first_day,last_day=analysis['trade_date'].min(),analysis['trade_date'].max()
    for day in (d for d in cal if first_day<=d<=last_day):
        i=pos[day]
        rows=universe.filter((pl.col('trade_date')==day)&pl.col('eligible')).to_dicts()
        weekly=i==len(cal)-1 or cal[i+1].isocalendar()[:2]!=day.isocalendar()[:2]
        chosen,state=representative_step(rows,state,weekly,day,cal[i-1] if i else day-timedelta(days=1))
        selected.extend(dict(r,selected=r['ts_code'] in chosen) for r in universe.filter(pl.col('trade_date')==day).to_dicts())
    analysis.write_parquet(work/'panel.parquet')
    pl.DataFrame(selected,infer_schema_length=None).write_parquet(work/'universe.parquet')
    entries.write_parquet(work/'entries.parquet'); requirements.write_parquet(work/'requirements.parquet')
    atomic_json(work/'calendar.json',{'dates':cal})
    atomic_json(work/'provenance.json',dict(provenance,source_hashes=source_hashes))
    atomic_json(work/'representatives.json',state)


def _features(root,config,work,mode):
    panel=_read_frame(root,'data','panel.parquet'); universe=_read_frame(root,'data','universe.parquet')
    cal=_calendar(root); cfg=_config(root,config)
    features=compute_features(panel,universe,cal,cfg['proposed']['feature_edges']['values'])
    features=features.join(panel.select(pl.col('trade_date').alias('signal_date'),'ts_code','signal_as_of'),
                           on=['signal_date','ts_code'],how='left',validate='1:1')
    features.write_parquet(work/'features.parquet')
    common_pool(features,universe).write_parquet(work/'coverage.parquet')
    if mode!='final_score':
        build_labels(panel,cal,_read_frame(root,'data','entries.parquet')).write_parquet(work/'labels.parquet')


def _fit_versions(root,config,work,mode,budget):
    cfg=_config(root,config); cal=_calendar(root)
    provenance=read_json(root/'data/provenance.json')
    versions=annual_schedule(cal)
    tasks=build_fit_tasks(versions,tuple(cfg['models']['model_ids']))
    atomic_json(work/'fit-tasks.json',{'tasks':tasks,'bounded_versions':provenance.get('versions')})
    features=_read_frame(root,'features','coverage.parquet').filter(pl.col('in_u'))
    # Preserve the original full raw feature schema, not joined audit columns.
    keys=features.select('signal_date','ts_code')
    features=_read_frame(root,'features','features.parquet').join(keys,on=['signal_date','ts_code'],how='semi')
    labels=_read_frame(root,'features','labels.parquet')
    entries=_read_frame(root,'data','entries.parquet'); requirements=_read_frame(root,'data','requirements.parquet')
    start=clock.monotonic(); registries=[]; excluded=[]
    for version in versions:
        if mode=='synthetic' and version['version_year'] not in provenance['versions']: continue
        cutoff=version['cutoff']
        historic=features.filter(pl.col('signal_date')<cutoff)
        mature=labels.filter((pl.col('signal_date')<cutoff)&(pl.col('exit_date')<cutoff))
        excluded.append(dict(version_year=version['version_year'],future_features=features.height-historic.height,
                             immature_or_future_labels=labels.height-mature.height))
        evidence=dict(input_kind=cfg['input_kind'],source_hashes=provenance['source_hashes'],
            market_calendar=cal,calendar_hash=fingerprint([d.isoformat() for d in cal]),
            remaining_total_seconds=max(0,budget-(clock.monotonic()-start)))
        if mode=='synthetic': evidence['provenance']=provenance
        else:
            receipt=dict(schema_version=1,stage='data_evidence',status='verified',
                source_hashes=evidence['source_hashes'],feature_hash=frame_hash(historic),label_hash=frame_hash(mature),
                calendar_hash=evidence['calendar_hash'],entries_hash=frame_hash(entries),requirements_hash=frame_hash(requirements))
            receipt_path=root/'training-evidence'/f"receipt-{version['version_year']}.json"
            atomic_json(receipt_path,receipt)
            evidence.update(entries=entries,requirements=requirements,
                receipt=dict(receipt,manifest_path=str(receipt_path.resolve()),manifest_sha256=sha256(receipt_path)))
        registry=fit_annual(version,historic,mature,cfg,evidence,work)
        registries.append(dict(version_year=version['version_year'],path=f"version-{version['version_year']}/registry.json"))
    atomic_json(work/'registries.json',{'registries':registries})
    atomic_json(work/'exclusions.json',{'exclusions':excluded})


def _registry(path):
    registry=read_json(path); registry['artifact_root']=str(path.parent.resolve())
    return registry


def _candidate_hook(index):
    """Fault injection only after durable candidate checkpoint."""


def _candidates(root,config,inputs,work,mode,identity):
    cfg=_config(root,config); cal=_calendar(root); provenance=read_json(root/'data/provenance.json')
    features=_read_frame(root,'features','features.parquet'); coverage=_read_frame(root,'features','coverage.parquet')
    if mode=='final_score':
        if 'frozen_registry' not in inputs: raise EvidenceMissing('final_score needs frozen_registry')
        registries=[_registry(Path(inputs['frozen_registry']))]
        if registries[0]['version_year']!=2023 or registries[0]['kind']!='final_frozen':
            raise InvalidData('final_score requires frozen 2023 registry')
    else:
        registries=[_registry(root/'train'/r['path']) for r in read_json(root/'train/registries.json')['registries']]
        if mode!='synthetic': registries=[r for r in registries if r['kind']=='development']
    if mode!='synthetic':
        for registry in registries:
            _require_real_registry(registry)
            require_registry_semantics(registry,config)
    periods={'development':[d.isoformat() for d in cal if date(2021,1,1)<=d<date(2024,1,1)],
             'final':[d.isoformat() for d in cal if date(2024,1,1)<=d<=date(2026,9,30)]}
    if mode=='synthetic': periods={'development':provenance['evaluation_dates']}
    if mode=='final_score': periods={'final':periods['final']}
    elif mode!='synthetic': periods={'development':periods['development']}
    score_frames=[]
    for registry in registries:
        start=date.fromisoformat(str(registry['score_start'])); end=date.fromisoformat(str(registry['score_end']))
        data=features.filter(pl.col('signal_date').is_between(start,end))
        if data.height:
            scores=score_frozen(registry,data,work/f"scores-{registry['version_year']}")
            score_frames.append(scores)
    if not score_frames: raise InvalidData('no scoreable input')
    scores=pl.concat(score_frames).sort(['signal_date','model_id','ts_code'])
    scores=scores.with_columns(pl.lit(1).alias('schema_version'),pl.lit(identity).alias('run_id'),
                              pl.lit('ETF').alias('asset_class'),pl.lit('CN_A_equity').alias('exposure_group'))
    scores.write_parquet(work/'scores.parquet')
    checkpoint=work/'checkpoint.json'
    state=load_checkpoint(checkpoint) if checkpoint.exists() else dict(identity=identity,done=[],buffers={},rows=[])
    if state['identity']!=identity: raise InvalidData('candidate checkpoint identity mismatch')
    minimum=cfg['proposed']['pool_rules']['values']['minimum_pool']
    for period,days in periods.items():
        for i,stamp in enumerate(days):
            key=period+'/'+stamp
            if key in state['done']: continue
            day=date.fromisoformat(stamp)
            pool=coverage.filter((pl.col('signal_date')==day)&pl.col('in_c'))
            codes=sorted(pool['ts_code'].to_list())
            for model in ('huber','mse','lambdarank','momentum20','all_pool'):
                observed=dict(zip(pool['ts_code'].to_list(),pool['ret_20'].to_list())) if model=='momentum20' else dict(
                    scores.filter((pl.col('signal_date')==day)&(pl.col('model_id')==model)).select('ts_code','raw_score').iter_rows())
                for rule in (('raw','buffered') if model in ('huber','mse','lambdarank') else ('raw',)):
                    strategy=f'{model}_{rule}' if model in ('huber','mse','lambdarank') else model
                    state_key=period+'/'+strategy
                    previous=state['buffers'].get(state_key,dict(selected=[],age=0,last_valid=None))
                    matching=[r for r in registries if date.fromisoformat(str(r['score_start']))<=day<=date.fromisoformat(str(r['score_end']))]
                    model_info={}
                    if model in ('huber','mse','lambdarank'):
                        if len(matching)!=1: raise InvalidData('missing or overlapping daily model version')
                        registry=matching[0]
                        model_info=dict(model_version=registry['version_year'],model_hash=registry['models'][model]['hash'],
                            processor_hash=registry['processor_hash'],training_cutoff=registry['cutoff'])
                    if model=='all_pool':
                        result=dict(selected=codes if len(codes)>=minimum else [],valid=len(codes)>=minimum,
                                    reason='ok' if len(codes)>=minimum else 'insufficient_pool',state_updated=len(codes)>=minimum)
                    else:
                        result=select_candidates([(code,observed.get(code)) for code in codes],tuple(previous['selected']),rule,minimum)
                    updated=dict(selected=list(result['selected']),age=0,last_valid=stamp,**model_info) if result['state_updated'] else dict(previous,age=previous['age']+1)
                    state['buffers'][state_key]=updated
                    state['rows'].append(jsonable(dict(period=period,signal_date=stamp,strategy=strategy,
                        rebalance=i%cfg['portfolio']['rebalance_days']==0,model_id=model,
                        previous_snapshot=previous,retained_snapshot=updated,**model_info,**result)))
            state['done'].append(key); save_checkpoint(checkpoint,state); _candidate_hook(len(state['done']))
    atomic_json(work/'candidates.json',{'rows':state['rows']})
    atomic_json(work/'periods.json',{'periods':periods,'market_calendar':cal})


def _account_inputs(root,inputs,mode,periods):
    panel=_read_frame(root,'data','panel.parquet')
    if mode=='synthetic':
        rules=[]; cal=_calendar(root); codes=sorted(panel['ts_code'].unique().to_list())
        for dates in periods.values():
            for stamp in dates:
                day=date.fromisoformat(stamp); next_day=cal[cal.index(day)+1]
                for code in codes:
                    for phase,hour in (('signal',18),('execution',15)):
                        rules.append(dict(date=stamp,phase=phase,ts_code=code,can_buy=True,can_sell=True,
                            buy_lot='1',odd_lot_rule='sell_all',settlement_date=next_day.isoformat(),
                            known_at='2015-01-01T00:00:00+08:00',
                            **{('signal_as_of' if phase=='signal' else 'execution_as_of'):datetime.combine(day,time(hour),synthetic.TZ).isoformat()}))
        return panel,rules,[]
    if not {'rules','events','account_receipt'}<=set(inputs):
        raise EvidenceMissing('account requires rules/events/account_receipt input files')
    rules=read_json(inputs['rules'])['rules']; events=read_json(inputs['events'])['events']
    entries=_read_frame(root,'data','entries.parquet')
    requests=[]
    # Every observed quote/code on every evaluated date needs BOTH actual action cutoffs.
    required={(stamp,code,phase) for dates in periods.values() for stamp in dates
              for code in panel.filter(pl.col('trade_date')==date.fromisoformat(stamp))['ts_code'].to_list()
              for phase in ('signal','execution')}
    lookup={(r['date'],r['ts_code'],r['phase']):r for r in rules}
    if len(lookup)!=len(rules) or not required<=set(lookup): raise EvidenceMissing('incomplete per-action rule coverage')
    for key in sorted(required):
        r=lookup[key]; field='signal_as_of' if r['phase']=='signal' else 'execution_as_of'
        if field not in r: raise EvidenceMissing('missing exact action timestamp')
        requests.extend(dict(ts_code=r['ts_code'],date=date.fromisoformat(r['date']),requirement=k,
            signal_as_of=datetime.fromisoformat(r[field])) for k in ACCOUNT_REQUIREMENTS)
    checked=validate_evidence(entries,pl.DataFrame(requests))
    if checked.filter(pl.col('status')!='verified').height: raise EvidenceMissing('account business evidence incomplete')
    receipt=read_json(inputs['account_receipt'])
    expected=dict(schema_version=1,stage='account_evidence',status='verified',
        rules_hash=sha256(inputs['rules']),events_hash=sha256(inputs['events']),
        entries_hash=frame_hash(entries),requirements_hash=frame_hash(pl.DataFrame(requests)),
        panel_hash=frame_hash(panel),calendar_hash=fingerprint([d.isoformat() for d in _calendar(root)]),
        source_hashes=read_json(root/'data/provenance.json')['source_hashes'],
        periods=periods)
    if any(receipt.get(k)!=v for k,v in expected.items()):
        raise EvidenceMissing('account evidence receipt is not bound to actual observations/rules/events')
    if not isinstance(receipt.get('source_ref'),str) or not receipt['source_ref'].strip():
        raise EvidenceMissing('account receipt needs attributable source_ref')
    return panel,rules,events


def _backtest(root,config,inputs,work,mode,identity):
    periods=read_json(root/'candidates/periods.json')['periods']
    if mode!='synthetic' and 'final' in periods:
        require_decisions(config,MODE_DECISION_GROUPS['final_score'])
        if not config.get('final_evaluation_enabled'): raise ProtocolPending('final_evaluation_enabled')
    panel,rules,events=_account_inputs(root,inputs,mode,periods)
    accounts=build_accounts()
    atomic_json(work/'account-contract.json',dict(input_kind=config['input_kind'],rules=rules,events=events))
    run_accounts(panel,read_json(root/'candidates/candidates.json')['rows'],accounts,periods,rules,events,work,mode+':'+identity)
    atomic_json(work/'report-inputs.json',dict(schema_version=1,input_kind=config['input_kind'],nonblind=True,
        technical_smoke=mode=='synthetic',periods=periods,market_calendar=_calendar(root),expected_accounts=[
            dict(a,account_id=period+'/'+a['account_id'],period=period) for period in periods for a in accounts],
        accounts='backtest/accounts.parquet',events='backtest/daily-events.json',checkpoint='backtest/checkpoint.json',
        coverage='features/coverage.parquet',scores='candidates/scores.parquet',candidates='candidates/candidates.json',
        panel='data/panel.parquet',failed_branches=[],initial_nav=1_000_000,
        scope=read_json(root/'data/provenance.json').get('scope','annual finite protocol')))


def run_stage(stage: str, config: dict, input_paths: dict[str,Path], out: Path, mode: str) -> dict:
    """Run one stage; synthetic prerequisites are generated automatically.

    Existing completed stages are restored only after recursive verification.
    Real prerequisites must already exist, never silently trigger fits. All
    failures preserve .work-STAGE and attempt records. No automatic retry loop.
    """
    _gate(stage,config,mode,input_paths)
    root=_root(out); root.mkdir(parents=True,exist_ok=True)
    inputs={key:Path(value) for key,value in input_paths.items()}
    dependencies={}
    for dependency in _dependencies(stage,mode):
        path=root/f'{dependency}.manifest.json'
        if mode=='synthetic' and (not path.exists() or read_json(path).get('status')!='completed'):
            run_stage(dependency,config,{},root,mode)
        if not path.exists(): raise EvidenceMissing(f'missing prerequisite {dependency}')
        dependency_manifest=read_json(path)
        if mode not in ('synthetic','audit'): _require_real_dependencies(root,dependency_manifest)
        _require_dependency_semantics(root,dependency_manifest,config)
        if mode=='final_score' and dependency_manifest['mode']!='final_score':
            raise InvalidData('final_score requires a separate label-free feature/data run')
        validate_manifest(root,dependency_manifest); dependencies[path.name]=sha256(path)
    if mode not in ('synthetic','audit') and stage not in ('data','audit'):
        if read_json(root/'data/provenance.json').get('kind')!='real':
            raise EvidenceMissing('real stage cannot consume generated synthetic lineage')
    input_hashes=_inputs_hash(inputs)
    # Admission must run even when a completed stage is restored from cache.
    external_files=_external_files(inputs,mode,config)
    implementation=_implementation()
    if stage=='report':
        implementation['source'].update({name:sha256(Path(__file__).with_name(name+'.py'))
            for name in ('report','export') if Path(__file__).with_name(name+'.py').exists()})
        implementation['dependencies']['matplotlib']=importlib.metadata.version('matplotlib')
    business=dict(stage=stage,mode=mode,config=config,input_hashes=input_hashes,
                  dependencies={name:read_json(root/name)['identity'] for name in dependencies},implementation=implementation)
    identity=fingerprint(business); manifest_path=root/f'{stage}.manifest.json'
    old=read_json(manifest_path) if manifest_path.exists() else None
    if old:
        if old['identity']!=identity: raise InvalidData('stage identity changed; use a distinct run directory')
        if old['status']=='completed': validate_manifest(root,old); return old
    work=root/f'.work-{stage}'; work.mkdir(exist_ok=True)
    attempts=[] if old is None else old['attempts']
    budget_path=root/'resource-budget.json'
    budget=load_checkpoint(budget_path) if budget_path.exists() else dict(consumed_seconds=0.,attempts=[])
    if stage=='train' and old and not budget_path.exists(): raise InvalidData('training budget record missing')
    if stage=='train' and old and old['status']=='running':
        # Process death may bypass finally; conservatively charge elapsed wall time.
        lost=max(0.,(datetime.now(timezone.utc)-datetime.fromisoformat(old['started_at'])).total_seconds())
        if old['attempt_id'] not in [a['attempt_id'] for a in budget['attempts']]:
            budget['consumed_seconds']+=lost
            budget['attempts'].append(dict(attempt_id=old['attempt_id'],seconds=lost,status='interrupted'))
            save_checkpoint(budget_path,budget)
        recorded=next(a for a in budget['attempts'] if a['attempt_id']==old['attempt_id'])
        attempts=attempts+[dict(recorded)]
    elif old and old['status']=='running':
        attempts=attempts+[dict(attempt_id=old['attempt_id'],status='interrupted',
            seconds=max(0.,(datetime.now(timezone.utc)-datetime.fromisoformat(old['started_at'])).total_seconds()))]
    # A crash after directory rename but before the final manifest write is
    # recovered only from the already-persisted complete output hash inventory.
    if old and old.get('outputs') and (root/stage).exists():
        recovered=dict(old,status='completed',attempts=attempts)
        validate_manifest(root,recovered)
        atomic_json(manifest_path,recovered)
        return recovered
    if stage=='train': save_checkpoint(budget_path,budget)
    attempt_id=f'{stage}/{len(attempts)+1}'
    manifest=dict(schema_version=1,stage=stage,mode=mode,status='running',identity=identity,
        business=business,input_hashes=input_hashes,dependencies=dependencies,outputs={},attempts=attempts,
        attempt_id=attempt_id,started_at=datetime.now(timezone.utc).isoformat(),errors=[],resources={})
    manifest['external_files']=external_files
    if stage=='candidates' and mode=='final_score' and 'frozen_registry' in inputs:
        manifest['model_registries']={str(inputs['frozen_registry'].resolve()):input_hashes['frozen_registry']}
    atomic_json(manifest_path,manifest); start=clock.monotonic()
    try:
        if stage=='audit':
            atomic_json(work/'diagnostics.json',dict(pending_decisions=config.get('pending_decisions',[]),
                missing_inputs=sorted({'source_manifest','calendar','entries','timing','rules','events'}-set(inputs)),
                input_hashes=input_hashes,certified=False,fit_tasks=12,branches_per_period=16))
        elif stage=='data': _data(config,inputs,work,mode)
        elif stage=='features': _features(root,config,work,mode)
        elif stage=='train':
            remaining=max(0.,config['proposed']['resource_limits']['values']['total_seconds']-budget['consumed_seconds'])
            _fit_versions(root,config,work,mode,remaining)
        elif stage=='candidates': _candidates(root,config,inputs,work,mode,identity)
        elif stage=='backtest': _backtest(root,config,inputs,work,mode,identity)
        elif stage=='report':
            from .report import build_report
            upstream=read_json(root/'backtest.manifest.json')
            validate_manifest(root,upstream)
            build_report(root,dict(upstream,runtime={'output_root':str(work.resolve()),
                'report_inputs':'backtest/report-inputs.json','protocol':config}))
        if stage=='data' and mode!='synthetic':
            source_rows=pl.read_parquet(work/'panel.parquet').select('source_path','source_sha256').unique()
            manifest['external_files'].update({str(contained(Path(config['source_root']),r['source_path'])):r['source_sha256']
                for r in source_rows.to_dicts()})
        if _inputs_hash(inputs)!=input_hashes: raise InvalidData('input changed during stage')
        target=root/stage
        if target.exists(): raise InvalidData('unpublished stage directory already exists')
        if stage=='train':
            # T08 explicitly excludes artifact_root from registry_hash, so the
            # published registry can be loaded directly after atomic relocation.
            for registry_path in work.glob('version-*/registry.json'):
                registry=read_json(registry_path)
                registry['artifact_root']=str((target/registry_path.parent.name).resolve())
                atomic_json(registry_path,registry)
        files=[p for p in work.rglob('*') if p.is_file() and not any(part.startswith('.pending-') for part in p.parts)]
        if not files: raise InvalidData('stage produced no materialized output')
        outputs={str(Path(stage)/p.relative_to(work)).replace('\\','/'):sha256(p) for p in files}
        if stage=='train' and (root/'training-evidence').exists():
            outputs.update({p.relative_to(root).as_posix():sha256(p) for p in (root/'training-evidence').glob('receipt-*.json')})
        manifest['outputs']=outputs
        atomic_json(manifest_path,manifest)
        work.rename(target)
        manifest.update(status='completed',outputs=outputs)
        validate_manifest(root,manifest)
    except BaseException as exc:
        manifest.update(status='blocked' if isinstance(exc,(ProtocolPending,EvidenceMissing,ModuleNotFoundError)) else 'failed',errors=[repr(exc)])
        raise
    finally:
        elapsed=clock.monotonic()-start
        manifest['elapsed_seconds']=elapsed
        manifest['attempts']=attempts+[dict(attempt_id=attempt_id,status=manifest['status'],seconds=elapsed,
                                          errors=manifest['errors'])]
        if stage=='train':
            budget['consumed_seconds']+=elapsed
            budget['attempts'].append(dict(attempt_id=attempt_id,status=manifest['status'],seconds=elapsed))
            save_checkpoint(budget_path,budget)
        manifest['resources']={'consumed_fit_wall_seconds':budget['consumed_seconds'],
                               'parent_rss_bytes_at_end':psutil.Process().memory_info().rss}
        if manifest['status']!='completed':
            scene=root/'failures'/attempt_id.replace('/','-')
            atomic_json(scene/'manifest.json',manifest)
            if (work/'checkpoint.json').exists():
                atomic_json(scene/'checkpoint.json',read_json(work/'checkpoint.json'))
        atomic_json(manifest_path,manifest)
    return manifest
