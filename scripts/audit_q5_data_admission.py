"""只读Q5真实接入审计：证券轴、数值质量、前向记录与证据缺口。"""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from q5_execution.admission import SecurityAxis, forward_rejections, require_admission


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def scan_stocks(path,out,snapshot_date):
    pf=pq.ParquetFile(path)
    fields=['open','high','low','close','vwap','pct_chg','volume','amt','turn']
    counts={name:Counter() for name in fields}
    registry={};date_counts=Counter();invalid_ids=set();bad_dates=0
    duplicates=descending=ohlc=0;previous_key=None;snapshot=[];price_mismatch=0;compared=0;examples=[]
    last_closes={}
    for group in range(pf.num_row_groups):
        df=pf.read_row_group(group,columns=['ts_code','trade_date',*fields]).to_pandas()
        ids=df.ts_code.astype(str);dates=df.trade_date.astype(str)
        invalid_ids.update(ids[~ids.str.fullmatch(r'\d{6}\.(?:SH|SZ|BJ)')].unique())
        bad_dates+=int(pd.to_datetime(dates,format='%Y%m%d',errors='coerce').isna().sum())
        keys=(ids+'|'+dates).to_numpy()
        descending+=int(np.sum(keys[1:]<keys[:-1]))
        duplicates+=int(df.duplicated(['ts_code','trade_date']).sum())
        if previous_key is not None:
            descending+=int(keys[0]<previous_key);duplicates+=int(keys[0]==previous_key)
        previous_key=keys[-1]
        date_counts.update(dates)
        for field in fields:
            v=df[field].to_numpy(dtype=float)
            counts[field].update(rows=len(v),nonfinite=int((~np.isfinite(v)).sum()),
                zero=int((v==0).sum()),negative=int((v<0).sum()))
        v=df[['open','high','low','close']].to_numpy()
        valid=np.isfinite(v).all(axis=1)&(v>0).all(axis=1)
        bad=valid&((v[:,1]<np.maximum(v[:,0],v[:,3])-1e-8)|(v[:,2]>np.minimum(v[:,0],v[:,3])+1e-8)|(v[:,1]<v[:,2]))
        ohlc+=int(bad.sum())
        for code,g in df.groupby('ts_code',sort=False):
            first,last=str(g.trade_date.min()),str(g.trade_date.max())
            item=registry.setdefault(code,dict(ts_code=code,exchange=code.rsplit('.',1)[-1],rows=0,
                first_observed=first,last_observed=last,identity_source='source_code_only',
                legal_name_verified=False,listing_date_verified=False))
            item['rows']+=len(g);item['first_observed']=min(first,item['first_observed']);item['last_observed']=max(last,item['last_observed'])
            close=g.close.to_numpy(float);pct=g.pct_chg.to_numpy(float)/100.
            prev=np.r_[last_closes.get(code,np.nan),close[:-1]]
            usable=np.isfinite(close)&np.isfinite(prev)&np.isfinite(pct)&(close>0)&(prev>0)
            implied=np.divide(close,prev,out=np.full_like(close,np.nan),where=usable)-1
            mismatch=usable&(np.abs(implied-pct)>.005)
            compared+=int(usable.sum());price_mismatch+=int(mismatch.sum())
            for j in np.flatnonzero(mismatch)[:max(0,20-len(examples))]:
                examples.append(dict(code=code,date=str(g.trade_date.iloc[j]),close_return=float(implied[j]),pct_return=float(pct[j])))
            last_closes[code]=close[-1]
        selected=df.loc[dates==str(snapshot_date)]
        if not selected.empty:snapshot.append(selected)
        if group%10==0:dump(out/'progress.json',dict(stage='stock_scan',row_group=group,total_groups=pf.num_row_groups))
    # 只有全表按键非递减时，组内/边界重复检查才能证明全局唯一。
    identity_pass=not (invalid_ids or bad_dates or duplicates or descending)
    registry_frame=pd.DataFrame(list(registry.values())).sort_values('ts_code')
    registry_frame.to_csv(out/'security_registry.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(sorted(date_counts.items()),columns=['observed_date','row_count']).to_csv(out/'observed_calendar.csv',index=False)
    joined=pd.concat(snapshot,ignore_index=True).sort_values('ts_code')
    axis=SecurityAxis(tuple(joined.ts_code))
    perm=np.random.default_rng(43).permutation(len(joined))
    for field in fields:
        aligned=axis.align(joined[field].to_numpy()[perm],joined.ts_code.to_numpy()[perm])
        np.testing.assert_array_equal(aligned,joined[field].to_numpy())
    aligned_risk=axis.align(joined.pct_chg.to_numpy()[None,perm]/100.,joined.ts_code.to_numpy()[perm],dimension=1)
    np.testing.assert_array_equal(aligned_risk,joined.pct_chg.to_numpy()[None,:]/100.)
    alignment=dict(date=snapshot_date,assets=len(axis.ids),fields=fields,risk_columns_checked=True,
        axis_sha=axis.fingerprint,permutation_seed=43,passed=True,
        meaning='identity roundtrip only; no holdings,orders or calibrated strategy created')
    dump(out/'alignment.json',alignment)
    result=dict(rows=pf.metadata.num_rows,columns=pf.schema_arrow.names,row_groups=pf.num_row_groups,
        securities=len(registry),observed_dates=len(date_counts),first_date=min(date_counts),last_date=max(date_counts),
        identity_structure='passed' if identity_pass else 'blocked',duplicate_keys=duplicates,
        descending_keys=descending,invalid_ids=sorted(invalid_ids),invalid_dates=bad_dates,
        fields={k:dict(v) for k,v in counts.items()},positive_ohlc_order_violations=ohlc,
        adjacent_source_close_comparisons=compared,pct_vs_adjacent_close_over_50bps=price_mismatch,
        mismatch_examples=examples,exchange_counts={k:int(v) for k,v in registry_frame.exchange.value_counts().items()},
        limitation='observed dates are not official calendar; adjacent rows may cross missing sessions; no adjustment/unit inference')
    dump(out/'stock_audit.json',result)
    return result,alignment


def audit_forward(cfg,bundle,out,contract_sha):
    provenance=json.loads((bundle/'configs/training_provenance.json').read_text(encoding='utf-8'))
    models={p.name:digest(p) for p in sorted((bundle/'models').iterdir()) if p.is_file()}
    rows=pd.read_csv(ROOT/cfg['frozen_run']/'risk_weekly.csv')
    rejected=[]
    for i,r in rows.iterrows():
        # 不把last_maturity伪造成fit时间；旧target_cvar也不是新费用后预测。
        record=dict(record_id=f'frozen-test-{i:03d}',strategy_id=cfg['strategy_id'],purpose='final_test',
            decision_date=int(r.signal_date),execution_date=int(r.execution_date),actual_cvar=float(r.executed_cvar))
        reasons=forward_rejections(record,asof=cfg['asof'],expected_strategy=cfg['strategy_id'],
            contract_sha=contract_sha,protected_intervals=cfg['protected_intervals'])
        rejected.append(dict(**record,calibration_eligible=False,reasons=reasons))
    dump(out/'rejected_forward_records.json',rejected)
    # 有效登记单独留空，不能将拒绝记录改名为可校准数据。
    dump(out/'admitted_forward_records.json',[])
    result=dict(candidate_records=len(rows),eligible_records=0,required_minimum=52,
        rejection_counts=dict(Counter(reason for row in rejected for reason in row['reasons'])),
        first_execution=int(rows.execution_date.min()),last_execution=int(rows.execution_date.max()),
        registered_models=models,provided_training_provenance=provenance,
        training_scripts_in_bundle=[str(p.relative_to(bundle)) for p in bundle.rglob('*.py') if 'train' in p.stem],
        status='blocked',reason='Only frozen Q5 models and exposed test executions; no admitted development execution records')
    dump(out/'forward_audit.json',result)
    return result


def main():
    base=ROOT/'artifacts/q5-admission'
    out=base/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    try:
        cfg=json.loads((ROOT/'configs/q5-data-admission.json').read_text(encoding='utf-8'))
        if cfg['real_data_enabled'] or cfg['business_evidence'] is not None:
            raise ValueError('This entry audits available evidence only, cannot self-certify new business claims')
        bundle=ROOT/cfg['bundle'];treasury=bundle/'treasury_levels.csv'
        files=[Path(cfg[k]) for k in ('stocks','source_note','benchmark')]+[treasury,ROOT/'configs/main.yaml',
            ROOT/'configs/q5-execution-repair.json',bundle/'configs/training_provenance.json',
            ROOT/cfg['frozen_run']/'risk_weekly.csv']
        registered=json.loads((bundle/'configs/files.sha256.json').read_text(encoding='utf-8'))
        for name,sha in registered.items():
            assert digest(bundle/name)==sha,name
        before={str(p):digest(p) for p in files}
        contract_sha=digest(ROOT/'src/q5_execution/engine.py')
        source_files=[Path(__file__),ROOT/'src/q5_execution/admission.py',ROOT/'configs/q5-data-admission.json']
        dump(out/'protocol.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),config=cfg,
            protected_hashes=before,engine_sha=contract_sha,source_hashes={str(p.relative_to(ROOT)):digest(p) for p in source_files},
            mode='read_only_admission_audit_no_calibration_or_strategy_evaluation'))
        inventory=[]
        for folder in [Path(cfg['stocks']).parent,ROOT.parent/'复现',bundle/'models']:
            for p in folder.iterdir():
                if p.is_file():inventory.append(dict(path=str(p),bytes=p.stat().st_size))
        dump(out/'local_inventory.json',inventory)
        stock,alignment=scan_stocks(Path(cfg['stocks']),out,cfg['alignment_date'])
        tr=pd.read_csv(treasury);tr['date']=pd.to_datetime(tr.date.astype(str),format='%Y%m%d',errors='raise')
        bond=dict(id='INDEX:CBA00621',kind='wealth_index_proxy_not_tradable_security',rows=len(tr),
            first=str(tr.date.min().date()),last=str(tr.date.max().date()),duplicate_dates=int(tr.date.duplicated().sum()),
            bad_levels=int((~np.isfinite(tr.close)|(tr.close<=0)).sum()),
            first_252_return_window_date=str(tr.sort_values('date').date.iloc[252].date()) if len(tr)>252 else None,
            price_unit='index_points_not_verified_cny_per_share')
        dump(out/'defensive_asset.json',bond)
        forward=audit_forward(cfg,bundle,out,contract_sha)
        checks={name:'unverified' for name in cfg['required_checks']}
        checks['identity_structure']=stock['identity_structure']
        checks['forward_calibration']='blocked'
        checks['tradable_defensive_asset']='blocked_index_only'
        try:require_admission(checks,cfg['required_checks'])
        except ValueError as exc:gate=str(exc)
        else:raise AssertionError('unverified raw data unexpectedly admitted')
        after={str(p):digest(p) for p in files};assert before==after
        dump(out/'summary.json',dict(completed=True,accepted_for_real_execution=False,checks=checks,
            gate=gate,source_unchanged=True,verified_bundle_files=len(registered),stock=stock,
            alignment=alignment,defensive_asset=bond,forward_eligible=forward['eligible_records'],
            rejected_frozen_records=forward['candidate_records'],seconds=time.perf_counter()-started))
        dump(out/'progress.json',dict(stage='completed',audit_completed=True,real_admission_passed=False))
        dump(out/'manifest.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
        print(json.dumps(dict(output=str(out),checks=checks,rows=stock['rows'],securities=stock['securities'],
            identity_structure=stock['identity_structure'],alignment=alignment,bond=bond,
            forward_eligible=0,source_unchanged=True,seconds=time.perf_counter()-started),ensure_ascii=False,indent=2))
    except Exception:
        dump(out/'failure.json',dict(traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
