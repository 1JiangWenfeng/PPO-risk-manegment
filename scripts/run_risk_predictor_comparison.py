"""Frozen 3-model x 3-year risk prediction experiment, no portfolio replay."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import argparse
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from run_expert_mixture import read,save,mark


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import torch
    import psutil
    from cvar_portfolio.multiasset_ppo.risk_predictor_comparison import fit,predict,evaluate
    resource=dict(available_memory_gib=psutil.virtual_memory().available/2**30,free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save(out/'resources.json',resource)
    if resource['available_memory_gib']<5:raise RuntimeError('RESOURCE_BLOCKED: post-import available RAM below 5 GiB')
    config=read(ROOT/'configs/risk-predictor-three-models-v1.json');save(out/'protocol.json',config)
    source=ROOT/config['source'];audit=read(source/'independent-audit.json');assert audit['status']=='passed'
    assert sha(source/'sample-index.csv')==audit['index_sha256']
    frozen=read(source/'frozen-models.json')
    for p,h in frozen.items():assert sha(ROOT/p)==h,p
    paths=[Path(__file__),ROOT/'configs/risk-predictor-three-models-v1.json',ROOT/'src/cvar_portfolio/multiasset_ppo/risk_predictor_comparison.py']
    save(out/'code.json',{p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    blocks=[];metadata=[];input_shas={}
    for name in read(source/'protocol.json')['sources']:
        folder=source/name;receipt=read(folder/'complete.json')
        for fn in ('samples.npz','samples.jsonl'):
            assert sha(folder/fn)==receipt['files'][fn];input_shas[f'{name}/{fn}']=sha(folder/fn)
        with np.load(folder/'samples.npz') as f:
            blocks.append(dict(x=np.c_[f['state'],f['proposal']],loss=f['loss_dynamic'].copy(),
                signal=f['signal'].copy(),execution=f['execution'].copy(),cutoff=f['cutoff'].copy(),exit=f['exit'].copy(),
                natural=f['b4_natural_calibration_eligible'].copy()))
        metadata.extend(json.loads(line) for line in (folder/'samples.jsonl').read_text(encoding='utf-8').splitlines())
    data={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    assert len(metadata)==len(data['loss'])==audit['rows'] and data['x'].shape==(1354,66)
    save(out/'input-sha.json',input_shas)
    results={};all_predictions=[];pooled={k:[] for k in config['models']}
    for year in config['years']:
        split_path=source/f'annual-split-{year}.csv'
        assert sha(split_path)==audit['split_sha256'][split_path.name]
        masks={r:np.zeros(len(metadata),bool) for r in ['train','selection','calibration']}
        for r in csv.DictReader(split_path.open(encoding='utf-8-sig')):
            i=int(r['row_id']);assert metadata[i]['signal']==int(r['signal']) and metadata[i]['exit']==int(r['exit'])
            masks[r['role']][i]=True
        tr,va,ca=(masks[k] for k in ['train','selection','calibration'])
        te=data['natural']&(data['execution']//10000==year)
        bounds=audit['annual_readiness'][str(year)]
        assert data['exit'][tr].max()<data['cutoff'][va].min()
        assert data['exit'][va].max()<data['cutoff'][ca].min()
        assert data['exit'][ca].max()<=bounds['trained_until']<=data['cutoff'][te].min()
        assert not (tr&te).any() and not (va&te).any()
        folder=out/str(year);folder.mkdir()
        save(folder/'split.json',dict(counts={k:int(v.sum()) for k,v in masks.items()},test=int(te.sum()),
            training_last_exit=int(data['exit'][tr].max()),selection_first_cutoff=int(data['cutoff'][va].min()),
            selection_last_exit=int(data['exit'][va].max()),calibration_first_cutoff=int(data['cutoff'][ca].min()),
            calibration_last_exit=int(data['exit'][ca].max()),fit_cutoff=bounds['trained_until'],calibration_enabled=False))
        fitted={}
        for kind in config['models']:
            mark(out,'training',year=year,model=kind)
            model,meta=fit(data['x'],data['loss'],data['signal'],tr,va,kind,config)
            v,_=predict(model,meta,data['x'][va]);threshold=float(np.quantile(v,config['alarm_quantile']))
            meta['alarm_threshold']=threshold
            torch.save(dict(state_dict=None if model is None else model.state_dict(),metadata=meta),folder/f'{kind}.pt')
            fitted[kind]=(model,meta)
        # All three models are frozen before any current-year predictive metrics are computed.
        results[str(year)]={}
        for kind,(model,meta) in fitted.items():
            prediction,raw=predict(model,meta,data['x'][te]);indices=np.flatnonzero(te)
            stats=evaluate(data['loss'][te],prediction,kind,meta,meta['alarm_threshold'])
            stats.update(parameters=meta['parameters'],selected_epoch=meta['selected_epoch'],
                raw_negative_predictions=int((raw<0).sum()),raw_above_one_predictions=int((raw>1).sum()))
            native=evaluate(data['loss'][te],prediction,kind,meta,.5 if kind=='binary' else .03)
            stats['native_threshold_alerts']={k:native[k] for k in ['selection_frozen_threshold','alerts','recall','false_positive_rate']}
            results[str(year)][kind]=stats
            pooled[kind].extend(zip(data['loss'][te].tolist(),prediction.tolist()))
            for i,p,r in zip(indices,prediction,raw):
                all_predictions.append(dict(year=year,model=kind,source_row_id=int(i),signal=int(data['signal'][i]),
                    execution=int(data['execution'][i]),exit=int(data['exit'][i]),actual_loss=float(data['loss'][i]),
                    event=int(data['loss'][i]>.03),score=float(p),raw_score=float(r),frozen_threshold=meta['alarm_threshold']))
            checkpoint=torch.load(folder/f'{kind}.pt',weights_only=False,map_location='cpu')
            if model is not None:model.load_state_dict(checkpoint['state_dict'])
            restored,_=predict(model,checkpoint['metadata'],data['x'][te]);np.testing.assert_array_equal(prediction,restored)
        save(folder/'results.json',results[str(year)])
    for p,h in frozen.items():assert sha(ROOT/p)==h,p
    for p,h in input_shas.items():assert sha(source/p)==h,p
    with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_predictions[0]));w.writeheader();w.writerows(all_predictions)
    save(out/'results.json',results)
    mark(out,'completed',models=9)
    save(out/'complete.json',dict(status='completed',models=9,years=config['years'],
        input_and_frozen_policy_sha_verified=True,checkpoint_roundtrip_exact=True,
        trading_filter_enabled=False,ppo_retrained=False,automatic_promotion=False,
        artifacts={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='status.json'}))
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    try:run(args.output.resolve())
    except Exception:
        error=traceback.format_exc();print(error)
        if args.output.exists():save(args.output/'failed.json',dict(error=error));mark(args.output,'failed')
        sys.exit(1)
