"""Independent persisted-data checks and coverage report; no policy fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def coverage(rows):
    positive=sorted((r for r in rows if r['label_dynamic']),key=lambda r:r['execution'])
    nonoverlap=0;last_exit=0
    for r in positive:
        if r['execution']>last_exit:
            nonoverlap+=1;last_exit=r['exit']
    return dict(rows=len(rows),anchors=len({r['signal'] for r in rows}),
        dynamic_positive=sum(r['label_dynamic'] for r in rows),
        hold_positive=sum(r['label_hold'] for r in rows),
        positive_dates=len({r['signal'] for r in rows if r['label_dynamic']}),
        discordant=sum(r['label_dynamic']!=r['label_hold'] for r in rows),
        nonoverlapping_positive_windows=nonoverlap)


def pressure_segments(natural):
    segments=[];current=None
    for row in sorted(natural,key=lambda r:r['execution']):
        if not row['pressure']:
            current=None;continue
        if current is None:
            current=dict(first_signal=row['signal'],last_signal=row['signal'],anchors=0,dynamic_positive=0)
            segments.append(current)
        current['last_signal']=row['signal'];current['anchors']+=1
        current['dynamic_positive']+=row['label_dynamic']
    return segments


def readiness(rows,year,last):
    natural=[r for r in rows if r['b4_natural_calibration_eligible']]
    cal=[r for r in natural if (year-1)*10000+701<=r['execution']<year*10000 and r['exit']<=last]
    if not cal:return dict(status='no_calibration_rows')
    val=[r for r in natural if (year-1)*10000+101<=r['execution']<(year-1)*10000+701
         and r['exit']<min(x['cutoff'] for x in cal)]
    if not val:return dict(status='no_selection_rows')
    train=[r for r in rows if r['execution']<(year-1)*10000 and r['exit']<min(x['cutoff'] for x in val)]
    groups=[{r['signal'] for r in group} for group in (train,val,cal)]
    assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    c=coverage(cal)
    return dict(status='coverage_only_no_training',training=coverage(train),selection=coverage(val),calibration=c,
        training_b4_rows=sum(r['policy_family']=='B4' for r in train),
        calibration_meets_existing_event_minimum=min(c['dynamic_positive'],c['rows']-c['dynamic_positive'])>=5
            and c['positive_dates']>=3,
        train_last_exit=max((r['exit'] for r in train),default=None),
        selection_first_cutoff=min(r['cutoff'] for r in val),selection_last_exit=max(r['exit'] for r in val),
        calibration_first_cutoff=min(r['cutoff'] for r in cal),calibration_last_exit=max(r['exit'] for r in cal),
        trained_until=last)


def main(root):
    done=read(root/'complete.json');assert done['status']=='completed'
    all_rows=[];max_state_error=0.;max_path_error=0.;max_initial_nav_error=0.
    for source in read(root/'protocol.json')['sources']:
        folder=root/source;receipt=read(folder/'complete.json')
        for name,h in receipt['files'].items():assert sha(folder/name)==h,(source,name)
        rows=[json.loads(x) for x in (folder/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
        ledger=[json.loads(x) for x in (folder/'reference-account/ledger.jsonl').read_text(encoding='utf-8').splitlines()]
        positions={r['date']:i for i,r in enumerate(ledger)}
        by_date={r['date']:r for r in ledger}
        with np.load(folder/'samples.npz') as f:
            assert f['state'].shape==(len(rows),62) and f['gate_context'].shape==(len(rows),15)
            assert np.isfinite(f['state']).all() and np.isfinite(f['gate_context']).all()
            assert f['hold_nav'].shape==f['dynamic_nav'].shape==(len(rows),20)
            for i,row in enumerate(rows):
                assert row['cutoff']<row['signal']<row['execution']<=row['exit']
                for key in ['signal','cutoff','execution','exit','label_dynamic','label_hold','candidate']:
                    assert f[key][i]==row[key]
                np.testing.assert_array_equal(f['proposal'][i],row['proposal'])
                state=f['state'][i]
                past=by_date.get(row['cutoff'])
                expected_categories=[0.,0.,0.,1.] if past is None else past['categories']
                max_state_error=max(max_state_error,float(np.abs(state[42:46]-expected_categories).max()))
                np.testing.assert_allclose(state[42:46],expected_categories,rtol=0,atol=1e-6)
                np.testing.assert_allclose(state[46:48],[0.,0.] if past is None else
                    [past['drawdown'],past['maximum_drawdown']],rtol=0,atol=1e-6)
                origin=by_date.get(row['signal'],{}).get('nav',100_000_000.)
                assert abs(origin-row['origin_nav'])<.0001
                flags=dict(hmm_stress=bool(state[38]>=.5),stock_drawdown=bool(state[5]>=.1),
                    gold_drawdown=bool(state[17]>=.1),account_drawdown=bool(state[46]>=.05))
                assert flags==row['pressure_flags'] and any(flags.values())==row['pressure']
                if row['candidate']:
                    assert row['pressure'] and row['auxiliary_training_only']
                for mode in ['dynamic','hold']:
                    path=f[mode+'_nav'][i]
                    assert np.isfinite(path).all() and (path>0).all()
                    loss=max(0.,1-path.min()/row['origin_nav'])
                    assert abs(loss-row['loss_'+mode])<1e-12 and int(loss>.03)==row['label_'+mode]
                assert abs(f['hold_nav'][i,0]-f['dynamic_nav'][i,0])<=.02
                max_initial_nav_error=max(max_initial_nav_error,float(abs(f['hold_nav'][i,0]-f['dynamic_nav'][i,0])))
                for v in row['continuation_versions']:
                    assert v['trained_until']<=v['cutoff']<v['execution']<=row['exit']
                    assert v['year']==v['execution']//10000
                if row['original_action']:
                    first=positions[row['execution']];future=ledger[first:first+20]
                    assert len(future)==20 and future[-1]['date']==row['exit']
                    np.testing.assert_allclose(f['dynamic_nav'][i],[r['nav'] for r in future],rtol=0,atol=.05)
                    max_path_error=max(max_path_error,float(np.abs(f['dynamic_nav'][i]-[r['nav'] for r in future]).max()))
                if not row['gate_context_valid']:assert not f['gate_context'][i].any()
        all_rows.extend(rows)
    for p,h in read(root/'frozen-models.json').items():assert sha(ROOT/p)==h,p
    by_year={}
    for year in range(2022,2027):
        rows=[r for r in all_rows if r['execution']//10000==year]
        natural=[r for r in rows if r['original_action']]
        by_year[str(year)]=dict(all=coverage(rows),natural=coverage(natural),
            pressure_anchors=sum(r['pressure'] for r in natural),
            pressure_segments=pressure_segments(natural),
            natural_examples=[{k:r[k] for k in ['signal','execution','exit','loss_dynamic','loss_hold',
                'label_dynamic','label_hold']} for r in natural if r['label_dynamic']!=r['label_hold']][:2])
    boundaries=read(ROOT/'artifacts/joint-ppo/expert-mixture-resume-v2/annual-boundaries.json')
    result=dict(status='passed',rows=len(all_rows),years=by_year,
        annual_readiness={str(y):readiness(all_rows,y,boundaries[str(y)]['last_training_date']) for y in [2024,2025,2026]},
        frozen_model_sha_verified=True,independent_label_and_path_checks=True,risk_models_retrained=False,
        max_category_state_error=max_state_error,max_reference_path_nav_error=max_path_error,
        max_first_execution_nav_error=max_initial_nav_error,
        audit_code_sha256=sha(Path(__file__)),
        reference_ledger_sha256={source:sha(root/source/'reference-account/ledger.jsonl')
            for source in read(root/'protocol.json')['sources']})
    index_fields=['policy_source','signal','cutoff','execution','exit','candidate','original_action',
        'pressure','b4_natural_calibration_eligible','auxiliary_training_only','gate_context_valid',
        'label_dynamic','label_hold','loss_dynamic','loss_hold']
    with (root/'sample-index.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['row_id','source_row']+index_fields);w.writeheader();offsets={}
        for i,r in enumerate(all_rows):
            source=r['policy_source'];j=offsets.get(source,0);offsets[source]=j+1
            w.writerow(dict(row_id=i,source_row=j,**{k:r[k] for k in index_fields}))
    split_files={}
    for year in [2024,2025,2026]:
        bounds=result['annual_readiness'][str(year)]
        if bounds['status']!='coverage_only_no_training':continue
        path=root/f'annual-split-{year}.csv'
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['row_id','role','signal','exit'])
            selected={'train':set(),'selection':set(),'calibration':set()}
            written=dict.fromkeys(selected,0)
            for i,r in enumerate(all_rows):
                role=None
                if r['execution']<(year-1)*10000 and r['exit']<bounds['selection_first_cutoff']:role='train'
                elif r['b4_natural_calibration_eligible']:
                    if (year-1)*10000+101<=r['execution']<(year-1)*10000+701 and r['exit']<bounds['calibration_first_cutoff']:role='selection'
                    elif (year-1)*10000+701<=r['execution']<year*10000 and r['exit']<=bounds['trained_until']:role='calibration'
                if role:
                    w.writerow([i,role,r['signal'],r['exit']]);selected[role].add(r['signal'])
                    written[role]+=1
            assert not(selected['train']&selected['selection'] or selected['train']&selected['calibration'] or selected['selection']&selected['calibration'])
            for role,key in [('train','training'),('selection','selection'),('calibration','calibration')]:
                assert written[role]==bounds[key]['rows']
        split_files[path.name]=sha(path)
    result['index_sha256']=sha(root/'sample-index.csv');result['split_sha256']=split_files
    (root/'independent-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())
