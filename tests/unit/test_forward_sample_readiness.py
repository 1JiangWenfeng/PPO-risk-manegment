import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location('forward_audit',Path(__file__).resolve().parents[2]/'scripts/audit_forward_safety_samples.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def row(execution,cutoff,exit,source='B4',candidate=0,label=0):
    return dict(execution=execution,signal=cutoff+1,cutoff=cutoff,exit=exit,
        b4_natural_calibration_eligible=source=='B4' and candidate==0,
        policy_family=source,label_dynamic=label,label_hold=0)


def test_readiness_calibration_natural_only_and_full_maturity_purging():
    data=[row(20221101,20221028,20221129,'single_balanced'),
        row(20221220,20221216,20230120,'single_balanced'),
        row(20230103,20221229,20230201),row(20230620,20230616,20230720),
        row(20230703,20230629,20230801,label=1),
        row(20230703,20230629,20230801,candidate=1,label=1),
        row(20231220,20231216,20240120)]
    r=module.readiness(data,2024,20231228)
    assert r['training']['rows']==1 and r['training_b4_rows']==0
    assert r['selection']['rows']==1 and r['calibration']['rows']==1
    assert r['train_last_exit']<r['selection_first_cutoff']
    assert r['selection_last_exit']<r['calibration_first_cutoff']
    assert r['calibration_last_exit']<=r['trained_until']
    assert not r['calibration_meets_existing_event_minimum']


def test_overlapping_positive_branches_do_not_count_as_independent_windows():
    a=row(20230103,20221229,20230201,label=1)
    b=row(20230109,20230105,20230207,label=1)
    c=row(20230206,20230202,20230303,label=1)
    assert module.coverage([a,a,b,c])['nonoverlapping_positive_windows']==2
    for r,p in [(a,True),(b,False),(c,True)]:r['pressure']=p
    assert len(module.pressure_segments([a,b,c]))==2
