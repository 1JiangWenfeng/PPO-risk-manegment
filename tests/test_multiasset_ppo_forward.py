import numpy as np
import pytest

from cvar_portfolio.multiasset_ppo.forward import annual_rows, labels_day, FactorCache


def test_annual_cutoff_uses_exit_not_signal_date():
    dates=np.array([20171225,20171226,20171227,20171228,20171229,20180102,20180103,
                    20181224,20181225,20181226,20181227,20181228,20190102,20190103,
                    20190104,20190107,20190108,20190109,20190110,20190111])
    train,pred=annual_rows(dates,np.arange(len(dates)),2019)
    assert np.array_equal(train,np.arange(6))
    assert dates[train[-1]+6]==20181228
    assert 6 not in train  # signal still 2018, exit already 2019
    assert pred[0]==12
    train20,_=annual_rows(np.r_[dates,20200102],np.arange(21),2020)
    assert 6 in train20


def test_labels_filter_requires_valid_entry_exit_and_signal_eligibility():
    close=np.ones((7,4))*10
    close[1]=[10,0,10,10]
    close[6]=[12,12,np.nan,12]
    eligible=np.ones((7,4),dtype=bool);eligible[0,3]=False
    valid,y=labels_day(close,eligible,0)
    assert valid.tolist()==[True,False,False,False]
    np.testing.assert_allclose(y,[.2])


def test_year_guard_excludes_final_test():
    with pytest.raises(ValueError,match='2019 through 2026'):
        annual_rows(np.arange(30),np.arange(30),2027)


def test_factor_cache_day_only_reads_selected_day(tmp_path):
    # Future cache payload corruption must not alter a past day's transform.
    from types import SimpleNamespace
    from scipy.stats import rankdata
    def transform(raw,eligible):
        return np.stack([rankdata(row) for row in raw]),eligible.copy(),raw.copy()
    p=tmp_path/'extra';p.mkdir()
    np.save(tmp_path/'core-rows.npy',np.arange(3*45*4).reshape(3,45,4))
    np.save(p/'x.npy',np.ones((3,4)))
    c=object.__new__(FactorCache)
    c.rows=np.array([5,6,7]);c.factor=tmp_path;c.codes=np.arange(4)
    c.core_ids=list(range(45));c.extra_ids=[45];c.excluded_ids=[]
    # Fill all remaining factor channels in this synthetic cache.
    c.predict=SimpleNamespace(EXTRA_IDS=['x']*46,transform_day=transform)
    c.extra_ids=list(range(45,91));c.eligible=np.ones((8,4),dtype=bool)
    before=c.day(5)
    a=np.load(tmp_path/'core-rows.npy',mmap_mode='r+');a[1:]=-777;a.flush();a._mmap.close()
    a=np.load(p/'x.npy',mmap_mode='r+');a[1:]=np.nan;a.flush();a._mmap.close()
    after=c.day(5)
    for x,y in zip(before,after): np.testing.assert_array_equal(x,y)
    c.excluded_ids = [2, 45]
    assert np.isnan(c.day(5)[2][c.excluded_ids]).all()


def test_mlp_checkpoint_roundtrip(tmp_path):
    import torch
    from cvar_portfolio.multiasset_ppo.forward import make_mlp
    torch.manual_seed(42)
    model=make_mlp().eval();x=torch.randn(6,182)
    before=model(x).detach()
    torch.save(model.state_dict(),tmp_path/'weights.pt')
    restored=make_mlp().eval();restored.load_state_dict(torch.load(tmp_path/'weights.pt',weights_only=True))
    torch.testing.assert_close(before,restored(x),rtol=0,atol=0)


@pytest.mark.parametrize('name',['LightGBM','XGBoost','MLP'])
def test_small_supervised_training_persists_bound_checkpoint(tmp_path,name):
    import json
    from pathlib import Path
    from cvar_portfolio.multiasset_ppo.forward import train_model,digest,write_json
    bundle=Path('artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble').resolve()
    rng=np.random.default_rng(7)
    np.save(tmp_path/'tree.npy',rng.normal(size=(64,91)).astype(np.float32))
    np.save(tmp_path/'linear.npy',rng.normal(size=(64,182)).astype(np.float32))
    np.save(tmp_path/'labels.npy',rng.normal(size=64).astype(np.float32)*.01)
    evidence={'year':2019,'bundle':str(bundle),'last_maturity':20181228,'cutoff_exclusive':20190101,
              'source_manifest_sha256':'synthetic','factor_manifest_sha256':'synthetic',
              'files':{p.name:digest(p) for p in tmp_path.iterdir()}}
    write_json(tmp_path/'prepared.json',evidence)
    write_json(tmp_path/'source-audit.json',{'prepared_sha256':digest(tmp_path/'prepared.json'),
        'source_manifest_sha256':'synthetic','factor_manifest_sha256':'synthetic'})
    train_model(tmp_path,name)
    record=json.loads((tmp_path/name/'trained.json').read_text())
    assert record['prepared_sha256']==digest(tmp_path/'prepared.json')
    assert record['checkpoint_sha256']==digest(tmp_path/name/record['checkpoint'])


@pytest.mark.parametrize('corrupt',[False,True])
def test_full_source_audit_rejects_payload_tampering(tmp_path,corrupt):
    from cvar_portfolio.multiasset_ppo.forward import audit_source,digest,write_json
    source=tmp_path/'source';out=tmp_path/'run';out.mkdir()
    names=['inputs/risk-window-store/dates.npy','market-cache/prepared/eligible.npy',
           'market-cache/prepared/close.npy']
    factor=['core-rows.npy','factor-session-rows.npy','rows.npy','dates.npy','codes.npy']
    factor += [f'extra/f{i}.npy' for i in range(46)]
    names += ['alpha/frozen_alpha/'+f for f in factor]
    for name in names:
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'original')
    write_json(source/'manifest.json',{'files':{name:digest(source/name) for name in names}})
    write_json(source/'alpha/frozen_alpha/manifest.json',{
        'files':{name:digest(source/'alpha/frozen_alpha'/name) for name in factor}})
    write_json(out/'prepared.json',{'source':str(source),
        'source_manifest_sha256':digest(source/'manifest.json'),
        'factor_manifest_sha256':digest(source/'alpha/frozen_alpha/manifest.json')})
    if corrupt:
        (source/'alpha/frozen_alpha/extra/f45.npy').write_bytes(b'tampered')
        with pytest.raises(ValueError,match='payload hash mismatch'): audit_source(out)
        assert not (out/'source-audit.json').exists()
    else:
        audit_source(out)
        assert (out/'source-audit.json').exists()
