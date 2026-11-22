"""Lossless archived scenarios remain independently auditable and source bound."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from test_q5ma_monitor import inputs
from test_q5ma_audit import good_run, seal
from cvar_portfolio.etf.artifacts import fingerprint
from cvar_portfolio.q5_multiasset.accounts import run_account, _save_window
from cvar_portfolio.q5_multiasset.contracts import MarketPanel, SignalPanel
from cvar_portfolio.q5_multiasset.market import window_at
from cvar_portfolio.q5_multiasset.window_storage import prepare_window_store, WindowStoreWriter, STORE
from cvar_portfolio.q5_multiasset.window_reader import WindowStoreReader


def prepare(root, panel):
    (root/'inputs').mkdir(parents=True)
    pd.DataFrame({'date': np.repeat(panel.dates,len(panel.codes)),
                  'code': np.tile(panel.codes,len(panel.dates)),
                  'research_price': panel.prices.ravel()}).to_parquet(root/'inputs/prices.parquet')
    prepare_window_store(root,panel)


@pytest.fixture
def stored(inputs,tmp_path):
    panel=inputs[0];root=tmp_path/'run';prepare(root,panel)
    window=window_at(panel,len(panel.dates)-2,panel.codes,np.full(252,1/252))
    writer=WindowStoreWriter(root)
    return root,panel,window,writer.descriptor(window)


def test_full_history_and_exact_readonly_reconstruction(stored):
    root,panel,window,descriptor=stored
    reader=WindowStoreReader(root)
    assert np.array_equal(reader.decode(descriptor),window.returns)
    dates,prices,positions=next(iter(reader.stores.values()))
    assert np.array_equal(prices,panel.prices,equal_nan=True)
    assert np.array_equal(dates,panel.dates) and list(positions)==list(panel.codes)
    assert not prices.flags.writeable and not dates.flags.writeable


@pytest.mark.parametrize('damage',['version','dtype','order','shape','codes','dates','digest','escape','missing'])
def test_descriptor_tampering_rejected(stored,damage):
    root,panel,window,descriptor=stored
    d=deepcopy(descriptor)
    if damage=='version':d['format']='q5-price-window-v99'
    elif damage=='dtype':d['dtype']='float32'
    elif damage=='order':d['order']='F'
    elif damage=='shape':d['shape'][0]=251
    elif damage=='codes':d['codes'][0],d['codes'][1]=d['codes'][1],d['codes'][0]
    elif damage=='dates':d['start_dates'][0]+=1
    elif damage=='digest':d['producer_sha256']='0'*64
    elif damage=='escape':d['store']='../escape.json'
    else:d['store']='inputs/missing.json'
    with pytest.raises((ValueError,OSError,KeyError)):
        WindowStoreReader(root).decode(d)


@pytest.mark.parametrize('name',['prices.npy','dates.npy','codes.json','metadata.json','source','lost'])
def test_shared_source_or_axes_tampering_rejected(stored,name):
    root,_,_,descriptor=stored
    folder=(root/STORE).parent
    path=root/'inputs/prices.parquet' if name=='source' else folder/('prices.npy' if name=='lost' else name)
    if name=='lost':path.unlink()
    else:
        with path.open('ab') as handle:handle.write(b'corruption')
    with pytest.raises((ValueError,OSError)):
        WindowStoreReader(root).decode(descriptor)


def test_actual_producer_error_cannot_be_recomputed_away(stored):
    root,_,window,_=stored
    wrong=window.returns.copy();wrong[10,1]+=1e-8
    d=WindowStoreWriter(root).descriptor(replace(window,returns=wrong))
    with pytest.raises(ValueError,match='original producer digest'):
        WindowStoreReader(root).decode(d)


def test_cached_reader_rechecks_each_digest_and_context_identity(stored):
    root,_,_,descriptor=stored
    reader=WindowStoreReader(root)
    reader.decode(descriptor)
    wrong=deepcopy(descriptor);wrong['producer_sha256']='0'*64
    with pytest.raises(ValueError,match='producer digest'):
        reader.decode(wrong)
    writer=WindowStoreWriter(root)
    with (root/'inputs/prices.parquet').open('ab') as handle:handle.write(b'changed')
    with pytest.raises(ValueError,match='changed during audit'):reader.verify_unchanged()
    with pytest.raises(ValueError,match='changed during account'):writer.verify_unchanged()


def test_snapshot_axis_tampering_cannot_override_descriptor(stored):
    root,_,window,_=stored
    _save_window(root,'snapshot.npz',window,'current_monitor',.02,{},storage=WindowStoreWriter(root))
    with np.load(root/'snapshot.npz',allow_pickle=False) as saved:
        arrays={key:saved[key] for key in saved.files}
    arrays['end_dates'][0]+=1
    np.savez_compressed(root/'snapshot.npz',**arrays)
    with pytest.raises(ValueError,match='axis mismatch'):
        WindowStoreReader(root).snapshot(root/'snapshot.npz')


def test_frozen_and_current_windows_retain_different_original_arrays(stored):
    root,panel,frozen,_=stored
    current=window_at(panel,len(panel.dates)-1,panel.codes,np.full(252,1/252))
    writer=WindowStoreWriter(root);reader=WindowStoreReader(root)
    _save_window(root,'frozen.npz',frozen,'posttrade_frozen',.02,{},storage=writer)
    _save_window(root,'current.npz',current,'current_monitor',.02,{},storage=writer)
    f=reader.snapshot(root/'frozen.npz');c=reader.snapshot(root/'current.npz')
    assert np.array_equal(f['returns'],frozen.returns)
    assert np.array_equal(c['returns'],current.returns)
    assert not np.array_equal(f['returns'],c['returns'])
    _save_window(root,'old.npz',frozen,'posttrade_frozen',.02,{})
    old=reader.snapshot(root/'old.npz')
    for key in old:assert np.array_equal(old[key],f[key])


@pytest.mark.parametrize('arm',['T','G','S','B0','B1','R0','R1','R2'])
def test_complete_dense_vs_stored_account_identical(inputs,tmp_path,arm):
    panel,signals,states,cfg,reference=inputs
    dense=tmp_path/'dense';stored=tmp_path/'stored';prepare(stored,panel)
    a=dense/'accounts'/arm;b=stored/'accounts'/arm
    for folder in (a,b):
        status=run_account(arm,panel,signals,states,.02,cfg,folder,reference=reference)
        assert status['status']=='completed',status
    for name in ('ledger.csv','orders.csv','fills.csv','monitor.csv','events.csv','targets.jsonl',
                 'initial_state.json','last_state.json','status.json'):
        assert (a/name).read_bytes()==(b/name).read_bytes(),name
    pd.testing.assert_frame_equal(pd.read_parquet(a/'positions.parquet'),pd.read_parquet(b/'positions.parquet'))
    reader=WindowStoreReader(stored)
    for path in a.rglob('*.npz'):
        other=b/path.relative_to(a)
        with np.load(other,allow_pickle=False) as compressed:
            assert 'returns' not in compressed and 'returns_descriptor' in compressed
        logical=reader.snapshot(other)
        with np.load(path,allow_pickle=False) as original:
            assert set(logical)==set(original.files)
            for key in original.files:assert np.array_equal(logical[key],original[key]),(path,key)
    for path in (a/'problems').glob('*.json'):
        original=json.loads(path.read_text(encoding='utf-8'))
        encoded=json.loads((b/'problems'/path.name).read_text(encoding='utf-8'))
        if original['problem'] is not None:assert isinstance(encoded['problem']['scenarios'],dict)
        assert fingerprint(original)==fingerprint(reader.problem(encoded))


def test_stored_full_account_passes_independent_audit(good_run,tmp_path):
    from cvar_portfolio.q5_multiasset.audit_risk import audit_risk
    from cvar_portfolio.q5_multiasset.sources import load_reference
    root=tmp_path/'audit-stored'
    shutil.copytree(good_run,root,ignore=shutil.ignore_patterns('accounts','manifest.json'))
    p=pd.read_parquet(root/'inputs/prices.parquet');q=pd.read_parquet(root/'inputs/quote_status.parquet')
    dates=p.date.unique();codes=tuple(p.code.unique());shape=(len(dates),len(codes))
    panel=MarketPanel(dates,codes,tuple(p.groupby('code',sort=False)['class'].first()),
        p.research_price.to_numpy().reshape(shape),q.can_buy.to_numpy().reshape(shape),
        q.can_sell.to_numpy().reshape(shape),{})
    prepare_window_store(root,panel)
    s=pd.read_parquet(root/'inputs/scores.parquet');stock=tuple(s.code.unique());sh=(len(s.date.unique()),len(stock))
    signals=SignalPanel(s.date.unique(),stock,*[s[k].to_numpy().reshape(sh) for k in
        ('raw_score','ema_score','risk_eligible','rank','q5_weight')])
    states=pd.read_parquet(root/'inputs/states.parquet')
    budget=json.loads((root/'calibration/budget.json').read_text(encoding='utf-8'))['budget']
    production=json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    ref=load_reference(Path('artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'))
    cfg=json.loads((root/'config.json').read_text(encoding='utf-8'))
    for arm in ('R0','R2','T'):
        result=run_account(arm,panel,signals,states,budget,production,root/'accounts'/arm,reference=ref)
        assert result['status']=='completed',result
    seal(root)
    for arm in ('R0','R2','T'):
        result=audit_risk(root/'accounts'/arm,root/'inputs',cfg)
        assert result['passed'],result
