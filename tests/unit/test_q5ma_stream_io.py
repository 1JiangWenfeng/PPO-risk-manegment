"""Independent low-memory readers preserve dense reference validation."""
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from test_q5ma_audit import good_run
from cvar_portfolio.q5_multiasset.audit_inputs import _read_inputs_dense, _verify_scores_dense, read_inputs, verify_scores, verify_states
from cvar_portfolio.q5_multiasset.audit_stream import rectangular_days, JsonRecords, JsonByKey, RebuiltHoldings, read_inputs_stream, AccountDayCursor


def test_independent_stream_equals_dense(good_run):
    cfg=json.loads((good_run/'config.json').read_text())
    dense=_read_inputs_dense(good_run/'inputs',cfg)
    stream=read_inputs_stream(good_run/'inputs',cfg)
    for field in ('dates','prices','risk_eligible','original_eligible'):
        np.testing.assert_array_equal(dense[field],stream[field])
    assert dense['classes']==stream['classes'] and dense['weekly']==stream['weekly']
    scores0=_verify_scores_dense(dense,cfg);scores1=verify_scores(stream,cfg)
    for day in scores0.index.get_level_values('date').unique():
        np.testing.assert_array_equal(scores0.loc[day].q5_weight,scores1.loc[day].q5_weight)
    pd.testing.assert_frame_equal(verify_states(dense),verify_states(stream))
    for day in stream['dates'][::37]:
        pd.testing.assert_frame_equal(dense['quotes'].loc[day][['can_buy','can_sell']],stream['quotes'].loc[day],check_names=False)
        for code in stream['codes']:
            assert dense['quotes'].loc[(day,code),'can_sell']==stream['quotes'].loc[(day,code),'can_sell']


def test_rectangular_reader_crosses_arrow_and_rowgroup_boundaries(tmp_path):
    codes=[str(i) for i in range(193)]
    ds=np.arange(180)+20200101
    f=pd.DataFrame({'date':np.repeat(ds,len(codes)),'code':codes*len(ds),'value':np.arange(len(ds)*len(codes),dtype=float)})
    path=tmp_path/'panel.parquet';f.to_parquet(path,index=False,row_group_size=101)
    result=list(rectangular_days(path,codes,ds))
    pd.testing.assert_frame_equal(pd.concat([x[1] for x in result],ignore_index=True),f)
    f.loc[len(codes)-1,'code']='wrong';f.to_parquet(path,index=False)
    with pytest.raises(ValueError,match='axes'):list(rectangular_days(path,codes,ds))


def test_stream_rejects_semantic_quote_tamper(good_run,tmp_path):
    folder=tmp_path/'inputs';shutil.copytree(good_run/'inputs',folder)
    f=pd.read_parquet(folder/'quote_status.parquet');f.loc[len(f)//2,'can_sell']=not f.loc[len(f)//2,'can_sell'];f.to_parquet(folder/'quote_status.parquet',index=False)
    cfg=json.loads((good_run/'config.json').read_text())
    with pytest.raises(ValueError,match='quote flags'):read_inputs_stream(folder,cfg)


def test_offset_journal_and_rebuilt_holdings(tmp_path):
    p=tmp_path/'journal';p.write_text('\n'+''.join(json.dumps({'date':i,'payload':[i]*17})+'\n' for i in range(9)))
    seq=JsonRecords(p);mapping=JsonByKey(seq,'date')
    assert len(seq)==9 and mapping[8]['payload']==[8]*17
    assert list(mapping)==list(range(9))
    held=RebuiltHoldings(directory=tmp_path);held[1]={'units':{'A':1.25},'cash':.1}
    assert Path(held.temp.name).parent==tmp_path
    assert held[1]['units']=={'A':1.25} and list(held)==[1]
    temporary=Path(held.temp.name);held.temp.cleanup();assert not temporary.exists()
    p.write_text('{"date":1}\n{"date":1}\n')
    with pytest.raises(ValueError,match='duplicate'):JsonByKey(JsonRecords(p),'date')


@pytest.mark.parametrize('suffix',['csv','parquet'])
def test_account_cursor_preserves_large_days_and_rejects_order(tmp_path,suffix):
    schema={'columns':['date','code','value'],'sort_keys':['date','code']}
    frame=pd.DataFrame({'date':np.repeat([20240102,20240104],17000),
                        'code':[f'S{i:05}' for i in range(17000)]*2,'value':np.arange(34000)*.1})
    path=tmp_path/('positions.'+suffix)
    def write(f):
        if suffix=='csv':f.to_csv(path,index=False)
        else:f.to_parquet(path,index=False,row_group_size=97)
    write(frame)
    cursor=AccountDayCursor(path,schema,[20240102,20240103,20240104])
    pd.testing.assert_frame_equal(cursor.at(20240102),frame.iloc[:17000].reset_index(drop=True))
    assert cursor.at(20240103).empty
    pd.testing.assert_frame_equal(cursor.at(20240104),frame.iloc[17000:].reset_index(drop=True))
    cursor.finish()
    bad=frame.iloc[[0,17000,1]];write(bad)
    with pytest.raises(ValueError,match='unsorted'):AccountDayCursor(path,schema,[20240102,20240104])
    bad=frame.iloc[:1].copy();bad['date']=20240102.5;write(bad)
    with pytest.raises(ValueError,match='orphan'):AccountDayCursor(path,schema,[20240102,20240104])
    write(frame.iloc[:0].rename(columns={'value':'wrong'}))
    with pytest.raises(ValueError,match='schema'):AccountDayCursor(path,schema,[])


def test_resource_union_keeps_tied_basket_and_old_holdings(tmp_path):
    from cvar_portfolio.q5_multiasset.resource_model import account_storage
    dates=np.array([20240102,20240103,20240104,20240105,20240108])
    folder=tmp_path/'inputs';folder.mkdir()
    (folder/'schema.json').write_text(json.dumps({'stock_codes':['A','B','C']}))
    weights=[[.5,.5,0],[0,0,1],[0,0,1],[0,0,1],[1,0,0]]
    pd.DataFrame({'date':np.repeat(dates,3),'code':['A','B','C']*5,
                  'q5_weight':np.array(weights).ravel()}).to_parquet(folder/'scores.parquet',index=False)
    cfg={'start':'2024-01-02','end':'2024-01-08'}
    result=account_storage(tmp_path,cfg,dates,3)
    # Jan2 initial basket A/B; Jan3/4 C is not yet a scheduled refresh.
    # Jan5 refresh adds C, and no prior eligible holdings are discarded.
    assert result['holdings_union_asset_days']==4+4+4+5+5
    assert result['maximum_union_assets']==5 and result['evaluation_days']==5
    with pytest.raises(ValueError,match='complete source'):account_storage(tmp_path,cfg,dates,2)


def test_resource_solver_fixed_scenarios_and_repeated_certificates():
    from cvar_portfolio.q5_multiasset.resource_model import solver_storage_bound, MiB
    bound=solver_storage_bound()
    # Independent count from the stored solver shape: CSC A/P + q/b, two
    # x/z/slack/Farkas attempts and final x/z. Raw numeric cells use <=9B;
    # unavailable field paths use pattern/attempt/element int64 triplets.
    for assets in (1,3,1000,5226):
        n=257;rows=520+3*assets;nnz=1800+9*assets
        matrices=2*nnz+258+18+258+n+rows
        attempts=2*(n+3*rows)
        top=n+rows
        nonfinite=2*(n+2*rows)+top
        serialized=3*(matrices*8+(attempts+top)*9+nonfinite*24+131072)
        assert bound['fixed_bytes']+assets*bound['asset_bytes'] >= serialized
    assert bound['fixed_bytes']==MiB and bound['asset_bytes']==3072
    assert bound['fixed_bytes']>0  # a tiny basket still has all 252 scenarios
    assert bound['phases']==3 and bound['attempts_per_phase']==2 and bound['persisted_copies']==1


def test_resource_disk_gate_includes_simultaneous_audit_and_report_copies(tmp_path):
    from cvar_portfolio.q5_multiasset.resource_model import account_storage
    dates=np.array([20240102,20240103,20240104,20240105,20240108])
    cfg={'start':'2024-01-02','end':'2024-01-08'}
    tiny=account_storage(tmp_path,cfg,dates,1)
    large=account_storage(tmp_path,cfg,dates,5224)
    assert tiny['potential_decision_count']==large['potential_decision_count']==30
    assert tiny['solver_fixed_disk_bytes']==large['solver_fixed_disk_bytes']>0
    assert tiny['solver_asset_disk_bytes']<large['solver_asset_disk_bytes']
    details=large['contribution_detail_disk_bytes']+large['turnover_detail_disk_bytes']
    assert large['report_peak_disk_bytes']==details+3*large['report_payload_disk_bytes']
    assert large['audit_temporary_disk_bytes']>0 and large['event_chain_disk_bytes']>=5*5*128
    components=('solver_fixed_disk_bytes','solver_asset_disk_bytes','account_record_disk_bytes',
                'event_chain_disk_bytes','audit_temporary_disk_bytes','report_peak_disk_bytes')
    assert large['journal_disk_bytes']==sum(large[k] for k in components)
    # The unchanged pipeline consumes these two aggregates, so no component
    # can be merely informational and omitted from the actual disk gate.
    assert large['scenario_disk_bytes']+large['journal_disk_bytes'] > sum(large[k] for k in components)


def test_resource_profile_downstream_floor_remains_in_force():
    from cvar_portfolio.q5_multiasset.resource_model import stage_bounds, PROFILE
    result=stage_bounds(PROFILE['days'],PROFILE['stocks'],
        measured_peak=max(PROFILE['core_peak_rss_bytes'],PROFILE['core_peak_private_bytes']),
        measured_cells=PROFILE['days']*PROFILE['stocks'])
    expected=max(PROFILE['downstream_peak_rss_bytes'],PROFILE['downstream_peak_private_bytes'])
    expected+=(PROFILE['days']-PROFILE['audit_fixture_score_rows'])*PROFILE['stocks']*8
    assert result['prepare_audit_peak_bytes']>=expected
