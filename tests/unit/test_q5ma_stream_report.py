"""Dense reference equivalence and bounded persisted report serialization."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset import report
from cvar_portfolio.q5_multiasset.audit_stream import JsonRecords
from cvar_portfolio.q5_multiasset.evaluation import evaluate, target_turnover
from cvar_portfolio.q5_multiasset.report_stream import stream_account, stream_target_turnover
from test_q5ma_audit import good_run
from test_q5ma_evaluation import (persisted, put_json, seal,
    test_report_prior_units_sold_position_locks_and_actual_correction_fees as sold_case)


def equal_tree(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected: equal_tree(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a,b in zip(actual,expected): equal_tree(a,b)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)
    else:
        assert actual == expected


def dense_account(run, folder, ledger, events, cfg, targets, scratch):
    p = pd.read_parquet(folder/'positions.parquet')
    f,o = [pd.read_csv(folder/(name+'.csv'),float_precision='round_trip') for name in ('fills','orders')]
    initial = json.loads((folder/'initial_state.json').read_text())
    ids = {t['order_id'] for t in targets if t.get('reason') in ('risk','weekly_and_risk') and t.get('outcome')=='scheduled'}
    cf = f.loc[f.order_id.isin(ids)]
    fees = cf.groupby('date').fee.sum().reindex(ledger.date,fill_value=0.) if len(cf) else pd.Series(0.,index=ledger.date)
    return dict(metrics=evaluate(ledger,p,f,events,cfg),positions=p,
        execution=report._execution_diagnostics(run,ledger,p,o,f,targets),
        contributions=report.asset_contributions(ledger,p,report._held_prices(run,ledger,p,initial),initial),
        execution_error=None,contribution_error=None,corrective_fees=fees)


@pytest.mark.parametrize('arm',['R0','R2','T'])
def test_persisted_accounts_all_fields_match_dense(good_run,tmp_path,arm):
    root = good_run; folder = root/'accounts'/arm
    cfg = json.loads((root/'config.json').read_text())
    ledger,events = [pd.read_csv(folder/(name+'.csv'),float_precision='round_trip') for name in ('ledger','events')]
    targets = JsonRecords(folder/'targets.jsonl')
    dense = dense_account(root,folder,ledger,events,cfg,targets,tmp_path)
    streamed = stream_account(root,folder,ledger,events,cfg,targets,tmp_path)
    for key in ('metrics','execution','contributions'):
        equal_tree(streamed[key],dense[key])
    assert streamed['execution_error'] is streamed['contribution_error'] is None
    np.testing.assert_allclose(streamed['corrective_fees'],dense['corrective_fees'],rtol=1e-12,atol=1e-10)
    equal_tree(stream_target_turnover(targets,ledger.date,252,tmp_path/'turnover.jsonl'),
               target_turnover(targets,ledger.date,252))
    # Every daily asset record is present in strict JSON, not a lazy repr.
    report._write_json(tmp_path/'all.json',streamed['contributions'])
    equal_tree(json.loads((tmp_path/'all.json').read_text()),dense['contributions'])


@pytest.mark.parametrize('variant',['sold_correction','cash_ties','failed_prefix','missing_quotes'])
def test_full_json_equivalence_and_no_dense_account_reads(tmp_path,monkeypatch,variant):
    if variant in ('sold_correction','missing_quotes'):
        sold_case(tmp_path)
        root = tmp_path/'run'
        if variant == 'missing_quotes': (root/'inputs/quote_status.parquet').unlink()
    else:
        root = persisted(tmp_path/'run')
    if variant == 'failed_prefix':
        folder = root/'accounts/R2'
        for name in ('ledger','monitor'):
            p=folder/(name+'.csv'); pd.read_csv(p).iloc[:2].to_csv(p,index=False)
        put_json(folder/'status.json',dict(arm='R2',status='failed',reason='NUMERICAL_FAILURE'))
    seal(root)
    # Reject attempts to materialize any complete parquet or account trade CSV.
    read_csv = pd.read_csv
    def bounded_csv(path,*args,**kwargs):
        if Path(path).name in ('fills.csv','orders.csv'):
            assert kwargs.get('chunksize') or kwargs.get('nrows') == 0
        return read_csv(path,*args,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(pd,'read_csv',bounded_csv)
        patch.setattr(pd,'read_parquet',lambda *a,**k: pytest.fail('full parquet materialization'))
        report.build_report(root,tmp_path/'streamed')
    import cvar_portfolio.q5_multiasset.report_stream as adapter
    monkeypatch.setattr(adapter,'stream_account',dense_account)
    monkeypatch.setattr(adapter,'stream_target_turnover',lambda t,d,a,p: target_turnover(t,d,a))
    report.build_report(root,tmp_path/'dense')
    for name in ('metrics.json','comparisons.json'):
        equal_tree(json.loads((tmp_path/'streamed'/name).read_text(encoding='utf-8')),
                   json.loads((tmp_path/'dense'/name).read_text(encoding='utf-8')))


def test_turnover_rejects_duplicate_and_keeps_final_and_old_holdings(tmp_path):
    t=dict(signal_date=20240102,signal_state=dict(date=20240102,units={'old':2.},cash=80.,nav=100.),
           signal_prices={'old':10.,'new':5.},execution_asset_weights={'new':.4},
           semantic_active_cash=.6,outcome='no_next_execution',execution_date=None)
    expected=target_turnover([t],[20240102])
    got=stream_target_turnover([t],[20240102],252,tmp_path/'targets.jsonl')
    equal_tree(got,expected)
    assert got['signals'][0]['actual_asset_weights']['old']==.2
    assert got['half_l1_total']==0.
    with pytest.raises(ValueError,match='signal date'):
        stream_target_turnover([t,t],[20240102],252,tmp_path/'duplicate.jsonl')


def test_wide_cross_section_spanning_reader_batches_keeps_every_asset(tmp_path):
    root=persisted(tmp_path/'run'); folder=root/'accounts/R0'
    cfg=json.loads((root/'config.json').read_text())
    ledger=pd.read_csv(folder/'ledger.csv',float_precision='round_trip')
    # More than one account-reader batch per day; non-power-of-two boundaries.
    n=16387; codes=[f'S{i:05d}' for i in range(n)]
    records=[]
    for day in ledger.date.iloc[1:]:
        records.append(pd.DataFrame(dict(date=int(day),code=codes,
            **{'class':'stock'},units=100000./n,price=10.,value=1000000./n,weight=1./n)))
    pd.concat(records,ignore_index=True).to_parquet(folder/'positions.parquet',row_group_size=997)
    ledger.loc[1:,'cash']=0.; ledger.to_csv(folder/'ledger.csv',index=False)
    pd.concat([pd.DataFrame(dict(date=day,code=codes,research_price=10.))
               for day in [20231229,*ledger.date]],ignore_index=True).to_parquet(
                   root/'inputs/prices.parquet',row_group_size=1009)
    events=pd.read_csv(folder/'events.csv'); targets=JsonRecords(folder/'targets.jsonl')
    scratch=tmp_path/'scratch';scratch.mkdir()
    expected=dense_account(root,folder,ledger,events,cfg,targets,scratch)
    actual=stream_account(root,folder,ledger,events,cfg,targets,scratch)
    for key in ('metrics','execution','contributions'): equal_tree(actual[key],expected[key])
    assert len(actual['positions'])==3
    assert len(actual['contributions']['daily'][-1]['gross_by_asset'])==n
    report._write_json(tmp_path/'wide.json',actual['contributions'])
    equal_tree(json.loads((tmp_path/'wide.json').read_text()),expected['contributions'])
