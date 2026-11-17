from dataclasses import replace
import numpy as np
import pytest

from q5_execution.admission import SecurityAxis, IdentifiedPlan, execute_identified, forward_rejections, require_admission
from q5_execution.engine import Book, Market, plan_orders


def test_axes_reorder_vectors_and_risk_columns_by_identity():
    axis=SecurityAxis(('000001.SZ','600000.SH','INDEX:CBA00621'))
    src=('INDEX:CBA00621','600000.SH','000001.SZ')
    np.testing.assert_array_equal(axis.align([30,20,10],src),[10,20,30])
    np.testing.assert_array_equal(axis.align([[3,2,1],[6,5,4]],src,dimension=1),[[1,2,3],[4,5,6]])
    assert axis.fingerprint!=SecurityAxis(src).fingerprint


@pytest.mark.parametrize('ids', [('000001.SZ','000001.SZ'),('000001','600000.SH'),('000001.sz',),('CBA00621',)])
def test_ambiguous_security_ids_fail_closed(ids):
    with pytest.raises(ValueError):SecurityAxis(ids)


def test_missing_incumbent_and_extra_security_are_not_silently_dropped():
    axis=SecurityAxis(('000001.SZ','600000.SH'))
    for ids,values in [(('000001.SZ',),[1]),(('000001.SZ','000002.SZ'),[1,2])]:
        with pytest.raises(ValueError):axis.align(values,ids)


def test_execute_requires_matching_order_axis_even_when_lengths_match():
    axis=SecurityAxis(('000001.SZ','600000.SH'))
    b=Book(0,np.zeros(2),10000.,np.zeros(2))
    m=Market(0,np.array([10.,20.]),np.ones(2,dtype=bool),np.ones(2,dtype=bool),
        np.full(2,.001),np.zeros(2),np.ones(2,dtype=bool),np.ones(2,dtype=bool))
    p=IdentifiedPlan(axis,plan_orders(b,m,np.array([.6,.4]),None,1.,1.,1,initial=True))
    out=execute_identified(axis,b,p,axis,replace(m,session=1))
    np.testing.assert_allclose(out.weights,[.6,.4],atol=1e-7)
    with pytest.raises(ValueError,match='identity'):
        execute_identified(SecurityAxis(tuple(reversed(axis.ids))),b,p,axis,replace(m,session=1))


def record():
    return dict(strategy_id='q5',purpose='development_oos',decision_date=20220107,execution_date=20220110,
        available_date=20220111,model_fit_until=20211231,preprocessing_until=20211231,
        selection_until=20211231,label_maturity_until=20211230,predicted_after_fee_cvar=.02,actual_cvar=.021,
        execution_contract_sha='a'*64,asset_axis_sha='b'*64,model_sha='c'*64,evidence={})


def test_forward_evidence_rejects_seen_test_despite_relabelled_purpose():
    r=record();r.update(decision_date=20240105,execution_date=20240108,available_date=20240109)
    reasons=forward_rejections(r,asof=20261117,expected_strategy='q5',contract_sha='a'*64,
        protected_intervals=((20240101,20260930),))
    assert 'protected_test_interval' in reasons


def test_selection_preprocessing_and_maturity_are_part_of_causality():
    for name in ('model_fit_until','preprocessing_until','selection_until','label_maturity_until'):
        r=record();r[name]=20220107
        assert name+'_not_before_decision' in forward_rejections(r,asof=20261117,
            expected_strategy='q5',contract_sha='a'*64,protected_intervals=())


def test_missing_after_fee_prediction_cannot_be_replaced_by_old_target():
    r=record();r.pop('predicted_after_fee_cvar');r['target_cvar']=.02
    reasons=forward_rejections(r,asof=20261117,expected_strategy='q5',contract_sha='d'*64,protected_intervals=())
    assert 'predicted_after_fee_cvar_missing_or_invalid' in reasons
    assert 'execution_contract_mismatch' in reasons
    assert 'evidence_missing:training' in reasons


def test_data_gate_never_accepts_only_proxy_or_identity_pass():
    with pytest.raises(ValueError):require_admission({'identity':'passed','price_basis':'unverified'},['identity','price_basis'])
    with pytest.raises(ValueError):require_admission({'identity':'passed'},['identity','trading_status'])
    require_admission({'identity':'passed','price_basis':'passed'},['identity','price_basis'])


def test_fake_evidence_hash_is_rejected(tmp_path):
    p=tmp_path/'evidence.json';p.write_text('{}')
    r=record();r['evidence']={'training':{'path':str(p),'sha256':'e'*64}}
    assert 'evidence_hash_mismatch:training' in forward_rejections(r,asof=20261117,
        expected_strategy='q5',contract_sha='a'*64,protected_intervals=())


def test_readonly_scanner_serializes_exchange_counts_and_preserves_source(tmp_path):
    import hashlib
    import importlib.util
    from pathlib import Path
    import pandas as pd
    script=Path(__file__).resolve().parents[2]/'scripts/audit_q5_data_admission.py'
    spec=importlib.util.spec_from_file_location('q5_admission_audit_test',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=tmp_path/'tiny.parquet'
    df=pd.DataFrame(dict(ts_code=['000001.SZ']*2,trade_date=['20231228','20231229'],
        open=[10.,11.],high=[10.,11.],low=[10.,11.],close=[10.,11.],vwap=[10.,11.],
        pct_chg=[0.,10.],volume=[100.,100.],amt=[1000.,1100.],turn=[1.,1.]))
    df.to_parquet(source,index=False,row_group_size=1)
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    result,aligned=module.scan_stocks(source,tmp_path,20231229)
    assert result['identity_structure']=='passed' and result['exchange_counts']=={'SZ':1}
    assert result['pct_vs_adjacent_close_over_50bps']==0 and aligned['passed']
    assert before==hashlib.sha256(source.read_bytes()).hexdigest()
