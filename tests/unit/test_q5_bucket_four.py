"""股票桶层、上层配置与独立账本审计的有意义回归。"""
import json
from pathlib import Path
import numpy as np
import pytest
from cvar_portfolio.q5_bucket_four.allocation import upper
from cvar_portfolio.q5_bucket_four.engine import check,run
from cvar_portfolio.q5_bucket_four.audit import audit
from cvar_portfolio.q5_hmm_four.data import reference_module
from test_q5_hmm_four import synthetic_inputs,scenarios


def fixture_inputs():
    x=synthetic_inputs()
    x.original,_=reference_module().modules()
    x.ranks=np.tile([.4,.9],(len(x.potential),1))
    x.state_index['single_cap']=.6
    return x


def cfg():
    return json.loads((Path(__file__).resolve().parents[2]/'configs/q5-bucket-four.json').read_text('utf-8'))


def test_upper_uses_external_raw_q5_budget_without_redefining_reference():
    r=scenarios(True);p=np.full(252,1/252)
    probe=upper(r,p,.7,1.,False)
    budget=(probe['reference_cvar']+probe['base_cvar'])/2
    n=upper(r,p,.7,budget,False);c=upper(r,p,.7,budget,True)
    assert n['budget']==c['budget']==budget
    assert c['cvar']<=budget+2e-6 and n['weights'][0]==c['weights'][0]==.7
    assert c['cash']==0 and c['weights'][2]<n['weights'][2]


def test_infeasible_defensive_endpoint_fails_without_stock_reduction():
    r=scenarios(True)
    with pytest.raises(ValueError,match='no feasible'):
        upper(r,np.full(252,1/252),.7,.01,True)


@pytest.mark.parametrize('tamper',[None,'lower_stock','lower_previous','upper_risk','cash','missing_day'])
def test_real_original_bucket_solver_and_independent_tamper_detection(tmp_path,tamper):
    x=fixture_inputs();c=cfg()
    gate=check(x,tmp_path,c);assert gate['path_dependent_precheck'] and gate['stock_targets']==4
    run(x,tmp_path,c)
    if tamper:
        path=tmp_path/('targets.jsonl' if tamper.startswith('lower') else 'C1.jsonl')
        rows=path.read_text('utf-8').splitlines()
        if tamper=='missing_day':rows.pop()
        else:
            at=1 if tamper.startswith('lower') else 0
            row=json.loads(rows[at])
            if tamper=='lower_stock':row['targets']['C1']['lower']['stock_weights']['A']+=.1
            if tamper=='lower_previous':row['targets']['C1']['lower']['previous']['A']+=.01
            if tamper=='upper_risk':row['diagnostics']['frozen_cvar']+=.01
            if tamper=='cash':row['ledger']['cash']+=1.
            rows[at]=json.dumps(row)
        path.write_text('\n'.join(rows)+'\n',encoding='utf-8')
        with pytest.raises((ValueError,StopIteration)):audit(x,tmp_path,c)
    else:
        result=audit(x,tmp_path,c)
        assert result['passed'] and result['gate_targets']==4
        assert all(v['max_cash_error']==0 for v in result['accounts'].values())
        targets=[json.loads(v) for v in (tmp_path/'targets.jsonl').read_text('utf-8').splitlines()]
        assert all(t['lower']['controlled'] for row in targets for t in row['targets'].values())
        assert any(abs(t['lower']['relative']['A']-.5)>1e-6 for t in targets[1]['targets'].values())


def test_future_prices_do_not_change_preexisting_stock_scenarios():
    x=fixture_inputs();before=x.returns(304,['A','B','511010.SH','518880.SH']).copy()
    x.prices[305:]*=2
    np.testing.assert_array_equal(before,x.returns(304,['A','B','511010.SH','518880.SH']))
