"""固定HMM股票的配置层数学性质，不使用真实评价收益选参。"""
import numpy as np
import pytest

from cvar_portfolio.q5_hmm_four.allocation import allocate
from cvar_portfolio.q5_four_bucket.audit import tail


def scenarios(gold_bad):
    t = np.arange(252)
    stock = np.where(t%20==0,-.10,.002)
    bond = np.where(t%20==0,-.001,.0002)+np.sin(t)*.00005
    gold = (np.where(t%20==0,-.15,.001) if gold_bad else -stock*.5)+np.cos(t)*.0004
    return np.column_stack((stock,bond,gold))


def test_binding_keeps_stock_and_moves_gold_to_feasible_defensive_mix():
    r = scenarios(True);p = np.full(252,1/252)
    direct = allocate(r,p,.7,False)
    result = allocate(r,p,.7,True)
    assert direct['base_cvar']>direct['budget']
    assert result['weights'][0]==.7 and result['cash']==0
    assert result['weights'][2]<direct['weights'][2]
    assert result['cvar']<=result['budget']+1e-12
    assert abs(tail(-(r@np.asarray(result['weights'])),p)-result['budget'])<1e-10


def test_hedging_gold_leaves_nonbinding_base_unchanged():
    r = scenarios(False);p = np.full(252,1/252)
    n0,c1 = allocate(r,p,.6,False),allocate(r,p,.6,True)
    assert c1['base_cvar']<c1['budget']
    assert n0['weights']==c1['weights'] and not c1['binding']


@pytest.mark.parametrize('equity',[0.,.6,.85,.9999689486633606,1.])
def test_dynamic_reference_always_provides_full_investment_feasibility(equity):
    r = scenarios(True);p = np.full(252,1/252)
    result = allocate(r,p,equity,True)
    assert result['weights'][0]==equity
    assert abs(sum(result['weights'])-1)<1e-12 and min(result['weights'])>=0
    assert result['cash']==0 and result['cvar']<=result['budget']+1e-12


def test_selected_weight_is_closest_feasible_grid_point_without_reducing_stock():
    r = scenarios(True);p = np.full(252,1/252);e=.75
    result = allocate(r,p,e,True)
    base = np.asarray(result['base'])
    grid = np.linspace(0,base[2],301)
    feasible = [g for g in grid if tail(-(r@np.array([e,1-e-g,g])),p)<=result['budget']+1e-14]
    assert feasible
    assert result['weights'][2]>=max(feasible)-1e-10
    assert result['weights'][2]-max(feasible)<=base[2]/300+1e-10


def test_bad_shape_and_nonfinite_input_rejected():
    with pytest.raises(ValueError):
        allocate(np.zeros((251,3)),np.full(251,1/251),.7,True)
    r=scenarios(True);r[0,0]=np.nan
    with pytest.raises(ValueError):
        allocate(r,np.full(252,1/252),.7,True)


def synthetic_inputs():
    import pandas as pd
    from cvar_portfolio.q5_hmm_four.data import Inputs

    class Synthetic:
        basket=Inputs.basket
        returns=Inputs.returns
        snapshot=Inputs.snapshot
        quotes=Inputs.quotes

        def probabilities(self,day):
            return np.full(252,1/252)

        def flags(self,day,codes):
            return dict.fromkeys(codes,True),dict.fromkeys(codes,True)

    x=Synthetic()
    x.dates=pd.bdate_range('2022-01-03',periods=320).strftime('%Y%m%d').astype(np.int64).to_numpy()
    x.stocks=['A','B'];x.codes=['A','B','511010.SH','518880.SH']
    x.positions={c:i for i,c in enumerate(x.codes)};x.stock_positions={'A':0,'B':1}
    t=np.arange(320)
    ret=np.column_stack((np.sin(t)*.01+.0003,np.cos(t)*.009+.0001,
                         np.sin(t*.7)*.0005+.0001,np.cos(t*.2)*.008+.0002))
    x.prices=100*np.cumprod(1+ret,axis=0)
    x.forward=np.vstack((x.prices[1:,:2]/x.prices[:-1,:2]-1,np.full((1,2),np.nan)))
    x.days=np.arange(300,310);x.potential=np.arange(299,310);x.first=299
    x.signal_rows=np.array([299,304]);x.q=np.tile([.5,.5],(11,1))
    x.probabilities_array=np.full((320,3),1/3)
    x.state_index=pd.DataFrame({'hybrid_stock':.7,'fit_cutoff':np.r_[20211231,x.dates[:-1]]},index=x.dates)
    x.reference_budgets=pd.Series(dtype=float)
    return x


@pytest.mark.parametrize('tamper',[None,'cash','risk','gate_equity','missing_day'])
def test_full_synthetic_pair_and_independent_tamper_rejection(tmp_path,tamper):
    import json
    from pathlib import Path
    from cvar_portfolio.q5_hmm_four.engine import check,run
    from cvar_portfolio.q5_hmm_four.audit import audit
    cfg=json.loads((Path(__file__).resolve().parents[2]/'configs/q5-hmm-four-experiment2.json').read_text('utf-8'))
    inputs=synthetic_inputs()
    check(inputs,tmp_path,cfg);run(inputs,tmp_path,cfg)
    if tamper:
        path=tmp_path/('gate.jsonl' if tamper=='gate_equity' else 'C1.jsonl')
        lines=path.read_text('utf-8').splitlines()
        if tamper=='missing_day':
            lines.pop()
        else:
            row=json.loads(lines[0])
            if tamper=='cash':row['ledger']['cash']+=1
            if tamper=='risk':row['diagnostics']['frozen_cvar']+=.01
            if tamper=='gate_equity':row['snapshot']['equity']-=.1
            lines[0]=json.dumps(row)
        path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        with pytest.raises((ValueError,StopIteration)):
            audit(inputs,tmp_path,cfg)
    else:
        result=audit(inputs,tmp_path,cfg)
        assert result['passed']
        assert all(v['days']==10 and v['signals']==2 and v['max_cash_error']==0 for v in result['accounts'].values())
