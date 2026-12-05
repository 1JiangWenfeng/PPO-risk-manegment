import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from audit_joint_cost import trade_cost
from cvar_portfolio.q5_multiasset.contracts import AccountState,FrozenOrder
from cvar_portfolio.q5_multiasset.execution import execute_order

@pytest.mark.parametrize('code',['stock','bond','Au99.99'])
def test_both_sides_and_all_asset_types_use_ten_bp(code):
    cfg={'cost_per_side':.001,'unit_step':1e-8}
    state=AccountState(20240101,{},1000000.,1000000.)
    order=FrozenOrder(20240101,20240102,{code:100.},'test','test',0.)
    buy=execute_order(state,order,{code:100.},{code:True},{code:True},20240102,cfg)
    assert buy.orders[0]['fee']==pytest.approx(10.)
    order=FrozenOrder(20240102,20240103,{code:-100.},'test','test',1.)
    sell=execute_order(buy.state,order,{code:100.},{code:True},{code:True},20240103,cfg)
    assert sell.orders[0]['fee']==pytest.approx(10.)
    assert sell.state.cash==pytest.approx(999980.)
    assert sell.orders[0]['fee']==trade_cost(-10000.,.001)

def test_no_trade_has_no_fee_and_rejects_bad_rate():
    assert trade_cost(0,.001)==0
    with pytest.raises(ValueError):trade_cost(10,-.001)
