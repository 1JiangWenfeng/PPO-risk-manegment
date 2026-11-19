import numpy as np
import pytest
from cvar_portfolio.etf_rotation.risk_overlay import (
    buffered_groups, tail_loss, volatility_budget, project_cvar,
)


def test_fractional_tail_not_quantile_slice():
    assert tail_loss([10,8,2,1,0], .7) == pytest.approx((10+.5*8)/1.5)


def test_buffer_uses_current_holdings_and_exits_rank_six():
    ranked = list('abcdefg')
    assert buffered_groups(ranked, {'d','f'}) == ['d','a','b']
    assert buffered_groups(ranked, set()) == ['a','b','c']
    assert buffered_groups(['a'], {'d'}) == ['a']


def test_vol_cap_and_missing_window_are_explicit():
    R = np.tile([[-.02],[.02]], (30,1))
    equity,sigma = volatility_budget(1., np.array([1.]), R)
    assert equity*sigma == pytest.approx(.10)
    assert volatility_budget(1., [1.], R[:-1]) == (0.,None)


def test_cvar_projection_controls_correlated_loss_with_cash():
    R = np.tile([[-.1,-.1,0.],[.01,.01,0.]], (100,1))
    w,info = project_cvar(R,[.5,.5,0],[0,0,1],[0,0,0],[.5,.5,1],
                         [1,1,0],1,{'a':[0],'b':[1]},.02)
    assert w[:2].sum() == pytest.approx(.2)
    assert w[2] == pytest.approx(.8)
    assert info['cvar'] <= .020001


def test_locked_infeasibility_is_not_hidden_by_cash():
    R = np.tile([[-.1,0.]], (200,1))
    with pytest.raises(ValueError, match='risk_projection_failed'):
        project_cvar(R,[.5,.5],[.5,.5],[.5,0],[.5,1],[1,0],1,{'a':[0]},.01)


def test_old_asset_cannot_be_increased_and_group_cap_applies_to_both_codes():
    R = np.zeros((200,3))
    w,_ = project_cvar(R,[.8,.2,0],[.1,.2,.7],[0,0,0],[.1,1,1],
                      [1,1,0],1,{'a':[0,1]},.01)
    assert w[0] <= .100001
    assert sum(w[:2]) <= .500001
