import numpy as np
import pytest

from cvar_portfolio.multiasset_ppo.hmm_mapping import stock_preference, MappedHMM


@pytest.mark.parametrize("p,expected", [([1, 0, 0], 1), ([0, 1, 0], .75),
                                        ([0, 0, 1], .5), ([.2, .5, .3], .725)])
def test_new_anchor_and_mixture(p, expected):
    assert stock_preference(p, [1, .75, .5], False, .75) == pytest.approx(expected)


def test_red_cap_does_not_raise_a_low_preference():
    assert stock_preference([1, 0, 0], [1, .75, .5], True, .75) == .75
    assert stock_preference([0, 0, 1], [1, .75, .5], True, .75) == .5


@pytest.mark.parametrize("p", [[.2, .3, .4], [1.1, -.1, 0], [np.nan, 0, 1]])
def test_invalid_probabilities_rejected(p):
    with pytest.raises(ValueError):
        stock_preference(p, [1, .75, .5], False, .75)


def test_only_lagged_probability_used_and_budget_untouched():
    from types import SimpleNamespace
    import pandas as pd
    base = SimpleNamespace(probs=np.array([[0, 0, 1], [1, 0, 0]]),
                           states=pd.DataFrame({"alert": ["green", "red"]}))
    context = (np.arange(180).reshape(60, 3)/10000, None, .6, .05, .0123)
    market = SimpleNamespace(base=base, context=lambda day: context)
    env = object.__new__(MappedHMM)
    env.market, env.day, env.anchors, env.red_cap = market, 1, [1, .75, .5], .75
    preference = env.allocation_preference(None)
    assert preference[0] == .5 and preference.sum() == pytest.approx(1)
    assert context[2:] == (.6, .05, .0123)
    assert env.cvar_buffer == 0
