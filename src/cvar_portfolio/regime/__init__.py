"""Economic regime labels and diagnostics for the three-state market model.

Design §8.1 fixes how an arbitrary HMM numbering becomes an economic state:
per-state training-window conditional means of the market features are
z-scored **across the three states**, then combined into one risk score

``+z(vol20) - z(dd60) + z(extreme_decline) + z(dispersion) - z(ret5)
- z(advance_share)``

with ``dd60 = NAV / peak - 1 <= 0`` (a deeper drawdown is more negative, so the
minus sign makes it riskier). The highest score is ``stress``, the lowest
``low`` and the remaining state ``normal``. Because the score is a function of
each state's own means, permuting the raw ids cannot change the labels --
pinned by ``tests/unit/regime/test_state_mapping.py``.

Modules:

* :mod:`cvar_portfolio.regime.diagnostics` -- :class:`StateMap`,
  :func:`map_states_economically`, :class:`RegimeDiagnostics`,
  :func:`diagnose`;
* :mod:`cvar_portfolio.regime.hmm` -- the three-state diagonal Gaussian HMM
  (Baum-Welch EM, fixed seeds, forward-only filtering, degenerate-fit audit);
* :mod:`cvar_portfolio.regime.rules` -- the volatility/drawdown rule baseline;
* :mod:`cvar_portfolio.regime.walkforward` -- the monthly point-in-time
  coordinator, the only API that fits a regime model and emits probabilities.
"""

from __future__ import annotations

from .diagnostics import (
    RISK_FEATURE_ALIASES,
    SCORE_WEIGHTS,
    STATE_ORDER,
    RegimeDiagnostics,
    StateMap,
    StateMappingError,
    diagnose,
    map_states_economically,
)
from .hmm import (
    FittedRegimeModel,
    HMMFitAudit,
    RegimeSelection,
    filter_probabilities,
    fit_hmm,
    select_regime_model,
)
from .rules import RuleBaselineError, RuleConfig, rule_probabilities
from .walkforward import run_regime_walkforward

__all__ = [
    "RISK_FEATURE_ALIASES",
    "SCORE_WEIGHTS",
    "STATE_ORDER",
    "FittedRegimeModel",
    "HMMFitAudit",
    "RegimeDiagnostics",
    "RegimeSelection",
    "RuleBaselineError",
    "RuleConfig",
    "StateMap",
    "StateMappingError",
    "diagnose",
    "filter_probabilities",
    "fit_hmm",
    "map_states_economically",
    "rule_probabilities",
    "run_regime_walkforward",
    "select_regime_model",
]
