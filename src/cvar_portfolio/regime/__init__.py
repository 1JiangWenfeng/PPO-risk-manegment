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
  :func:`diagnose`.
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

__all__ = [
    "RISK_FEATURE_ALIASES",
    "SCORE_WEIGHTS",
    "STATE_ORDER",
    "RegimeDiagnostics",
    "StateMap",
    "StateMappingError",
    "diagnose",
    "map_states_economically",
]
