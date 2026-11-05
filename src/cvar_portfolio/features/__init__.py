"""Feature engineering for the CVaR portfolio research pipeline.

Modules:

* :mod:`cvar_portfolio.features.transforms` -- per-date winsorisation and
  cross-sectional z-score (design §9.2);
* :mod:`cvar_portfolio.features.stock` -- point-in-time weekly stock features
  and the frozen ``STOCK_FEATURE_NAMES`` consumed by Stage 3.

No module here writes to the raw parquet; the label column ``y_ret_1d`` is
never read (design §16).
"""

from __future__ import annotations

from .stock import (
    FEATURE_VERSION,
    REGIME_PROBABILITY_COLUMNS,
    STOCK_FEATURE_NAMES,
    build_weekly_stock_feature_table,
    build_weekly_stock_features,
)
from .transforms import winsorize_zscore_by_date, winsorize_zscore_diagnostics

__all__ = [
    "FEATURE_VERSION",
    "REGIME_PROBABILITY_COLUMNS",
    "STOCK_FEATURE_NAMES",
    "build_weekly_stock_feature_table",
    "build_weekly_stock_features",
    "winsorize_zscore_by_date",
    "winsorize_zscore_diagnostics",
]
