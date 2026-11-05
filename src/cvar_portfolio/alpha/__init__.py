"""Alpha (stock-ranking) layer: datasets, temporal folds and ranking metrics.

Design §9 ranks the point-in-time model universe every week and design §10
evaluates three one-year-ahead folds. This package owns the two contracts both
halves of Stage 3 share:

* :mod:`cvar_portfolio.alpha.dataset` -- :func:`build_alpha_dataset` joins
  Stage 1 labels, Stage 2 features, regime probabilities and the weekly
  universe into a date-sorted :class:`AlphaDataset` whose ``group_sizes`` match
  the LightGBM query groups exactly; :meth:`AlphaDataset.training_slice`
  enforces the retraining cutoff (a label must have exited before
  ``as_of_date``); :func:`make_annual_folds` derives the three folds with a
  purge measured in market trading dates.
* :mod:`cvar_portfolio.alpha.metrics` -- :func:`ranking_metrics` returns
  NDCG@k, weekly Rank IC, ICIR and the IC hit rate per validation frame.

Nothing here reads the final-test period: the fold builder raises if a
validation window would start in 2024 or later (design §16).
"""

from __future__ import annotations

from .dataset import (
    ALPHA_DATASET_VERSION,
    ANNUAL_FOLD_COUNT,
    MIN_GROUP_SIZE,
    AlphaDataset,
    TemporalFold,
    build_alpha_dataset,
    make_annual_folds,
)
from .metrics import (
    DEFAULT_LABEL_COLUMN,
    RELEVANCE_COLUMN,
    GroupRanking,
    RankingMetrics,
    ranking_metrics,
)

__all__ = [
    "ALPHA_DATASET_VERSION",
    "ANNUAL_FOLD_COUNT",
    "DEFAULT_LABEL_COLUMN",
    "GroupRanking",
    "MIN_GROUP_SIZE",
    "RELEVANCE_COLUMN",
    "AlphaDataset",
    "RankingMetrics",
    "TemporalFold",
    "build_alpha_dataset",
    "make_annual_folds",
    "ranking_metrics",
]
