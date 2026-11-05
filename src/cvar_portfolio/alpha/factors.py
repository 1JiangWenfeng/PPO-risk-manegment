"""Fixed-factor baseline with frozen signs and equal weights (design §9.3).

The baseline is deliberately untrained: it exists to answer "did the learned
ranker add anything over a transparent factor blend?".

Contract
--------
* The factor set and the signs are exactly those of design §9.3 and may not be
  tuned: ``momentum_20/60/120`` is positive, ``return_5`` is negative
  (reversal), ``volatility_20/60``, ``max_drawdown_20/60`` and
  ``amihud_illiquidity_20`` are negative. A configuration that renames a factor
  or flips a sign raises instead of quietly producing an in-sample-tuned
  baseline.
* Each factor is converted to a **within-date** cross-sectional percentile
  first (average ranks over the stocks that have a valid value, so ties share a
  rank and a single-stock cross-section is neutral at 0.5). A negative-signed
  factor is then mirrored with ``1 - percentile``, so every transformed value
  is "higher is more attractive" in ``[0, 1]``.
* The score is the equal-weight mean of the available transformed factors.
  Missing values are excluded from that factor's percentile and do not
  contribute: they are never filled with zero. A stock without any valid factor
  receives a null raw score and is excluded downstream while keeping its row.
"""

from __future__ import annotations

import polars as pl

from ..config import AlphaConfig, ExperimentConfig
from ..contracts import COL_SIGNAL_DATE
from .base import AlphaModel, score_frame

__all__ = [
    "DESIGN_FACTOR_SIGNS",
    "FACTOR_FEATURE_COLUMNS",
    "FACTOR_MODEL_ID",
    "FixedFactorModel",
]

#: Frozen factor directions of design §9.3 (name -> +1 attractive when high).
DESIGN_FACTOR_SIGNS: dict[str, int] = {
    "momentum_20": 1,
    "momentum_60": 1,
    "momentum_120": 1,
    "return_5": -1,
    "volatility_20": -1,
    "volatility_60": -1,
    "max_drawdown_20": -1,
    "max_drawdown_60": -1,
    "amihud_illiquidity_20": -1,
}

#: Design factor name -> Stage 2 feature column
#: (:data:`cvar_portfolio.features.stock.STOCK_FEATURE_NAMES`).
FACTOR_FEATURE_COLUMNS: dict[str, str] = {
    "momentum_20": "ret_20",
    "momentum_60": "ret_60",
    "momentum_120": "ret_120",
    "return_5": "ret_5",
    "volatility_20": "vol_20",
    "volatility_60": "vol_60",
    "max_drawdown_20": "mdd_20",
    "max_drawdown_60": "mdd_60",
    "amihud_illiquidity_20": "amihud_20",
}

#: Version tag of the frozen factor specification (bump only with a design change).
FACTOR_MODEL_ID = "fixed_factor_v1"


def _percentile_expr(column: str) -> pl.Expr:
    """Within-date percentile of ``column`` in ``[0, 1]`` (null stays null)."""
    value = (
        pl.when(pl.col(column).is_not_null() & pl.col(column).is_finite())
        .then(pl.col(column))
        .otherwise(None)
    )
    rank = value.rank(method="average").over(COL_SIGNAL_DATE)
    count = value.count().over(COL_SIGNAL_DATE)
    return (
        pl.when(value.is_null())
        .then(None)
        .when(count > 1)
        .then((rank - 1.0) / (count - 1.0))
        # A single valid observation carries no cross-sectional information.
        .otherwise(0.5)
    )


class FixedFactorModel(AlphaModel):
    """Equal-weighted, sign-fixed factor blend (design §9.3)."""

    def __init__(self, config: ExperimentConfig | AlphaConfig) -> None:
        alpha = config.alpha if isinstance(config, ExperimentConfig) else config
        if not isinstance(alpha, AlphaConfig):
            raise TypeError(
                "FixedFactorModel needs an ExperimentConfig or AlphaConfig, got "
                f"{type(config).__name__}"
            )
        factors = tuple((factor.name, factor.sign) for factor in alpha.fixed_factors)
        unknown = sorted({name for name, _ in factors} - set(DESIGN_FACTOR_SIGNS))
        if unknown:
            raise ValueError(
                "fixed factor(s) outside design §9.3: "
                + ", ".join(unknown)
                + "; the baseline factor set is frozen"
            )
        missing = sorted(set(DESIGN_FACTOR_SIGNS) - {name for name, _ in factors})
        if missing:
            raise ValueError(
                "fixed factor configuration is missing design §9.3 factor(s): "
                + ", ".join(missing)
            )
        mismatched = sorted(
            name for name, sign in factors if DESIGN_FACTOR_SIGNS[name] != sign
        )
        if mismatched:
            raise ValueError(
                "fixed factor sign(s) differ from the frozen design §9.3 direction: "
                + ", ".join(
                    f"{name} (configured {dict(factors)[name]:+d}, "
                    f"design {DESIGN_FACTOR_SIGNS[name]:+d})"
                    for name in mismatched
                )
                + "; signs must not be tuned"
            )
        self._factors = factors
        self._fitted = False

    @property
    def model_id(self) -> str:
        return FACTOR_MODEL_ID

    @property
    def factors(self) -> tuple[tuple[str, int], ...]:
        """Configured ``(name, sign)`` pairs in configuration order."""
        return self._factors

    def factor_weights(self) -> pl.DataFrame:
        """Diagnostic table of the equal-weighted blend."""
        weight = 1.0 / len(self._factors)
        return pl.DataFrame(
            {
                "factor": [name for name, _ in self._factors],
                "feature": [FACTOR_FEATURE_COLUMNS[name] for name, _ in self._factors],
                "sign": [sign for _, sign in self._factors],
                "weight": [weight] * len(self._factors),
            },
            schema_overrides={"weight": pl.Float64},
        )

    def _require_columns(self, dataset) -> None:
        frame = dataset.frame
        missing = [
            FACTOR_FEATURE_COLUMNS[name]
            for name, _ in self._factors
            if FACTOR_FEATURE_COLUMNS[name] not in frame.columns
        ]
        if missing:
            raise ValueError(
                "alpha dataset is missing fixed-factor column(s): "
                + ", ".join(sorted(set(missing)))
            )

    def fit(self, dataset) -> "FixedFactorModel":
        """Validate the factor columns; there is nothing to estimate."""
        self._require_columns(dataset)
        self._fitted = True
        return self

    def score(self, dataset) -> pl.DataFrame:
        if not self._fitted:
            raise RuntimeError(
                "FixedFactorModel must be fitted before score(); call fit(dataset) first"
            )
        self._require_columns(dataset)
        frame = dataset.frame

        signed_columns: list[str] = []
        expressions: list[pl.Expr] = []
        for index, (name, sign) in enumerate(self._factors):
            percentile = _percentile_expr(FACTOR_FEATURE_COLUMNS[name])
            signed = percentile if sign > 0 else 1.0 - percentile
            alias = f"_factor_{index}"
            expressions.append(signed.alias(alias))
            signed_columns.append(alias)

        if expressions:
            prepared = frame.with_columns(expressions)
            raw = prepared.select(
                pl.mean_horizontal(
                    [pl.col(column) for column in signed_columns], ignore_nulls=True
                ).alias("_raw")
            )["_raw"].to_numpy()
        else:  # pragma: no cover - the frozen design always has factors
            raw = [None] * frame.height
        return score_frame(dataset, raw, self.model_id)
