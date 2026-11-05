"""LightGBM regression ablation on the continuous executable return (design §9.3).

The ablation must predict the **continuous** ``forward_vwap_return`` of the same
week, not the 20-bin relevance label, so that a later comparison with
LambdaRank isolates the learning objective rather than the target. The output
is ranked exactly like the ranker output: within-date percentile with the same
tie-break, so Top-50 selection is identical across models (global constraint of
the Stage 3 plan).

Feature list, seed handling, early stopping and the deterministic boosting
switches are shared with :class:`~cvar_portfolio.alpha.lambdarank.LambdaRankModel`;
the hyperparameter grid lives in ``configs/main.yaml`` (``alpha.regression``).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import polars as pl

import lightgbm
from lightgbm import LGBMRegressor

from ..config import ExperimentConfig
from ..contracts import COL_FORWARD_VWAP_RETURN
from .base import (
    AlphaModel,
    assert_group_layout,
    check_lightgbm_params,
    config_fingerprint8,
    design_matrix,
    feature_importance_frame,
    score_frame,
)

__all__ = ["RegressionModel"]

_MODEL_ID_PREFIX = "regression"


def _target(frame: pl.DataFrame) -> np.ndarray:
    values = np.asarray(frame[COL_FORWARD_VWAP_RETURN].to_numpy(), dtype=np.float64)
    if values.size and not np.isfinite(values).all():
        raise ValueError(
            f"{COL_FORWARD_VWAP_RETURN} must be finite for regression; "
            f"{int((~np.isfinite(values)).sum())} value(s) are null or non-finite"
        )
    return values


class RegressionModel(AlphaModel):
    """Continuous-return LightGBM ablation of the LambdaRank main model."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        params: Mapping[str, float | int] | None = None,
    ) -> None:
        if not isinstance(config, ExperimentConfig):
            raise TypeError(
                "RegressionModel needs an ExperimentConfig, got "
                f"{type(config).__name__}"
            )
        model_config = config.alpha.regression
        if model_config.objective != "regression":
            raise ValueError(
                "config.alpha.regression.objective must be 'regression', got "
                f"{model_config.objective!r}"
            )
        if not model_config.grid:
            raise ValueError("config.alpha.regression.grid must not be empty")
        self._params = check_lightgbm_params(
            model_config.grid[0] if params is None else params
        )
        self._n_estimators = model_config.n_estimators
        self._early_stopping_rounds = model_config.early_stopping_rounds
        self._random_state = model_config.random_state
        self._model_id = f"{_MODEL_ID_PREFIX}_{config_fingerprint8(self._identity())}"
        self._booster: LGBMRegressor | None = None
        self._feature_names: tuple[str, ...] = ()

    # -- identity / diagnostics ---------------------------------------------
    def _identity(self) -> dict[str, Any]:
        return {
            "model": _MODEL_ID_PREFIX,
            "objective": "regression",
            "target": COL_FORWARD_VWAP_RETURN,
            "params": {name: self._params[name] for name in sorted(self._params)},
            "n_estimators": self._n_estimators,
            "early_stopping_rounds": self._early_stopping_rounds,
            "random_state": self._random_state,
        }

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def params(self) -> Mapping[str, float | int]:
        """Frozen LightGBM parameter set used by :meth:`fit`."""
        return dict(self._params)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Feature order pinned at fit time."""
        return self._feature_names

    @property
    def best_iteration(self) -> int:
        """Early-stopping best iteration, or ``0`` when early stopping was off."""
        if self._booster is None:
            return 0
        return int(self._booster.best_iteration_ or 0)

    def feature_importance(self) -> pl.DataFrame:
        """``feature / gain / split`` table of the fitted booster."""
        if self._booster is None:
            raise RuntimeError(
                "RegressionModel must be fitted before feature_importance()"
            )
        return feature_importance_frame(
            self._booster.booster_.feature_importance(importance_type="gain"),
            self._booster.feature_importances_,
            self._feature_names,
        )

    # -- training ------------------------------------------------------------
    def _estimator(self) -> LGBMRegressor:
        parameters: dict[str, Any] = {
            "objective": "regression",
            "eval_metric": "l2",
            "n_estimators": self._n_estimators,
            "random_state": self._random_state,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 1,
            "verbosity": -1,
        }
        parameters.update(self._params)
        return LGBMRegressor(**parameters)

    def fit(self, dataset, *, validation=None) -> "RegressionModel":
        """Fit on the continuous forward VWAP return, optionally with early stopping.

        Args:
            dataset: Date-sorted training panel; the group layout is asserted so
                a misaligned date block cannot silently mix retraining months.
            validation: Optional date-sorted panel used only for early stopping.

        Returns:
            ``self``.
        """
        assert_group_layout(dataset)
        feature_names = tuple(dataset.feature_names)
        matrix = design_matrix(dataset, feature_names)
        target = _target(dataset.frame)

        fit_kwargs: dict[str, Any] = {}
        callbacks: list[Any] = []
        if validation is not None:
            assert_group_layout(validation)
            validation_names = tuple(validation.feature_names)
            if validation_names != feature_names:
                raise ValueError(
                    "validation feature list differs from the training feature list: "
                    f"{list(validation_names)} vs {list(feature_names)}"
                )
            validation_matrix = design_matrix(validation, feature_names)
            fit_kwargs.update(
                eval_X=(matrix, validation_matrix),
                eval_y=(target, _target(validation.frame)),
            )
            if self._early_stopping_rounds > 0:
                callbacks.append(
                    lightgbm.early_stopping(self._early_stopping_rounds, verbose=False)
                )

        booster = self._estimator()
        booster.fit(matrix, target, callbacks=callbacks, **fit_kwargs)
        self._booster = booster
        self._feature_names = feature_names
        return self

    # -- scoring -------------------------------------------------------------
    def score(self, dataset) -> pl.DataFrame:
        if self._booster is None:
            raise RuntimeError(
                "RegressionModel must be fitted before score(); call fit(dataset) first"
            )
        feature_names = tuple(dataset.feature_names)
        if feature_names != self._feature_names:
            raise ValueError(
                "scoring feature list differs from the fitted feature list: "
                f"{list(feature_names)} vs {list(self._feature_names)}"
            )
        matrix = design_matrix(dataset, feature_names)
        best_iteration = self.best_iteration
        raw = self._booster.predict(
            matrix, num_iteration=best_iteration if best_iteration > 0 else None
        )
        return score_frame(dataset, raw, self._model_id)
