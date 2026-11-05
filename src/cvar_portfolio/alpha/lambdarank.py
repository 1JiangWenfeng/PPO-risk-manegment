"""LightGBM LambdaRank main model (design §9.1, plan Stage 3 Task 2).

One weekly ``signal_date`` is one query group, so the training panel is passed
to LightGBM in exactly its date-sorted row order with ``group`` equal to the
per-date row counts. :func:`~cvar_portfolio.alpha.base.assert_group_layout`
proves that the declared group sizes describe the frame's contiguous date
blocks before the booster exists; a layout that merely sums to the right row
count is rejected instead of mixing query groups.

Labels are the graded relevance integers ``0..19`` of design §9.1, and
``label_gain`` is ``2**relevance - 1`` for each bin of
``alpha.label_bins``, i.e. consistent with the 20-bin label range.

The hyperparameter grid, estimator count, early-stopping patience and random
state come from ``configs/main.yaml`` (``alpha.lambdarank``). The first grid
entry is the default parameter set; the walk-forward coordinator passes the
candidate it selected on validation folds explicitly. Early stopping is only
enabled when a validation dataset is supplied, in which case both the training
and the validation group sizes are forwarded to LightGBM.

Boosting is deterministic for a fixed seed (``deterministic=True``,
``force_row_wise=True``, one thread), which the unit tests pin: two fits with
the same configuration produce bit-identical scores.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import polars as pl

import lightgbm
from lightgbm import LGBMRanker

from ..config import ExperimentConfig
from ..contracts import COL_RELEVANCE_20
from .base import (
    AlphaModel,
    assert_group_layout,
    check_lightgbm_params,
    config_fingerprint8,
    design_matrix,
    feature_importance_frame,
    score_frame,
)

__all__ = ["LambdaRankModel", "relevance_label_gain"]

#: Marker used in the model id; the 8-hex suffix makes it traceable.
_MODEL_ID_PREFIX = "lambdarank"


def relevance_label_gain(label_bins: int) -> tuple[int, ...]:
    """``2**i - 1`` for ``i`` in ``0..label_bins-1`` (LightGBM gain schedule)."""
    if label_bins < 2:
        raise ValueError(f"label_bins must be at least 2, got {label_bins}")
    return tuple(2**index - 1 for index in range(label_bins))


def _labels(frame: pl.DataFrame, label_range: tuple[int, int]) -> np.ndarray:
    values = frame[COL_RELEVANCE_20].to_numpy()
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(
            f"{COL_RELEVANCE_20} must be an integer column for LambdaRank, got "
            f"{values.dtype}"
        )
    low, high = label_range
    if values.size and (values.min() < low or values.max() > high):
        raise ValueError(
            f"{COL_RELEVANCE_20} must lie in [{low}, {high}], got "
            f"[{values.min()}, {values.max()}]"
        )
    return values.astype(np.int64, copy=False)


class LambdaRankModel(AlphaModel):
    """LambdaRank reranker over weekly cross-sectional relevance labels."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        params: Mapping[str, float | int] | None = None,
    ) -> None:
        if not isinstance(config, ExperimentConfig):
            raise TypeError(
                "LambdaRankModel needs an ExperimentConfig, got "
                f"{type(config).__name__}"
            )
        model_config = config.alpha.lambdarank
        if model_config.objective != "lambdarank":
            raise ValueError(
                "config.alpha.lambdarank.objective must be 'lambdarank', got "
                f"{model_config.objective!r}"
            )
        if not model_config.grid:
            raise ValueError("config.alpha.lambdarank.grid must not be empty")
        self._params = check_lightgbm_params(
            model_config.grid[0] if params is None else params
        )
        self._n_estimators = model_config.n_estimators
        self._early_stopping_rounds = model_config.early_stopping_rounds
        self._random_state = model_config.random_state
        self._eval_at = tuple(model_config.eval_at)
        self._label_range = config.alpha.label_range
        self._label_gain = relevance_label_gain(config.alpha.label_bins)
        self._model_id = f"{_MODEL_ID_PREFIX}_{config_fingerprint8(self._identity())}"
        self._booster: LGBMRanker | None = None
        self._feature_names: tuple[str, ...] = ()

    # -- identity / diagnostics ---------------------------------------------
    def _identity(self) -> dict[str, Any]:
        return {
            "model": _MODEL_ID_PREFIX,
            "objective": "lambdarank",
            "params": {name: self._params[name] for name in sorted(self._params)},
            "n_estimators": self._n_estimators,
            "early_stopping_rounds": self._early_stopping_rounds,
            "random_state": self._random_state,
            "eval_at": list(self._eval_at),
            "label_range": list(self._label_range),
            "label_gain": list(self._label_gain),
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
                "LambdaRankModel must be fitted before feature_importance()"
            )
        return feature_importance_frame(
            self._booster.booster_.feature_importance(importance_type="gain"),
            self._booster.feature_importances_,
            self._feature_names,
        )

    # -- training ------------------------------------------------------------
    def _estimator(self) -> LGBMRanker:
        parameters: dict[str, Any] = {
            "objective": "lambdarank",
            "label_gain": list(self._label_gain),
            "n_estimators": self._n_estimators,
            "random_state": self._random_state,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 1,
            "verbosity": -1,
        }
        parameters.update(self._params)
        return LGBMRanker(**parameters)

    def fit(self, dataset, *, validation=None) -> "LambdaRankModel":
        """Fit on date-blocked query groups, optionally with early stopping.

        Args:
            dataset: Date-sorted training panel; its group layout is asserted
                against the frame before LightGBM is called.
            validation: Optional date-sorted panel used only for early stopping.
                Both its raw groups and the training groups are forwarded, and
                it must expose the same feature list.

        Returns:
            ``self``, so the call reads ``model.fit(train).score(valid)``.
        """
        sizes = assert_group_layout(dataset)
        feature_names = tuple(dataset.feature_names)
        matrix = design_matrix(dataset, feature_names)
        labels = _labels(dataset.frame, self._label_range)

        fit_kwargs: dict[str, Any] = {"group": list(sizes)}
        callbacks: list[Any] = []
        if validation is not None:
            validation_sizes = assert_group_layout(validation)
            validation_names = tuple(validation.feature_names)
            if validation_names != feature_names:
                raise ValueError(
                    "validation feature list differs from the training feature list: "
                    f"{list(validation_names)} vs {list(feature_names)}"
                )
            validation_matrix = design_matrix(validation, feature_names)
            validation_labels = _labels(validation.frame, self._label_range)
            fit_kwargs.update(
                eval_X=(matrix, validation_matrix),
                eval_y=(labels, validation_labels),
                eval_group=[list(sizes), list(validation_sizes)],
                eval_at=self._eval_at,
            )
            if self._early_stopping_rounds > 0:
                callbacks.append(
                    lightgbm.early_stopping(self._early_stopping_rounds, verbose=False)
                )

        booster = self._estimator()
        booster.fit(matrix, labels, callbacks=callbacks, **fit_kwargs)
        self._booster = booster
        self._feature_names = feature_names
        return self

    # -- scoring -------------------------------------------------------------
    def score(self, dataset) -> pl.DataFrame:
        if self._booster is None:
            raise RuntimeError(
                "LambdaRankModel must be fitted before score(); call fit(dataset) first"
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
