"""Point-in-time alpha dataset and the annual fold schedule (design §6, §9, §10).

The dataset builder is the only place where Stage 1 labels, Stage 2 stock
features, the point-in-time regime probabilities and the weekly universe meet.
It fails loudly on every ambiguity instead of repairing data:

* the ``(signal_date, ts_code)`` join between stock features and labels must be
  strictly one-to-one -- duplicate keys on either side raise
  :class:`~cvar_portfolio.contracts.DataContractError` and a join that would
  fan out is re-checked against both anti-joins;
* a signal date without a regime row is a hard error, because the three state
  probabilities are model features (design §9.2) and silently dropping them
  would change the research design;
* ``relevance_20`` must be an integer inside ``config.alpha.label_range``
  (``0..19``); a float label, a null or an out-of-range value raises;
* a stock-week whose required features are null, NaN or infinite is dropped and
  audited, and its query group survives when at least :data:`MIN_GROUP_SIZE`
  valid labels remain (design §6: never delete a whole date for a bad member);
* groups below :data:`MIN_GROUP_SIZE` are dropped and audited; their ``count``
  is the number of rows still present at that point, so a date whose rows were
  all removed earlier is recorded with ``0`` instead of vanishing.

Every drop therefore lands in :attr:`AlphaDataset.audit` (``signal_date``,
``reason``, ``count``) and each row appears under exactly one reason: the
``count`` values of the different reasons never double-count a row. The
surviving frame is sorted by
``(signal_date, ts_code)`` with :attr:`AlphaDataset.group_sizes` describing the
consecutive date blocks in exactly that order -- the layout LightGBM needs for
``group`` lengths.

``training_slice`` enforces the retraining cutoff rule of design §10.2: only
labels whose ``exit_date`` is **strictly earlier** than ``as_of_date`` may be
trained on, because a label whose exit VWAP is not yet known is future
information even when its signal date is old enough. ``max_years`` additionally
truncates by calendar years (not 365-day blocks), which is the six-year cap of
design §10.2.

``make_annual_folds`` derives the three one-year-ahead folds from
``config.folds`` and the **trading calendar**: the purge is measured in market
trading dates between the last training label's exit and the first validation
signal date. Because a training label can exit after the nominal ``train_end``
(a signal on the last trading day of December exits in January), the fold walks
back to the latest training signal whose label still leaves at least
``config.folds.purge_trading_days`` trading dates before validation; every fold
exposes the resulting ``purge_dates`` and raises if fewer than five trading
dates can be found or if a validation window would start inside the locked
final-test period.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Iterable, Sequence

import polars as pl

from ..config import ExperimentConfig, FoldsConfig
from ..contracts import (
    COL_ELIGIBLE,
    COL_ENTRY_DATE,
    COL_EXIT_DATE,
    COL_FORWARD_VWAP_RETURN,
    COL_IS_SIGNAL_DATE,
    COL_NEXT_TRADE_DATE,
    COL_RELEVANCE_20,
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
    COL_TS_CODE,
    DataContractError,
)
from ..data.calendar import to_date_expr
from ..features.stock import REGIME_PROBABILITY_COLUMNS, STOCK_FEATURE_NAMES

__all__ = [
    "ALPHA_DATASET_VERSION",
    "ANNUAL_FOLD_COUNT",
    "AUDIT_COLUMNS",
    "AUDIT_GROUP_TOO_SMALL",
    "AUDIT_INVALID_FEATURE",
    "AUDIT_INVALID_LABEL",
    "AUDIT_MISSING_FEATURE",
    "AUDIT_MISSING_LABEL",
    "AUDIT_MISSING_REGIME",
    "AUDIT_UNIVERSE_INELIGIBLE",
    "AlphaDataset",
    "MIN_GROUP_SIZE",
    "TemporalFold",
    "build_alpha_dataset",
    "make_annual_folds",
]

#: Version tag of the dataset contract (written into every manifest).
ALPHA_DATASET_VERSION = "alpha_dataset_v1"

#: Design §9.1: one query group per weekly signal date, and a cross-sectional
#: rank needs at least two members.
MIN_GROUP_SIZE = 2

#: Design §10.2 fixes exactly three one-year-ahead folds.
ANNUAL_FOLD_COUNT = 3

#: Drop-reason vocabulary of :attr:`AlphaDataset.audit`.
AUDIT_UNIVERSE_INELIGIBLE = "universe_ineligible"
AUDIT_MISSING_LABEL = "missing_label_row"
AUDIT_MISSING_FEATURE = "missing_feature_row"
AUDIT_MISSING_REGIME = "missing_regime"
AUDIT_INVALID_FEATURE = "nonfinite_feature"
AUDIT_INVALID_LABEL = "nonfinite_label"
AUDIT_GROUP_TOO_SMALL = "group_below_min_labels"

#: Fixed column order of the audit ledger.
AUDIT_COLUMNS: tuple[str, ...] = (COL_SIGNAL_DATE, "reason", "count")

_KEYS: tuple[str, str] = (COL_SIGNAL_DATE, COL_TS_CODE)
_MODEL_FEATURE_NAMES: tuple[str, ...] = (*STOCK_FEATURE_NAMES, *REGIME_PROBABILITY_COLUMNS)
_DATASET_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    COL_ENTRY_DATE,
    COL_EXIT_DATE,
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
    *_MODEL_FEATURE_NAMES,
)
_LABEL_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    COL_ENTRY_DATE,
    COL_EXIT_DATE,
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
)
_CALENDAR_COLUMNS: tuple[str, ...] = (
    COL_TRADE_DATE,
    COL_IS_SIGNAL_DATE,
    COL_NEXT_TRADE_DATE,
)


# --------------------------------------------------------------------------- #
# Audit helpers
# --------------------------------------------------------------------------- #
def _empty_audit() -> pl.DataFrame:
    return pl.DataFrame(
        schema={COL_SIGNAL_DATE: pl.Date, "reason": pl.String, "count": pl.Int64}
    )


def _audit_counts(frame: pl.DataFrame, reason: str) -> list[tuple[date, str, int]]:
    """One ``(signal_date, reason, count)`` record per date of ``frame``."""
    if frame.height == 0:
        return []
    return [
        (row[COL_SIGNAL_DATE], reason, int(row["count"]))
        for row in frame.group_by(COL_SIGNAL_DATE)
        .agg(pl.len().cast(pl.Int64).alias("count"))
        .sort(COL_SIGNAL_DATE)
        .iter_rows(named=True)
    ]


def _audit_frame(records: Iterable[tuple[date, str, int]]) -> pl.DataFrame:
    rows = list(records)
    if not rows:
        return _empty_audit()
    return pl.DataFrame(
        rows,
        schema={COL_SIGNAL_DATE: pl.Date, "reason": pl.String, "count": pl.Int64},
        orient="row",
    ).sort([COL_SIGNAL_DATE, "reason"])


# --------------------------------------------------------------------------- #
# Input normalisation
# --------------------------------------------------------------------------- #
def _require_mapping(frame: Any, name: str) -> pl.DataFrame:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} must be a polars DataFrame, got {type(frame).__name__}")
    return frame


def _check_columns(frame: pl.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataContractError(
            f"{name} is missing required column(s): " + ", ".join(missing)
        )


def _check_numeric(frame: pl.DataFrame, columns: Sequence[str], name: str) -> None:
    schema = frame.collect_schema()
    non_numeric = [column for column in columns if not schema[column].is_numeric()]
    if non_numeric:
        raise DataContractError(
            f"{name} column(s) {', '.join(non_numeric)} must be numeric"
        )


def _parse_dates(frame: pl.DataFrame, columns: Sequence[str], name: str) -> pl.DataFrame:
    parsed = frame.with_columns(
        [to_date_expr(column).alias(column) for column in columns]
    )
    for column in columns:
        nulls = parsed[column].null_count()
        if nulls:
            raise DataContractError(
                f"{name} has {nulls} unparsable {column!r} value(s)"
            )
    return parsed


def _reject_duplicate_keys(frame: pl.DataFrame, name: str) -> None:
    duplicates = (
        frame.group_by(list(_KEYS))
        .len()
        .filter(pl.col("len") > 1)
        .sort(pl.col("len"), descending=True)
    )
    if duplicates.height:
        first = duplicates.row(0, named=True)
        raise DataContractError(
            f"{name} has {duplicates.height} duplicate (signal_date, ts_code) key(s); "
            f"first {first[COL_SIGNAL_DATE]} {first[COL_TS_CODE]} appears {first['len']} times"
        )


def _normalize_features(features: pl.DataFrame) -> pl.DataFrame:
    _require_mapping(features, "features")
    _check_columns(features, (COL_SIGNAL_DATE, COL_TS_CODE, *STOCK_FEATURE_NAMES), "features")
    _check_numeric(features, STOCK_FEATURE_NAMES, "features")
    frame = features.select(COL_SIGNAL_DATE, COL_TS_CODE, *STOCK_FEATURE_NAMES)
    frame = _parse_dates(frame, (COL_SIGNAL_DATE,), "features")
    frame = frame.with_columns(
        [pl.col(column).cast(pl.Float64) for column in STOCK_FEATURE_NAMES]
    )
    _reject_duplicate_keys(frame, "features")
    return frame


def _integer_labels(series: pl.Series, label_range: tuple[int, int]) -> pl.Series:
    """Return ``series`` as ``Int64`` relevance labels within ``label_range``."""
    low, high = label_range
    if series.null_count():
        raise DataContractError(
            f"{COL_RELEVANCE_20} has {series.null_count()} null value(s); the graded "
            "relevance label must be an integer for every row"
        )
    if series.dtype.is_integer():
        values = series.cast(pl.Int64)
    elif series.dtype.is_numeric():
        non_integral = series.filter(
            ~series.is_finite() | (series != series.round(0))
        )
        if non_integral.len():
            raise DataContractError(
                f"{COL_RELEVANCE_20} must be integral; {non_integral.len()} value(s) are "
                f"fractional or non-finite, first {non_integral.head(1).to_list()[0]!r}"
            )
        values = series.cast(pl.Int64)
    else:
        raise DataContractError(
            f"{COL_RELEVANCE_20} must be an integer column, got {series.dtype}"
        )
    out_of_range = values.filter((values < low) | (values > high))
    if out_of_range.len():
        raise DataContractError(
            f"{COL_RELEVANCE_20} must lie in [{low}, {high}]; "
            f"{out_of_range.len()} value(s) are outside, first "
            f"{out_of_range.head(1).to_list()[0]!r}"
        )
    return values


def _normalize_labels(
    labels: pl.DataFrame, label_range: tuple[int, int]
) -> pl.DataFrame:
    _require_mapping(labels, "labels")
    _check_columns(labels, _LABEL_COLUMNS, "labels")
    _check_numeric(labels, (COL_FORWARD_VWAP_RETURN, COL_RELEVANCE_20), "labels")
    frame = labels.select(list(_LABEL_COLUMNS))
    frame = _parse_dates(frame, (COL_SIGNAL_DATE, COL_ENTRY_DATE, COL_EXIT_DATE), "labels")
    frame = frame.with_columns(
        pl.col(COL_FORWARD_VWAP_RETURN).cast(pl.Float64),
        _integer_labels(frame[COL_RELEVANCE_20], label_range).alias(COL_RELEVANCE_20),
    )
    late = frame.filter(pl.col(COL_ENTRY_DATE) <= pl.col(COL_SIGNAL_DATE))
    if late.height:
        raise DataContractError(
            f"{late.height} label(s) enter at or before their signal date; the trading "
            "calendar must be strictly forward looking (design §6)"
        )
    early_exit = frame.filter(pl.col(COL_EXIT_DATE) <= pl.col(COL_ENTRY_DATE))
    if early_exit.height:
        raise DataContractError(
            f"{early_exit.height} label(s) exit at or before their entry date; the label "
            "span must be at least one trading week (design §6)"
        )
    _reject_duplicate_keys(frame, "labels")
    return frame


def _normalize_regime(regime_probs: pl.DataFrame) -> pl.DataFrame:
    _require_mapping(regime_probs, "regime_probs")
    required = (COL_SIGNAL_DATE, *REGIME_PROBABILITY_COLUMNS)
    _check_columns(regime_probs, required, "regime_probs")
    _check_numeric(regime_probs, REGIME_PROBABILITY_COLUMNS, "regime_probs")
    frame = regime_probs.select(list(required))
    frame = _parse_dates(frame, (COL_SIGNAL_DATE,), "regime_probs").with_columns(
        [pl.col(column).cast(pl.Float64) for column in REGIME_PROBABILITY_COLUMNS]
    )
    invalid = frame.filter(
        pl.any_horizontal(
            [
                pl.col(column).is_null() | ~pl.col(column).is_finite()
                for column in REGIME_PROBABILITY_COLUMNS
            ]
        )
    )
    if invalid.height:
        raise DataContractError(
            f"regime_probs has {invalid.height} row(s) with null or non-finite "
            "probabilities; state probabilities are model features (design §9.2)"
        )
    disagreement = frame.group_by(COL_SIGNAL_DATE).agg(
        [pl.col(column).n_unique().alias(column) for column in REGIME_PROBABILITY_COLUMNS]
    )
    conflicting = disagreement.filter(
        pl.any_horizontal(
            [pl.col(column) > 1 for column in REGIME_PROBABILITY_COLUMNS]
        )
    )
    if conflicting.height:
        first = conflicting.sort(COL_SIGNAL_DATE).row(0, named=True)
        raise DataContractError(
            f"regime_probs has {conflicting.height} signal date(s) with conflicting "
            f"probabilities; first {first[COL_SIGNAL_DATE]}"
        )
    return frame.unique(subset=[COL_SIGNAL_DATE], keep="first", maintain_order=True)


def _normalize_universe(universe: pl.DataFrame) -> pl.DataFrame:
    _require_mapping(universe, "universe")
    _check_columns(universe, (COL_SIGNAL_DATE, COL_TS_CODE, COL_ELIGIBLE), "universe")
    frame = universe.select(COL_SIGNAL_DATE, COL_TS_CODE, COL_ELIGIBLE)
    frame = _parse_dates(frame, (COL_SIGNAL_DATE,), "universe").with_columns(
        pl.col(COL_ELIGIBLE).cast(pl.Boolean, strict=False).fill_null(False)
    )
    _reject_duplicate_keys(frame, "universe")
    return frame.filter(pl.col(COL_ELIGIBLE)).select(list(_KEYS))


def _feature_version(features: pl.DataFrame) -> str:
    if "feature_version" not in features.columns:
        return "unknown"
    versions = features["feature_version"].drop_nulls().unique().sort().to_list()
    if len(versions) != 1:
        raise DataContractError(
            "features must carry exactly one non-null feature_version, got "
            f"{versions if versions else 'none'}"
        )
    return str(versions[0])


# --------------------------------------------------------------------------- #
# Layout helpers
# --------------------------------------------------------------------------- #
def _layout(frame: pl.DataFrame) -> tuple[tuple[date, ...], tuple[int, ...]]:
    """Return ``(group_dates, group_sizes)`` of the date-sorted frame."""
    if frame.height == 0:
        return (), ()
    rle = frame[COL_SIGNAL_DATE].rle()
    dates = tuple(rle.struct.field("value").to_list())
    sizes = tuple(int(value) for value in rle.struct.field("len").to_list())
    return dates, sizes


def _validate_layout(
    frame: pl.DataFrame, group_sizes: tuple[int, ...], group_dates: tuple[date, ...]
) -> None:
    if sum(group_sizes) != frame.height:
        raise DataContractError(
            f"group sizes sum to {sum(group_sizes)} but the frame holds {frame.height} rows"
        )
    dates, sizes = _layout(frame)
    if sizes != tuple(group_sizes):
        raise DataContractError(
            "group sizes do not match the date-sorted layout: declared "
            f"{list(group_sizes)}, observed {list(sizes)}"
        )
    if dates != tuple(group_dates):
        raise DataContractError(
            "group dates do not match the date-sorted layout: declared "
            f"{list(group_dates)[:3]}..., observed {list(dates)[:3]}..."
        )
    previous_date = pl.col(COL_SIGNAL_DATE).shift(1)
    previous_code = pl.col(COL_TS_CODE).shift(1)
    unsorted = frame.filter(
        previous_date.is_not_null()
        & (
            (pl.col(COL_SIGNAL_DATE) < previous_date)
            | (
                (pl.col(COL_SIGNAL_DATE) == previous_date)
                & (pl.col(COL_TS_CODE) < previous_code)
            )
        )
    )
    if unsorted.height:
        raise DataContractError(
            f"frame is not sorted by (signal_date, ts_code); {unsorted.height} row(s) "
            "break the order LightGBM group lengths rely on"
        )


def _years_before(value: date, years: int) -> date:
    """Calendar-year subtraction, clamping 29 February to 28 February."""
    try:
        return value.replace(year=value.year - years)
    except ValueError:  # 29 February in a non-leap target year
        return value.replace(year=value.year - years, day=28)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class AlphaDataset:
    """Date-sorted point-in-time alpha panel plus its layout and audit trail.

    Attributes:
        frame: Rows sorted by ``(signal_date, ts_code)`` with
            :data:`_DATASET_COLUMNS` (identifiers, label columns, the ordered
            :data:`~cvar_portfolio.features.stock.STOCK_FEATURE_NAMES` and the
            three regime probabilities).
        feature_names: Ordered model inputs (stock features followed by
            ``p_low``/``p_normal``/``p_stress``), exactly the columns a model
            may read.
        group_sizes: Number of rows of each consecutive signal-date block, in
            ascending date order; the sum equals ``len(frame)``.
        group_dates: Signal date of each block, aligned with ``group_sizes``.
        dataset_version: Contract/feature version string for the manifest.
        audit: ``(signal_date, reason, count)`` ledger of every dropped row.
            ``count`` is the number of rows removed under that reason (for a
            dropped query group, the rows it still had), so the reasons never
            double-count a row.
    """

    frame: pl.DataFrame
    feature_names: tuple[str, ...]
    group_sizes: tuple[int, ...]
    group_dates: tuple[date, ...]
    dataset_version: str
    audit: pl.DataFrame = field(default_factory=_empty_audit)

    def __post_init__(self) -> None:
        if not isinstance(self.frame, pl.DataFrame):
            raise TypeError(
                f"frame must be a polars DataFrame, got {type(self.frame).__name__}"
            )
        if not self.feature_names:
            raise ValueError("feature_names must not be empty")
        _check_columns(self.frame, (*_DATASET_COLUMNS, *self.feature_names), "alpha dataset")
        _validate_layout(self.frame, self.group_sizes, self.group_dates)
        if self.audit.height:
            _check_columns(self.audit, AUDIT_COLUMNS, "audit")

    @property
    def n_rows(self) -> int:
        return self.frame.height

    @property
    def n_groups(self) -> int:
        return len(self.group_sizes)

    def training_slice(
        self, as_of_date: date, max_years: int | None = None
    ) -> "AlphaDataset":
        """Return the sub-dataset usable for a retrain dated ``as_of_date``.

        Only rows whose ``exit_date`` is **strictly earlier** than ``as_of_date``
        are kept: a label whose exit VWAP is not yet observed is future
        information even when its signal date is old enough (design §10.2,
        plan review focus 2). With ``max_years`` the window is additionally
        truncated to ``signal_date >= as_of_date - max_years calendar years``
        (six years in the frozen configuration).

        The parent dataset is never modified; the returned dataset carries its
        own recomputed ``group_sizes``/``group_dates``.
        """
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.date()
        if not isinstance(as_of_date, date):
            raise TypeError(
                f"as_of_date must be a date, got {type(as_of_date).__name__}"
            )
        if max_years is not None:
            if isinstance(max_years, bool) or not isinstance(max_years, int):
                raise TypeError("max_years must be an int or None")
            if max_years < 1:
                raise ValueError(f"max_years must be positive, got {max_years}")

        frame = self.frame.filter(pl.col(COL_EXIT_DATE) < as_of_date)
        if max_years is not None:
            frame = frame.filter(
                pl.col(COL_SIGNAL_DATE) >= _years_before(as_of_date, max_years)
            )
        dates, sizes = _layout(frame)
        return AlphaDataset(
            frame=frame,
            feature_names=self.feature_names,
            group_sizes=sizes,
            group_dates=dates,
            dataset_version=self.dataset_version,
            audit=self.audit,
        )


def build_alpha_dataset(
    features: pl.DataFrame,
    labels: pl.DataFrame,
    regime_probs: pl.DataFrame,
    universe: pl.DataFrame,
    config: ExperimentConfig,
) -> AlphaDataset:
    """Join the Stage 1/2 tables into the date-sorted :class:`AlphaDataset`.

    Args:
        features: Weekly stock features with ``signal_date``, ``ts_code`` and the
            ordered :data:`STOCK_FEATURE_NAMES` (Stage 2). Any ``p_*`` column
            already present here is ignored; the regime probabilities are taken
            from ``regime_probs`` so the source is unambiguous.
        labels: Weekly execution-aligned labels (Stage 1): ``signal_date``,
            ``ts_code``, ``entry_date``, ``exit_date``, ``forward_vwap_return``,
            ``relevance_20``.
        regime_probs: Point-in-time state probabilities, one row per signal date
            (extra columns such as ``model_version`` are ignored).
        universe: Weekly point-in-time universe; only ``eligible`` rows enter the
            dataset.
        config: Frozen experiment configuration (``alpha.label_bins`` and
            ``alpha.label_range`` drive the relevance contract).

    Returns:
        A dataset whose ``frame`` is sorted by ``(signal_date, ts_code)``, whose
        ``group_sizes`` sum to its row count, and whose ``audit`` records every
        dropped row by reason.

    Raises:
        DataContractError: On duplicate keys, a join that would fan out, a
            missing regime row, a non-integral or out-of-range relevance label,
            a missing feature column, or a label that enters at or before its
            signal date.
        TypeError: If an input frame or ``config`` has the wrong type.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError(
            f"config must be an ExperimentConfig, got {type(config).__name__}"
        )
    feature_frame = _normalize_features(features)
    label_frame = _normalize_labels(labels, config.alpha.label_range)
    regime_frame = _normalize_regime(regime_probs)
    eligible = _normalize_universe(universe)
    version = _feature_version(features)

    audit: list[tuple[date, str, int]] = []

    # --- universe ---------------------------------------------------------
    restricted_features = feature_frame.join(eligible, on=list(_KEYS), how="inner")
    outside_universe = feature_frame.join(eligible, on=list(_KEYS), how="anti")
    audit += _audit_counts(outside_universe, AUDIT_UNIVERSE_INELIGIBLE)
    restricted_labels = label_frame.join(eligible, on=list(_KEYS), how="inner")

    # --- one-to-one feature/label join (design §6, §9.1) ------------------
    if restricted_features.height == 0 or restricted_labels.height == 0:
        return _finalize(
            pl.DataFrame(schema=_dataset_schema()),
            audit,
            version,
            config,
        )

    joined = restricted_features.join(restricted_labels, on=list(_KEYS), how="inner")
    missing_label = restricted_features.join(
        restricted_labels, on=list(_KEYS), how="anti"
    )
    missing_feature = restricted_labels.join(
        restricted_features, on=list(_KEYS), how="anti"
    )
    audit += _audit_counts(missing_label, AUDIT_MISSING_LABEL)
    audit += _audit_counts(missing_feature, AUDIT_MISSING_FEATURE)
    expected = restricted_features.height - missing_label.height
    if joined.height != expected or joined.height != (
        restricted_labels.height - missing_feature.height
    ):
        raise DataContractError(
            "the feature/label join is not one-to-one: joined "
            f"{joined.height} rows, expected {expected} from "
            f"{restricted_features.height} feature rows and "
            f"{restricted_labels.height} label rows"
        )

    # --- regime probabilities (hard requirement, design §9.2) -------------
    with_regime = joined.join(regime_frame, on=COL_SIGNAL_DATE, how="left")
    regime_missing = with_regime.filter(
        pl.any_horizontal(
            [pl.col(column).is_null() for column in REGIME_PROBABILITY_COLUMNS]
        )
    )
    if regime_missing.height:
        audit += _audit_counts(regime_missing, AUDIT_MISSING_REGIME)
        dates = (
            regime_missing[COL_SIGNAL_DATE].unique().sort().head(3).to_list()
        )
        raise DataContractError(
            f"{regime_missing.height} row(s) on {regime_missing[COL_SIGNAL_DATE].n_unique()} "
            f"signal date(s) have no regime probability row (first {dates}); regime "
            "probabilities are model features and may not be dropped"
        )

    # --- feature validity: drop only the affected stock-weeks -------------
    features_finite = pl.all_horizontal(
        [
            pl.col(column).is_not_null() & pl.col(column).is_finite()
            for column in _MODEL_FEATURE_NAMES
        ]
    )
    valid = with_regime.filter(features_finite)
    audit += _audit_counts(with_regime.filter(~features_finite), AUDIT_INVALID_FEATURE)

    # --- label validity ---------------------------------------------------
    return_finite = pl.col(COL_FORWARD_VWAP_RETURN).is_not_null() & pl.col(
        COL_FORWARD_VWAP_RETURN
    ).is_finite()
    invalid_labels = valid.filter(~return_finite)
    audit += _audit_counts(invalid_labels, AUDIT_INVALID_LABEL)
    valid = valid.filter(return_finite)

    # --- drop query groups that became too small (design §6) --------------
    # The comparison runs over every date that reached the regime join, so a
    # date whose rows were all removed for bad features is still audited (with
    # a remaining count of 0) instead of quietly disappearing.
    all_dates = with_regime.select(pl.col(COL_SIGNAL_DATE)).unique()
    valid_sizes = valid.group_by(COL_SIGNAL_DATE).agg(
        pl.len().cast(pl.Int64).alias("_n")
    )
    sized = all_dates.join(valid_sizes, on=COL_SIGNAL_DATE, how="left").with_columns(
        pl.col("_n").fill_null(0).cast(pl.Int64)
    )
    small = sized.filter(pl.col("_n") < MIN_GROUP_SIZE)
    if small.height:
        audit += [
            (row[COL_SIGNAL_DATE], AUDIT_GROUP_TOO_SMALL, int(row["_n"]))
            for row in small.sort(COL_SIGNAL_DATE).iter_rows(named=True)
        ]
        valid = valid.join(
            sized.filter(pl.col("_n") >= MIN_GROUP_SIZE).select(COL_SIGNAL_DATE),
            on=COL_SIGNAL_DATE,
            how="semi",
        )

    return _finalize(valid, audit, version, config)


def _dataset_schema() -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {
        COL_SIGNAL_DATE: pl.Date,
        COL_TS_CODE: pl.String,
        COL_ENTRY_DATE: pl.Date,
        COL_EXIT_DATE: pl.Date,
        COL_FORWARD_VWAP_RETURN: pl.Float64,
        COL_RELEVANCE_20: pl.Int64,
    }
    schema.update({name: pl.Float64 for name in _MODEL_FEATURE_NAMES})
    return schema


def _finalize(
    frame: pl.DataFrame,
    audit: list[tuple[date, str, int]],
    feature_version: str,
    config: ExperimentConfig,
) -> AlphaDataset:
    ordered = frame.select(list(_DATASET_COLUMNS)).sort([COL_SIGNAL_DATE, COL_TS_CODE])
    dates, sizes = _layout(ordered)
    dataset_version = (
        f"{ALPHA_DATASET_VERSION}:features={feature_version}"
        f":label_bins={config.alpha.label_bins}"
    )
    return AlphaDataset(
        frame=ordered,
        feature_names=_MODEL_FEATURE_NAMES,
        group_sizes=sizes,
        group_dates=dates,
        dataset_version=dataset_version,
        audit=_audit_frame(audit),
    )


# --------------------------------------------------------------------------- #
# Annual folds
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class TemporalFold:
    """One one-year-ahead fold with its purge measured in trading dates.

    Attributes:
        name: Fold name from ``config.folds`` (``fold_1``...``fold_3``).
        train_start: Nominal training-window start (config).
        train_end: Nominal training-window end (config). Labels that exit after
            the purge boundary are excluded from ``train_signal_dates``.
        validate_start: Nominal validation-window start (config).
        validate_end: Nominal validation-window end (config).
        train_signal_dates: Signal dates actually usable for training after the
            purge truncation.
        validation_signal_dates: Signal dates of the validation window.
        last_train_label_exit: Exit date of the label of the last usable
            training signal date.
        first_validation_signal: First validation signal date; every training
            label exits at least ``purge_trading_days`` dates before it.
        purge_dates: Market trading dates strictly between the last training
            label exit and the first validation signal (never fewer than
            ``config.folds.purge_trading_days``).
    """

    name: str
    train_start: date
    train_end: date
    validate_start: date
    validate_end: date
    train_signal_dates: tuple[date, ...]
    validation_signal_dates: tuple[date, ...]
    last_train_label_exit: date
    first_validation_signal: date
    purge_dates: tuple[date, ...]


def _folds_config(config: ExperimentConfig | FoldsConfig) -> FoldsConfig:
    if isinstance(config, ExperimentConfig):
        return config.folds
    if isinstance(config, FoldsConfig):
        return config
    raise TypeError(
        "config must be an ExperimentConfig or a FoldsConfig, got "
        f"{type(config).__name__}"
    )


def _normalize_calendar(calendar: pl.DataFrame) -> pl.DataFrame:
    _require_mapping(calendar, "calendar")
    _check_columns(calendar, _CALENDAR_COLUMNS, "calendar")
    frame = calendar.select(list(_CALENDAR_COLUMNS)).with_columns(
        to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE),
        to_date_expr(COL_NEXT_TRADE_DATE).alias(COL_NEXT_TRADE_DATE),
    )
    unparsable = frame[COL_TRADE_DATE].null_count()
    if unparsable:
        raise DataContractError(
            f"calendar has {unparsable} unparsable {COL_TRADE_DATE!r} value(s)"
        )
    if frame[COL_TRADE_DATE].n_unique() != frame.height:
        raise DataContractError("calendar has duplicate trade_date rows")
    frame = frame.sort(COL_TRADE_DATE)
    # ``next_trade_date`` is null only on the final trading date; any other null
    # is an unparsable value that would silently shorten a purge measurement.
    missing_next = frame.filter(pl.col(COL_NEXT_TRADE_DATE).is_null())
    if missing_next.height > 1 or (
        missing_next.height == 1
        and missing_next[COL_TRADE_DATE][0] != frame[COL_TRADE_DATE][-1]
    ):
        raise DataContractError(
            f"calendar has {missing_next.height} row(s) without a next_trade_date; only "
            "the final trading date may lack one"
        )
    return frame


def _signal_schedule(calendar: pl.DataFrame) -> list[dict[str, Any]]:
    """``(signal_date, entry_date, exit_date)`` of every calendar signal date."""
    signals = calendar.filter(pl.col(COL_IS_SIGNAL_DATE).fill_null(False)).sort(
        COL_TRADE_DATE
    )
    if signals.height == 0:
        raise DataContractError(
            "calendar has no signal date; the fold schedule cannot be derived"
        )
    schedule = signals.select(
        pl.col(COL_TRADE_DATE).alias(COL_SIGNAL_DATE),
        pl.col(COL_NEXT_TRADE_DATE).alias(COL_ENTRY_DATE),
        pl.col(COL_NEXT_TRADE_DATE).shift(-1).alias(COL_EXIT_DATE),
    )
    return list(schedule.iter_rows(named=True))


def make_annual_folds(
    calendar: pl.DataFrame, config: ExperimentConfig | FoldsConfig
) -> list[TemporalFold]:
    """Derive the three annual folds of design §10.2 from the trading calendar.

    Args:
        calendar: Trading calendar with ``trade_date``, ``is_signal_date`` and
            ``next_trade_date`` (Stage 1). Purge distances are counted on these
            dates, never on calendar days or per-stock row counts.
        config: Frozen :class:`~cvar_portfolio.config.ExperimentConfig` (its
            ``folds`` section) or the ``FoldsConfig`` itself.

    Returns:
        Exactly three :class:`TemporalFold` records:
        train 2017-2020 / validate 2021, train 2017-2021 / validate 2022, train
        2017-2022 / validate 2023, each with its purged training signal dates
        and the trading dates forming the purge gap.

    Raises:
        DataContractError: If the configuration does not hold exactly three
            folds, a validation window starts at or after the locked final-test
            start, the calendar misses the needed signal dates, or no training
            label leaves ``purge_trading_days`` trading dates before validation.
    """
    folds_config = _folds_config(config)
    definitions = folds_config.definitions
    if len(definitions) != ANNUAL_FOLD_COUNT:
        raise DataContractError(
            f"config.folds must define exactly {ANNUAL_FOLD_COUNT} annual folds, got "
            f"{len(definitions)}"
        )
    calendar_frame = _normalize_calendar(calendar)
    schedule = _signal_schedule(calendar_frame)
    trade_dates = calendar_frame[COL_TRADE_DATE].to_list()
    position = {value: index for index, value in enumerate(trade_dates)}
    purge_days = folds_config.purge_trading_days

    folds: list[TemporalFold] = []
    for definition in definitions:
        if definition.validate_start >= folds_config.final_test_start:
            raise DataContractError(
                f"{definition.name}: validation starts {definition.validate_start} at or "
                f"after the locked final-test start {folds_config.final_test_start}"
            )
        validation = [
            row
            for row in schedule
            if definition.validate_start
            <= row[COL_SIGNAL_DATE]
            <= definition.validate_end
            and row[COL_ENTRY_DATE] is not None
        ]
        if not validation:
            raise DataContractError(
                f"{definition.name}: the calendar has no signal date in the validation "
                f"window {definition.validate_start}..{definition.validate_end}"
            )
        first_validation = validation[0][COL_SIGNAL_DATE]
        if first_validation >= folds_config.final_test_start:
            raise DataContractError(
                f"{definition.name}: the first validation signal {first_validation} falls "
                f"inside the locked final-test period ({folds_config.final_test_start})"
            )
        first_validation_position = position[first_validation]

        candidates = [
            row
            for row in schedule
            if definition.train_start <= row[COL_SIGNAL_DATE] <= definition.train_end
            and row[COL_EXIT_DATE] is not None
        ]
        if not candidates:
            raise DataContractError(
                f"{definition.name}: the calendar has no labelled training signal in "
                f"{definition.train_start}..{definition.train_end}"
            )

        chosen: tuple[dict[str, Any], date, int] | None = None
        for row in reversed(candidates):
            exit_date = row[COL_EXIT_DATE]
            exit_position = position.get(exit_date)
            if exit_position is None or exit_position >= first_validation_position:
                continue
            if first_validation_position - exit_position - 1 >= purge_days:
                chosen = (row, exit_date, exit_position)
                break
        if chosen is None:
            raise DataContractError(
                f"{definition.name}: no training label exits at least {purge_days} trading "
                f"dates before the first validation signal {first_validation}; the calendar "
                "does not support this fold"
            )
        last_row, last_exit, last_exit_position = chosen
        purge_dates = tuple(trade_dates[last_exit_position + 1 : first_validation_position])
        if len(purge_dates) < purge_days:
            raise DataContractError(
                f"{definition.name}: purge covers {len(purge_dates)} trading date(s), "
                f"fewer than the required {purge_days}"
            )

        last_train_signal = last_row[COL_SIGNAL_DATE]
        train_signals = tuple(
            row[COL_SIGNAL_DATE]
            for row in candidates
            if row[COL_SIGNAL_DATE] <= last_train_signal
        )
        folds.append(
            TemporalFold(
                name=definition.name,
                train_start=definition.train_start,
                train_end=definition.train_end,
                validate_start=definition.validate_start,
                validate_end=definition.validate_end,
                train_signal_dates=train_signals,
                validation_signal_dates=tuple(
                    row[COL_SIGNAL_DATE] for row in validation
                ),
                last_train_label_exit=last_exit,
                first_validation_signal=first_validation,
                purge_dates=purge_dates,
            )
        )
    return folds
