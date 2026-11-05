"""Trading calendar derived from the observed source dates.

The source file carries no exchange calendar, so the calendar is *observed*:
the set of ``trade_date`` values present in the parquet, sorted ascending.
Design section 6 fixes the signal rule -- during each ISO calendar week the
signal is generated on the last observed trading date and execution happens on
the next observed trading date. A holiday-shortened week is therefore handled
implicitly: whatever the last observed date of the week is, that date signals
and the following date of the next week executes.

A cross-check against an official exchange calendar is *not* possible with the
available inputs; :func:`cvar_portfolio.data.audit.audit_source` reports that
gap as an unresolved item.
"""

from __future__ import annotations

import polars as pl

from ..contracts import (
    CALENDAR_COLUMNS,
    COL_IS_SIGNAL_DATE,
    COL_NEXT_TRADE_DATE,
    COL_TRADE_DATE,
    COL_WEEK_ID,
    DataContractError,
)

__all__ = [
    "DATE_FORMATS",
    "ISO_WEEK_FORMAT",
    "build_trading_calendar",
    "to_date_expr",
]

#: Accepted ``trade_date`` renderings, tried in order (``20160104`` first).
DATE_FORMATS: tuple[str, ...] = ("%Y%m%d", "%Y-%m-%d")

#: ISO-8601 year-week, e.g. ``2024-W06``. ``%G`` is the ISO year so that
#: 2021-01-01 correctly belongs to ``2020-W53``.
ISO_WEEK_FORMAT = "%G-W%V"


def to_date_expr(column: str | pl.Expr) -> pl.Expr:
    """Return an expression parsing ``column`` into a :class:`polars.Date`.

    Accepts a column name or an expression; works for ``Date`` columns
    (round-tripped through their ISO text form) and for ``String`` columns in
    either of :data:`DATE_FORMATS`. Unparsable values become null, which the
    callers turn into a :class:`DataContractError`.
    """
    expr = column if isinstance(column, pl.Expr) else pl.col(column)
    text = expr.cast(pl.String)
    return pl.coalesce([text.str.to_date(fmt, strict=False) for fmt in DATE_FORMATS])


def build_trading_calendar(dates: pl.Series) -> pl.DataFrame:
    """Build the ``trade_date, week_id, is_signal_date, next_trade_date`` table.

    Args:
        dates: Observed trading dates, as ``Date`` or ``String`` values. The
            series may contain duplicates and may be unsorted.

    Returns:
        A frame with the canonical :data:`CALENDAR_COLUMNS` schema, sorted
        ascending and unique. ``is_signal_date`` is true exactly once per ISO
        week (on the last observed date of that week) and ``next_trade_date``
        is null only for the final observed date.

    Raises:
        DataContractError: If the input is empty, contains unparsable dates, or
            would not yield exactly one signal date per week.
    """
    if not isinstance(dates, pl.Series):
        raise TypeError(f"dates must be a polars Series, got {type(dates).__name__}")

    frame = dates.to_frame(COL_TRADE_DATE).with_columns(
        to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE)
    )
    unparsable = frame[COL_TRADE_DATE].null_count()
    if unparsable:
        raise DataContractError(
            f"trading calendar: {unparsable} trade_date value(s) could not be parsed "
            f"with formats {list(DATE_FORMATS)}"
        )

    frame = frame.unique(maintain_order=True).sort(COL_TRADE_DATE)
    if frame.height == 0:
        raise DataContractError("trading calendar: no trade_date values supplied")

    frame = frame.with_columns(
        pl.col(COL_TRADE_DATE).dt.strftime(ISO_WEEK_FORMAT).alias(COL_WEEK_ID),
        pl.col(COL_TRADE_DATE).shift(-1).alias(COL_NEXT_TRADE_DATE),
    ).with_columns(
        (
            pl.col(COL_NEXT_TRADE_DATE).is_null()
            | (pl.col(COL_WEEK_ID).shift(-1) != pl.col(COL_WEEK_ID))
        ).alias(COL_IS_SIGNAL_DATE)
    )

    per_week = frame.group_by(COL_WEEK_ID).agg(
        pl.col(COL_IS_SIGNAL_DATE).sum().alias("_signals")
    )
    if per_week.height != frame[COL_WEEK_ID].n_unique():
        raise DataContractError("trading calendar: week_id is not unique per week")
    wrong = per_week.filter(pl.col("_signals") != 1)
    if wrong.height:
        worst = wrong.sort(COL_WEEK_ID).head(1).row(0, named=True)
        raise DataContractError(
            f"trading calendar: {wrong.height} week(s) do not have exactly one signal "
            f"date, e.g. {worst[COL_WEEK_ID]} has {worst['_signals']}"
        )

    return frame.select(list(CALENDAR_COLUMNS))
