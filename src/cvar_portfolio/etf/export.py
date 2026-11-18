"""Point-in-time observation boundary: labels and unknown metadata never pass."""
from datetime import datetime

import polars as pl

from .contracts import InvalidData


OBSERVATION_COLUMNS = (
    'signal_date', 'ts_code', 'model_id', 'raw_score', 'score_unit',
    'rank_percentile', 'model_version', 'training_cutoff', 'signal_as_of',
    'quality_flags',
)


def export_observations(scores: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    """Reject the whole request if any score is unobservable; never drop rows."""
    if not set(OBSERVATION_COLUMNS) <= set(scores.columns):
        raise InvalidData('missing observation contract columns')
    if not isinstance(as_of, datetime) or as_of.tzinfo is None or as_of.utcoffset() is None:
        raise InvalidData('observation as_of must be timezone aware')
    dtype = scores.schema['signal_as_of']
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone is None or scores['signal_as_of'].null_count():
        raise InvalidData('score signal_as_of must be complete and timezone aware')
    if scores.filter(pl.col('signal_as_of') > as_of).height:
        raise InvalidData('future score is not observable')
    return scores.select(OBSERVATION_COLUMNS)
