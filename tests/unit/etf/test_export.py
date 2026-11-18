from datetime import date, datetime, timezone, timedelta

import polars as pl
import pytest

from cvar_portfolio.etf.contracts import InvalidData
from cvar_portfolio.etf.export import export_observations


def observations():
    stamp = datetime(2023, 1, 3, 10, tzinfo=timezone.utc)
    return pl.DataFrame(dict(signal_date=[date(2023, 1, 3)], ts_code=['A'],
        model_id=['huber'], raw_score=[.01], score_unit=['return_decimal'],
        rank_percentile=[.8], model_version=[2022], training_cutoff=[date(2022, 12, 30)],
        signal_as_of=[stamp], quality_flags=['ok'], return_5d=[9.99], secret=['no'])), stamp


def test_only_observation_whitelist_and_same_instant_timezone():
    frame, stamp = observations()
    out = export_observations(frame, stamp.astimezone(timezone(timedelta(hours=8))))
    assert set(out.columns) == set(frame.columns) - {'return_5d', 'secret'}
    assert out['raw_score'][0] == .01
    assert frame.columns[-1] == 'secret'


@pytest.mark.parametrize('fault', ['future', 'naive_call', 'naive_score', 'null_score', 'missing'])
def test_reject_unobservable_or_incomplete_contract(fault):
    frame, stamp = observations()
    if fault == 'future': stamp -= timedelta(microseconds=1)
    if fault == 'naive_call': stamp = stamp.replace(tzinfo=None)
    if fault == 'naive_score': frame = frame.with_columns(pl.col('signal_as_of').dt.replace_time_zone(None))
    if fault == 'null_score': frame = frame.with_columns(pl.lit(None).alias('signal_as_of'))
    if fault == 'missing': frame = frame.drop('training_cutoff')
    with pytest.raises(InvalidData): export_observations(frame, stamp)
