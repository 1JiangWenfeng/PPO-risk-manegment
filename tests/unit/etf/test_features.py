from datetime import date, timedelta, datetime, timezone
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf.features import daily_returns, compute_features
from cvar_portfolio.etf.contracts import FEATURE_NAMES, InvalidData


def fixture():
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(65)]
    rows = []
    for code in ['a', 'b']:
        for i, day in enumerate(days):
            stamp = datetime(day.year, day.month, day.day, 16, tzinfo=timezone.utc)
            p = 100 + i
            rows.append(dict(trade_date=day, ts_code=code, signal_as_of=stamp, price_available_at=stamp,
                total_return_close=p, return_valid=True, high=p+1, low=p-1, close=p, amount_cny=1_000_000.))
    return days, pl.DataFrame(rows), pl.DataFrame([dict(trade_date=days[-1], ts_code=x, index_id=x) for x in ['a','b']])


def test_gap_is_not_one_day_return():
    out = daily_returns(np.array([100., np.nan, 121., 133.1]))
    assert np.isnan(out[:3]).all() and np.isclose(out[3], .1)


def test_factors_and_ties():
    days, panel, universe = fixture()
    result = compute_features(panel, universe, days, {})
    row = result.row(0, named=True)
    assert len(FEATURE_NAMES) == 24 and row['valid_count'] == 24
    assert row['mdd_20'] == 0 and row['ret_rank_20'] == .5
    assert row['ret_20'] == pytest.approx(164/144-1)
    assert row['ma_gap_5'] == pytest.approx(164/162-1)
    assert row['log_amt_20'] == pytest.approx(np.log1p(1_000_000))
    assert row['illiq_20'] == pytest.approx(np.mean([1/(100+i-1) for i in range(45,65)]))


def test_cutoffs_event_gap_and_quotes():
    days, panel, universe = fixture()
    panel = panel.with_columns(pl.when((pl.col('ts_code')=='a') & (pl.col('trade_date')==days[-10])).then(False).otherwise(pl.col('return_valid')).alias('return_valid'))
    row = compute_features(panel, universe, days, {}).filter(pl.col('ts_code')=='a').row(0,named=True)
    assert row['ret_20'] is None and row['mdd_20'] is None
    panel2 = panel.with_columns(pl.when(pl.col('trade_date')==days[-1]).then(pl.lit(datetime(2030,1,1,tzinfo=timezone.utc))).otherwise(pl.col('price_available_at')).alias('price_available_at'))
    assert compute_features(panel2, universe, days, {})['ret_1'].null_count() == 2


def test_requires_representatives_and_empty_schema():
    days, panel, universe = fixture()
    duplicate = universe.with_columns(pl.lit('same').alias('index_id'))
    with pytest.raises(InvalidData): compute_features(panel, duplicate, days, {})
    empty = compute_features(panel, universe.head(0), days, {})
    assert empty.height == 0 and set(FEATURE_NAMES) <= set(empty.columns)


def test_downside_zero_range_and_missing_quote():
    days, panel, universe = fixture()
    panel = panel.with_columns(
        pl.when(pl.col('trade_date')==days[-1]).then(pl.col('total_return_close')-2).otherwise(pl.col('total_return_close')).alias('total_return_close'),
        pl.when(pl.col('trade_date')==days[-1]).then(pl.col('close')).otherwise(pl.col('high')).alias('high'),
        pl.when(pl.col('trade_date')==days[-1]).then(pl.col('close')).otherwise(pl.col('low')).alias('low'))
    row = compute_features(panel,universe,days,{}).row(0,named=True)
    assert row['downside_20'] == pytest.approx((1/163)/np.sqrt(20))
    assert row['close_position'] is None
    missing = panel.filter(pl.col('trade_date') != days[-10])
    row = compute_features(missing,universe,days,{}).row(0,named=True)
    assert row['ret_20'] is not None and row['mdd_20'] is None


def test_future_changes_cannot_change_past_features():
    days, panel, universe = fixture()
    earlier = universe.with_columns(pl.lit(days[-2]).alias('trade_date'))
    before = compute_features(panel,earlier,days,{})
    altered = panel.with_columns(pl.when(pl.col('trade_date')==days[-1]).then(9999.).otherwise(pl.col('total_return_close')).alias('total_return_close'))
    assert before.equals(compute_features(altered,earlier,days,{}))
    delayed = panel.with_columns(pl.when(pl.col('trade_date')==days[-10]).then(pl.lit(datetime(2030,1,1,tzinfo=timezone.utc))).otherwise(pl.col('price_available_at')).alias('price_available_at'))
    assert compute_features(delayed,earlier,days,{})['ret_20'].null_count()==2


def test_explicit_event_reason_blocks_even_if_flag_inconsistent():
    days, panel, universe = fixture()
    panel = panel.with_columns(pl.when(pl.col('trade_date')==days[-10]).then(pl.lit('unresolved')).otherwise(None).alias('event_invalid_reason'))
    assert compute_features(panel,universe,days,{})['ret_20'].null_count()==2


def test_event_keeps_available_raw_quote_factors():
    days, panel, universe = fixture()
    panel = panel.with_columns(pl.when(pl.col('trade_date')==days[-1]).then(False).otherwise(pl.col('return_valid')).alias('return_valid'))
    row = compute_features(panel,universe,days,{}).row(0,named=True)
    assert row['ret_1'] is None and row['close_position'] == .5
    assert row['amt_today_ratio_20'] == 1 and row['range_mean_5'] is not None


def test_late_middle_quote_does_not_break_endpoint_return():
    days, panel, universe = fixture()
    panel = panel.with_columns(pl.when(pl.col('trade_date')==days[-10]).then(pl.lit(datetime(2030,1,1,tzinfo=timezone.utc))).otherwise(pl.col('price_available_at')).alias('price_available_at'))
    panel = panel.with_columns(pl.col('signal_as_of').alias('event_mapping_available_at'))
    row = compute_features(panel,universe,days,{}).row(0,named=True)
    assert row['ret_20'] == pytest.approx(164/144-1)
    assert row['mdd_20'] is None


def test_late_quote_requires_known_event_mapping_to_cross():
    days, panel, universe = fixture()
    panel = panel.with_columns(pl.when(pl.col('trade_date')==days[-10]).then(pl.lit(datetime(2030,1,1,tzinfo=timezone.utc))).otherwise(pl.col('price_available_at')).alias('price_available_at'))
    assert compute_features(panel,universe,days,{})['ret_20'].null_count()==2
    panel = panel.with_columns(pl.col('signal_as_of').alias('event_mapping_available_at'))
    assert compute_features(panel,universe,days,{})['ret_20'].null_count()==0
