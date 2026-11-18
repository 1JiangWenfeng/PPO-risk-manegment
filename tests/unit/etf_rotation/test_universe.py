from cvar_portfolio.etf_rotation.universe import window_stats


def test_gap_cannot_be_compressed_out_of_rolling_window():
    prices = [100 + i * .1 + (i % 2) * .01 for i in range(300)]
    amounts = [10_000_000.] * 300
    prices[-2] = None
    stats = window_stats(prices, amounts)
    assert stats['history_count'] == 299
    assert stats['vol60'] is None
    amounts[-2] = None
    assert window_stats(prices, amounts)['amount20'] is None

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.universe import eligibility, SCHEMA
from cvar_portfolio.etf_rotation.protocol import TABLE_SCHEMAS, load_protocol
from cvar_portfolio.etf_rotation.data import CALENDAR_SCHEMA


def fixture(n=260):
    days = [date(2021, 1, 1) + timedelta(days=i) for i in range(n)]
    zone = ZoneInfo('Asia/Shanghai')
    cal = pl.DataFrame([dict(trade_date=d, known_at=datetime(2020, 1, 1, tzinfo=zone),
                            source_sha256='a'*64) for d in days], schema=CALENDAR_SCHEMA)
    panel = pl.DataFrame([dict(trade_date=d, ts_code='A', group_id='g', asset_type='industry',
        unit_price=100 + i * .1 + (i % 2) * .01, amount_cny=1e7,
        quote_known_at=datetime.combine(d, datetime.min.time(), tzinfo=zone),
        return_valid=True, observed=True, tradable=True) for i, d in enumerate(days)],
        schema=TABLE_SCHEMAS['admitted'])
    return panel, cal, load_protocol(Path('configs/etf-industry-rotation.json'))


def last(panel, cal, config):
    return eligibility(panel, cal, config).row(-1, named=True)


def test_251_252_boundary_and_exact_liquidity():
    p, c, cfg = fixture(252)
    out = eligibility(p, c, cfg)
    assert out.row(-2, named=True)['history_count'] == 251
    assert not out.row(-2, named=True)['member_eligible']
    assert out.row(-1, named=True)['member_eligible']
    assert out.row(-1, named=True)['proxy_eligible']
    assert out.row(-1, named=True)['amount20'] == 1e7
    assert not last(p.with_columns((pl.col('amount_cny') - .01).alias('amount_cny')), c, cfg)['member_eligible']


def test_zero_amount_is_complete_but_missing_is_incomplete():
    p, c, cfg = fixture()
    end = c['trade_date'][-1]
    for value, expected in [(0., 9_500_000.), (None, None)]:
        altered = p.with_columns(pl.when(pl.col('trade_date') == end).then(pl.lit(value, dtype=pl.Float64))
                                 .otherwise(pl.col('amount_cny')).alias('amount_cny'))
        result = last(altered, c, cfg)
        assert result['amount20'] == expected
        assert not result['member_eligible']


def test_gap_and_recovery_count_prices_without_compressing_windows():
    p, c, cfg = fixture(320)
    missing = c['trade_date'][255]
    p = p.filter(pl.col('trade_date') != missing).with_columns(
        pl.when(pl.col('trade_date') == c['trade_date'][256]).then(False)
          .otherwise(pl.col('return_valid')).alias('return_valid'))
    out = eligibility(p, c, cfg)
    assert out.filter(pl.col('date') == missing)['member_eligible'].item() is False
    recovered = out.filter(pl.col('date') == c['trade_date'][256]).row(0, named=True)
    assert recovered['history_count'] == 256  # includes recovered close, despite return_valid=False
    assert recovered['vol60'] is None
    assert recovered['amount20'] is None
    assert out.row(-1, named=True)['history_count'] == 319
    assert out.row(-1, named=True)['proxy_eligible']
    # Independent reference matches every output, including missing calendar position.
    quotes = {r['trade_date']: r for r in p.to_dicts()}
    prices, amounts = [], []
    for row in out.to_dicts():
        quote = quotes.get(row['date'])
        prices.append(quote['unit_price'] if quote else None)
        amounts.append(quote['amount_cny'] if quote else None)
        assert {key: row[key] for key in ('history_count', 'amount20', 'vol60')} == window_stats(prices, amounts)


def test_today_identity_tradability_and_observation_required():
    p, c, cfg = fixture()
    for column, value in [('group_id', None), ('tradable', False), ('observed', False), ('unit_price', 0.)]:
        altered = p.with_columns(pl.when(pl.col('trade_date') == c['trade_date'][-1])
            .then(pl.lit(value, dtype=p.schema[column])).otherwise(pl.col(column)).alias(column))
        assert not last(altered, c, cfg)['member_eligible']
    # T02 excludes terminated/unknown rows; do not carry earlier identities forward.
    result = last(p.head(259), c, cfg)
    assert result['group_id'] is None
    assert not result['member_eligible']


def test_zero_volatility_member_but_no_proxy():
    p, c, cfg = fixture()
    result = last(p.with_columns(pl.lit(1.).alias('unit_price')), c, cfg)
    assert result['member_eligible']
    assert not result['proxy_eligible']
    assert result['reason'] == 'invalid_vol60'


def test_shuffle_and_future_rows_do_not_change_past():
    p, c, cfg = fixture()
    second = p.with_columns(pl.lit('B').alias('ts_code'))
    p = pl.concat([p, second])
    out = eligibility(p, c, cfg)
    assert out.equals(eligibility(p.sample(fraction=1., shuffle=True, seed=7), c.reverse(), cfg))
    cutoff = c['trade_date'][252]
    prefix = eligibility(p.filter(pl.col('trade_date') <= cutoff), c.filter(pl.col('trade_date') <= cutoff), cfg)
    assert prefix.equals(out.filter(pl.col('date') <= cutoff))


def test_unavailable_quote_not_counted_or_used():
    p, c, cfg = fixture(252)
    p = p.with_columns(pl.when(pl.col('trade_date') == c['trade_date'][-1])
        .then(pl.col('quote_known_at') + pl.duration(days=1)).otherwise(pl.col('quote_known_at')).alias('quote_known_at'))
    result = last(p, c, cfg)
    assert result['history_count'] == 251
    assert not result['member_eligible']


def test_empty_and_duplicate_calendar():
    p, c, cfg = fixture()
    assert eligibility(p.head(0), c, cfg).schema == SCHEMA
    with pytest.raises(ValueError, match='calendar dates'):
        eligibility(p, pl.concat([c, c.head(1)]), cfg)
