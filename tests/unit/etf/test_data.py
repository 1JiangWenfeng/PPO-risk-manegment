from datetime import date, datetime
import math
import polars as pl
import pytest
from cvar_portfolio.etf.contracts import InvalidData, EvidenceMissing
from cvar_portfolio.etf.data import amount_to_cny, normalize_quote, SOURCE_COLUMNS, COLUMN_MAP, build_analysis_prices


def quote():
    return dict(zip(SOURCE_COLUMNS, ['20200102', '510300.SH', 'ETF', '1', '1.2', '.9', '1.1', '1', '.1', '10', '0', '0', '2']))


def test_amount_unit_and_nonfinite():
    assert amount_to_cny(10000) == 10000000
    for v in (float('nan'), float('inf'), -1):
        with pytest.raises(InvalidData): amount_to_cny(v)


def test_normalize_mapping_and_raw_factor():
    row = normalize_quote(quote(), COLUMN_MAP)
    assert row['trade_date'] == date(2020,1,2)
    assert row['adj_factor'] == 2
    assert row['volume_lots'] == 0
    assert 'total_return_close' not in row
    with pytest.raises(InvalidData): normalize_quote(quote(), {'close':'wrong'})


@pytest.mark.parametrize('col,value', [('开盘价(元)','0'),('最高价(元)','1'),('复权因子','-1'),('成交量(手)','-1')])
def test_invalid_quote(col,value):
    row = quote(); row[col] = value
    with pytest.raises(InvalidData): normalize_quote(row,COLUMN_MAP)


def test_uncertified_prices_fail():
    row = normalize_quote(quote(), COLUMN_MAP)
    with pytest.raises(EvidenceMissing): build_analysis_prices(pl.DataFrame([row]),pl.DataFrame())


@pytest.mark.parametrize('name', ['', None])
def test_missing_display_name_preserved_but_evidence_still_required(name):
    raw = quote()
    raw[COLUMN_MAP['name_snapshot']] = name
    row = normalize_quote(raw, COLUMN_MAP)
    assert row['name_snapshot'] is name
    assert row['ts_code'] == '510300.SH'
    assert row['close'] == 1.1
    row['quote_available_at'] = datetime.fromisoformat('2020-01-02T18:00:00+08:00')
    with pytest.raises(EvidenceMissing):
        build_analysis_prices(pl.DataFrame([row]), pl.DataFrame())


def certified_fixture(algorithm='price_times_factor'):
    from datetime import timezone
    from cvar_portfolio.etf.evidence import TRAINING_REQUIREMENTS
    row=normalize_quote(quote(),COLUMN_MAP)
    row['quote_available_at']=datetime(2020,1,2,10,tzinfo=timezone.utc)
    evidence=pl.DataFrame([dict(ts_code=row['ts_code'],requirement=r,effective_from=date(2019,1,1),effective_to=date(2021,1,1),known_at=datetime(2019,1,1,tzinfo=timezone.utc),status='verified',source_ref='synthetic-fixture',algorithm=algorithm if r=='adjustment' else None) for r in TRAINING_REQUIREMENTS])
    return row,evidence


def test_only_certified_algorithm_materializes():
    row,evidence=certified_fixture()
    out=build_analysis_prices(pl.DataFrame([row]),evidence)
    assert out['total_return_close'][0]==2.2
    assert out['price_available_at'][0]==row['quote_available_at']
    _,evidence=certified_fixture('unknown')
    with pytest.raises(EvidenceMissing,match='algorithm'): build_analysis_prices(pl.DataFrame([row]),evidence)


@pytest.mark.parametrize('when',[datetime(2020,1,2,18),datetime.fromisoformat('2019-01-01T18:00:00+08:00'),datetime.fromisoformat('2020-01-03T18:00:00+08:00')])
def test_availability_requires_date_and_timezone(when):
    row,evidence=certified_fixture(); row['quote_available_at']=when
    with pytest.raises(EvidenceMissing): build_analysis_prices(pl.DataFrame([row]),evidence)


def test_unknown_event_isolates_price_for_labels():
    row,evidence=certified_fixture(); row['event_invalid_reason']='unresolved >50bp event'
    out=build_analysis_prices(pl.DataFrame([row]),evidence)
    assert out['total_return_close'][0] is None and not out['return_valid'][0]
    assert out['return_invalid_reason'][0]==row['event_invalid_reason']


def test_evidence_publication_delays_price_availability():
    from datetime import timezone
    row,evidence=certified_fixture()
    later=datetime(2020,1,2,11,tzinfo=timezone.utc)
    row['signal_as_of']=later
    evidence=evidence.with_columns(pl.when(pl.col('requirement')=='corporate_actions').then(pl.lit(later)).otherwise(pl.col('known_at')).alias('known_at'))
    assert build_analysis_prices(pl.DataFrame([row]),evidence)['price_available_at'][0]==later


def test_signal_availability_publication_delays_price():
    from datetime import timezone
    row,evidence=certified_fixture()
    actual=row.pop('quote_available_at')
    later=datetime(2020,1,2,11,tzinfo=timezone.utc)
    row['signal_as_of']=later
    records=evidence.to_dicts()
    records.append(dict(records[0],requirement='signal_availability',known_at=later,value=actual.isoformat(),algorithm=None))
    evidence=pl.DataFrame(records,infer_schema_length=None)
    out=build_analysis_prices(pl.DataFrame([row]),evidence)
    assert out['price_available_at'][0]==later


def test_event_mapping_timestamp_separate_from_quote():
    row,evidence=certified_fixture()
    out=build_analysis_prices(pl.DataFrame([row]),evidence)
    assert out['event_mapping_available_at'][0] == evidence['known_at'][0]
    row['event_invalid_reason']='unknown event'
    assert build_analysis_prices(pl.DataFrame([row]),evidence)['event_mapping_available_at'][0] is None
