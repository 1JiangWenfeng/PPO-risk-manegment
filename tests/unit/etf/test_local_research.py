from datetime import date, timedelta

import polars as pl
import pytest

from cvar_portfolio.etf.local_research import classify_name, prepare_panel, research_labels, STATUS
from cvar_portfolio.etf.pipeline import _require_real_registry
from cvar_portfolio.etf.contracts import EvidenceMissing


@pytest.mark.parametrize('name', [None,'','货币ETF','国债ETF','纳指ETF','港股科技ETF','黄金ETF','未知产品'])
def test_research_names_exclude_unknown_and_non_domestic_equity(name):
    assert classify_name(name)[0] is None


def test_name_proxy_is_not_historical_index_certification():
    assert classify_name('华夏沪深300ETF')[0] == classify_name('沪深300ETF华夏')[0]
    assert classify_name('沪深300ETF退市')[0] == classify_name('沪深300ETF')[0]
    assert classify_name('科创50ETF')[0] != classify_name('上证50ETF')[0]
    with pytest.raises(EvidenceMissing):
        _require_real_registry(dict(evidence=dict(input_kind=STATUS,status=STATUS)))


def raw_fixture():
    days=[]; d=date(2019,1,1)
    while len(days)<270:
        if d.weekday()<5: days.append(d)
        d+=timedelta(days=1)
    rows=[dict(trade_date=d,ts_code='510300.SH',name_snapshot='沪深300ETF',
               open=1.,high=1.1,low=.9,close=1.,pre_close=1.,adj_factor=1.,pct_chg=0.,
               volume_lots=100.,amount_cny=20_000_000.) for d in days]
    return days,pl.DataFrame(rows)


def test_proxy_pool_does_not_backfill_names_or_use_future_rows():
    days,raw=raw_fixture()
    _,first=prepare_panel(raw,days)
    changed=raw.with_columns(pl.when(pl.col('trade_date')==days[-1]).then(pl.lit('国债ETF')).otherwise(pl.col('name_snapshot')).alias('name_snapshot'))
    _,second=prepare_panel(changed,days)
    assert first.filter(pl.col('trade_date')<days[-1]).equals(second.filter(pl.col('trade_date')<days[-1]))
    assert not second.tail(1)['eligible'][0]
    assert first.filter(pl.col('selected')).height==18
    missing=raw.with_columns(pl.when(pl.col('trade_date')==days[-2]).then(pl.lit('')).otherwise(pl.col('name_snapshot')).alias('name_snapshot'))
    _,third=prepare_panel(missing,days)
    assert third.filter(pl.col('trade_date')==days[-2])['identity_reason'][0]=='missing_name'


def test_labels_use_t1_t6_and_event_or_gap_breaks_horizon():
    days,raw=raw_fixture()
    # Smooth, source-consistent synthetic returns with a known exact ratio.
    prices=[1+.001*i for i in range(len(days))]
    raw=raw.with_columns(pl.Series('close',prices),pl.Series('pct_chg',[0.]+[(prices[i]/prices[i-1]-1)*100 for i in range(1,len(days))]))
    panel,_=prepare_panel(raw,days)
    labels=research_labels(panel,days)
    first=labels.row(0,named=True)
    assert first['entry_date']==days[1] and first['exit_date']==days[6]
    assert first['return_5d']==pytest.approx(prices[6]/prices[1]-1)
    assert first['evidence_status']==STATUS
    event_panel=panel.with_columns(pl.when(pl.col('trade_date')==days[3]).then(pl.lit(False)).otherwise(pl.col('return_valid')).alias('return_valid'))
    assert not research_labels(event_panel,days).row(0,named=True)['label_valid']
    gap=panel.filter(pl.col('trade_date')!=days[3])
    assert not research_labels(gap,days).row(0,named=True)['label_valid']


def test_return_discrepancy_isolates_event_and_preserves_unverified_marker():
    days,raw=raw_fixture()
    raw=raw.with_columns(pl.when(pl.col('trade_date')==days[20]).then(pl.lit(2.)).otherwise(pl.col('adj_factor')).alias('adj_factor'))
    panel,audit=prepare_panel(raw,days)
    assert audit['event_isolated'].sum()==2  # Jump and reversal are both unexplained.
    assert panel['data_certified'].to_list()==[False]*len(days)
    assert 'quote_available_at' not in panel.columns
    assert panel['assumed_available_at'][0]==panel['price_available_at'][0]
