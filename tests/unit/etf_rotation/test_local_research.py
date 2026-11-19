"""Research assumptions stay separate; same-row identities and prefix invariance."""
from datetime import date, timedelta, datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from cvar_portfolio.etf_rotation.local_research import classify, prepare, run
from cvar_portfolio.etf_rotation.protocol import load_protocol
from cvar_portfolio.etf_rotation.data import CALENDAR_SCHEMA
from cvar_portfolio.etf_rotation.universe import eligibility
from cvar_portfolio.etf_rotation.signals import industry_returns, score_industries

SPEC=json.loads(Path('configs/etf-industry-rotation.local-research.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('name,asset,group',[
    ('国泰银行ETF','industry','银行'),('中银证券银行ETF','industry','银行'),
    ('半导体ETF','industry','电子'),('消费电子ETF','industry','电子'),
    ('港股消费电子ETF',None,None),('生物科技ETF','industry','医药医疗'),
    ('恒生生物科技ETF',None,None),('电力设备ETF','industry','电力设备'),
    ('煤炭ETF(退市)','industry','煤炭'),('国债ETF','treasury','国债'),
    ('公司债ETF',None,None),('沪深300ETF',None,None),('消费ETF',None,None),
    ('新能源车ETF',None,None),('机器人ETF',None,None),('金融地产ETF',None,None),
    ('银行医药ETF',None,None),('',None,None)])
def test_same_row_classifier(name,asset,group):
    assert classify(name,SPEC)[:2]==(asset,group)


def raw_fixture(n=340):
    days=[date(2019,1,1)+timedelta(days=i) for i in range(n)]
    rows=[dict(trade_date=d,ts_code=code,name_snapshot=('银行ETF' if j==0 else '医药ETF') if i>=5 else '',
         close=2+(i*.003)+.02*((i+j)%7),adj_factor=1.,pct_chg=0.,
         volume_lots=1000.,amount_cny=20_000_000.)
         for i,d in enumerate(days) for j,code in enumerate(['A','B'])]
    return days,pl.DataFrame(rows)


def test_first_anchor_missing_names_gaps_and_future_do_not_rewrite_prefix():
    days,raw=raw_fixture()
    full=prepare(raw,days,SPEC)
    assert full[0]['trade_date'].min()==days[5]  # No name backfill from later days.
    assert full[1].filter((pl.col('ts_code')=='A') & (pl.col('trade_date')==days[0]))['unit_price'].item()==1.
    cutoff=days[320]
    changed=raw.with_columns(
        pl.when(pl.col('trade_date')>cutoff).then(pl.col('close')*400).otherwise(pl.col('close')).alias('close'),
        pl.when(pl.col('trade_date')>cutoff).then(pl.lit('国债ETF')).otherwise(pl.col('name_snapshot')).alias('name_snapshot'))
    altered=prepare(changed,days,SPEC)
    prefix=prepare(raw.filter(pl.col('trade_date')<=cutoff),[d for d in days if d<=cutoff],SPEC)
    for a,b,c in zip(full,altered,prefix):
        assert_frame_equal(a.filter(pl.col('trade_date')<=cutoff),b.filter(pl.col('trade_date')<=cutoff))
        assert_frame_equal(a.filter(pl.col('trade_date')<=cutoff),c)
    missing=raw.filter(~((pl.col('ts_code')=='A') & (pl.col('trade_date')==days[20])))
    panel=prepare(missing,days,SPEC)[0]
    assert not panel.filter((pl.col('ts_code')=='A') & (pl.col('trade_date')==days[21]))['return_valid'].item()
    assert panel.filter((pl.col('ts_code')=='A') & (pl.col('trade_date')==days[21]))['unit_price'].item()>0


def test_research_scores_are_prefix_invariant():
    days,raw=raw_fixture()
    cfg=load_protocol(Path('configs/etf-industry-rotation.json'))
    calendar=pl.DataFrame([dict(trade_date=d,known_at=datetime(2015,1,1,tzinfo=ZoneInfo('Asia/Shanghai')),
                               source_sha256='assumed') for d in days],schema=CALENDAR_SCHEMA)
    cut=days[325]; prefix_calendar=calendar.filter(pl.col('trade_date')<=cut)
    full_panel=prepare(raw,days,SPEC)[0]
    short_panel=prepare(raw.filter(pl.col('trade_date')<=cut),days[:326],SPEC)[0]
    full_eligible=eligibility(full_panel,calendar,cfg)
    short_eligible=eligibility(short_panel,prefix_calendar,cfg)
    assert_frame_equal(full_eligible.filter(pl.col('date')<=cut),short_eligible)
    full_returns,_=industry_returns(full_panel,full_eligible,calendar)
    short_returns,_=industry_returns(short_panel,short_eligible,prefix_calendar)
    a=score_industries(full_returns,calendar); b=score_industries(short_returns,prefix_calendar)
    assert_frame_equal(a.filter(pl.col('date')<=cut),b)


def test_research_output_cannot_overwrite_strict_inputs(tmp_path):
    with pytest.raises(ValueError,match='new child'):
        run('configs/etf-industry-rotation.local-research.json',tmp_path/'bad')
