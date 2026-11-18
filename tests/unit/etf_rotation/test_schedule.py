from datetime import date, datetime
from zoneinfo import ZoneInfo
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.schedule import weekly_schedule, select_treasury, scope_dates, EvidenceMissing

TZ = ZoneInfo('Asia/Shanghai')
def calendar(days, late=None):
    return pl.DataFrame({'trade_date': [date.fromisoformat(d) for d in days],
        'known_at': [datetime(2020,1,1,tzinfo=TZ) if d != late else datetime(2022,1,1,tzinfo=TZ) for d in days],
        'source_sha256': ['synthetic']*len(days)})

def test_holiday_and_sample_tail():
    cal=calendar(['2021-02-08','2021-02-09','2021-02-10','2021-02-18','2021-02-19','2021-02-22'])
    assert weekly_schedule(cal,date(2021,2,8),date(2021,2,18)).rows()==[(date(2021,2,10),date(2021,2,18))]

def test_friday_closed_and_signal_before_start():
    cal=calendar(['2020-12-28','2020-12-31','2021-01-04','2021-01-08','2021-01-11'])
    assert weekly_schedule(cal,date(2021,1,1),date(2021,1,4)).rows()==[(date(2020,12,31),date(2021,1,4))]

def test_no_tail_signal_or_outside_execution():
    cal=calendar(['2021-01-04','2021-01-06','2021-01-08','2021-01-11'])
    assert weekly_schedule(cal,date(2021,1,4),date(2021,1,6)).is_empty()
    with pytest.raises(EvidenceMissing,match='calendar_unavailable'):
        weekly_schedule(calendar(['2021-01-04','2021-01-06']),date(2021,1,4),date(2021,1,6))

def test_future_announcement_cannot_make_thursday_endpoint():
    cal=calendar(['2021-01-07','2021-01-08','2021-01-11'],late='2021-01-08')
    with pytest.raises(EvidenceMissing,match='calendar_unavailable'):
        weekly_schedule(cal,date(2021,1,7),date(2021,1,11))

def test_treasury_member_not_proxy_and_fixed_historical_choice():
    rows=[{'date':date(2020,12,31),'ts_code':c,'asset_type':'treasury','member_eligible':True,'proxy_eligible':False,'amount20':a} for c,a in [('B',20.),('A',20.)]]
    rows += [{'date':date(2021,1,4),'ts_code':'B','asset_type':'treasury','member_eligible':True,'proxy_eligible':True,'amount20':1000.}]
    chosen=select_treasury(pl.DataFrame(rows),date(2020,12,31))
    assert chosen=={'code':'A','selection_date':date(2020,12,31),'amount20':20.,'evidence_ids':[]}
    assert chosen['code']=='A'
    with pytest.raises(EvidenceMissing,match='treasury_unavailable'):
        select_treasury(pl.DataFrame(rows).with_columns(pl.lit(False).alias('member_eligible')),date(2020,12,31))

def test_scope_uses_calendar_not_quotes():
    cal=calendar(['2020-12-31','2021-01-04','2024-01-02'])
    cfg={'development':['2021-01-01','2023-12-31'],'evaluation':['2024-01-01','2026-09-30']}
    assert scope_dates(cal,'development',cfg)==[date(2021,1,4)]
    with pytest.raises(ValueError): scope_dates(cal,'other',cfg)

def test_revision_removal_does_not_rewrite_earlier_signal():
    original=calendar(['2021-01-04','2021-01-08','2021-01-11','2021-01-14','2021-01-15','2021-01-18','2021-01-22','2021-01-25'])
    old=original.with_columns(pl.lit('old').alias('revision_id'),pl.lit(date(2021,1,4)).alias('coverage_start'),pl.lit(date(2021,1,31)).alias('coverage_end'))
    revised=old.filter(pl.col('trade_date')!=date(2021,1,15)).with_columns(pl.lit('new').alias('revision_id'),pl.lit(datetime(2021,1,12,tzinfo=TZ)).alias('known_at'))
    cal=pl.concat([old,revised])
    assert weekly_schedule(cal,date(2021,1,4),date(2021,1,18)).rows()==[(date(2021,1,8),date(2021,1,11)),(date(2021,1,14),date(2021,1,18))]
    assert date(2021,1,15) not in scope_dates(cal,'development',{'development':['2021-01-04','2021-01-31']})


def test_revision_addition_is_available_only_after_publication():
    old=calendar(['2021-01-04','2021-01-07','2021-01-11','2021-01-14','2021-01-18']).with_columns(pl.lit('old').alias('revision_id'),pl.lit(date(2021,1,4)).alias('coverage_start'),pl.lit(date(2021,1,31)).alias('coverage_end'))
    new=calendar(['2021-01-04','2021-01-07','2021-01-08','2021-01-11','2021-01-14','2021-01-15','2021-01-18']).with_columns(pl.lit('new').alias('revision_id'),pl.lit(date(2021,1,4)).alias('coverage_start'),pl.lit(date(2021,1,31)).alias('coverage_end'),pl.lit(datetime(2021,1,12,tzinfo=TZ)).alias('known_at'))
    assert weekly_schedule(pl.concat([old,new]),date(2021,1,4),date(2021,1,18)).rows()==[(date(2021,1,7),date(2021,1,11)),(date(2021,1,15),date(2021,1,18))]


@pytest.mark.parametrize('change', ['null','duplicate','partial_revision'])
def test_bad_calendar_metadata(change):
    cal=calendar(['2021-01-04','2021-01-08','2021-01-11'])
    if change=='null': cal=cal.with_columns(pl.lit(None,dtype=pl.String).alias('source_sha256'))
    elif change=='duplicate': cal=pl.concat([cal,cal.head(1)])
    else: cal=cal.with_columns(pl.lit('r1').alias('revision_id'))
    with pytest.raises(ValueError): weekly_schedule(cal,date(2021,1,4),date(2021,1,8))

def test_treasury_does_not_fall_back_to_stale_membership():
    old=pl.DataFrame({'date':[date(2020,12,30)],'ts_code':['A'],'asset_type':['treasury'],'member_eligible':[True],'amount20':[20.]})
    with pytest.raises(EvidenceMissing,match='treasury_unavailable'):
        select_treasury(old,date(2020,12,31))


def test_treasury_passes_actual_evidence_identifiers():
    rows=pl.DataFrame({'date':[date(2020,12,31)],'ts_code':['A'],'asset_type':['treasury'],'member_eligible':[True],'amount20':[20.],'evidence_ids':[['identity-sha','liquidity-sha']]})
    assert select_treasury(rows,date(2020,12,31))['evidence_ids']==['identity-sha','liquidity-sha']


def test_revision_missing_certified_interval_blocks():
    cal=calendar(['2021-01-04','2021-01-08','2021-01-11']).with_columns(pl.lit('r').alias('revision_id'),pl.lit(date(2021,1,4)).alias('coverage_start'),pl.lit(date(2021,1,17)).alias('coverage_end'))
    with pytest.raises(EvidenceMissing,match='calendar_unavailable'):
        weekly_schedule(cal,date(2021,1,1),date(2021,1,11))

@pytest.mark.parametrize('missing', ['week_coverage','publication','next_publication'])
def test_prestart_signal_with_missing_evidence_blocks(missing):
    cal=calendar(['2021-01-08','2021-01-11','2021-01-15','2021-01-18'])
    if missing=='week_coverage':
        cal=cal.with_columns(pl.lit('r').alias('revision_id'),pl.lit(date(2021,1,8)).alias('coverage_start'),pl.lit(date(2021,1,24)).alias('coverage_end'))
    elif missing=='publication':
        cal=cal.with_columns(pl.lit('r').alias('revision_id'),pl.lit(date(2021,1,4)).alias('coverage_start'),pl.lit(date(2021,1,24)).alias('coverage_end'),pl.lit(datetime(2021,1,9,tzinfo=TZ)).alias('known_at'))
    else:
        cal=cal.with_columns(pl.when(pl.col('trade_date')==date(2021,1,11)).then(pl.lit(datetime(2021,1,9,tzinfo=TZ))).otherwise(pl.col('known_at')).alias('known_at'))
    with pytest.raises(EvidenceMissing,match='calendar_unavailable'):
        weekly_schedule(cal,date(2021,1,11),date(2021,1,11))


def test_irrelevant_earlier_incomplete_week_does_not_block():
    cal=calendar(['2020-12-31','2021-01-04','2021-01-08','2021-01-11','2021-01-15','2021-01-18']).with_columns(pl.lit('r').alias('revision_id'),pl.lit(date(2020,12,31)).alias('coverage_start'),pl.lit(date(2021,1,24)).alias('coverage_end'))
    assert weekly_schedule(cal,date(2021,1,11),date(2021,1,11)).rows()==[(date(2021,1,8),date(2021,1,11))]

def test_prestart_signal_without_then_known_next_open_blocks():
    old=calendar(['2021-01-08']).with_columns(pl.lit('old').alias('revision_id'),pl.lit(date(2021,1,4)).alias('coverage_start'),pl.lit(date(2021,1,10)).alias('coverage_end'))
    new=calendar(['2021-01-08','2021-01-11','2021-01-15','2021-01-18']).with_columns(pl.lit('new').alias('revision_id'),pl.lit(date(2021,1,4)).alias('coverage_start'),pl.lit(date(2021,1,24)).alias('coverage_end'),pl.lit(datetime(2021,1,9,tzinfo=TZ)).alias('known_at'))
    with pytest.raises(EvidenceMissing,match='calendar_unavailable'):
        weekly_schedule(pl.concat([old,new]),date(2021,1,11),date(2021,1,11))
