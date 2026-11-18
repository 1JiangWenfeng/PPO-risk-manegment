from datetime import date, datetime, timezone
import pandas as pd
import polars as pl
import pytest
from cvar_portfolio.etf.splits import annual_schedule, split_samples
from cvar_portfolio.etf.contracts import InvalidData


def test_schedule_synthetic_weekdays():
    cal=pd.bdate_range('2016-01-01','2026-09-30').date.tolist()
    versions=annual_schedule(cal)
    assert [v['version_year'] for v in versions]==[2020,2021,2022,2023]
    assert versions[-1]['score_end']==date(2026,9,30)
    assert all(v['cutoff'].year<2024 for v in versions)
    with pytest.raises(InvalidData): annual_schedule(cal[:-10])


def test_purge_maturity_and_common_groups():
    v=dict(cutoff=date(2020,12,31),earlystop_start=date(2020,7,1))
    rows=[]
    for day,exit in [(date(2020,6,1),date(2020,6,9)),(date(2020,6,30),date(2020,7,2)),(date(2020,8,1),date(2020,8,8)),(date(2020,12,1),date(2020,12,31))]:
        for i in range(10): rows.append(dict(ts_code=str(i),signal_date=day,exit_date=exit,available_at=datetime(2020,12,30,tzinfo=timezone.utc),label_valid=True,return_5d=float(i)))
    policy=dict(min_group_size=10,min_fit_days=1,min_fit_rows=10,min_earlystop_days=1,min_earlystop_rows=10)
    out=split_samples(pl.DataFrame(rows),v,datetime(2020,12,31,tzinfo=timezone.utc),policy)
    assert out['fit'].height==10 and out['earlystop'].height==10
    assert out['diagnostics']['purged_rows'][0]==10
    assert out['diagnostics']['immature_rows'][0]==10
    with pytest.raises(InvalidData): split_samples(pl.DataFrame(rows),v,datetime(2020,12,31),policy)
    with pytest.raises(InvalidData, match='insufficient training samples') as exc:
        split_samples(pl.DataFrame(rows),v,datetime(2020,12,31,tzinfo=timezone.utc),{})
    assert exc.value.diagnostics['insufficient_samples']


def test_constant_and_small_groups_are_diagnosed():
    version=dict(cutoff=date(2020,12,31),earlystop_start=date(2020,7,1))
    rows=[]
    for day, count, constant in [(date(2020,1,1),10,False),(date(2020,2,1),10,True),(date(2020,3,1),9,False),(date(2020,8,1),10,False)]:
        for i in range(count):
            rows.append(dict(ts_code=str(i),signal_date=day,exit_date=day,available_at=datetime(2020,12,1,tzinfo=timezone.utc),label_valid=True,return_5d=0.0 if constant else float(i)))
    policy=dict(min_fit_days=1,min_fit_rows=10,min_earlystop_days=1,min_earlystop_rows=10)
    out=split_samples(pl.DataFrame(rows),version,datetime(2020,12,31,tzinfo=timezone.utc),policy)
    assert out['diagnostics']['constant_group_days'][0]==1
    assert out['diagnostics']['small_group_days'][0]==1
