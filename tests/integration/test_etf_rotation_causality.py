"""Adversarial prefix tests on artificial data, never actual ETF observations."""
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
import polars as pl
import pytest
from cvar_portfolio.etf_rotation import pipeline as p
from cvar_portfolio.etf_rotation.data import admit_panel, CALENDAR_SCHEMA
from cvar_portfolio.etf_rotation.evidence import time
from cvar_portfolio.etf_rotation.protocol import load_protocol
from cvar_portfolio.etf_rotation.synthetic import synthetic_inputs

CONFIG=Path('configs/etf-industry-rotation.json')


def test_future_prices_amount_classification_listing_do_not_change_prefix(tmp_path,monkeypatch):
    config=load_protocol(CONFIG); fixture=synthetic_inputs(config)
    days=fixture['panel']['trade_date'].unique().sort().to_list(); cutoff=days[390]
    normal=p.run_stage('backtest',CONFIG,{},tmp_path/'normal','synthetic')
    changed=deepcopy(fixture)
    changed['quotes']=fixture['quotes'].with_columns(
        pl.when(pl.col('trade_date')>cutoff).then(pl.col('close')*500).otherwise(pl.col('close')).alias('close'),
        pl.when(pl.col('trade_date')>cutoff).then(1.).otherwise(pl.col('amount_cny')).alias('amount_cny'))
    future=cutoff+timedelta(days=1)
    for r in changed['evidence']:
        if r['ts_code']=='SYN0' and r['kind'] in ('industry','listing'):
            r['effective_to']=str(cutoff)
    for kind,payload in [('industry',{'group_id':'future_group'}),('listing',{'listed':False})]:
        old=next(r for r in fixture['evidence'] if r['ts_code']=='SYN0' and r['kind']==kind)
        changed['evidence'].append(dict(old,effective_from=str(future),published_at=f'{future}T10:00:00+08:00',payload=payload))
    changed['panel'],changed['exclusions']=admit_panel(changed['quotes'],changed['evidence'],
        p.causal_calendar(changed['calendar'],days[-1]),config)
    monkeypatch.setattr(p,'synthetic_inputs',lambda c:changed)
    altered=p.run_stage('backtest',CONFIG,{},tmp_path/'altered','synthetic')
    import json
    for account in json.loads((Path(normal['manifest_path']).parent/'accounts.json').read_text()):
        def prefix(result,key):
            rows=json.loads((Path(result['manifest_path']).parent/account/'account.json').read_text())[key]
            return [r for r in rows if r.get('signal_date',r.get('date'))<=str(cutoff)]
        for key in ('orders','ledger','positions','fills'):
            assert prefix(normal,key)==prefix(altered,key)
    for table,column in [('eligible','date'),('returns','date'),('scores','date'),('targets-rotation','signal_date')]:
        a=pl.read_parquet(tmp_path/'normal/signals/attempt-0001'/f'{table}.parquet')
        b=pl.read_parquet(tmp_path/'altered/signals/attempt-0001'/f'{table}.parquet')
        assert a.filter(pl.col(column)<=cutoff).equals(b.filter(pl.col(column)<=cutoff))


def test_midweek_prefix_uses_full_calendar_and_matches_history(tmp_path,monkeypatch):
    config=load_protocol(CONFIG);fixture=synthetic_inputs(config)
    days=fixture['panel']['trade_date'].unique().sort().to_list()
    cutoff=next(d for d in days[380:] if d.weekday()==2)
    full=p.run_stage('backtest',CONFIG,{},tmp_path/'full','synthetic')
    prefix=deepcopy(fixture)
    prefix['panel']=prefix['panel'].filter(pl.col('trade_date')<=cutoff)
    prefix['demonstration_scope'][1]=str(cutoff)
    monkeypatch.setattr(p,'synthetic_inputs',lambda c:prefix)
    short=p.run_stage('backtest',CONFIG,{},tmp_path/'prefix','synthetic')
    import json
    for account in json.loads((Path(full['manifest_path']).parent/'accounts.json').read_text()):
        a=json.loads((Path(full['manifest_path']).parent/account/'account.json').read_text())
        b=json.loads((Path(short['manifest_path']).parent/account/'account.json').read_text())
        for key in ('orders','ledger','positions','fills'):
            assert [r for r in a[key] if r.get('date',r.get('execute_date'))<=str(cutoff)]==b[key]
    schedule=pl.read_parquet(tmp_path/'prefix/signals/attempt-0001/schedule.parquet')
    assert cutoff not in schedule['signal_date'].to_list()


def test_future_calendar_revision_cannot_rewrite_past():
    fixture=synthetic_inputs(load_protocol(CONFIG)); calendar=fixture['calendar']
    days=calendar['trade_date'].to_list();cutoff=days[360]
    future=calendar.filter(pl.col('trade_date')!=days[100]).with_columns(
        pl.lit('revision-later').alias('revision_id'),
        pl.lit(time(f'{cutoff+timedelta(days=1)}T12:00:00+08:00')).cast(CALENDAR_SCHEMA['known_at']).alias('known_at'))
    revised=pl.concat([calendar,future])
    assert p.causal_calendar(calendar,cutoff).equals(p.causal_calendar(revised,cutoff))
    assert p.weekly_schedule(calendar,days[315],cutoff).equals(p.weekly_schedule(revised,days[315],cutoff))
