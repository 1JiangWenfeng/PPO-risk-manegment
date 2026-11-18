from datetime import date, datetime, timezone

import polars as pl
import pytest

from cvar_portfolio.etf.contracts import EvidenceMissing
from cvar_portfolio.etf.data import select_equity_scope, build_analysis_prices


def fixture():
    rows = [dict(trade_date=date(2020, 1, day), ts_code=code,
                 signal_as_of=datetime(2020, 1, day, 10, tzinfo=timezone.utc),
                 name_snapshot='future label', close=1., adj_factor=1.)
            for day in (2, 3) for code in ('510300.SH', '511010.SH')]
    entries = [dict(ts_code=code, requirement=kind,
                    effective_from=date(2020, 1, 1), effective_to=date(2021, 1, 1),
                    known_at=datetime(2019, 1, 1, tzinfo=timezone.utc),
                    status='verified', source_ref='synthetic-test',
                    value=identity if kind == 'classification' else 'test-index')
               for code, identity in [('510300.SH', 'ETF|equity|CN_A'), ('511010.SH', 'ETF|bond|CN')]
               for kind in ('classification', 'index_id')]
    return pl.DataFrame(rows), pl.DataFrame(entries)


def test_scope_ignores_names_and_still_requires_price_evidence():
    panel, entries = fixture()
    kept, audit = select_equity_scope(panel, entries)
    assert kept.height == 2 and kept['ts_code'].unique().to_list() == ['510300.SH']
    assert audit.height == panel.height
    assert audit.filter(~pl.col('in_scope'))['reason'].to_list() == ['outside mainland equity ETF scope'] * 2
    with pytest.raises(EvidenceMissing):
        build_analysis_prices(kept, entries)
    changed = panel.with_columns(pl.lit(None, dtype=pl.String).alias('name_snapshot'))
    assert select_equity_scope(changed, entries)[1].equals(audit)


def test_late_identity_excludes_only_unknown_dates():
    panel, entries = fixture()
    entries = entries.with_columns(pl.when(pl.col('requirement') == 'classification')
        .then(pl.lit(datetime(2020, 1, 3, 9, tzinfo=timezone.utc))).otherwise(pl.col('known_at')).alias('known_at'))
    kept, audit = select_equity_scope(panel, entries)
    assert kept.select('trade_date', 'ts_code').rows() == [(date(2020, 1, 3), '510300.SH')]
    assert 'published after' in audit.filter((pl.col('ts_code') == '510300.SH') & (pl.col('trade_date') == date(2020, 1, 2)))['reason'][0]


@pytest.mark.parametrize('change', ['missing_index', 'blank_index', 'overlapping_identity', 'missing_timing'])
def test_unknown_or_ambiguous_identity_never_admitted(change):
    panel, entries = fixture()
    if change == 'missing_index':
        entries = entries.filter(pl.col('requirement') != 'index_id')
    elif change == 'blank_index':
        entries = entries.with_columns(pl.when(pl.col('requirement') == 'index_id').then(pl.lit('')).otherwise(pl.col('value')).alias('value'))
    elif change == 'overlapping_identity':
        entries = pl.concat([entries, entries.filter(pl.col('requirement') == 'classification')])
    else:
        panel = panel.with_columns(pl.lit(None, dtype=pl.Datetime('us', 'UTC')).alias('signal_as_of'))
    kept, audit = select_equity_scope(panel, entries)
    assert kept.is_empty() and audit.height == 4 and not audit['in_scope'].any()


def test_empty_evidence_excludes_and_empty_panel_has_stable_schema():
    panel, _ = fixture()
    kept, audit = select_equity_scope(panel, pl.DataFrame())
    assert kept.is_empty() and audit.height == 4
    kept, audit = select_equity_scope(panel.head(0), pl.DataFrame())
    assert kept.is_empty() and audit.schema['in_scope'] == pl.Boolean
