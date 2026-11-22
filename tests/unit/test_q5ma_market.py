"""Causal, endpoint-aligned market histories and bound-source adapters."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

from cvar_portfolio.etf.artifacts import sha256
from cvar_portfolio.q5_multiasset.contracts import MarketPanel, ResearchError
from cvar_portfolio.q5_multiasset import market


def test_endpoint_alignment_and_history():
    p = np.array([[100.], [110.], [99.]])
    r = market.end_returns(p)
    assert np.isnan(r[0, 0])
    np.testing.assert_allclose(r[1:, 0], [.1, -.1])
    assert market.history_mask(r, 2)[:, 0].tolist() == [False, False, True]
    r[1, 0] = np.nan
    assert not market.history_mask(r, 2)[2, 0]


@pytest.mark.parametrize('prices', [[[0.], [2.]], [[2.], [-1.]], [[np.inf], [2.]]])
def test_invalid_prices_never_become_zero_returns(prices):
    assert np.isnan(market.end_returns(prices)).all()


def test_zero_returns_are_real_and_253_prices_required():
    r = market.end_returns(np.ones((254, 2)))
    mask = market.history_mask(r)
    assert not mask[251].any()
    assert mask[252:].all()
    r[100, 1] = np.nan
    assert mask[252, 0] and not market.history_mask(r)[252, 1]


@pytest.mark.parametrize('fn,args', [(market.end_returns, ([1, 2],)),
                                      (market.history_mask, ([[0.]], 0)),
                                      (market.history_mask, ([0.], 1))])
def test_bad_shapes_or_window_fail(fn, args):
    with pytest.raises(ValueError):
        fn(*args)


def panel(prices):
    dates = pd.bdate_range('2021-01-01', periods=len(prices)).strftime('%Y%m%d').astype(int).to_numpy()
    return MarketPanel(dates, ('A', 'B'), ('stock', 'stock'), prices,
                       np.ones_like(prices, dtype=bool), np.ones_like(prices, dtype=bool), {})


def test_window_does_not_drop_old_holding_or_compress_gap():
    p = np.ones((254, 2)); p[100, 1] = np.nan
    m = panel(p)
    w = market.window_at(m, 252, ('A',), np.ones(252) / 252)
    np.testing.assert_array_equal(w.start_dates, m.dates[:252])
    np.testing.assert_array_equal(w.end_dates, m.dates[1:253])
    assert (w.returns == 0).all() and not w.returns.flags.writeable
    with pytest.raises(ResearchError, match='B'):
        market.window_at(m, 252, ('B', 'A'), np.ones(252) / 252)
    with pytest.raises(ResearchError):
        market.window_at(m, 251, ('A',), np.ones(252) / 252)


def test_future_perturbation_keeps_history_prefix():
    p = np.arange(1, 301.)[:, None]
    q = p.copy(); q[280:] *= 300
    np.testing.assert_array_equal(market.end_returns(p)[:280], market.end_returns(q)[:280])
    np.testing.assert_array_equal(market.history_mask(market.end_returns(p))[:280],
                                  market.history_mask(market.end_returns(q))[:280])


@pytest.fixture
def bound(tmp_path, monkeypatch):
    dates = [20211231, 20220104, 20220105, 20220106]
    rows = [dict(trade_date=d, ts_code='A', open=10., high=11., low=9., close=10.,
                 volume=2., amt=20., vwap=10., turn=1., pct_chg=0.) for d in dates]
    rows += [dict(rows[-1], trade_date=20270101, ts_code='FUTURE')]
    pl.DataFrame(rows).write_parquet(tmp_path / 'stocks.parquet')
    pd.DataFrame({'date': dates, 'close': [100.] * 4}).to_csv(tmp_path / 'benchmark.csv', index=False)
    calendar = pd.DataFrame({'date': ['2022-01-04', '2022-01-05', '2022-01-06']})
    calendar.to_csv(tmp_path / 'calendar.csv', index=False)
    etfs = ('510300.SH', '511010.SH', '518880.SH')
    pd.DataFrame({'date': calendar.date, **{c: [1., 1.1, 1.2] for c in etfs}}).to_csv(tmp_path / 'prices.csv', index=False)
    etf_rows = [dict(date=d, code=c, unit_price=p, volume_lots=10., amount_cny=20.,
                     tradable=True, available_at=d+'T18:00:00+08:00', price_basis='unverified')
                for d, p in zip(calendar.date, [1., 1.1, 1.2]) for c in etfs]
    pd.DataFrame(etf_rows).to_parquet(tmp_path / 'unified_panel.parquet', index=False)
    (tmp_path / 'manifest.json').write_text(json.dumps({'outputs': {'unified_panel.parquet': sha256(tmp_path / 'unified_panel.parquet')}}))
    pd.DataFrame({'date': dates, 'close': [100., 101., 101., 102.],
                  'return': [np.nan, .01, 0., 102/101-1]}).to_csv(tmp_path / 'treasury.csv', index=False)
    pd.DataFrame({'date': dates, 'close': [100., 101., 101., 102.]}).to_csv(tmp_path / 'treasury_levels.csv', index=False)
    names = dict(stocks='stocks.parquet', benchmark='benchmark.csv', etf_calendar='calendar.csv',
                 etf_prices='prices.csv', etf_manifest='manifest.json', treasury_levels='treasury.csv')
    cfg = {'end': '2026-09-30', 'etf_history_start': '2022-01-04', 'risk_window': 252,
           'available_time': '18:00:00+08:00', 'sources': {k: {'sha256': sha256(tmp_path / v)} for k, v in names.items()}}
    bindings = {'sources': {k: {'path': str(tmp_path / v), 'sha256': sha256(tmp_path / v)} for k, v in names.items()},
                'bundle': {'path': str(tmp_path)}}
    bindings['derived_dependencies'] = market.bind_derived_dependencies(bindings['sources'])
    def prepared(quote, days):
        quote['open'][0] = np.nan  # Real function mutates input; preserve original prices/status.
        return np.isfinite(quote['close']), np.vstack([np.zeros((len(days)-1, 1)), [[np.nan]]]), 0
    def quotes(scan, days, codes, fields):
        data = scan.collect().to_pandas().set_index(['trade_date', 'ts_code'])
        ix = pd.MultiIndex.from_product([days, codes])
        return {f: data[f].reindex(ix).to_numpy().reshape(len(days), len(codes)) for f in fields}
    predict = SimpleNamespace(load_quotes=quotes, prepared_market=prepared,
                              benchmark_close=lambda path, days: np.ones(len(days)))
    monkeypatch.setattr(market, 'validate_config', lambda c: c)
    monkeypatch.setattr(market, 'load_reference', lambda path: SimpleNamespace(predict=predict))
    return cfg, bindings, tmp_path


def test_load_capped_axes_bound_etf_proxy_and_readonly_inference(bound):
    cfg, bindings, _ = bound
    m, inputs = market.load_market(cfg, bindings)
    assert inputs['codes'] == ('A',) and len(inputs['dates']) == 4
    assert 'FUTURE' not in m.codes
    assert m.metadata['instruments']['CBA00621']['instrument_kind'] == 'index_proxy'
    assert m.metadata['instruments']['CBA00621']['permitted_arms'] == ['B0']
    assert m.metadata['instruments']['CBA00621']['real_tradeable'] is False
    assert m.classes[m.codes.index('CBA00621')] == 'treasury'
    assert m.can_buy[:, m.codes.index('CBA00621')].all()
    assert np.isnan(m.prices[0, m.codes.index('511010.SH')])
    assert not m.can_buy[0, m.codes.index('511010.SH')]
    assert m.prices[0, m.codes.index('A')] == 10.
    for a in [inputs['dates'], inputs['eligible'], inputs['returns'], *inputs['quote'].values()]:
        assert not a.flags.writeable
    assert m.metadata['calendar_audit']['matched'] is True
    assert not m.metadata['risk_eligible'].any()


def test_streamed_bound_market_matches_original(bound,monkeypatch):
    from pathlib import Path
    from cvar_portfolio.q5_multiasset.sources import load_reference
    cfg,bindings,root=bound
    reference=load_reference(Path(__file__).resolve().parents[2]/'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble')
    monkeypatch.setattr(market,'load_reference',lambda path:reference)
    expected,old=market.load_market(cfg,bindings)
    actual,new=market.load_market(cfg,bindings,scratch=root.parent/('stream-'+root.name))
    assert actual.codes==expected.codes and actual.classes==expected.classes
    for name in ('dates','prices','can_buy','can_sell'):
        np.testing.assert_array_equal(getattr(actual,name),getattr(expected,name))
    for name in ('risk_eligible','exclusion_reason'):
        np.testing.assert_array_equal(actual.metadata[name],expected.metadata[name])
    for name in ('open','close','high','low','volume','amt','pct_chg','direction','reason'):
        np.testing.assert_array_equal(actual.metadata['stock_quote_status'][name],expected.metadata['stock_quote_status'][name])
    for name in ('eligible','returns','dates','benchmark'):
        np.testing.assert_array_equal(new[name],old[name])
    for name in old['quote']:
        np.testing.assert_array_equal(new['quote'][name],old['quote'][name])


def test_bound_child_hash_checked_before_etf_read(bound):
    cfg, bindings, root = bound
    with (root / 'unified_panel.parquet').open('ab') as f:
        f.write(b'tamper')
    with pytest.raises(ResearchError, match='hash'):
        market.load_market(cfg, bindings)


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'unsorted'])
def test_calendar_mismatch_and_invalid_axis_fail(bound, problem):
    cfg, bindings, root = bound
    frame = pd.read_csv(root / 'calendar.csv')
    frame = frame.iloc[1:] if problem == 'missing' else (pd.concat([frame, frame.iloc[:1]]) if problem == 'duplicate' else frame.iloc[::-1])
    frame.to_csv(root / 'calendar.csv', index=False)
    digest = sha256(root / 'calendar.csv')
    cfg['sources']['etf_calendar']['sha256'] = digest
    bindings['sources']['etf_calendar']['sha256'] = digest
    with pytest.raises(ResearchError):
        market.load_market(cfg, bindings)


def test_duplicate_stock_pair_fails(bound):
    cfg, bindings, root = bound
    f = pl.read_parquet(root / 'stocks.parquet')
    pl.concat([f, f.head(1)]).write_parquet(root / 'stocks.parquet')
    digest = sha256(root / 'stocks.parquet')
    cfg['sources']['stocks']['sha256'] = bindings['sources']['stocks']['sha256'] = digest
    with pytest.raises(ResearchError, match='duplicate'):
        market.load_market(cfg, bindings)


def test_stock_direction_proxies_use_current_information_only():
    quote = {f: np.full((5, 1), 10.) for f in ('open', 'high', 'low', 'close', 'volume', 'amt')}
    quote['pct_chg'] = np.array([[np.nan], [1.], [-1.], [0.], [0.]])
    quote['volume'][-1] = 0
    buy, sell, reason, direction = market._stock_flags(quote)
    assert buy[:, 0].tolist() == [False, False, True, True, False]
    assert sell[:, 0].tolist() == [False, True, False, True, False]
    assert reason[0, 0] == 6 and reason[-1, 0] == 1
    assert np.isnan(direction[0, 0])
    quote['close'][-1] = 900
    buy2, sell2, _, _ = market._stock_flags(quote)
    np.testing.assert_array_equal(buy[:4], buy2[:4])
    np.testing.assert_array_equal(sell[:4], sell2[:4])


def rebind_child(cfg, bindings, root, mutate):
    frame = pd.read_parquet(root / 'unified_panel.parquet')
    mutate(frame).to_parquet(root / 'unified_panel.parquet', index=False)
    (root / 'manifest.json').write_text(json.dumps({'outputs': {'unified_panel.parquet': sha256(root / 'unified_panel.parquet')}}))
    cfg['sources']['etf_manifest']['sha256'] = bindings['sources']['etf_manifest']['sha256'] = sha256(root / 'manifest.json')
    bindings['derived_dependencies'] = market.bind_derived_dependencies(bindings['sources'])


@pytest.mark.parametrize('damage',['missing','digest','path'])
def test_market_requires_exact_child_binding(bound,damage):
    cfg,bindings,root=bound
    if damage=='missing':
        bindings.pop('derived_dependencies')
    else:
        child=bindings['derived_dependencies']['etf_manifest/unified_panel.parquet']
        child['sha256' if damage=='digest' else 'path']='0'*64 if damage=='digest' else str(root/'../escape')
    with pytest.raises(ResearchError,match='dependency binding'):
        market.load_market(cfg,bindings)


def test_etf_status_comes_from_bound_volume_and_tradable(bound):
    cfg, bindings, root = bound
    def mutate(frame):
        frame.loc[(frame.code == '511010.SH') & (frame.date == '2022-01-05'), 'volume_lots'] = 0.
        frame.loc[(frame.code == '518880.SH') & (frame.date == '2022-01-06'), 'tradable'] = False
        return frame
    rebind_child(cfg, bindings, root, mutate)
    m, _ = market.load_market(cfg, bindings)
    for day, code in [(2, '511010.SH'), (3, '518880.SH')]:
        col = m.codes.index(code)
        assert np.isfinite(m.prices[day, col]) and not m.can_buy[day, col] and not m.can_sell[day, col]


@pytest.mark.parametrize('issue', ['missing', 'duplicate', 'different_price'])
def test_etf_evidence_requires_every_fixed_asset(bound, issue):
    cfg, bindings, root = bound
    def mutate(frame):
        if issue == 'missing':
            return frame.iloc[1:]
        if issue == 'duplicate':
            return pd.concat([frame, frame.iloc[:1]])
        frame.loc[0, 'unit_price'] = 20.
        return frame
    rebind_child(cfg, bindings, root, mutate)
    with pytest.raises(ResearchError):
        market.load_market(cfg, bindings)


@pytest.mark.parametrize('issue', ['missing', 'wrong_return'])
def test_index_endpoints_are_complete_and_recomputed(bound, issue):
    cfg, bindings, root = bound
    frame = pd.read_csv(root / 'treasury.csv')
    if issue == 'missing':
        frame = frame.iloc[1:]
    else:
        frame.loc[2, 'return'] = .2
    frame.to_csv(root / 'treasury.csv', index=False)
    cfg['sources']['treasury_levels']['sha256'] = bindings['sources']['treasury_levels']['sha256'] = sha256(root / 'treasury.csv')
    with pytest.raises(ResearchError):
        market.load_market(cfg, bindings)


def test_window_preserves_requested_code_order_and_validates_requests():
    p = np.column_stack([np.ones(253), 1.01 ** np.arange(253)])
    m = panel(p)
    w = market.window_at(m, 252, ('B', 'A'), np.ones(252)/252)
    assert w.codes == ('B', 'A')
    np.testing.assert_allclose(w.returns[:, 0], .01)
    np.testing.assert_allclose(w.returns[:, 1], 0.)
    for codes in [('unknown',), ('A', 'A'), ()]:
        with pytest.raises(ResearchError):
            market.window_at(m, 252, codes, np.ones(252)/252)


def test_original_treasury_overlap_disagreement_fails(bound):
    cfg, bindings, root = bound
    frame = pd.read_csv(root / 'treasury_levels.csv')
    frame.loc[1, 'close'] = 900.
    frame.to_csv(root / 'treasury_levels.csv', index=False)
    with pytest.raises(ResearchError, match='endpoints disagree'):
        market.load_market(cfg, bindings)


def test_raw_close_evidence_survives_preprocessing(bound, monkeypatch):
    cfg,bindings,root=bound
    frame=pl.read_parquet(root/'stocks.parquet').to_pandas()
    frame.loc[frame.trade_date==20211231,'close']=-5.
    frame.loc[frame.trade_date==20220104,['open','high','low','close']]=10.
    frame.loc[frame.trade_date==20220104,'pct_chg']=np.nan
    pl.from_pandas(frame).write_parquet(root/'stocks.parquet')
    digest=sha256(root/'stocks.parquet')
    cfg['sources']['stocks']['sha256']=bindings['sources']['stocks']['sha256']=digest
    reference=market.load_reference(root)
    prior=reference.predict.prepared_market
    def sanitize(quote,days):
        result=prior(quote,days)
        quote['close'][quote['close']<=0]=np.nan
        return result
    monkeypatch.setattr(reference.predict,'prepared_market',sanitize)
    m,inputs=market.load_market(cfg,bindings)
    evidence=m.metadata['stock_quote_status']
    assert evidence['close'][0,0]==-5.
    assert np.isnan(inputs['quote']['close'][0,0])
    assert evidence['direction'][1,0]==15.
    assert not m.can_buy[1,m.codes.index('A')]
    assert m.can_sell[1,m.codes.index('A')]
    assert not evidence['close'].flags.writeable
    with pytest.raises(ValueError):
        evidence['close'][0,0]=99.
