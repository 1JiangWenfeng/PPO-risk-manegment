from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D

import pytest

from cvar_portfolio.etf.contracts import EvidenceMissing, IncompleteAccount, InvalidData
from cvar_portfolio.etf.ledger import Book, apply_events, mark_nav


DAY = date(2021, 1, 4)


def book(**kwargs):
    values = dict(date=DAY, cash=D('1000'), shares={}, sellable={},
                  receivables={}, applied_events=(), entitlements={}, unsettled=())
    values.update(kwargs)
    return Book(**values)


def event(kind, event_id, day=DAY, **kwargs):
    return dict(type=kind, event_id=event_id, ts_code='A', effective_date=day,
                known_at=datetime(2021, 1, 1, tzinfo=timezone.utc),
                status='verified', **kwargs)


def test_book_copies_nested_input_and_successive_snapshots():
    shares = {'A': D('10')}
    pending = {'ts_code': 'A', 'quantity': D('3'), 'settlement_date': date(2021, 1, 5)}
    before = book(shares=shares, sellable={'A': D('7')}, unsettled=(pending,))
    shares['A'] = D('999')
    pending['quantity'] = D('999')
    assert before.shares == {'A': D('10')}
    after = apply_events(before, [], date(2021, 1, 5))
    assert after.sellable == {'A': D('10')} and after.unsettled == ()
    after.shares['A'] = D('8')
    assert before.shares == {'A': D('10')}
    assert before.sellable == {'A': D('7')}


@pytest.mark.parametrize('kwargs', [
    {'cash': D('-1')}, {'cash': D('NaN')}, {'cash': 1.0},
    {'applied_events': ({},)},
    {'shares': {'A': D('-1')}}, {'sellable': {'A': D('1')}},
    {'shares': {'A': D('1')}, 'sellable': {'A': D('2')}},
    {'shares': {'A': D('1')}, 'unsettled': ({'ts_code': 'A', 'quantity': D('2'),
                                              'settlement_date': date(2021, 1, 5)},)},
])
def test_invalid_accounts_fail(kwargs):
    with pytest.raises(InvalidData):
        book(**kwargs)


def test_dividend_snapshot_survives_sale_and_payment_does_not_add_nav():
    before = book(cash=D('0'), shares={'A': D('100')}, sellable={'A': D('100')})
    registered = apply_events(before, [event('dividend_record', 'record', distribution_id='d')], DAY)
    sold = book(date=date(2021, 1, 5), cash=D('500'), shares={'A': D('50')},
                sellable={'A': D('50')}, entitlements=registered.entitlements,
                applied_events=registered.applied_events)
    ex = event('dividend_ex', 'ex', date(2021, 1, 5), distribution_id='d', amount_per_share=D('1'))
    accrued = apply_events(sold, [ex], date(2021, 1, 5))
    assert accrued.receivables == {'d': D('100')}
    pay = event('dividend_pay', 'pay', date(2021, 1, 6), distribution_id='d')
    after = apply_events(accrued, [pay], date(2021, 1, 6))
    assert after.cash == D('600') and after.receivables == {}
    assert mark_nav(after, {'A': D('4')}) == mark_nav(accrued, {'A': D('4')})
    assert apply_events(after, [pay], date(2021, 1, 6)) == after


def test_ex_dividend_receivable_offsets_raw_price_change():
    before = book(cash=D('0'), shares={'A': D('100')}, sellable={'A': D('100')})
    registered = apply_events(before, [event('dividend_record', 'record', distribution_id='d')], DAY)
    after = apply_events(registered, [event('dividend_ex', 'ex', date(2021, 1, 5),
                         distribution_id='d', amount_per_share=D('1'))], date(2021, 1, 5))
    assert mark_nav(before, {'A': D('5')}) == mark_nav(after, {'A': D('4')})


def test_split_rescales_sellable_and_unsettled_without_nav_gain():
    before = book(cash=D('20'), shares={'A': D('100')}, sellable={'A': D('40')},
                  unsettled=({'ts_code': 'A', 'quantity': D('60'),
                              'settlement_date': date(2021, 1, 6)},))
    split = event('split', 's', date(2021, 1, 5), ratio=D('2'))
    after = apply_events(before, [split], date(2021, 1, 5))
    assert after.shares['A'] == D('200') and after.sellable['A'] == D('80')
    assert after.unsettled[0]['quantity'] == D('120')
    assert mark_nav(before, {'A': D('5')}) == mark_nav(after, {'A': D('2.5')})
    assert apply_events(after, [split], date(2021, 1, 5)) == after


def test_missing_entitlement_or_payment_receivable_fails_closed():
    with pytest.raises(IncompleteAccount, match='entitlement'):
        apply_events(book(), [event('dividend_ex', 'ex', distribution_id='d',
                                   amount_per_share=D('1'))], DAY)
    with pytest.raises(IncompleteAccount, match='receivable'):
        apply_events(book(), [event('dividend_pay', 'pay', distribution_id='d')], DAY)


@pytest.mark.parametrize('change', [
    {'known_at': datetime(2021, 1, 5, tzinfo=timezone.utc)},
    {'known_at': datetime(2021, 1, 1)}, {'status': 'unknown'},
])
def test_unknown_or_future_events_cannot_be_applied(change):
    action = event('split', 's', ratio=D('2'))
    action.update(change)
    with pytest.raises((InvalidData, EvidenceMissing)):
        apply_events(book(), [action], DAY)


def test_missed_action_and_conflicting_duplicate_ids_stop_account():
    with pytest.raises(IncompleteAccount, match='missed'):
        apply_events(book(), [event('split', 's', ratio=D('2'))], date(2021, 1, 5))
    with pytest.raises(InvalidData, match='duplicate'):
        apply_events(book(), [event('split', 's', ratio=D('2')),
                              event('split', 's', ratio=D('3'))], DAY)


@pytest.mark.parametrize('quote', [None, D('0'), D('-1'), D('NaN'), 2.0])
def test_missing_or_invalid_held_price_stops_valuation(quote):
    before = book(shares={'A': D('1')}, sellable={'A': D('1')})
    quotes = {} if quote is None else {'A': quote}
    with pytest.raises(IncompleteAccount):
        mark_nav(before, quotes)


def test_nav_includes_cash_receivables_and_final_unliquidated_holdings():
    before = book(cash=D('20'), shares={'A': D('3')}, sellable={'A': D('3')},
                  receivables={'d': D('2')})
    assert mark_nav(before, {'A': D('5')}) == D('37')


def test_event_known_on_next_chinese_day_is_future_even_if_utc_date_is_prior_day():
    action = event('split', 's', ratio=D('2'))
    action['known_at'] = datetime(2021, 1, 5, 1, tzinfo=timezone(timedelta(hours=8)))
    with pytest.raises(EvidenceMissing):
        apply_events(book(), [action], DAY)
