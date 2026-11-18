from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D

import pytest

from cvar_portfolio.etf.contracts import EvidenceMissing, InvalidData
from cvar_portfolio.etf.ledger import Book, apply_events, mark_nav
from cvar_portfolio.etf.execution import (
    Order, PlanningFailure, execute_orders, plan_orders, plan_orders_with_diagnostics,
)


SIGNAL = date(2021, 1, 4)
DAY = date(2021, 1, 5)


def book(**kwargs):
    values = dict(date=SIGNAL, cash=D('1000'), shares={}, sellable={},
                  receivables={}, applied_events=(), entitlements={}, unsettled=())
    values.update(kwargs)
    return Book(**values)


def rule(**kwargs):
    values = dict(can_buy=True, can_sell=True, buy_lot=D('1'), odd_lot_rule='sell_all',
                  settlement_date=date(2021, 1, 6),
                  known_at=datetime(2021, 1, 1, tzinfo=timezone.utc))
    values.update(kwargs)
    return values


def test_buy_is_not_resized_using_future_close():
    before = book(cash=D('100'))
    order = Order('o1', SIGNAL, DAY, 'A', 'buy', D('10'))
    after, fills = execute_orders(before, (order,), {'A': D('10.1')}, {'A': rule()}, D('.0005'), DAY)
    assert after.cash == D('100') and after.shares == {}
    assert fills[0]['reason'] == 'insufficient_cash'
    assert fills[0]['quantity'] == D('10') and fills[0]['fee'] == D('0')
    assert fills[0]['price'] == D('10.1')


def test_first_fee_and_t_plus_one_are_real_cash_and_quantity_changes():
    before = book()
    order = Order('o1', SIGNAL, DAY, 'A', 'buy', D('100'))
    after, fills = execute_orders(before, (order,), {'A': D('5')}, {'A': rule()}, D('.0005'), DAY)
    assert after.cash == D('499.75') and mark_nav(after, {'A': D('5')}) == D('999.75')
    assert after.sellable.get('A', D('0')) == 0
    assert fills[0]['notional'] == D('500') and fills[0]['fee'] == D('.25')
    sale = Order('o2', SIGNAL, DAY, 'A', 'sell', D('100'))
    locked, refusals = execute_orders(after, (sale,), {'A': D('5')}, {'A': rule()}, D('.0005'), DAY)
    assert locked.shares == after.shares and refusals[0]['reason'] == 'insufficient_sellable'
    mature = apply_events(after, [], date(2021, 1, 6))
    assert mature.sellable['A'] == D('100') and mature.unsettled == ()
    assert before.cash == D('1000') and before.shares == {}


def test_stable_sell_before_buy_execution_funds_fixed_buy():
    before = book(cash=D('0'), shares={'Z': D('10')}, sellable={'Z': D('10')})
    orders = (Order('b', SIGNAL, DAY, 'A', 'buy', D('9')),
              Order('s', SIGNAL, DAY, 'Z', 'sell', D('10')))
    after, fills = execute_orders(before, orders, {'A': D('10'), 'Z': D('10')},
                                  {'A': rule(), 'Z': rule()}, D('.001'), DAY)
    assert [r['order_id'] for r in fills] == ['s', 'b']
    assert after.cash == D('9.810') and after.shares == {'A': D('9')}


@pytest.mark.parametrize('change', [
    {'known_at': datetime(2021, 1, 6, tzinfo=timezone.utc)},
    {'known_at': datetime(2021, 1, 1)}, {'can_buy': None},
    {'buy_lot': D('0')}, {'odd_lot_rule': 'guess'}, {'settlement_date': DAY},
])
def test_invalid_execution_rules_reject_without_fee(change):
    order = Order('o', SIGNAL, DAY, 'A', 'buy', D('1'))
    after, fills = execute_orders(book(), (order,), {'A': D('5')}, {'A': rule(**change)}, D('.001'), DAY)
    assert fills[0]['status'] == 'rejected' and fills[0]['fee'] == 0
    assert after.cash == D('1000') and not after.shares


@pytest.mark.parametrize('field', ['can_buy', 'can_sell', 'buy_lot', 'odd_lot_rule',
                                   'settlement_date', 'known_at'])
def test_missing_rule_field_is_never_assumed_tradeable(field):
    rules = rule()
    rules.pop(field)
    order = Order('o', SIGNAL, DAY, 'A', 'buy', D('1'))
    _, rows = execute_orders(book(), (order,), {'A': D('5')}, {'A': rules}, D('.001'), DAY)
    assert rows[0]['status'] == 'rejected'
    with pytest.raises(EvidenceMissing):
        plan_orders(book(), ('A',), {'A': D('5')}, {'A': rules}, D('.001'), SIGNAL, DAY)


def test_future_execution_status_cannot_size_signal_orders():
    rules = {'A': rule(known_at=datetime(2021, 1, 5, tzinfo=timezone.utc))}
    with pytest.raises(EvidenceMissing):
        plan_orders(book(), ('A',), {'A': D('5')}, rules, D('.001'), SIGNAL, DAY)


def test_lot_and_odd_lot_rules_are_enforced():
    before = book(shares={'A': D('105')}, sellable={'A': D('105')})
    orders = (Order('s1', SIGNAL, DAY, 'A', 'sell', D('5')),)
    unchanged, rows = execute_orders(before, orders, {'A': D('5')},
                                     {'A': rule(buy_lot=D('100'))}, D('0'), DAY)
    assert rows[0]['reason'] == 'invalid_lot' and unchanged.shares == before.shares
    all_sale = Order('s2', SIGNAL, DAY, 'A', 'sell', D('105'))
    after, rows = execute_orders(before, (all_sale,), {'A': D('5')},
                                 {'A': rule(buy_lot=D('100'))}, D('0'), DAY)
    assert not after.shares and after.cash == D('1525')
    bad_buy = Order('b', SIGNAL, DAY, 'A', 'buy', D('5'))
    _, rows = execute_orders(book(), (bad_buy,), {'A': D('5')},
                             {'A': rule(buy_lot=D('100'))}, D('0'), DAY)
    assert rows[0]['reason'] == 'invalid_lot'


def test_orders_expire_and_duplicate_identity_is_invalid_before_any_fill():
    order = Order('o', SIGNAL, DAY, 'A', 'buy', D('1'))
    after, rows = execute_orders(book(), (order,), {'A': D('5')}, {'A': rule()}, D('0'), date(2021, 1, 6))
    assert rows[0]['reason'] == 'wrong_execution_date' and not after.shares
    with pytest.raises(InvalidData, match='duplicate'):
        execute_orders(book(), (order, order), {'A': D('5')}, {'A': rule()}, D('0'), DAY)


@pytest.mark.parametrize('args', [
    ('o', DAY, DAY, 'A', 'buy', D('1')),
    ('o', SIGNAL, DAY, 'A', 'buy', D('NaN')),
    ('o', SIGNAL, DAY, 'A', 'sell', D('-1')),
    ('o', SIGNAL, DAY, 'A', 'bad', D('1')),
])
def test_invalid_orders_fail_at_boundary(args):
    with pytest.raises(InvalidData):
        Order(*args)


def test_split_cancels_preexisting_orders_via_explicit_rule_evidence():
    action = dict(type='split', event_id='s', ts_code='A', effective_date=DAY,
                  known_at=datetime(2021, 1, 5, tzinfo=timezone.utc), status='verified', ratio=D('2'))
    before = book(shares={'A': D('10')}, sellable={'A': D('10')})
    adjusted = apply_events(before, [action], DAY)
    order = Order('o', SIGNAL, DAY, 'A', 'sell', D('10'))
    after, rows = execute_orders(adjusted, (order,), {'A': D('2.5')},
                                 {'A': rule(corporate_actions=[action])}, D('.001'), DAY)
    assert rows[0]['status'] == 'cancelled' and rows[0]['reason'] == 'corporate_action_after_signal'
    assert rows[0]['event_id'] == 's' and after.shares == {'A': D('20')}


@pytest.mark.parametrize('cash, price, expected', [
    ('1000', '5', '199'), ('100', '1', '99'), ('1', '1', '0'),
    ('1000000', '3.7', '270135'),
])
def test_binary_budget_integer_threshold_returns_maximum_feasible_lots(cash, price, expected):
    orders = plan_orders(book(cash=D(cash)), ('A',), {'A': D(price)}, {'A': rule()},
                         D('.0005'), SIGNAL, DAY)
    quantity = sum((o.quantity for o in orders), D('0'))
    assert quantity == D(expected)
    assert quantity * D(price) * D('1.0005') <= D(cash)
    assert (quantity + 1) * D(price) * D('1.0005') > D(cash)


def test_ongoing_members_trade_only_difference_and_year_does_not_reset_account():
    before = book(date=date(2021, 12, 31), cash=D('0'),
                  shares={'A': D('100')}, sellable={'A': D('100')})
    assert plan_orders(before, ('A',), {'A': D('5')}, {'A': rule()}, D('.0005'),
                       date(2021, 12, 31), date(2022, 1, 4)) == ()
    before = book(cash=D('100'), shares={'A': D('80')}, sellable={'A': D('80')})
    orders = plan_orders(before, ('A',), {'A': D('5')}, {'A': rule()}, D('.0005'), SIGNAL, DAY)
    assert len(orders) == 1 and orders[0].side == 'buy' and orders[0].quantity == D('19')


def test_locked_old_position_occupies_budget_and_has_explicit_diagnostic():
    before = book(cash=D('100'), shares={'Z': D('50')}, sellable={'Z': D('50')})
    result = plan_orders_with_diagnostics(before, ('A',), {'A': D('5'), 'Z': D('5')},
             {'A': rule(), 'Z': rule(can_sell=False)}, D('.0005'), SIGNAL, DAY)
    assert len(result.orders) == 1 and result.orders[0].quantity == D('19')
    assert any(d['reason'] == 'locked_position' and d['ts_code'] == 'Z' for d in result.diagnostics)
    after, rows = execute_orders(before, result.orders, {'A': D('5'), 'Z': D('5')},
                                 {'A': rule(), 'Z': rule(can_sell=False)}, D('.0005'), DAY)
    assert after.cash >= 0 and after.shares['Z'] == D('50')


def test_receivables_cannot_fund_new_buy_and_all_locked_cashless_book_stays_put():
    before = book(cash=D('0'), receivables={'d': D('100')})
    assert plan_orders(before, ('A',), {'A': D('5')}, {'A': rule()}, D('0'), SIGNAL, DAY) == ()
    before = book(cash=D('0'), shares={'Z': D('50')}, sellable={},
                  unsettled=({'ts_code': 'Z', 'quantity': D('50'), 'settlement_date': DAY},))
    assert plan_orders(before, ('A',), {'A': D('5'), 'Z': D('5')},
                       {'A': rule(), 'Z': rule()}, D('.0005'), SIGNAL, DAY) == ()


def test_nonconvergence_is_explicit_and_emits_no_partial_orders():
    with pytest.raises(PlanningFailure, match='planning_failure'):
        plan_orders(book(cash=D('1e40')), ('A',), {'A': D('1')}, {'A': rule()},
                    D('.0005'), SIGNAL, DAY)


def test_rule_known_on_next_chinese_day_is_not_signal_available():
    future = datetime(2021, 1, 5, 1, tzinfo=timezone(timedelta(hours=8)))
    with pytest.raises(EvidenceMissing):
        plan_orders(book(), ('A',), {'A': D('5')}, {'A': rule(known_at=future)},
                    D('.0005'), SIGNAL, DAY)


def test_precise_optional_as_of_does_not_admit_later_same_day_rule():
    china = timezone(timedelta(hours=8))
    rules = {'A': rule(known_at=datetime(2021, 1, 4, 19, tzinfo=china),
                       signal_as_of=datetime(2021, 1, 4, 18, tzinfo=china))}
    with pytest.raises(EvidenceMissing):
        plan_orders(book(), ('A',), {'A': D('5')}, rules, D('.0005'), SIGNAL, DAY)
    rules = {'A': rule(known_at=datetime(2021, 1, 5, 16, tzinfo=china),
                       execution_as_of=datetime(2021, 1, 5, 15, tzinfo=china))}
    order = Order('o', SIGNAL, DAY, 'A', 'buy', D('1'))
    after, rows = execute_orders(book(), (order,), {'A': D('5')}, rules, D('.0005'), DAY)
    assert rows[0]['status'] == 'rejected' and after.cash == D('1000')


def test_multicode_equal_budget_and_per_code_historical_lots():
    result = plan_orders_with_diagnostics(book(), ('A', 'B'), {'A': D('3'), 'B': D('7')},
                 {'A': rule(buy_lot=D('10')), 'B': rule(buy_lot=D('5'))},
                 D('.001'), SIGNAL, DAY)
    assert result.targets == {'A': D('160'), 'B': D('70')}
    assert result.estimated_cash == D('29.030')
    # The next distinct equal-budget vector increments A by 10 and exceeds cash.
    assert D('170') * D('3') * D('1.001') + D('70') * D('7') * D('1.001') > D('1000')


def test_sell_all_odd_residue_and_locked_candidate_do_not_create_fractional_buys():
    before = book(cash=D('110'), shares={'A': D('5')}, sellable={'A': D('5')})
    orders = plan_orders(before, ('A',), {'A': D('1')}, {'A': rule(buy_lot=D('10'))},
                         D('.001'), SIGNAL, DAY)
    assert orders[0].quantity == D('100') and orders[0].quantity % 10 == 0
    before = book(cash=D('10'), shares={'A': D('500')}, sellable={})
    result = plan_orders_with_diagnostics(before, ('A', 'B'), {'A': D('1'), 'B': D('1')},
            {'A': rule(), 'B': rule()}, D('.001'), SIGNAL, DAY)
    assert result.targets['A'] == D('500') and result.targets['B'] == D('9')


def test_unknown_split_evidence_rejects_instead_of_trading_old_quantity():
    action = dict(type='split', event_id='s', ts_code='A', effective_date=DAY,
                  known_at=datetime(2021, 1, 1, tzinfo=timezone.utc), status='unknown', ratio=D('2'))
    order = Order('o', SIGNAL, DAY, 'A', 'buy', D('1'))
    after, rows = execute_orders(book(), (order,), {'A': D('5')},
                  {'A': rule(corporate_actions=[action])}, D('.001'), DAY)
    assert rows[0]['reason'] == 'rules_unavailable' and after.cash == D('1000')


@pytest.mark.parametrize('price', [None, D('0'), D('NaN'), 2.0])
def test_bad_execution_price_is_logged_without_filling(price):
    order = Order('o', SIGNAL, DAY, 'A', 'buy', D('1'))
    quotes = {} if price is None else {'A': price}
    after, rows = execute_orders(book(), (order,), quotes, {'A': rule()}, D('.001'), DAY)
    assert rows[0]['reason'] == 'invalid_price' and after.cash == D('1000')


def test_split_cancellation_evidence_must_be_known_by_execution_time():
    china = timezone(timedelta(hours=8))
    action = dict(type='split', event_id='s', ts_code='A', effective_date=DAY,
                  known_at=datetime(2021, 1, 5, 16, tzinfo=china), status='verified', ratio=D('2'))
    order = Order('o', SIGNAL, DAY, 'A', 'buy', D('1'))
    after, rows = execute_orders(book(), (order,), {'A': D('5')},
                 {'A': rule(corporate_actions=[action],
                       execution_as_of=datetime(2021, 1, 5, 15, tzinfo=china))}, D('.001'), DAY)
    assert rows[0]['status'] == 'rejected' and rows[0]['reason'] == 'rules_unavailable'
    assert after.cash == D('1000')


def test_effective_rule_intervals_use_exclusive_end_like_evidence_contract():
    order = Order('o', SIGNAL, DAY, 'A', 'buy', D('1'))
    _, rows = execute_orders(book(), (order,), {'A': D('5')},
              {'A': rule(effective_from=SIGNAL, effective_to=DAY)}, D('.001'), DAY)
    assert rows[0]['reason'] == 'rules_unavailable'


def test_nonstrings_in_candidate_tuple_are_invalid_data():
    with pytest.raises(InvalidData):
        plan_orders(book(), ([],), {'A': D('5')}, {'A': rule()}, D('.001'), SIGNAL, DAY)


def test_final_partial_sale_reports_odd_lot_deviation_even_when_full_exit_is_allowed():
    before = book(cash=D('1500'), shares={'A': D('105')}, sellable={'A': D('105')})
    result = plan_orders_with_diagnostics(before, ('A', 'B'), {'A': D('10'), 'B': D('10')},
             {'A': rule(buy_lot=D('100')), 'B': rule(buy_lot=D('100'))},
             D('.0005'), SIGNAL, DAY)
    assert result.targets == {'A': D('105'), 'B': D('100')}
    assert [(o.ts_code, o.side, o.quantity) for o in result.orders] == [('B', 'buy', D('100'))]
    assert result.diagnostics == (dict(ts_code='A', reason='odd_lot_restriction',
           quantity=D('5'), desired_quantity=D('100'), actual_quantity=D('105')),)
