"""Independent cash-flow/quantity reconstruction of a synthetic closing account."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D

from cvar_portfolio.etf.ledger import Book, apply_events, mark_nav
from cvar_portfolio.etf.execution import Order, execute_orders, plan_orders


def test_daily_cash_quantity_and_nav_reconcile_through_corporate_actions():
    start = date(2021, 12, 29)
    account = Book(start, D('1000'), {}, {}, {}, (), {}, ())
    independent_cash = D('1000')
    independent_shares = D('0')
    independent_receivable = D('0')
    previous_nav = D('1000')
    prices = list(map(D, ['5', '5', '4', '2', '2', '2.2']))
    observed = []
    for index, price in enumerate(prices):
        day = start + timedelta(days=index)
        rules = {'A': dict(can_buy=True, can_sell=True, buy_lot=D('1'),
                          odd_lot_rule='sell_all', settlement_date=day + timedelta(days=1),
                          known_at=datetime(2021, 1, 1, tzinfo=timezone.utc))}
        def action(kind, key, **kwargs):
            return dict(type=kind, event_id=key, ts_code='A', effective_date=day,
                        known_at=datetime(2021, 1, 1, tzinfo=timezone.utc), status='verified', **kwargs)
        before_events = []
        if index == 2:
            before_events = [action('dividend_ex', 'ex', distribution_id='d', amount_per_share=D('1'))]
            independent_receivable = D('100')
        if index == 3:
            split = action('split', 'split', ratio=D('2'))
            before_events = [split]
            rules['A']['corporate_actions'] = [split]
            independent_shares *= 2
        if index == 4:
            before_events = [action('dividend_pay', 'pay', distribution_id='d')]
            independent_cash += independent_receivable
            independent_receivable = D('0')
        account = apply_events(account, before_events, day)
        orders = ()
        if index == 1:
            orders = (Order('first', start, day, 'A', 'buy', D('100')),)
        if index == 2:
            orders = (Order('sell', day - timedelta(days=1), day, 'A', 'sell', D('25')),)
        if index == 3:
            orders = (Order('cancel', day - timedelta(days=1), day, 'A', 'sell', D('25')),)
        account, fills = execute_orders(account, orders, {'A': price}, rules, D('.0005'), day)
        for row in fills:
            if row['status'] == 'filled':
                signed_quantity = row['quantity'] if row['side'] == 'buy' else -row['quantity']
                # Independently compute every cash flow from fixed quantity and raw close;
                # do not use returned notional/fee/NAV to reconstruct the reference book.
                independent_cash -= signed_quantity * price + abs(signed_quantity) * price * D('.0005')
                independent_shares += signed_quantity
        if index == 1:
            account = apply_events(account, [action('dividend_record', 'record', distribution_id='d')], day)
            assert account.entitlements['d'] == D('100')  # today's closing purchase is entitled
        reference_nav = independent_cash + independent_receivable + independent_shares * price
        assert account.cash == independent_cash
        assert sum(account.shares.values(), D('0')) == independent_shares
        assert sum(account.receivables.values(), D('0')) == independent_receivable
        assert abs(mark_nav(account, {'A': price}) - reference_nav) <= D('0.000000000001')
        observed.append(reference_nav / previous_nav - 1)
        previous_nav = reference_nav
    assert observed[0] == 0 and observed[1] == D('-.00025')
    assert independent_shares == D('150')  # final close values holdings; no fictitious liquidation
    assert account.cash == D('699.7000')


def test_signal_to_next_close_does_not_collect_preexecution_price_return():
    signal = date(2021, 1, 4)
    day = date(2021, 1, 5)
    before = Book(signal, D('1000'), {}, {}, {}, (), {}, ())
    rules = {'A': dict(can_buy=True, can_sell=True, buy_lot=D('1'), odd_lot_rule='sell_all',
                      settlement_date=date(2021, 1, 6),
                      known_at=datetime(2021, 1, 1, tzinfo=timezone.utc))}
    orders = plan_orders(before, ('A',), {'A': D('5')}, rules, D('.0005'), signal, day)
    after, fills = execute_orders(before, orders, {'A': D('4')}, rules, D('.0005'), day)
    assert fills[0]['quantity'] == D('199')
    assert mark_nav(after, {'A': D('4')}) == D('999.602')


def test_record_snapshot_excludes_shares_sold_at_record_day_close():
    signal, day = date(2021, 1, 4), date(2021, 1, 5)
    before = Book(signal, D('0'), {'A': D('100')}, {'A': D('100')}, {}, (), {}, ())
    rules = {'A': dict(can_buy=True, can_sell=True, buy_lot=D('1'), odd_lot_rule='sell_all',
                      settlement_date=date(2021, 1, 6),
                      known_at=datetime(2021, 1, 1, tzinfo=timezone.utc))}
    before_fills = apply_events(before, [], day)
    after, rows = execute_orders(before_fills, (Order('sell', signal, day, 'A', 'sell', D('25')),),
                                  {'A': D('5')}, rules, D('.0005'), day)
    record = dict(type='dividend_record', event_id='record', distribution_id='d', ts_code='A',
                  effective_date=day, known_at=datetime(2021, 1, 1, tzinfo=timezone.utc), status='verified')
    registered = apply_events(after, [record], day)
    assert registered.entitlements['d'] == D('75')
    assert registered.cash == D('124.9375')
