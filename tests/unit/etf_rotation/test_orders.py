from datetime import date
from decimal import Decimal as D
from cvar_portfolio.etf.ledger import Book
from cvar_portfolio.etf_rotation.orders import plan_weighted_orders, fill_weighted_orders

T,U,V = date(2021,1,8),date(2021,1,11),date(2021,1,12)
STEP=D('.00000001')

def book(cash='100', shares=None):
    shares=shares or {}
    return Book(T,D(cash),shares,shares,{},(),{},())

def plan(b, weights, prices, cost=D(0), tradable=None):
    return plan_weighted_orders(b,weights,prices,set(prices) if tradable is None else tradable,cost,T,U,STEP)

def fill(b, orders, prices, cost=D(0), tradable=None, day=U):
    return fill_weighted_orders(b,orders,prices,set(prices) if tradable is None else tradable,cost,day,V,STEP)

def test_fixed_quantity_does_not_look_at_next_close():
    b=book()
    orders,_=plan(b,{'a':D(1)},{'a':D(10)})
    low,fl=fill(b,orders,{'a':D(9)})
    high,fh=fill(b,orders,{'a':D(11)})
    assert orders[0].quantity == D(10)
    assert low.cash == D(10) and high.cash == D(100)
    assert fl[0]['status']=='filled' and fh[0]['reason']=='insufficient_cash'

import pytest
from cvar_portfolio.etf.contracts import InvalidData
from cvar_portfolio.etf_rotation.orders import WeightedOrder


def test_full_target_fee_budget_and_immutable_input():
    b=book()
    orders,diags=plan(b,{'a':D(1)},{'a':D(10)},D('.0005'))
    after,rows=fill(b,orders,{'a':D(10)},D('.0005'))
    assert after.cash >= 0 and after.cash < D('.000001')
    assert rows[0]['fee']==orders[0].quantity*D(10)*D('.0005')
    assert diags[0]['reason']=='fee_budget_scaling'
    assert b==book()


def test_sell_then_buy_both_fees_and_failed_sale_budget():
    b=book('0',{'s':D(10)})
    orders,_=plan(b,{'b':D(1)},{'s':D(10),'b':D(10)},D('.0005'))
    after,rows=fill(b,orders,{'s':D(10),'b':D(10)},D('.0005'))
    assert [r['side'] for r in rows]==['sell','buy']
    assert all(r['fee']>0 and r['status']=='filled' for r in rows)
    assert after.cash>=0
    failed,rows=fill(b,orders,{'b':D(10)},D('.0005'),{'s','b'})
    assert [r['reason'] for r in rows]==['invalid_price','insufficient_cash']
    assert all(r['fee']==0 for r in rows)
    assert failed.shares==b.shares


def test_priority_and_stable_account_bound_ids():
    b=book()
    weights={'a':D('.4'),'z':D('.6')}
    prices={'a':D(10),'z':D(10)}
    orders,_=plan(b,weights,prices)
    after,rows=fill(b,tuple(reversed(orders)),{'a':D(20),'z':D(10)})
    assert [r['ts_code'] for r in rows]==['z','a']
    assert [r['status'] for r in rows]==['filled','rejected']
    assert after.shares=={'z':D(6)}
    again,_=plan(b,dict(reversed(list(weights.items()))),prices)
    other,_=plan_weighted_orders(b,weights,prices,set(prices),D(0),T,U,STEP,account_id='other')
    assert orders==again
    assert {o.order_id for o in orders}.isdisjoint(o.order_id for o in other)


def test_expired_missing_invalid_disabled_and_zero():
    b=book()
    orders,_=plan(b,{'a':D(1)},{'a':D(10)})
    after,rows=fill(b,orders,{'a':D(10)},day=T)
    assert rows[0]['reason']=='wrong_execution_date' and after.cash==100
    after,rows=fill_weighted_orders(b,orders,{'a':D(10)},{'a'},D(0),V,date(2021,1,13),STEP)
    assert rows[0]['reason']=='wrong_execution_date'
    for price in (D(0),D('-1'),D('NaN'),None):
        _,rows=fill(b,orders,{'a':price})
        assert rows[0]['reason']=='invalid_price' and rows[0]['fee']==0
    _,rows=fill(b,orders,{'a':D(10)},tradable=set())
    assert rows[0]['reason']=='trading_disabled'
    assert plan(b,{'a':D(0)},{'a':D(10)})[0]==()
    assert plan(b,{'a':D(1)},{})[0]==()


def test_cached_held_mark_only_values_nav_and_sellable_limits():
    b=book('100',{'s':D(10)})
    orders,_=plan(b,{'a':D('.5')},{'s':D(10),'a':D(10)},tradable={'a'})
    assert [(o.ts_code,o.quantity) for o in orders]==[('a',D(10))]
    locked=Book(T,D(0),{'s':D(10)},{'s':D(3)},{},(),{},())
    orders,_=plan(locked,{'a':D(1)},{'s':D(10),'a':D(10)})
    assert [(o.side,o.quantity) for o in orders]==[('sell',D(3)),('buy',D(3))]
    _,rows=fill(Book(T,D(0),{'s':D(10)},{},{},(),{},()),orders,{'s':D(10),'a':D(10)})
    assert [r['reason'] for r in rows]==['insufficient_sellable','insufficient_cash']


def test_settlement_matures_next_week_without_mutation():
    b=book()
    buys,_=plan(b,{'a':D(1)},{'a':D(10)})
    after,_=fill(b,buys,{'a':D(10)})
    mature,_=fill_weighted_orders(after,(),{},set(),D(0),V,date(2021,1,13),STEP)
    assert mature.sellable=={'a':D(10)} and not mature.unsettled
    assert after.sellable=={} and after.unsettled


@pytest.mark.parametrize('weight',[D('-1'),D('1.1'),D('NaN')])
def test_invalid_weights(weight):
    with pytest.raises(InvalidData):
        WeightedOrder('id',T,U,'a','buy',D(1),weight)



def test_zero_after_rounding_and_duplicate_batch_rejected():
    assert plan(book('1'),{'a':D(1)},{'a':D('1000000000')})[0]==()
    orders,_=plan(book(),{'a':D(1)},{'a':D(10)})
    with pytest.raises(InvalidData, match='duplicate'):
        fill(book(),orders+orders,{'a':D(10)})


def test_sell_code_and_equal_weight_buy_code_order():
    b=book('100',{'d':D(2),'c':D(2)})
    orders,_=plan(b,{'z':D('.5'),'a':D('.5')},dict.fromkeys(['a','z','c','d'],D(10)))
    _,rows=fill(b,tuple(reversed(orders)),dict.fromkeys(['a','z','c','d'],D(10)))
    assert [r['ts_code'] for r in rows]==['c','d','a','z']


def test_invalid_observed_signal_does_not_create_order():
    orders,diags=plan(book(),{'a':D(1)},{'a':D(0)})
    assert orders==() and diags[0]['reason']=='invalid_signal_price'
