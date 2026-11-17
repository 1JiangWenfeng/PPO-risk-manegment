"""新执行候选：自融资、冻结库存、因果校准与跨日纠偏的行为验收。"""
import numpy as np
import pytest

from q5_execution.engine import Book, Market, Risk, plan_orders, execute, weighted_cvar
from q5_execution.calibration import Observation, calibrate, CalibrationUnavailable
from q5_execution.controller import RepairController


def market(session=0, prices=(10., 100.), buy=(True, True), sell=(True, True), lots=(0., 0.)):
    return Market(session, np.array(prices), np.array(buy), np.array(sell),
                  np.array([.001, .0005]), np.array(lots), np.array([True, False]), np.array([True, False]))


def risk(budget=.03, buffer=0., asof=0):
    return Risk(asof, np.tile([-.05, -.001], (252, 1)), np.full(252, 1/252), budget, buffer)


def test_weighted_fractional_tail():
    assert weighted_cvar(np.array([.01,.02,.03]), np.array([.94,.04,.02]), .95) == pytest.approx(.024)


def test_fee_consistent_plan_and_execution_recover_target():
    b=Book(0,np.zeros(2),100000.,np.zeros(2))
    p=plan_orders(b,market(),np.array([.75,.25]),None,1.,1.,1,initial=True)
    out=execute(b,p,market(1))
    assert p.status=='feasible'
    np.testing.assert_allclose(out.weights,[.75,.25],atol=1e-7)
    assert out.nav+out.fee == pytest.approx(100000.,abs=1e-5)
    assert out.book.cash>=0
    assert out.risk is None


def test_cash_shortfall_scales_both_sleeves_without_overdraft():
    b=Book(0,np.zeros(2),10000.,np.zeros(2))
    p=plan_orders(b,market(),np.array([.6,.4]),None,1.,1.,1,initial=True)
    out=execute(b,p,market(1,prices=(12.,102.)))
    assert out.book.cash>=0 and out.unfilled_buy>0
    assert out.nav+out.fee == pytest.approx(10000.,abs=1e-5)


def test_locked_holding_is_not_erased_to_pass_risk():
    b=Book(0,np.array([8000.,0.]),20000.,np.array([8000.,0.]))
    p=plan_orders(b,market(sell=(False,True)),np.array([.6,.4]),risk(.02),1.,1.,1)
    assert p.status=='risk_infeasible'
    assert p.predicted_risk>.02
    assert p.units[0]>=8000.-1e-7
    assert p.minimum_feasible_risk is not None


def test_known_no_buy_respected_and_stock_exposure_can_fall():
    b=Book(0,np.zeros(2),10000.,np.zeros(2))
    p=plan_orders(b,market(buy=(False,True)),np.array([.6,.4]),risk(.02),.6,1.,1,initial=True)
    assert p.units[0]==pytest.approx(0.,abs=1e-6)
    assert p.status=='feasible'


def test_buffer_reduces_stock_exposure_without_changing_original_budget():
    b=Book(0,np.zeros(2),100000.,np.zeros(2))
    p=plan_orders(b,market(),np.array([.6,.4]),risk(.03,.003),.6,1.,1,initial=True)
    assert p.status=='feasible'
    assert p.predicted_risk<=.027+2e-6
    assert p.weights[0]<.6
    assert p.risk_contract.budget==.03


def test_no_same_close_execution_and_no_future_information():
    b=Book(0,np.zeros(2),10000.,np.zeros(2))
    with pytest.raises(ValueError,match='future|时点'):
        plan_orders(b,market(1),np.array([.6,.4]),risk(),1.,1.,2)
    with pytest.raises(ValueError,match='later|后续'):
        plan_orders(b,market(),np.array([.6,.4]),risk(),1.,1.,0)
    with pytest.raises(ValueError,match='future|时点'):
        plan_orders(b,market(),np.array([.6,.4]),risk(asof=1),1.,1.,2)


def test_lots_tplusone_and_stale_order_rejection():
    b=Book(0,np.zeros(2),10000.,np.zeros(2))
    p=plan_orders(b,market(lots=(100.,0.)),np.array([.6,.4]),risk(.1),1.,1.,1,initial=True)
    out=execute(b,p,market(1,lots=(100.,0.)))
    assert out.book.units[0]%100==pytest.approx(0.)
    assert out.book.sellable[0]==0
    assert out.book.advance(2).sellable[0]==out.book.units[0]
    with pytest.raises(ValueError,match='stale|已变化'):
        execute(out.book,p,market(1,lots=(100.,0.)))


def observations(split='synthetic',fit=-1):
    return [Observation(i,i+1,fit,.02,.0201+i*.000001,split) for i in range(60)]


def test_buffer_cannot_use_test_or_in_sample_or_future_records():
    estimate=calibrate(observations(),asof=100,min_observations=52)
    assert estimate.value>0 and estimate.domain=='synthetic'
    with pytest.raises(CalibrationUnavailable):
        estimate.require_real()
    with pytest.raises(ValueError):
        calibrate(observations('final_test'),asof=100)
    with pytest.raises(ValueError):
        calibrate(observations(fit=100),asof=101)
    with pytest.raises(ValueError):
        calibrate(observations(),asof=10)
    with pytest.raises(CalibrationUnavailable):
        calibrate(observations()[:5],asof=100)


def test_controller_waits_for_next_regular_slot_and_closes_after_real_fill():
    c=RepairController((5,10,15))
    c.observe(5,.04,.03)
    assert c.state=='pending' and c.due==10
    assert not c.can_execute(5)
    c.observe(6,.035,.03)
    assert c.due==10
    c.mark_blocked(10,'locked_inventory')
    assert c.state=='blocked' and c.due==15
    c.observe(15,.02,.03)
    assert c.state=='resolved' and c.resolved_session==15


def test_controller_does_not_erase_incident_by_raising_budget():
    c=RepairController((5,10))
    c.observe(1,.04,.03)
    with pytest.raises(ValueError,match='budget|预算'):
        c.observe(2,.04,.05)


def test_recovery_duration_stops_when_incident_closes():
    c=RepairController((5,10))
    c.observe(1,.04,.03)
    c.observe(5,.02,.03)
    c.observe(6,.02,.03)
    assert [e['active_days'] for e in c.events]==[0,4,4]
    assert c.events[1]['recovered_now'] is True
    assert c.events[2]['recovered_now'] is False


def test_unknown_or_invalid_market_contracts_rejected():
    with pytest.raises(ValueError):
        market(prices=(0.,100.))
    with pytest.raises(ValueError):
        Book(0,np.array([-1.,0.]),100.,np.zeros(2))


def test_price_jump_is_reported_then_corrected_only_in_later_slot():
    b=Book(0,np.zeros(2),100000.,np.zeros(2))
    contract=risk(.03)
    first=plan_orders(b,market(),np.array([.6,.4]),contract,.6,1.,1,initial=True)
    shocked=execute(b,first,market(1,prices=(12.,100.)))
    assert shocked.status=='breach'
    c=RepairController((1,5,10))
    c.observe(1,shocked.risk,.03)
    assert c.due==5 and not c.can_execute(1)
    second=c.prepare(shocked.book,market(1,prices=(12.,100.)),np.array([.6,.4]),contract,.6,1.)
    assert c.state=='pending_execution'
    repaired=execute(shocked.book,second,market(5,prices=(12.,100.)))
    assert repaired.risk<=.03+2e-6
    c.observe(5,repaired.risk,.03)
    assert c.state=='resolved'
    assert repaired.book.units[0]<shocked.book.units[0]


def test_buffer_absorbs_small_jump_but_does_not_guarantee_large_jump():
    b=Book(0,np.zeros(2),100000.,np.zeros(2))
    p=plan_orders(b,market(),np.array([.6,.4]),risk(.03,.003),.6,1.,1,initial=True)
    out=execute(b,p,market(1,prices=(10.5,100.)))
    assert out.status=='passed'
    assert out.risk<=.03+2e-6
    severe=execute(b,p,market(1,prices=(12.,100.)))
    assert severe.status=='breach'
    unbuffered=plan_orders(b,market(),np.array([.6,.4]),risk(.03),.6,1.,1,initial=True)
    assert severe.risk<execute(b,unbuffered,market(1,prices=(12.,100.))).risk


def test_execution_turnover_includes_fee_driven_cash_change():
    b=Book(0,np.zeros(2),100000.,np.zeros(2))
    p=plan_orders(b,market(),np.array([1.,0.]),None,1.,1.,1,turnover_cap=.5)
    out=execute(b,p,market(1,prices=(12.,100.)))
    actual=.5*(out.buy_value+out.sell_value+abs(out.book.cash-b.cash))/100000.
    assert actual<=.5+1e-10


def test_structural_conflict_returns_blocked_not_false_success():
    b=Book(0,np.array([8000.,0.]),20000.,np.array([8000.,0.]))
    p=plan_orders(b,market(sell=(False,True)),np.array([.6,.4]),risk(.02),.6,1.,1)
    assert p.status=='constraints_infeasible'
    assert p.minimum_feasible_risk is None
    with pytest.raises(ValueError,match='infeasible'):
        execute(b,p,market(1))


def test_unexpected_next_day_sell_block_preserves_units_and_breach():
    b=Book(0,np.array([8000.,0.]),20000.,np.array([8000.,0.]))
    p=plan_orders(b,market(),np.array([.4,.6]),risk(.025),.6,1.,1)
    out=execute(b,p,market(1,sell=(False,True)))
    assert out.book.units[0]==8000
    assert out.unfilled_sell>0
    assert out.status=='breach'


def test_lot_rounding_risk_is_independently_checked():
    # 只有一手，目标减到半手无法成交；不能把连续LP可行冒充整手可行。
    b=Book(0,np.array([100.,0.]),0.,np.array([100.,0.]))
    p=plan_orders(b,market(lots=(100.,0.)),np.array([.5,.5]),risk(.026),1.,1.,1)
    assert p.status=='rounding_or_execution_breach'
    assert p.predicted_risk>.026


def test_odd_lot_full_exit_and_no_shorting():
    b=Book(0,np.array([150.,0.]),100.,np.array([150.,0.]))
    p=plan_orders(b,market(lots=(100.,0.)),np.zeros(2),risk(.1),1.,1.,1,initial=True)
    out=execute(b,p,market(1,lots=(100.,0.)))
    assert out.book.units[0]==0
    assert out.book.cash>1500


def test_order_and_book_arrays_are_immutable():
    b=Book(0,np.zeros(2),1000.,np.zeros(2))
    with pytest.raises(ValueError):
        b.units[0]=99


def test_real_calibration_requires_verified_provenance():
    with pytest.raises(CalibrationUnavailable):
        calibrate(observations('development_oos'),asof=100)


def test_controller_prepare_rejects_same_close_slot():
    c=RepairController((5,10))
    c.observe(5,.04,.03)
    b=Book(10,np.zeros(2),1000.,np.zeros(2))
    with pytest.raises(ValueError):
        c.prepare(b,market(10),np.array([.6,.4]),risk(.03),.6,1.)


def test_twenty_asset_weighted_scenarios_and_turnover_constraints():
    n=20
    rng=np.random.default_rng(7)
    r=rng.normal(0.,.02,(252,n))
    r[:,-1]=rng.normal(0.,.001,252)
    probs=np.linspace(1.,4.,252);probs/=probs.sum()
    m=Market(0,np.full(n,10.),np.ones(n,bool),np.ones(n,bool),np.r_[np.full(n-1,.001),.0005],
             np.zeros(n),np.arange(n)<n-1,np.arange(n)<n-1)
    b=Book(0,np.r_[np.full(n-1,300.),0.],43000.,np.r_[np.full(n-1,300.),0.])
    target=np.r_[np.full(n-1,.6/(n-1)),.4]
    contract=Risk(0,r,probs,.01)
    p=plan_orders(b,m,target,contract,.6,.05,1,turnover_cap=.5)
    assert p.status=='feasible'
    assert p.predicted_risk<=.01+2e-6
    assert p.weights[:-1].max()<=.05+2e-6
