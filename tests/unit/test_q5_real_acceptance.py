import numpy as np
import pandas as pd
import pytest

from q5_execution.acceptance import audit_daily_ledger, audit_risk_register, is_conflicting_q5_process


def ledger():
    d = pd.DataFrame(dict(return_dates=[20240102, 20240103], rebalance_day=[True, False],
        cash=[699.8,699.8], stock_value=[100.,105.], bond_value=[200.,220.],
        dividend_receivable=[0.,0.], dividend_income=[0.,0.], dividend_cash_paid=[0.,0.],
        stock_pnl=[0.,5.], bond_pnl=[0.,20.], stock_fee=[.1,0.], bond_fee=[.1,0.],
        stock_buy_amount=[100.,0.], stock_sell_amount=[0.,0.], bond_buy_amount=[200.,0.],
        bond_sell_amount=[0.,0.], bond_units=[20.,20.]))
    d['nav_amount'] = d.cash + d.stock_value + d.bond_value
    prev = np.r_[1000., d.nav_amount.to_numpy()[:-1]]
    d['fee_amount'] = d.stock_fee + d.bond_fee
    d['buy_amount'] = d.stock_buy_amount + d.bond_buy_amount
    d['sell_amount'] = d.stock_sell_amount + d.bond_sell_amount
    d['net_nav'] = d.nav_amount/1000.
    d['net_return'] = d.nav_amount/prev-1
    d['fee'] = d.fee_amount/prev
    for kind in ('stock', 'bond'):
        d[kind+'_exposure'] = d[kind+'_value']/d.nav_amount
        d[kind+'_turnover'] = .5*(d[kind+'_buy_amount']+d[kind+'_sell_amount'])/prev
    d['cash_ratio'] = d.cash/d.nav_amount
    d['turnover'] = d.stock_turnover+d.bond_turnover
    return d


def audit(d):
    prices = pd.DataFrame({'date':[20240102,20240103], 'close':[10.,11.]})
    return audit_daily_ledger(d, prices, [20240102,20240103], 1000., .001, .0005)


def test_cross_day_cash_bond_quantity_and_pnl_are_independently_reconciled():
    result, rows = audit(ledger())
    assert result['aggregate_accounting_passed']
    assert result['bond_proxy_quantity_passed']
    assert result['stock_security_quantity_audited'] is False
    assert not result['accepted_for_real_execution']
    assert rows.shape[0] == 2


@pytest.mark.parametrize('field', ['cash', 'bond_units', 'stock_fee', 'stock_pnl', 'turnover', 'net_return'])
def test_corrupted_ledger_is_detected(field):
    d = ledger(); d.loc[1,field] += .01
    result, _ = audit(d)
    assert not result['all_numeric_checks_passed']


def test_cash_loan_and_wrong_quantity_cannot_be_hidden_by_balanced_nav():
    d = ledger(); d.loc[1,'cash'] = -5
    d.loc[1,'nav_amount'] = d.loc[1,['cash','stock_value','bond_value']].sum()
    result, _ = audit(d)
    assert not result['nonnegative_balances_passed']


@pytest.mark.parametrize('kind', ['missing_date','duplicate_date','nonfinite','missing_price','nonrebalance_trade'])
def test_invalid_ledger_structure_or_trade_clock_fails(kind):
    d = ledger()
    prices = pd.DataFrame({'date':[20240102,20240103], 'close':[10.,11.]})
    if kind == 'missing_date': d = d.iloc[:1]
    if kind == 'duplicate_date': d.loc[1,'return_dates'] = 20240102
    if kind == 'nonfinite': d.loc[0,'cash'] = np.nan
    if kind == 'missing_price': prices = prices.iloc[:1]
    if kind == 'nonrebalance_trade': d.loc[1,'stock_buy_amount'] = 1.
    with pytest.raises(ValueError):
        audit_daily_ledger(d,prices,[20240102,20240103],1000.,.001,.0005)


def risk_register():
    return pd.DataFrame(dict(signal_date=[20231229], execution_date=[20240102], budget=[.01],
        executed_cvar=[.011], executed_excess=[.001], target_cvar=[np.nan],
        target_budget_excess=[np.nan], fallback=['initial_reference'],
        executed_stock=[100./999.8], executed_bond=[200./999.8], executed_turnover=[.3]))


def test_risk_breach_is_not_accounting_failure_and_is_not_new_cvar_estimate():
    result, _ = audit_risk_register(risk_register(),ledger(),2e-6)
    assert result['register_consistency_passed']
    assert result['executed_exceedances'] == 1
    assert not result['executed_risk_compliant']
    assert not result['scenario_cvar_recomputed']


@pytest.mark.parametrize('field,value', [('executed_excess',0.),('signal_date',20240102),('execution_date',20240103),('executed_stock',.9)])
def test_risk_register_misstatement_fails(field,value):
    r = risk_register(); r.loc[0,field] = value
    with pytest.raises(ValueError): audit_risk_register(r,ledger(),2e-6)


def test_shell_containing_launch_command_is_not_a_second_python_job():
    p = dict(pid=5,name='powershell.exe',cmdline=['powershell.exe','-Command','python scripts/accept_q5_real_execution.py'])
    assert not is_conflicting_q5_process(p,{1,2})


def test_own_python_launcher_is_not_a_duplicate_but_foreign_job_is():
    p = dict(pid=5,name='python.exe',cmdline=['python.exe','-B','scripts/accept_q5_real_execution.py'])
    assert not is_conflicting_q5_process(p,{1,2,5})
    assert is_conflicting_q5_process(p,{1,2})


def test_unrelated_python_script_is_not_q5_replay():
    assert not is_conflicting_q5_process(dict(pid=5,name='python.exe',cmdline=['python','other.py']),{1,2})
