"""已保存真实行情代理回放的独立验收；金额恒等式不认证真实可交易性。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import PureWindowsPath

AMOUNT_TOLERANCE = 1e-6
RATIO_TOLERANCE = 1e-10
QUANTITY_TOLERANCE = 1e-8


def is_conflicting_q5_process(info, own_process_ids):
    if info['pid'] in own_process_ids or str(info.get('name','')).lower() not in {'python.exe','pythonw.exe','python','python3'}:
        return False
    scripts = {'accept_q5_real_execution.py','audit_q5_data_admission.py','replay_portable_q5_parquet.py','attribute_q5_execution_risk.py'}
    return any(PureWindowsPath(arg).name in scripts for arg in (info.get('cmdline') or []))


def _ordered_dates(values):
    raw = pd.Series(list(values)).astype(str)
    if raw.empty or not raw.str.fullmatch(r'\d{8}').all():
        raise ValueError('invalid/empty dates')
    pd.to_datetime(raw, format='%Y%m%d', errors='raise')
    dates = raw.astype('int64').to_numpy()
    if np.any(np.diff(dates) <= 0):
        raise ValueError('duplicate/unordered dates')
    return dates


def audit_daily_ledger(daily, treasury, expected_dates, initial_cash, stock_fee, bond_fee):
    d = daily.copy()
    dates = _ordered_dates(d.return_dates)
    if not np.array_equal(dates, _ordered_dates(expected_dates)):
        raise ValueError('ledger dates do not match frozen expected calendar')
    numeric = ['nav_amount','net_nav','net_return','cash','stock_value','bond_value','dividend_receivable',
               'dividend_income','dividend_cash_paid','stock_pnl','bond_pnl','stock_fee','bond_fee',
               'stock_buy_amount','stock_sell_amount','bond_buy_amount','bond_sell_amount','bond_units',
               'fee_amount','fee','buy_amount','sell_amount','stock_turnover','bond_turnover','turnover',
               'cash_ratio','stock_exposure','bond_exposure']
    if not np.isfinite(d[numeric].to_numpy(dtype=float)).all() or (d.nav_amount <= 0).any():
        raise ValueError('nonfinite ledger or nonpositive NAV')
    if d.rebalance_day.dtype != bool:
        raise ValueError('rebalance flag must be boolean')
    flow = ['stock_buy_amount','stock_sell_amount','bond_buy_amount','bond_sell_amount','fee_amount']
    if (d.loc[~d.rebalance_day, flow].abs() > AMOUNT_TOLERANCE).any().any():
        raise ValueError('trade or fee outside declared rebalance dates')
    _ordered_dates(treasury.date)
    prices = pd.DataFrame({'date': dates}).merge(treasury[['date','close']], on='date', how='left', validate='one_to_one').close.to_numpy()
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError('missing/invalid bond proxy prices')
    nav = d.nav_amount.to_numpy()
    prev_nav = np.r_[initial_cash, nav[:-1]]
    prev_cash = np.r_[initial_cash, d.cash.to_numpy()[:-1]]
    prev_bond = np.r_[0., d.bond_units.to_numpy()[:-1]]
    prev_receivable = np.r_[0., d.dividend_receivable.to_numpy()[:-1]]
    r = pd.DataFrame({'date': dates})
    r['nav_identity'] = nav-d.cash-d.stock_value-d.bond_value-d.dividend_receivable
    r['cash_transition'] = d.cash-prev_cash-d.sell_amount+d.buy_amount+d.fee_amount-d.dividend_cash_paid
    r['receivable_transition'] = d.dividend_receivable-prev_receivable-d.dividend_income+d.dividend_cash_paid
    r['pnl_identity'] = nav-prev_nav-d.stock_pnl-d.bond_pnl-d.dividend_income+d.fee_amount
    r['stock_fee_identity'] = d.stock_fee-(d.stock_buy_amount+d.stock_sell_amount)*stock_fee
    r['bond_fee_identity'] = d.bond_fee-(d.bond_buy_amount+d.bond_sell_amount)*bond_fee
    r['fee_total_identity'] = d.fee_amount-d.stock_fee-d.bond_fee
    r['buy_total_identity'] = d.buy_amount-d.stock_buy_amount-d.bond_buy_amount
    r['sell_total_identity'] = d.sell_amount-d.stock_sell_amount-d.bond_sell_amount
    r['stock_value_transition'] = d.stock_value-np.r_[0.,d.stock_value.to_numpy()[:-1]]-d.stock_pnl-d.stock_buy_amount+d.stock_sell_amount
    r['bond_mark_identity'] = d.bond_value-d.bond_units*prices
    r['bond_quantity_transition'] = d.bond_units-prev_bond-(d.bond_buy_amount-d.bond_sell_amount)/prices
    r['bond_pnl_identity'] = d.bond_pnl-prev_bond*(prices-np.r_[prices[0],prices[:-1]])
    r['return_identity'] = d.net_return-(nav/prev_nav-1.)
    r['normalized_nav_identity'] = d.net_nav-nav/initial_cash
    r['fee_ratio_identity'] = d.fee-d.fee_amount/prev_nav
    r['cash_ratio_identity'] = d.cash_ratio-d.cash/nav
    r['stock_exposure_identity'] = d.stock_exposure-d.stock_value/nav
    r['bond_exposure_identity'] = d.bond_exposure-d.bond_value/nav
    r['stock_turnover_identity'] = d.stock_turnover-.5*(d.stock_buy_amount+d.stock_sell_amount)/prev_nav
    r['bond_turnover_identity'] = d.bond_turnover-.5*(d.bond_buy_amount+d.bond_sell_amount)/prev_nav
    r['turnover_identity'] = d.turnover-d.stock_turnover-d.bond_turnover
    ratio_columns = list(r.columns[r.columns.get_loc('return_identity'):])
    residuals = {c: float(r[c].abs().max()) for c in r.columns if c != 'date'}
    checks = {c: v <= (RATIO_TOLERANCE if c in ratio_columns else QUANTITY_TOLERANCE if c == 'bond_quantity_transition' else AMOUNT_TOLERANCE)
              for c,v in residuals.items()}
    balances = ['cash','stock_value','bond_value','dividend_receivable','bond_units',*flow,'stock_fee','bond_fee']
    nonnegative = bool((d[balances] >= -AMOUNT_TOLERANCE).all().all())
    result = dict(rows=len(d), start=int(dates[0]), end=int(dates[-1]),
        all_numeric_checks_passed=all(checks.values()) and nonnegative,
        aggregate_accounting_passed=all(checks[c] for c in checks if not c.startswith('bond_')) and nonnegative,
        bond_proxy_quantity_passed=checks['bond_quantity_transition'] and checks['bond_mark_identity'] and checks['bond_pnl_identity'],
        nonnegative_balances_passed=nonnegative, checks=checks, max_absolute_residuals=residuals,
        tolerances=dict(amount=AMOUNT_TOLERANCE,ratio=RATIO_TOLERANCE,quantity=QUANTITY_TOLERANCE),
        stock_security_quantity_audited=False, accepted_for_real_execution=False,
        meaning='existing proxy ledger arithmetic; no stock event ledger or business certification')
    return result,r


def audit_risk_register(risk, daily, tolerance):
    """核对既有风险登记与账本；未重新构建252情景，不称独立CVaR估计。"""
    r = risk.copy()
    dates = _ordered_dates(r.execution_date)
    signals = _ordered_dates(r.signal_date)
    expected = daily.loc[daily.rebalance_day, 'return_dates'].to_numpy()
    if not np.array_equal(dates, expected) or np.any(signals >= dates):
        raise ValueError('risk register date alignment/causality mismatch')
    fields = ['budget','executed_cvar','executed_excess','executed_stock','executed_bond','executed_turnover']
    if not np.isfinite(r[fields].to_numpy(dtype=float)).all() or (r.budget < 0).any():
        raise ValueError('invalid risk register values')
    actual_excess = np.maximum(r.executed_cvar-r.budget,0.)
    if not np.allclose(actual_excess, r.executed_excess, atol=RATIO_TOLERANCE, rtol=0.):
        raise ValueError('reported executed excess mismatch')
    initial = r.fallback.eq('initial_reference').to_numpy()
    if initial.sum() != 1 or not initial[0]:
        raise ValueError('unexpected initial reference row')
    if not r.loc[initial,['target_cvar','target_budget_excess']].isna().all().all():
        raise ValueError('initial row must not invent an optimized target')
    target = r.loc[~initial]
    if not np.isfinite(target[['target_cvar','target_budget_excess']].to_numpy(dtype=float)).all():
        raise ValueError('missing optimized target risk')
    if not np.allclose(np.maximum(target.target_cvar-target.budget,0.),target.target_budget_excess,atol=RATIO_TOLERANCE,rtol=0.):
        raise ValueError('reported target excess mismatch')
    aligned = daily.set_index('return_dates').loc[dates]
    turnover = np.maximum(aligned.buy_amount,aligned.sell_amount)/(aligned.nav_amount+aligned.fee_amount)
    for name,values in [('executed_stock',aligned.stock_exposure),('executed_bond',aligned.bond_exposure),('executed_turnover',turnover)]:
        if not np.allclose(r[name], values.to_numpy(), atol=RATIO_TOLERANCE, rtol=0.):
            raise ValueError('risk register and ledger mismatch: '+name)
    r['recomputed_excess_from_registered_cvar'] = actual_excess
    r['exceeds_tolerance'] = actual_excess > tolerance
    result = dict(rebalances=len(r),target_records=len(target), register_consistency_passed=True,
        executed_exceedances=int(r.exceeds_tolerance.sum()), target_exceedances=int((target.target_budget_excess>tolerance).sum()),
        max_executed_excess=float(actual_excess.max()), executed_risk_compliant=not bool(r.exceeds_tolerance.any()),
        risk_tolerance=tolerance, scenario_cvar_recomputed=False,
        meaning='reconciles saved risk values and ledger exposures; no new financial evaluation or calibration')
    return result,r
