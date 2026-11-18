from datetime import date
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.evaluation import evaluate_account


def test_first_fee_and_year_boundary():
    ledger=pl.DataFrame({'date':[date(2021,12,31),date(2022,1,4)],'nav':['99','108.9']})
    result=evaluate_account(ledger,100).to_dicts()
    assert result[0]['total_return']==pytest.approx(.089)
    assert result[1]['total_return']==pytest.approx(-.01)
    assert result[2]['total_return']==pytest.approx(.1)


def test_fractional_tail_and_cash():
    from cvar_portfolio.etf.metrics import cvar_loss, sharpe
    import numpy as np
    assert cvar_loss(np.array([-.2,-.1]+[0.]*37))==pytest.approx((.2+.95*.1)/1.95)
    assert sharpe(np.zeros(39)) is None
    r=evaluate_account(pl.DataFrame({'date':[date(2021,1,1)],'nav':['100']}),100).to_dicts()[0]
    assert r['sharpe'] is None and r['fees'] is None

def test_actual_exposures_cost_and_stale_diagnostics():
    from decimal import Decimal as D
    d1=date(2021,12,31); d2=date(2022,1,4)
    ledger=pl.DataFrame([dict(date=d1,nav='100',actual_equity='.8',actual_treasury='.1',actual_unclassified='0',actual_cash='.1',target_equity='.9',actual_groups={'g':'.8'}),dict(date=d2,nav='110',actual_equity='.9',actual_treasury='0',actual_unclassified='0',actual_cash='.1',target_equity='.8',actual_groups={'g':'.9'})])
    fills=pl.DataFrame([dict(date=d1,status='filled',fee='.05',notional='100'),dict(date=d2,status='rejected',fee='0',notional='0')])
    positions=pl.DataFrame([dict(date=d1,ts_code='a',asset_type='equity',group_id='g',value='80',price_as_of=d1),dict(date=d2,ts_code='b',asset_type='equity',group_id='g',value='99',price_as_of=d1)])
    r=evaluate_account(ledger,100,fills=fills,positions=positions,diagnostics=pl.DataFrame()).to_dicts()[0]
    assert r['fees']==.05 and r['annualized_turnover']==126
    assert r['mean_equity_exposure']==pytest.approx(.85)
    assert r['mean_abs_equity_deviation']==pytest.approx(.1)
    assert r['mean_stale_exposure']==pytest.approx(.45)
    assert r['proxy_switches']==1 and r['mean_industry_count']==1
    assert r['execution_rejections']==0
    partial=evaluate_account(ledger,100,complete=False).to_dicts()[0]
    assert partial['ranking_eligible'] is False and 'sharpe' not in partial
