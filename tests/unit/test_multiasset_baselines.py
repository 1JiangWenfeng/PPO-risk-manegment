"""Timing, missing-session, self-financing and causal-prefix regression tests."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.multiasset_baselines import CODES, align_panel, metrics, simulate, validate_config, signal_indices, save_json
from cvar_portfolio.multiasset_baselines_audit import audit


@pytest.fixture
def config():
    return json.loads((Path(__file__).resolve().parents[2]/'configs/multiasset-baselines.json').read_text(encoding='utf-8'))


def market():
    days=pd.bdate_range('2022-01-04',periods=20).strftime('%Y-%m-%d').tolist()
    prices=pd.DataFrame(np.exp(np.arange(20)[:,None]*np.array([.01,-.002,.004])),index=days,columns=CODES)
    return prices,pd.DataFrame(True,index=days,columns=CODES)


def test_signal_cannot_earn_execution_day_return(config):
    p,t=market();p.iloc[1:]=2
    ledger,trades,orders=simulate(p,t,[1,0,0],config)
    assert ledger.iloc[0].nav==config['initial_cash']
    assert ledger.iloc[1].daily_return<0
    assert trades.iloc[0].date==p.index[1]
    assert trades.iloc[0].signal_date==p.index[0]
    assert ledger.cash.min()>=-1e-7
    assert orders.iloc[0].buy_cash_scale<1


def test_future_prices_do_not_change_prefix_orders_or_ledger(config):
    p,t=market()
    a=simulate(p,t,[.4,.4,.2],config)
    changed=p.copy();changed.iloc[12:]*=7
    b=simulate(changed,t,[.4,.4,.2],config)
    pd.testing.assert_frame_equal(a[0].iloc[:12],b[0].iloc[:12])
    pd.testing.assert_frame_equal(a[2][a[2].execution_date<p.index[12]],b[2][b[2].execution_date<p.index[12]])
    # An order planned before a future price shock retains its target quantity.
    last=a[2][a[2].signal_date<p.index[12]]
    other=b[2][b[2].signal_date<p.index[12]]
    np.testing.assert_array_equal(last.desired_quantity,other.desired_quantity)


def test_untradable_orders_expire_without_fabricated_fills(config):
    p,t=market();t.iloc[1,0]=False
    ledger,trades,orders=simulate(p,t,[1,0,0],config)
    assert len(trades[trades.date==p.index[1]])==0
    assert ledger.iloc[1].cash==config['initial_cash']
    assert orders.iloc[0].unfilled_delta>0


def panel_fixture():
    p,_=market()
    rows=[dict(date=d,code=k,raw_close=p.loc[d,k],adj_factor=1,analysis_price=p.loc[d,k],volume_lots=1,amount_cny=1) for d in p.index for k in CODES]
    return pd.DataFrame(rows),list(p.index)


def test_missing_session_blocks_instead_of_changing_horizon():
    frame,days=panel_fixture()
    with pytest.raises(ValueError,match='Missing observed prices'):
        align_panel(frame.drop(index=4),days)


def test_synchronized_endpoints_and_no_initial_return():
    frame,days=panel_fixture();panel,p,d,w=align_panel(frame,days)
    assert d.start_date.tolist()==days[:-1]
    assert d.end_date.tolist()==days[1:]
    np.testing.assert_allclose(d[CODES].to_numpy(),p.to_numpy()[1:]/p.to_numpy()[:-1]-1)
    assert len(d)==len(days)-1


def test_fractional_tail_cvar(config):
    r=np.array([-.10,-.05]+[0.]*28)
    frame=pd.DataFrame(dict(date=pd.bdate_range('2022-01-03',periods=30).strftime('%Y-%m-%d'),
        daily_return=r,nav=1e6*np.cumprod(1+r),cash=0,fees=0,two_way_turnover=0))
    for k in CODES:frame['weight_'+k]=1/3
    m=metrics(frame,config)
    assert m['daily_cvar95']==pytest.approx((.10+.5*.05)/1.5)
    assert m['max_drawdown']==pytest.approx(-.145)


@pytest.mark.parametrize('weights',[[1,1,0],[-.1,.5,.6],[float('nan'),0,1]])
def test_invalid_weights_fail(config,weights):
    config['accounts']['bad']=weights
    with pytest.raises(ValueError):validate_config(config)


def test_fee_and_drift_conservation(config):
    p,t=market();ledger,trades,_=simulate(p,t,[.4,.4,.2],config)
    np.testing.assert_allclose(ledger.pretrade_nav-ledger.fees,ledger.nav,atol=1e-7)
    assert trades.fee.sum()==pytest.approx(ledger.fees.sum())
    assert ledger.cash.min()>=-1e-7
    assert ledger.loc[2,'quantity_510300.SH']==ledger.loc[1,'quantity_510300.SH']


def persisted_fixture(path,c):
    frame,days=panel_fixture()
    frame['available_at']=frame.date+'T18:00:00+08:00'
    frame['availability_verified']=False
    frame.to_csv(path/'source_observations.csv',index=False,float_format='%.17g')
    panel,p,d,w=align_panel(frame,days)
    panel.to_parquet(path/'unified_panel.parquet',index=False)
    p.to_csv(path/'unit_prices.csv',float_format='%.17g')
    d.to_csv(path/'daily_returns.csv',index=False,float_format='%.17g')
    w.to_csv(path/'weekly_returns.csv',index=False,float_format='%.17g')
    pd.DataFrame({'date':days}).to_csv(path/'calendar.csv',index=False)
    pd.DataFrame([dict(signal_date=days[i],signal_at=days[i]+'T18:00:00+08:00',
        execution_date=days[i+1],execution_at=days[i+1]+'T15:00:00+08:00') for i in signal_indices(days)]).to_csv(path/'schedule.csv',index=False)
    save_json(path/'config.json',c)
    all_metrics={}
    for name,weights in c['accounts'].items():
        dest=path/name;dest.mkdir()
        ledger,trades,orders=simulate(p,pd.DataFrame(True,index=days,columns=CODES),weights,c)
        for key,table in [('ledger',ledger),('trades',trades),('orders',orders)]:
            table.to_csv(dest/(key+'.csv'),index=False,float_format='%.17g')
        all_metrics[name]=metrics(ledger,c)
    save_json(path/'metrics.json',all_metrics)


def test_persisted_independent_reconstruction(tmp_path,config):
    persisted_fixture(tmp_path,config)
    result=audit(tmp_path)
    assert result['engineering_passed']
    assert not result['strict_data_admission']
    assert len(result['accounts'])==6


@pytest.mark.parametrize('file,column',[
    ('daily_returns.csv','510300.SH'),
    ('equity_only/ledger.csv','nav'),
    ('equity_only/orders.csv','desired_quantity'),
])
def test_independent_audit_rejects_tampering(tmp_path,config,file,column):
    persisted_fixture(tmp_path,config)
    frame=pd.read_csv(tmp_path/file,float_precision='round_trip')
    frame.loc[0,column]+=0.1
    frame.to_csv(tmp_path/file,index=False,float_format='%.17g')
    with pytest.raises(ValueError,match='mismatch'):
        audit(tmp_path)
