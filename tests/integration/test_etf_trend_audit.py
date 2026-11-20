import numpy as np
import pytest
from cvar_portfolio.etf_rotation.trend_audit import empirical_cvar, maximum_scale

def test_fractional_tail_mass():
    assert empirical_cvar(np.array([1.,2.,3.]), .5) == pytest.approx(8/3)

@pytest.mark.parametrize('sample,alpha', [([], .95), ([np.nan], .95), ([1], 1)])
def test_invalid_tail(sample, alpha):
    with pytest.raises(ValueError): empirical_cvar(sample, alpha)

def test_nonmonotone_radial_interval():
    # Bond loses 10%, equity gains 10% in one scenario; the reverse in the other.
    R=np.array([[.1,-.1],[-.1,.1]])
    assert maximum_scale(R,np.array([1.,0.]),1,np.array([1,0]),np.zeros(2),np.ones(2),{},.02,.5)==pytest.approx(.6)

@pytest.fixture
def bundle(tmp_path, monkeypatch):
    import polars as pl
    from test_etf_trend_accounts import make_case
    from cvar_portfolio.etf_rotation.signals import SCORE_SCHEMA
    from cvar_portfolio.etf_rotation.universe import SCHEMA
    from cvar_portfolio.etf_rotation.trend_features import build_trend_features
    from cvar_portfolio.etf_rotation.trend_scores import build_trend_scores
    from cvar_portfolio.etf_rotation.trend_targets import build_reference_targets
    from cvar_portfolio.etf_rotation.trend_accounts import run_accounts, decode_frozen
    from cvar_portfolio.etf_rotation import trend_audit
    from cvar_portfolio.etf.artifacts import atomic_json
    cfg,_,history,frozen=make_case(); cfg.update(vol_window=60,annual_vol_target=.1)
    parsed=decode_frozen(frozen); dates=history.dates
    prices=pl.DataFrame([dict(trade_date=d,ts_code=c,unit_price=float(np.exp(rate*i))) for c,rate in {'a':.001,'b':.0005,'bond':.0001}.items() for i,d in enumerate(dates)])
    calendar=pl.DataFrame({'trade_date':dates}).with_columns(pl.lit(None,dtype=pl.Datetime('us','Asia/Shanghai')).alias('known_at'),pl.lit('synthetic').alias('source_sha256'))
    returns=pl.DataFrame([dict(date=d,group_id=c,daily_return=float(np.expm1(rate)),valid=True,reason='valid') for c,rate in {'a':.001,'b':.0005}.items() for d in dates])
    from cvar_portfolio.etf_rotation.signals import RETURN_SCHEMA
    returns=returns.select(list(RETURN_SCHEMA)).cast(RETURN_SCHEMA)
    schedule=parsed['schedule']
    eligible=pl.DataFrame([dict(date=d,ts_code=c,group_id=c,asset_type='industry',history_count=290,amount20=100.,vol60=.1,member_eligible=True,proxy_eligible=True,reason='valid') for d in schedule['signal_date'] for c in ['a','b']],schema=SCHEMA)
    base=pl.DataFrame([dict(date=d,group_id=c,score=0.,return60=.05,vol60=.1,valid=True,reason='valid') for d in schedule['signal_date'] for c in ['a','b']],schema=SCORE_SCHEMA)
    raw=build_trend_features(returns,calendar); scores,detail,_=build_trend_scores(raw,base,eligible,schedule,base)
    original,sized,_,_=build_reference_targets(scores,eligible,schedule,history,'bond',cfg)
    data=dict(prices=prices,calendar=calendar,returns=returns,schedule=schedule,eligible=eligible,base_scores=base,reference_scores=base,treasury='bond',budgets={2020:.1},frozen=frozen)
    raw.write_parquet(tmp_path/'trend-features.parquet'); scores.write_parquet(tmp_path/'scores-trend.parquet'); detail.write_parquet(tmp_path/'trend-candidates.parquet')
    for name,targets in [('base-targets',original),('vol-targets',sized)]: atomic_json(tmp_path/(name+'.json'),[dict(signal_date=d,weights=w) for d,w in targets.items()])
    atomic_json(tmp_path/'config.json',cfg)
    run_accounts(tmp_path,cfg,sized,history,'bond',data['budgets'],frozen)
    source=tmp_path/'synthetic-source'; source.mkdir()
    tables=[k for k,v in data.items() if isinstance(v,pl.DataFrame)]
    for key in tables: data[key].write_parquet(source/(key+'.parquet'))
    atomic_json(source/'manifest.json',dict(status='completed',synthetic=True))
    atomic_json(source/'inputs.json',dict(treasury='bond',budgets={'2020':.1},frozen=frozen))
    def load_synthetic(*args):
        from cvar_portfolio.etf.artifacts import read_json
        payload=read_json(source/'inputs.json'); payload['budgets']={int(k):v for k,v in payload['budgets'].items()}
        return dict(payload,**{key:pl.read_parquet(source/(key+'.parquet')) for key in tables})
    monkeypatch.setattr(trend_audit.trend_contract,'load_inputs',load_synthetic)
    return tmp_path,cfg,data


def test_complete_preseal_bundle(bundle):
    from cvar_portfolio.etf_rotation.trend_audit import audit_trend_run
    out,cfg,_=bundle
    result=audit_trend_run(out,cfg,out)
    assert result['status']=='passed' and result['volatility_targets_rebuilt']==2

@pytest.mark.parametrize('kind',['rank','candidate','target','bond','scenario','actual','future','cost',
                                 'initial_nav','initial_cash','record_budget','record_codes'])
def test_persisted_tamper_detected(bundle,kind):
    import polars as pl
    from cvar_portfolio.etf.artifacts import read_json,atomic_json
    from cvar_portfolio.etf_rotation.trend_audit import audit_trend_run
    out,cfg,_=bundle; dest=out/'T1__cost_0.0005'
    if kind in ['rank','candidate','future']:
        p=out/'trend-candidates.parquet'; table=pl.read_parquet(p)
        if kind=='rank': table=table.with_columns((pl.col('score')+.1).alias('score'))
        elif kind=='candidate': table=table.with_columns(pl.lit('wrong').alias('ts_code'))
        else: table=table.with_columns(pl.col('date').dt.offset_by('10y'))
        table.write_parquet(p)
    elif kind in ['target','bond']:
        p=dest/'targets.json'; rows=read_json(p)
        if kind=='target': rows[0]['weights']['a']=str(float(rows[0]['weights']['a'])-.01)
        rows[0]['weights']['bond']=str(float(rows[0]['weights']['bond'])+.01); atomic_json(p,rows)
    elif kind=='cost':
        p=dest/'audit-inputs.json'; value=read_json(p); value['cost']='0.001'; atomic_json(p,value)
    elif kind in ['initial_nav','initial_cash']:
        p=dest/'states.json'; rows=read_json(p)
        if kind=='initial_nav': rows[0]['nav']='999999'
        else: rows[0]['weights']['__cash__']=.9
        atomic_json(p,rows)
    elif kind in ['record_budget','record_codes']:
        p=dest/'risk-audit.json'; rows=read_json(p)
        if kind=='record_budget': rows[0]['budget']+=.01
        else: rows[0]['codes'][0]='wrong'
        atomic_json(p,rows)
    else:
        p=next(dest.glob('risk-*.npz'))
        with np.load(p) as z: values={k:z[k].copy() for k in z.files}
        values['returns' if kind=='scenario' else 'actual'].flat[0]+=.01
        np.savez_compressed(p,**values)
    with pytest.raises((ValueError,AssertionError)):
        audit_trend_run(out,cfg,out)

