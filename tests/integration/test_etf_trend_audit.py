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


def _feature_case(histories, length):
    from datetime import date, timedelta
    import polars as pl
    from cvar_portfolio.etf_rotation.signals import RETURN_SCHEMA, SCORE_SCHEMA
    from cvar_portfolio.etf_rotation.universe import SCHEMA
    days=[date(2020,1,1)+timedelta(days=i) for i in range(length)]
    returns=pl.DataFrame([dict(date=days[i],group_id=g,daily_return=v,valid=True,reason='valid')
        for g,values in histories.items() for i,v in values.items()],schema=RETURN_SCHEMA)
    base=pl.DataFrame([dict(date=days[-1],group_id=g,score=0.,return60=.1,vol60=.1,valid=True,reason='valid')
        for g in histories],schema=SCORE_SCHEMA)
    eligible=pl.DataFrame([dict(date=days[-1],ts_code=g,group_id=g,asset_type='industry',
        history_count=length,amount20=100.,vol60=.1,member_eligible=True,proxy_eligible=True,reason='valid')
        for g in histories],schema=SCHEMA)
    calendar=pl.DataFrame({'trade_date':days}).with_columns(
        pl.lit(None,dtype=pl.Datetime('us','Asia/Shanghai')).alias('known_at'),
        pl.lit('synthetic').alias('source_sha256'))
    return dict(returns=returns,calendar=calendar,base_scores=base,
        reference_scores=base,eligible=eligible,schedule=pl.DataFrame({
            'signal_date':[days[-1]],'execute_date':[days[-1]+timedelta(days=1)]}))


def _assert_feature_score_parity(data, tmp_path):
    from polars.testing import assert_frame_equal
    from cvar_portfolio.etf_rotation.trend_features import build_trend_features
    from cvar_portfolio.etf_rotation.trend_scores import build_trend_scores
    from cvar_portfolio.etf_rotation.trend_audit import _signal_rebuild, _check_table
    raw=build_trend_features(data['returns'],data['calendar'])
    scores,detail,_=build_trend_scores(raw,data['base_scores'],data['eligible'],data['schedule'],data['reference_scores'])
    rebuilt,rebuilt_scores,rebuilt_detail=_signal_rebuild(data)
    # Exact discrete signs AND floating values: a tolerant table check alone is insufficient.
    assert raw.to_dicts()==rebuilt
    assert_frame_equal(scores.sort('date','group_id'),rebuilt_scores.sort('date','group_id'),check_exact=True)
    for name,table,expected in [('features',raw,rebuilt),('candidates',detail,rebuilt_detail)]:
        path=tmp_path/(name+'.parquet'); table.write_parquet(path)
        _check_table(path,expected,[k for k in expected[0] if k not in ['date','group_id']],name)
    return raw


def test_late_group_whole_table_warmup_and_missing_calendar(tmp_path):
    data=_feature_case({'early':{i:.001 for i in range(120)},
                        'late':{i:.01 for i in range(20,120) if i!=35}},120)
    raw=_assert_feature_score_parity(data,tmp_path)
    late=[r for r in raw.to_dicts() if r['group_id']=='late']
    assert len(late)==100
    assert all(r['reason']=='insufficient_history' for r in late[:59])
    assert all(r['reason']=='invalid_window' for r in late[59:75])
    assert all(r['valid'] for r in late[75:])


@pytest.mark.parametrize('flat_days,perturbation',[(10,0.),(20,0.),(60,0.),(20,1e-16),(20,-1e-16)])
def test_flat_and_near_equal_windows_preserve_exact_signs_and_ranks(tmp_path,flat_days,perturbation):
    values=[.001]*(60-flat_days)+[0.]*flat_days
    near=list(values); near[-1]=perturbation
    _assert_feature_score_parity(_feature_case({
        'a':dict(enumerate(values)), 'b':dict(enumerate(values)),
        'near':dict(enumerate(near))},60),tmp_path)


def test_fractional_cross_section_ranks_preserve_numpy_score_mean(tmp_path):
    # Non-binary fractions expose Python/NumPy reduction differences in final scores.
    rng=np.random.default_rng(20261120)
    data=_feature_case({str(g):dict(enumerate(rng.normal(0,.01,60))) for g in range(23)},60)
    _assert_feature_score_parity(data,tmp_path)


@pytest.mark.parametrize('excess',[0.,5e-7,1e-6*(1-1e-8),1e-6*(1+1e-8),2e-6])
def test_identity_tolerance_uses_constraint_units_and_projected_lp(monkeypatch,excess):
    from cvar_portfolio.etf_rotation import trend_audit as audit
    from cvar_portfolio.etf_rotation.radial_cvar import radial_projection
    R=np.tile([-(.02+excess),0.],(200,1)); base=np.array([1.,0.])
    args=(R,base,1,np.array([1,0]),np.zeros(2),np.ones(2),{},.02,.95)
    target,detail=radial_projection(*args,tolerance=1e-6)
    calls=[]; independent=audit.maximum_scale
    def tracked(*params):
        calls.append(params[-2]); return independent(*params)
    monkeypatch.setattr(audit,'maximum_scale',tracked)
    residual=max(0.,audit.empirical_cvar(-R@target,.95)-.02)
    audit._certify_scale(detail['scale'],detail['identity'],residual,1e-6,*args)
    assert detail['identity']==(excess<1e-6)
    assert calls==([] if detail['identity'] else [.02])
    if excess==5e-7:
        assert 1-independent(*args)>1e-6  # Original false rejection in scale units.


def test_scale_certificate_rejects_infeasibility_and_false_maximum():
    from cvar_portfolio.etf_rotation.trend_audit import _certify_scale
    _certify_scale(1.,True,1e-6,1e-6)
    with pytest.raises(ValueError,match='target_constraints'):
        _certify_scale(1.,True,np.nextafter(1e-6,np.inf),1e-6)
    with pytest.raises(ValueError,match='identity_scale'):
        _certify_scale(.9,True,0.,1e-6)
    R=np.tile([-.04,0.],(200,1))
    with pytest.raises(ValueError,match='maximum_scale'):
        _certify_scale(.4,False,0.,1e-6,R,np.array([1.,0.]),1,np.array([1,0]),
                       np.zeros(2),np.ones(2),{},.02,.95)

