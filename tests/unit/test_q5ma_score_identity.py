"""Verified score evidence retains its exact downstream snapshot identity."""
import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset.audit_inputs import _verify_scores_dense
from cvar_portfolio.q5_multiasset.audit_stream import verify_scores_stream


@pytest.fixture
def cross_section(tmp_path):
    # Real failure dimensions. The 4742nd-fifth boundary owns 0.4 of one
    # rank interval; the other 948 members each own one full interval.
    n=5224;size=4742;day=20240102
    stock=[f'S{i:05}' for i in range(n)];codes=stock+['511010.SH','518880.SH']
    eligible=np.arange(n)<size
    raw=np.where(eligible,np.arange(n,dtype=float),np.nan)
    ranks=np.where(eligible,(np.arange(n)+1)/size,np.nan)
    q=np.zeros(n);q[3793]=0.00042176296921139913;q[3794:size]=1/948.4
    frame=pd.DataFrame(dict(date=day,code=stock,observation_row=0,
        LightGBM=raw,XGBoost=raw,MLP=raw,raw_score=raw,ema_score=raw,
        original_eligible=eligible,risk_eligible=eligible,
        exclusion_reason=np.where(eligible,'complete_history','incomplete_contiguous_history'),
        rank=ranks,q5_weight=q,warmup_only=False))
    frame.to_parquet(tmp_path/'scores.parquet',index=False,row_group_size=997)
    data=dict(schema=dict(stock_codes=stock,model_order=['LightGBM','XGBoost','MLP']),
        folder=tmp_path,dates=np.array([day]),codes=codes,prices=np.ones((1,n+2)),
        classes={c:'stock' if c in stock else 'treasury' for c in codes},
        original_eligible=eligible[None,:],risk_eligible=np.r_[eligible,True,True][None,:],
        tables={'scores.parquet':frame})
    return data,dict(membership_buffer=2.25),frame


def test_verified_full_cross_section_keeps_persisted_weight_identity(cross_section):
    data,cfg,frame=cross_section
    streamed=verify_scores_stream(data,cfg).loc[20240102].q5_weight
    dense=_verify_scores_dense(data,cfg).loc[20240102].q5_weight
    # A second mathematically equivalent rank-overlap calculation is valid,
    # but its rounding must not replace verified producer evidence.
    np.testing.assert_array_equal(streamed,frame.q5_weight)
    np.testing.assert_array_equal(streamed,dense)
    assert streamed.iloc[3793].hex()=='0x1.ba40228d03219p-12'
    assert np.count_nonzero(streamed)==949


@pytest.mark.parametrize('damage',['weight','member','date','eligibility','tiny_member','negative'])
def test_cross_section_still_rejects_invalid_membership_evidence(cross_section,damage):
    data,cfg,frame=cross_section
    if damage=='weight':frame.loc[3793,'q5_weight']+=1e-5
    elif damage=='member':frame.loc[3793,'code']='wrong-member'
    elif damage=='date':frame['date']=20240103
    elif damage=='tiny_member':frame.loc[0,'q5_weight']=1e-12
    elif damage=='negative':frame.loc[0,'q5_weight']=-1e-12
    else:frame.loc[3793,'risk_eligible']=False
    frame.to_parquet(data['folder']/'scores.parquet',index=False)
    with pytest.raises(ValueError):verify_scores_stream(data,cfg)
