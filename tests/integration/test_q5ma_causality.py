"""Future perturbation and invisible-future tests retain the known calendar."""
import json

import numpy as np
import pandas as pd
import pytest

from test_q5ma_end_to_end import calculate, CUTOFF, p, synthetic_run


def prefix(frame, date='date'):
    return frame.loc[frame[date] <= CUTOFF].reset_index(drop=True)


@pytest.mark.parametrize('variant', ['perturbed', 'truncated'])
def test_future_prices_cannot_change_frozen_history(synthetic_run, tmp_path, variant):
    ref,cfg,panel,original,rows,scores,states,fits,signals,budget,points = calculate(variant)
    root=synthetic_run
    original_scores=pd.read_parquet(root/'inputs/scores.parquet')
    changed=pd.DataFrame(dict(date=np.repeat(signals.dates,20),code=list(signals.codes)*len(signals.dates),
        raw_score=signals.raw_scores.ravel(),ema_score=signals.ema_scores.ravel(),
        risk_eligible=signals.risk_eligible.ravel(),rank=signals.ranks.ravel(),q5_weight=signals.q5.ravel()))
    pd.testing.assert_frame_equal(prefix(original_scores[changed.columns]),prefix(changed),check_exact=True)
    old_states=pd.read_parquet(root/'inputs/states.parquet')
    pd.testing.assert_frame_equal(prefix(old_states),prefix(states),check_exact=True)
    assert budget == p.read_json(root/'calibration/budget.json')['budget']
    old_points=pd.read_csv(root/'calibration/points.csv',float_precision='round_trip').fillna({'scenario_ref':''})
    pd.testing.assert_frame_equal(old_points,points,check_exact=True)
    # Actual original monthly fits and causal filtering, not mocked probabilities.
    assert len(fits) > 20 and (fits.status == 'ok').any()
    for arm in p.ARMS:
        out=tmp_path/variant/arm
        result=p.run_account(arm,panel,signals,states,budget,cfg,out,reference=ref)
        assert result['last_ledger_date'] >= CUTOFF, (arm,result)
        if variant == 'truncated':
            assert result['status'] == 'failed' and result['failed_date'] > CUTOFF
        original_account=root/'accounts'/arm
        for table in ('ledger.csv','orders.csv','fills.csv','monitor.csv'):
            old=pd.read_csv(original_account/table,float_precision='round_trip')
            new=pd.read_csv(out/table,float_precision='round_trip')
            # Exact dates, codes, frozen quantities and monetary ledger values.
            pd.testing.assert_frame_equal(prefix(old),prefix(new),check_exact=True)
        for name in ('positions.parquet',):
            pd.testing.assert_frame_equal(prefix(pd.read_parquet(original_account/name)),
                prefix(pd.read_parquet(out/name)),check_exact=True)
        for filename in ('targets.jsonl',):
            old=[json.loads(s) for s in (original_account/filename).read_text().splitlines()]
            new=[json.loads(s) for s in (out/filename).read_text().splitlines()]
            assert [r for r in old if r['signal_date']<=CUTOFF] == [r for r in new if r['signal_date']<=CUTOFF]
        for file in (original_account/'monitor-risk').glob('*.npz'):
            if int(file.stem)>CUTOFF:continue
            with np.load(file) as old, np.load(out/'monitor-risk'/file.name) as new:
                for name in ('returns','probabilities','actual_weights'):
                    np.testing.assert_array_equal(old[name],new[name])
