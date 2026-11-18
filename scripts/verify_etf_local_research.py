"""Verify stored unverified annual models and export historical Q5 snapshots.

Loads no original prices and performs no fitting. Financial account performance
is intentionally not inferred from overlapping supervised return labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy.stats import rankdata

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf.models import load_model, predict_model
from cvar_portfolio.etf.preprocessing import transform
from cvar_portfolio.etf.walkforward import INPUT_NAMES
from cvar_portfolio.etf.candidates import select_candidates
from cvar_portfolio.etf.artifacts import atomic_json
from cvar_portfolio.etf.config import REPOSITORY_ROOT


def verify(root):
    root=Path(root).resolve()
    allowed=(REPOSITORY_ROOT/'artifacts/etf-ranking').resolve()
    if root==allowed or not root.is_relative_to(allowed):
        raise ValueError('expected repository research run directory')
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    if summary['data_certified'] is not False or summary['status']!='completed':
        raise ValueError('expected completed unverified research run')
    features=pl.read_parquet(root/'features.parquet'); labels=pl.read_parquet(root/'labels.parquet')
    checks=[]; comparison=[]; splits=[]; candidates=[]
    for year in (2020,2021,2022,2023):
        stage=root/f'version-{year}'
        reg=json.loads((stage/'research-registry.json').read_text(encoding='utf-8'))
        assert reg['data_certified'] is False and reg['kind']=='local_research_unverified'
        processor=json.loads((stage/'processor.json').read_text(encoding='utf-8'))
        fit=pl.read_ipc(stage/'fit.ipc'); early=pl.read_ipc(stage/'earlystop.ipc')
        cutoff=reg['version']['cutoff']; boundary=reg['version']['earlystop_start']
        joined=fit.select('signal_date','ts_code').join(labels,on=['signal_date','ts_code'])
        assert joined.height==fit.height and joined['exit_date'].max().isoformat()<boundary
        joined_early=early.select('signal_date','ts_code').join(labels,on=['signal_date','ts_code'])
        assert joined_early.height==early.height and joined_early['exit_date'].max().isoformat()<cutoff
        assert fit['signal_date'].max()<early['signal_date'].min()
        splits.append(dict(version=year,fit_first=str(fit['signal_date'].min()),fit_last=str(fit['signal_date'].max()),fit_rows=fit.height,early_first=str(early['signal_date'].min()),early_last=str(early['signal_date'].max()),early_rows=early.height))
        for info in reg['models'].values():
            for name,digest in info['files'].items():
                path=(stage/name).resolve()
                assert path.is_relative_to(stage.resolve())
                assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        if year<2023:
            scores=pl.read_parquet(stage/'forward-scores.parquet')
            assert not set(scores.columns)&{'return_5d','entry_date','exit_date','label_valid'}
            assert scores['signal_date'].min().year==year+1 and scores['signal_date'].max().year==year+1
            assert scores.select('signal_date','ts_code','model_id').n_unique()==scores.height
            expected=features.filter((pl.col('signal_date').dt.year()==year+1)&(pl.col('valid_count')>=22)).sort(['signal_date','ts_code'])
            transformed=transform(expected,processor)
            for arm,info in reg['models'].items():
                actual=scores.filter(pl.col('model_id')==arm).sort(['signal_date','ts_code'])
                assert actual.select('signal_date','ts_code').equals(expected.select('signal_date','ts_code'))
                pred=predict_model(load_model(stage/f'{arm}.txt'),transformed.select(INPUT_NAMES).to_numpy())
                assert np.array_equal(pred,actual['raw_score'].to_numpy())
                evals=actual.join(labels.filter(pl.col('label_valid')).select('signal_date','ts_code','return_5d'),on=['signal_date','ts_code'])
                values=[]
                for day in evals.partition_by('signal_date'):
                    x=day['raw_score'].to_numpy(); y=day['return_5d'].to_numpy()
                    if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0:
                        values.append(float(np.corrcoef(rankdata(x),rankdata(y))[0,1]))
                stored=json.loads((stage/'forward-diagnostics.json').read_text(encoding='utf-8'))
                stated=next(m for m in stored['metrics'] if m['model_id']==arm)['standard_mean_rank_ic']
                assert abs(float(np.mean(values))-stated)<1e-12
                comparison.append(dict(score_year=year+1,model=arm,score_rows=actual.height,evaluable_days=len(values),rank_ic=float(np.mean(values)),best_iteration=info['best_iteration']))
        checks.append(dict(version=year,checks='artifact hashes, purged split, frozen reload / forward identity',passed=True))
    scores=pl.concat([pl.read_parquet(root/f'version-{y}/forward-scores.parquet') for y in (2020,2021,2022)])
    all_score_rows=scores.height
    common=features.filter(pl.col('ret_20').is_not_null()).select('signal_date','ts_code')
    scores=scores.join(common,on=['signal_date','ts_code'],how='semi').sort(['signal_date','model_id','ts_code'])
    states={}
    for group in scores.partition_by(['signal_date','model_id'],maintain_order=True):
        day=group['signal_date'][0]; arm=group['model_id'][0]
        for rule in ('raw','buffered'):
            key=(arm,rule)
            selected=select_candidates(group.select('ts_code','raw_score').rows(),states.get(key,[]),rule,10)
            if selected['state_updated']: states[key]=list(selected['selected'])
            candidates.append(dict(signal_date=day,model_id=arm,rule=rule,model_version=group['model_version'][0],selected=list(selected['selected']),valid=selected['valid'],reason=selected['reason'],pool_size=group.height,evidence_status='local_research_unverified',data_certified=False))
    pl.DataFrame(candidates,infer_schema_length=None).write_parquet(root/'forward-candidates.parquet')
    result=dict(status='passed',data_certified=False,checks=checks,model_count=len(summary['models']),score_rows=all_score_rows,
                common_pool_score_rows=scores.height,candidate_snapshot_rows=len(candidates),annual_splits=splits,
                forward_metrics=comparison,fit_wall_seconds=summary['total_fit_wall_seconds'],
                max_fit_child_rss_bytes=max(m['peak_rss_bytes'] for m in summary['models']),
                verification_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(root/'independent-verification.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    result=verify(parser.parse_args().output)
    print(json.dumps({k:result[k] for k in ('status','model_count','score_rows','candidate_snapshot_rows','data_certified')},ensure_ascii=False))
