"""Reproduce frozen early stopping; no new portfolio or candidate selection."""
import json
import sys
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import lightgbm as lgb
import numpy as np
import polars as pl
from cvar_portfolio.etf import models
from cvar_portfolio.etf.preprocessing import transform
from cvar_portfolio.treasury_top10.panel import FEATURES


def main():
    source = ROOT / 'artifacts/treasury-top10/research-v2'
    output = ROOT / 'artifacts/treasury-factor-diagnostics/single-tree-v1'
    output.mkdir(parents=True, exist_ok=False)
    panel = pl.read_parquet(source / 'candidate-panel.parquet')
    columns = FEATURES + tuple('missing_' + x for x in FEATURES)
    summary = []
    original = lgb.train
    for year in (2022, 2023):
        folder = source / 'models' / str(year)
        processor = json.loads((folder / 'preprocessing.json').read_text(encoding='utf-8'))
        train, valid = [panel.join(pl.read_parquet(folder / f'{name}_keys.parquet'),
                                  on=['signal_date', 'ts_code', 'exit_date'], how='inner', validate='1:1')
                        .sort('signal_date', 'ts_code') for name in ('fit', 'earlystop')]
        recorded = {}
        def traced(*args, **kwargs):
            kwargs['callbacks'] = list(kwargs.get('callbacks', [])) + [lgb.record_evaluation(recorded)]
            return original(*args, **kwargs)
        lgb.train = traced
        try:
            model = models.fit_ranker(transform(train, processor), transform(valid, processor),
                                      columns, 'lambdarank', {}, required_dimensions=len(columns))
        finally:
            lgb.train = original
        saved = models.load_model(folder / 'lambdarank.txt')
        x = transform(valid, processor).select(columns).to_numpy()
        err = float(np.max(np.abs(model.predict(x) - saved.predict(x))))
        assert err == 0, err
        curve = recorded['valid_0']['day_rank_ic']
        pl.DataFrame({'round': range(1, len(curve)+1), 'earlystop_rank_ic': curve}).write_csv(output / f'{year}-curve.csv')
        info = model.dump_model()
        importance = dict(zip(model.feature_name(), model.feature_importance('gain').tolist()))
        groups = valid.group_by('signal_date').agg(pl.len().alias('n'))
        daily = valid.select('signal_date', 'ts_code').with_columns(pl.Series('score', saved.predict(x))).group_by('signal_date').agg(pl.col('score').n_unique().alias('unique'), pl.len().alias('n'))
        item = dict(year=year, train_rows=train.height, valid_rows=valid.height,
                    evaluated_rounds=len(curve), best_iteration=model.best_iteration,
                    first_ic=curve[0], last_ic=curve[-1], best_after_first=max(curve[1:]),
                    prediction_max_error=err, num_leaves=info['tree_info'][0]['num_leaves'],
                    split_gain=importance, median_valid_candidates=float(groups['n'].median()),
                    mean_unique_scores_per_day=float(daily['unique'].mean()),
                    label_std=float(valid['return_5d'].std()),
                    feature_missing_rates={f: float(np.mean(~np.isfinite(train[f].to_numpy()))) for f in FEATURES})
        summary.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'complete.json').write_text(json.dumps({'status': 'diagnostic_reproduction_completed',
        'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
