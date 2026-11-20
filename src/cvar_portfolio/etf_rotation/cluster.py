"""Fixed causal complete-link clustering over frozen original score candidates."""
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from . import trend_contract
from .allocation import choose_proxies

_FIXED_JSON = '{"version": "etf_cluster_pair_v1", "mode": "local_research_unverified", "arms": ["G0", "G1"], "costs": ["0.0005"], "start": "2021-01-04", "end": "2023-12-29", "expected_days": 727, "expected_signals": 152, "vol_window": 60, "annual_vol_target": 0.1, "risk_window": 252, "min_joint_scenarios": 180, "alpha": 0.95, "group_cap": 0.5, "tolerance": 1e-06, "turnover_penalty": 0.0, "bootstrap": {"replicates": 1000, "block": 20, "seed": 20261119}, "search": false, "retrain": false, "buffer": false, "data_certified": false, "promotion_allowed": false, "sources": {"source": {"path": "artifacts/etf-industry-rotation/local-research-20261119-r2", "manifest_sha256": "7900b4af3b59225ae93746d13735428a216fb2ff30b522064645bb3432f7c1d6"}, "scores": {"path": "artifacts/etf-industry-rotation/multifactor-20261119-r1", "manifest_sha256": "a40046ff1b3bd93538862e3bf2d797f50c341f2c42851f74f3f08e9457a2ed4c"}, "risk": {"path": "artifacts/etf-industry-rotation/risk-ablation-20261119-r1", "manifest_sha256": "3f0ec51b8111c96881475252b70296b98f2cebffd407d93ed50e56d76f05e44e"}, "b4": {"path": "artifacts/etf-industry-rotation/vol-only-20261119-r1", "manifest_sha256": "70ec2bab366ef3201c25f345c0bc61472545a2093d6fef88108b5ab054285014"}, "b6": {"path": "artifacts/etf-industry-rotation/radial-cvar-20261120-r1", "manifest_sha256": "0b49ec28c9dee946e978e685cc569b45f317ad73e4a4c968a15e39d7173cfd71"}}, "internal_arms": {"T0": "G0", "T1": "G1"}, "cluster_window": 60, "correlation": "pearson", "linkage": "complete", "correlation_threshold": 0.8, "cluster_tolerance": 1e-12, "max_groups": 3, "completed_fits": 0}'


def _validate(cfg):
    if not trend_contract._same(cfg, json.loads(_FIXED_JSON)):
        raise ValueError('fixed_cluster_config: parameters or sources differ')


def load_config(path: Path) -> dict:
    cfg = trend_contract._read(path)
    _validate(cfg)
    return cfg


def load_inputs(cfg: dict, root: Path) -> dict:
    _validate(cfg)
    original = json.loads(trend_contract._FIXED_JSON)
    if not trend_contract._same(cfg['sources'], original['sources']):
        raise ValueError('cluster_source_binding')
    return trend_contract.load_inputs(original, root)


def _keys(frame, keys):
    if any(frame[k].null_count() for k in keys) or frame.select(keys).is_duplicated().any():
        raise ValueError('cluster_duplicate_or_missing_key:' + ','.join(keys))


def _partition(groups, corr, cfg):
    index = {g: i for i, g in enumerate(groups)}
    clusters, merges = [(g,) for g in groups], []
    while len(clusters) > 1:
        distance, a, b = min((max(1-float(corr[index[x], index[y]]) for x in a for y in b), a, b)
                             for i, a in enumerate(clusters) for b in clusters[i+1:])
        if distance > 1-cfg['correlation_threshold']+cfg['cluster_tolerance']:
            break
        merged = tuple(sorted(a+b))
        merges.append(dict(left=list(a), right=list(b), distance=distance, merged=list(merged)))
        clusters = sorted([c for c in clusters if c != a and c != b] + [merged])
    return clusters, merges


def build_cluster_selection(data: dict, cfg: dict) -> tuple[pl.DataFrame, dict]:
    """Keep original score values and all rows; mask only allocation eligibility.

    Fail closed for a common candidate's incomplete/invalid window. An exception
    includes signal/group identity so the caller can retain the failed run.
    """
    _validate(cfg)
    scores, base = data['reference_scores'], data['base_scores']
    returns, calendar, schedule = data['returns'], data['calendar'], data['schedule']
    for frame, keys in [(scores, ['date','group_id']), (base, ['date','group_id']),
                        (returns, ['date','group_id']), (calendar, ['trade_date']),
                        (schedule, ['signal_date'])]:
        _keys(frame, keys)
    days = sorted(calendar['trade_date'].to_list())
    lookup = {(r['date'],r['group_id']):r for r in returns.to_dicts()}
    decisions, masks = [], {}
    for day in sorted(schedule['signal_date'].to_list()):
        if day not in days:
            raise ValueError('cluster_signal_outside_calendar:' + str(day))
        rows = scores.filter(pl.col('date') == day).sort(['score','group_id'], descending=[True,False], nulls_last=True).to_dicts()
        active = {r['group_id'] for r in rows if r['valid'] is True}
        base_active = set(base.filter((pl.col('date') == day) & pl.col('valid'))['group_id'].to_list())
        if active != base_active:
            raise ValueError('cluster_candidate_mismatch:' + str(day))
        proxies = {r['group_id']:r for r in choose_proxies(data['eligible'], day).to_dicts()}
        groups = sorted(active & proxies.keys())
        end = days.index(day)+1
        window = days[max(0,end-cfg['cluster_window']):end]
        vectors = []
        for group in groups:
            history = [lookup.get((d,group)) for d in window]
            if len(history) != 60 or any(r is None or r['valid'] is not True or r['daily_return'] is None
                 or not math.isfinite(r['daily_return']) or r['daily_return'] <= -1 for r in history):
                raise ValueError(f'cluster_invalid_window:{day}:{group}')
            x = np.array([r['daily_return'] for r in history], dtype=float)
            centered = x-x.mean()
            norm = float(np.linalg.norm(centered))
            if np.all(x == x[0]) or not math.isfinite(norm) or norm <= 0:
                raise ValueError(f'cluster_zero_variance:{day}:{group}')
            vectors.append(centered/norm)
        corr = np.clip(np.array(vectors) @ np.array(vectors).T, -1., 1.) if groups else np.empty((0,0))
        np.fill_diagonal(corr, 1.)
        clusters, merges = _partition(groups, corr, cfg)
        membership = {g:c[0] for c in clusters for g in c}
        chosen, used, reasons, original = [], set(), {}, []
        for row in rows:
            g = row['group_id']
            if row['valid'] is not True or any(row[k] is None or not math.isfinite(row[k]) for k in ['score','return60','vol60']) or row['vol60'] <= 0:
                reason = 'invalid_score:' + (row['reason'] or 'invalid')
            elif g not in proxies:
                reason = 'no_eligible_proxy'
            elif row['return60'] <= 0:
                reason = 'non_positive_momentum'
            else:
                if len(original) < 3:
                    original.append(g)
                if membership[g] in used:
                    reason = 'same_cluster'
                elif len(chosen) >= 3:
                    reason = 'rank_beyond_top3'
                else:
                    reason = 'selected'
                    chosen.append(g)
                    used.add(membership[g])
            reasons[g] = reason
            masks[(day,g)] = (reason == 'selected', reason)
        decisions.append(dict(signal_date=day.isoformat(), candidates=[dict(group_id=g,ts_code=proxies[g]['ts_code']) for g in groups],
            window_dates=[d.isoformat() for d in window], correlations=[dict(left=a,right=b,correlation=float(corr[i,j])) for i,a in enumerate(groups) for j,b in enumerate(groups) if i < j],
            merges=merges, clusters=[dict(cluster_id=c[0],members=list(c)) for c in clusters], selected=chosen, reasons=reasons,
            original_top3=original, added=sorted(set(chosen)-set(original)), removed=sorted(set(original)-set(chosen))))
    # Rows outside the signal schedule cannot become allocation candidates.
    output = []
    for row in scores.to_dicts():
        valid, reason = masks.get((row['date'],row['group_id']), (False,'not_signal_date'))
        output.append(dict(row, valid=valid, reason=reason))
    return pl.DataFrame(output, schema=scores.schema), dict(completed_fits=0, signals=decisions)
