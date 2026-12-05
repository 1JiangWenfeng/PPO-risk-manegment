"""Recover the exact pre-change allocator and compare its original-mode replay."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import numpy as np

from run_hmm_cvar_stock_mapping import REPO, CORRECTED, _inputs, _evaluate, JointMarket, read, save_json, digest
from cvar_portfolio.multiasset_ppo import joint_environment
from cvar_portfolio.multiasset_ppo.report_baselines import HMMJointEnvironment


def recover(output):
    path=REPO/'src/cvar_portfolio/multiasset_ppo/allocation.py'
    source=path.read_text(encoding='utf-8')
    edits=[
        ('def _profile(q, ranks, previous, cap, bond, retain_old_bonds=False):',
         'def _profile(q, ranks, previous, cap, bond):'),
        ('    old_bonds = n + np.flatnonzero((bond == 0) & (previous[n:n+len(bond)] > 0))\n    if retain_old_bonds and len(old_bonds):\n        groups.append(old_bonds)\n',''),
        ('            raw = bond[ids - n] if bond[ids[0]-n] > 0 else previous[ids]\n            if bond[ids[0]-n] == 0:\n                limits[j] = min(1., raw.sum())', '            raw = bond[ids - n]'),
        ('             cvar_buffer=0., retain_old_bonds=False, allow_turnover_relaxation=True):','             cvar_buffer=0.):'),
        ('_profile(q, ranks, previous, single_cap, bond, retain_old_bonds)', '_profile(q, ranks, previous, single_cap, bond)'),
        ("        if not allow_turnover_relaxation:\n            raise AllocationError(f'Strict turnover cap infeasible: minimum={minimum:.12f}, cap={TURNOVER_CAP}')\n",''),
        ("    if retain_old_bonds:\n        for j, ids in enumerate(groups):\n            if n <= ids[0] < n+nb and bond[ids[0]-n] == 0:\n                # Remove solver roundoff at the reduce-only boundary before orders.\n                excess = max(0., buckets[j]-float(previous[ids].sum()))\n                buckets[j] -= excess\n                buckets[-1] += excess\n",''),
        ("    old_bonds = n + np.flatnonzero(bond == 0)\n    if retain_old_bonds and np.max(weights[old_bonds]-previous[old_bonds], initial=0.) > TOL:\n        raise AllocationError('Retained bond target increased')\n",''),
        ("    if retain_old_bonds:\n        selected_bonds = n + np.flatnonzero(bond > 0)\n        certificate.update(bond_transition='old_holdings_reduce_only',\n            selected_bond_weight=float(weights[selected_bonds].sum()),\n            retained_bond_weight=float(weights[old_bonds].sum()),\n            old_bond_indices=old_bonds.tolist(),\n            old_bond_previous_weights=previous[old_bonds].tolist())\n",'')]
    for new, old in edits:
        assert source.count(new)==1,new
        source=source.replace(new,old,1)
    expected=read(REPO/'artifacts/joint-ppo/hmm-lower-mapping-v1/code.json')[path.relative_to(REPO).as_posix()]
    for blob in (source.encode('utf-8'),source.replace('\n','\r\n').encode('utf-8')):
        if hashlib.sha256(blob).hexdigest()==expected:
            target=output/'pre_transition_allocation.py'
            target.write_bytes(blob)
            return target,expected
    raise AssertionError('recovered allocator does not match pre-change hash')


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    path,expected=recover(output)
    spec=importlib.util.spec_from_file_location('pre_transition_allocator',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    base,bonds,gold,inputs=_inputs(CORRECTED,REPO.parent/'数据/02_国债资产.zip',REPO.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(REPO/'artifacts/joint-ppo/hmm-bond-transition-v2/inputs.json')
    market=JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    current=joint_environment.allocate
    def adapter(*args,**kwargs):
        assert not kwargs.pop('retain_old_bonds',False)
        kwargs.pop('allow_turnover_relaxation',None)
        return module.allocate(*args,**kwargs)
    joint_environment.allocate=adapter
    try:
        metrics=_evaluate(market,output/'original_mode',environment_type=HMMJointEnvironment)
    finally:
        joint_environment.allocate=current
    fresh=read(REPO/'artifacts/joint-ppo/hmm-bond-transition-v2/regression_original/complete.json')
    assert metrics==fresh, 'pre/post change default replay differs'
    for name in ('ledger.jsonl','decisions.jsonl'):
        assert digest(output/'original_mode'/name)==digest(REPO/'artifacts/joint-ppo/hmm-bond-transition-v2/regression_original'/name)
    save_json(output/'equivalence.json',dict(status='exact_pre_post_change_replay',pre_change_allocator_sha256=expected,
        current_allocator_sha256=digest(REPO/'src/cvar_portfolio/multiasset_ppo/allocation.py'),
        metrics=metrics,ledger_and_decisions_identical=True,
        frozen_baseline_delta_annual_return=metrics['full']['annual_return']-read(REPO/'artifacts/joint-ppo/treasury-reference-v3/metrics.json')['hmm_cvar']['full']['annual_return']))
    from run_hmm_mapping_sweep import seal
    seal(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
