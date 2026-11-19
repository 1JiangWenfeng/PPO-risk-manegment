"""Independent read-only reconstruction of B6 risk and account evidence."""
import argparse
from bisect import bisect_right
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, project):
    m=read(root/'manifest.json'); cfg=read(root/'config.json')
    assert m['status']=='completed' and m['completed_accounts']==2 and m['completed_fits']==0
    for rel,sha in m['outputs'].items(): assert digest(root/rel)==sha, rel
    for rel,sha in m['identity']['implementation'].items(): assert digest(project/rel)==sha, rel
    for name,key in [('source_run','source_sha256'),('score_run','scores_sha256'),
                     ('comparison_run','comparison_sha256'),('base_run','base_sha256'),('b5_run','b5_sha256')]:
        assert digest(project/cfg[name]/'manifest.json')==m['identity'][key]
    assert digest(project/'configs/etf-rotation-radial-cvar.json')==m['identity']['config_sha256']
    cal=read(root/'budgets.json')
    assert cal==read(project/cfg['comparison_run']/'budgets.json')
    assert all(r['signal_date']<r['fit_as_of'] for r in cal['calibration'])
    for year,budget in cal['budgets'].items():
        assert abs(np.median([r['reference_cvar'] for r in cal['calibration'] if r['year']==int(year)])-budget)<1e-14
    b4={r['signal_date']:r['weights'] for r in read(project/cfg['base_run']/'targets.json')}
    source=project/cfg['source_run']; bond=read(source/'treasury.json')['code']
    calendar=[d.isoformat() for d in pl.read_parquet(source/'calendar.parquet')['trade_date'].sort().to_list()]
    predecessors=dict(zip(calendar[1:],calendar[:-1]))
    prices={}
    for r in pl.read_parquet(source/'prices.parquet').iter_rows(named=True):
        prices.setdefault(r['ts_code'],{})[r['trade_date'].isoformat()]=r['unit_price']
    extra={}; checked=0
    for cost in cfg['costs']:
        folder=root/f'B6__cost_{cost}'
        audits=read(folder/'risk-audit.json'); account=read(folder/'account.json')
        ledger={r['date']:r for r in account['ledger']}
        decisions={r['signal_date']:r for r in read(folder/'decisions.json')}
        targets={r['signal_date']:r['weights'] for r in read(folder/'targets.json')}
        contracts={r['signal_date']:r for r in read(folder/'risk-contracts.json')}
        stats=[]
        for r in audits:
            signal=r['signal_date']; detail=decisions[signal]; contract=contracts[signal]
            with np.load(folder/f'risk-{signal}.npz') as z:
                codes=z['codes'].tolist(); R=z['returns']; dates=z['dates'].tolist()
                assert max(dates)<=signal and len(R)>=180 and codes[-1]=='__cash__'
                assert contract['codes']==codes
                end=bisect_right(calendar,signal); expected=[]; expected_dates=[]
                for d in calendar[max(0,end-252):end]:
                    prev=predecessors.get(d); values=[]
                    for c in codes[:-1]:
                        p=prices[c]
                        values.append(p[d]/p[prev]-1 if d in p and prev in p and p[prev]!=0 else np.nan)
                    if np.isfinite(values).all():
                        expected.append(values+[0.]); expected_dates.append(d)
                assert expected_dates==dates
                np.testing.assert_allclose(R,expected,rtol=0,atol=1e-14)
                for key in ['target','actual']:
                    losses=-R@z[key]
                    # Rockafellar-Uryasev formula, independent of fractional-tail implementation.
                    eta=np.quantile(losses,.95,method='higher')
                    value=eta+np.maximum(losses-eta,0).mean()/.05
                    assert abs(value-r[key+'_cvar'])<1e-12
                    assert abs(z[key].sum()-1)<1e-10
                assert r['budget']==cal['budgets'][r['execute_date'][:4]]
                stored=np.array([float(targets[signal].get(c,0)) for c in codes])
                stored[-1]=float(1-sum(map(Decimal,targets[signal].values()),Decimal(0)))
                np.testing.assert_allclose(stored,z['target'],rtol=0,atol=1e-14)
                if detail['identity']:
                    assert targets[signal]==b4[signal]
                else:
                    stats.append(dict(signal_date=signal,base_cvar=detail['base_cvar'],
                        target_cvar=r['target_cvar'],budget=r['budget'],scale=detail['scale'],target_distance=detail['target_distance']))
                base=np.array([float(b4[signal].get(c,0)) for c in codes]); base[-1]=1-sum(base[:-1])
                losses=-R@base; eta=np.quantile(losses,.95,method='higher')
                assert abs(eta+np.maximum(losses-eta,0).mean()/.05-detail['base_cvar'])<1e-12
                assert (stored>=z['lower']-1e-6).all() and (stored<=z['upper']+1e-6).all()
                assert np.array(contract['equity_mask'])@stored<=contract['equity_cap']+1e-6
                for ids in contract['groups'].values(): assert stored[ids].sum()<=.5+1e-6
                for i,c in enumerate(codes[:-1]):
                    if float(b4[signal].get(c,0))<=0:
                        assert abs(z['upper'][i]-z['lower'][i])<1e-14
                s=detail['scale']; assert 0<=s<=1
                eq=np.array(contract['equity_mask']); bond_index=codes.index(bond)
                a=base*eq; equity=float(a.sum()); a[bond_index]=-equity
                b=base-a
                np.testing.assert_allclose(stored,b+a*s,rtol=0,atol=1e-13)
                assert abs(stored[-1]-base[-1])<1e-13
                # A supporting tail distribution and linear bounds certify a global upper bound on s.
                losses=-R@(b+a*s); order=np.argsort(-losses); mass=len(R)*.05
                full=int(np.floor(mass)); probabilities=np.zeros(len(R))
                probabilities[order[:full]]=1/mass
                probabilities[order[full]]=(mass-full)/mass
                l0=-R@b; l1=-R@a
                slope=float(probabilities@l1); intercept=float(probabilities@l0)
                upper_bounds=[1.]
                if slope>1e-12: upper_bounds.append((r['budget']-intercept)/slope)
                for i in range(len(codes)):
                    if a[i]>1e-12: upper_bounds.append((z['upper'][i]-b[i])/a[i])
                    if a[i]<-1e-12: upper_bounds.append((z['lower'][i]-b[i])/a[i])
                for ids in contract['groups'].values():
                    slope_group=float(a[ids].sum())
                    if slope_group>1e-12: upper_bounds.append((.5-b[ids].sum())/slope_group)
                upper_bound=min(upper_bounds)
                assert abs(upper_bound-s)<1e-7, (signal,s,upper_bound)
                assert r['target_cvar']<=r['budget']+1e-6
                day=r['execute_date']; nav=float(ledger[day]['nav'])
                actual={p['ts_code']:float(p['value'])/nav for p in account['positions'] if p['date']==day}
                actual['__cash__']=float(ledger[day]['cash'])/nav
                np.testing.assert_allclose(z['actual'],[actual.get(c,0.) for c in codes],rtol=0,atol=1e-12)
                checked+=1
        extra[cost]=dict(signals=len(audits),projected=stats,identity=len(audits)-len(stats),
            actual_violations=sum(r['actual_violation'] for r in audits),minimum_scenarios=min(r['scenarios'] for r in audits))
    protected={
        'configs/main.yaml':'5a2e7cd9b91fddf4850b751ff680c7193183a252319655416e9a08196fd661a2',
        'artifacts/runs/lock.json':'a88196dc5dc0e1c9cf9a3f45763416e41773cf66a2704f31603e781b11e8d8a9',
        'configs/etf-ranking.yaml':'7fb2e520f0f7b92345b54c27553de23bb207d151e7922bbba03f403afb25b72d',
        'configs/etf-rotation-multifactor.json':'1f6c99a1278a05f91bf16a012a54e9e8a4ecc100662180dcfbe7a54f426e5bda',
        'configs/etf-industry-rotation.json':'47bc2bc5db9a585c2a2a8623a8ae1795e8c1432405f37ae109073f81f5069104'}
    for rel,sha in protected.items(): assert digest(project/rel)==sha,rel
    return dict(status='passed',output_files_verified=len(m['outputs']),implementation_files_verified=len(m['identity']['implementation']),
        calibration_points=len(cal['calibration']),scenario_matrices_rebuilt=checked,independent_tail_formula_checks=checked*3,
        target_and_actual_weights_rebuilt=checked,radial_maximum_certificates=checked,risk=extra,protected_hashes=protected,checker_sha256=digest(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); result=verify(args.run.resolve(),Path(__file__).resolve().parents[1])
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
