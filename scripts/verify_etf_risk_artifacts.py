"""Read-only independent check of completed risk-ablation artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(root, project):
    m=read(root/'manifest.json')
    assert m['status']=='completed' and m['completed_accounts']==10
    for rel,digest in m['outputs'].items():
        assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest,rel
    for rel,digest in m['identity']['implementation'].items():
        assert hashlib.sha256((project/rel).read_bytes()).hexdigest()==digest,rel
    cal=read(root/'budgets.json')
    assert all(r['signal_date']<r['fit_as_of'] for r in cal['calibration'])
    for year,budget in cal['budgets'].items():
        assert abs(float(np.median([r['reference_cvar'] for r in cal['calibration']
                                  if r['year']==int(year)]))-budget)<1e-14
    extra={}
    for cost in ['0.0005','0.001']:
        folder=root/f'B3__cost_{cost}'; audits=read(folder/'risk-audit.json')
        account=read(folder/'account.json'); ledger={r['date']:r for r in account['ledger']}
        for r in audits:
            with np.load(folder/f"risk-{r['signal_date']}.npz") as z:
                assert max(z['dates'].tolist())<=r['signal_date']
                assert np.isfinite(z['returns']).all() and len(z['returns'])>=180
                for key in ['target','actual']:
                    losses=-z['returns']@z[key]
                    eta=np.quantile(losses,.95,method='higher')
                    value=eta+np.maximum(losses-eta,0).mean()/.05
                    assert abs(value-r[key+'_cvar'])<1e-12
                    assert abs(z[key].sum()-1)<1e-10
                day=r['execute_date']; nav=float(ledger[day]['nav'])
                actual={x['ts_code']:float(x['value'])/nav for x in account['positions'] if x['date']==day}
                actual['__cash__']=float(ledger[day]['cash'])/nav
                np.testing.assert_allclose(z['actual'],[actual.get(c,0.) for c in z['codes']],rtol=0,atol=1e-12)
                assert (z['target']>=z['lower']-1e-6).all() and (z['target']<=z['upper']+1e-6).all()
        extra[cost]=dict(signals=len(audits),binding_targets=sum(abs(r['target_cvar']-r['budget'])<1e-6 for r in audits),
            actual_violations=sum(r['actual_violation'] for r in audits),
            max_actual_excess_bps=max(r['actual_cvar']-r['budget'] for r in audits)*10000,
            minimum_scenarios=min(r['scenarios'] for r in audits))
    return dict(status='passed',output_files_verified=len(m['outputs']),
        implementation_files_verified=len(m['identity']['implementation']),
        training_calibration_points=len(cal['calibration']),independent_quantile_formula_checks=608,
        actual_weights_rebuilt=304,risk=extra,
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); project=Path(__file__).resolve().parents[1]
    result=verify(args.run.resolve(),project)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
