"""Replay the three frozen report policies at two initial capital levels."""
import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd
import psutil
import torch

from run_treasury_reference import (REPO, BEGIN, END, YEARS, CORRECTED, _inputs,
    JointMarket, JointEnvironment, read, save_json, digest, status,
    load_checkpoint, validate_market_sources)
from cvar_portfolio.multiasset_ppo.environment import metrics, calendar
from cvar_portfolio.multiasset_ppo.report_baselines import FullQ5Environment, hmm_preference
from cvar_portfolio.multiasset_ppo.five_state_hmm import FiveStateHMM
from cvar_portfolio.q5_multiasset.contracts import AccountState
from report_joint_bond_selection import verify_files, performance
from report_three_methods import extra_metrics

CONFIG = REPO/'configs/report-capital-100m.json'
LABELS = {'full_q5': '满仓股票', 'hmm_cvar': '五状态HMM-CVaR', 'ppo_cvar': '加宽PPO-CVaR'}


class FrozenFiveStateHMM(FiveStateHMM):
    def allocation_preference(self, latent):
        cutoff = int(self.market.dates[self.day-1])
        row = self.five_states.loc[cutoff]
        assert int(row.fit_cutoff) < cutoff
        # JSON stores the exact original probability-weighted preference. CSV's
        # decimal parsing can perturb last bits and a degenerate optimizer path.
        return hmm_preference(float(row.frozen_preference), self.market.context(self.day)[0])


class CapitalMixin:
    """Change capital without editing any frozen production implementation."""
    initial_capital = 100_000_000.

    def reset(self):
        self.k, self.day = 0, int(self.signals[0])
        self.state = AccountState(int(self.market.dates[self.day]), {},
                                  self.initial_capital, self.initial_capital)
        self.peak, self.mdd, self.current_dd = self.initial_capital, 0., 0.
        self.total_fees, self.unfilled, self.last_relax = 0., 0., 0.
        self.last_proposal = self.last_target = np.array([0., 0., 0., 1.])
        self.daily, self.decisions = [], []
        self.reset_count += 1
        return self.observation()

    def observation(self):
        result = super().observation()
        # The production fallback peak is 1m. Replace only that initial fallback;
        # the historical-information cutoff and every other feature stay intact.
        if len(self.daily) < 2:
            nav, _ = self._weights_at(self.day-1)
            dd = max(0., 1-nav/self.initial_capital)
            assert result.shape == (62,)
            result[46:48] = dd
        return result


def account_audit(folder, initial_capital, expected):
    """Independent cash/quantity/return reconciliation from saved trade records."""
    cash, nav, units = initial_capital, initial_capital, {}
    rows, max_error = [], 0.
    tolerance = max(1e-6, initial_capital*1e-12)
    for line in (folder/'ledger.jsonl').open(encoding='utf-8'):
        d = json.loads(line)
        for e in d['cashflows']:
            assert abs(units[e['code']]-e['units']) < 1e-7
            assert abs(e['credit']-e['units']*e['amount']) < tolerance
            cash += e['credit']
            if e['kind'] == 'principal': del units[e['code']]
        fee, gross = 0., 0.
        for t in d['trades']:
            value = t['filled_delta']*t['price']
            cost = abs(value)*.0005
            assert abs(cost-t['fee']) < 1e-8
            cash -= value+cost
            if t['filled_delta']:
                units[t['code']] = units.get(t['code'], 0.)+t['filled_delta']
            fee += cost
            gross += abs(value)
        units = {c: u for c, u in units.items() if u > 0}
        assert set(units) == set(d['units'])
        assert max((abs(u-d['units'][c]) for c,u in units.items()), default=0.) < 1e-7
        value = math.fsum([cash, *(u*d['markets'][c] for c,u in units.items())])
        error = max(abs(value-d['nav']), abs(cash-d['cash']))
        assert error < tolerance, (d['date'], error, tolerance)
        assert abs(fee-d['fee']) < tolerance
        net = value/nav-1
        assert abs(net-d['return_net']) < 1e-11
        rows.append(dict(date=d['date'], fee=fee, return_net=net, categories=d['categories'],
            excess=d['excess'], budget=d['budget'], gross_turnover=gross/nav,
            requests=sum(abs(t['requested_delta'])>1e-7 for t in d['trades']),
            unfilled=sum(abs(t['unfilled_delta'])>1e-7 for t in d['trades'])))
        max_error = max(max_error, error)
        nav = value
    assert len(rows) == 666
    result = dict(full=performance(rows), annual={str(y):performance([d for d in rows if d['date']//10000==y]) for y in YEARS})
    for section, orig in [(result['full'], expected['full']), *((result['annual'][y],v) for y,v in expected['annual'].items())]:
        for key, val in orig.items():
            np.testing.assert_allclose(section[key], val, rtol=1e-9, atol=1e-8, err_msg=key)
    result['monthly_returns'] = extra_metrics(rows, result['full'])
    for y, values in result['annual'].items():
        extra_metrics([r for r in rows if r['date']//10000==int(y)], values)
    steps = [json.loads(s) for s in (folder/'decisions.jsonl').open(encoding='utf-8')]
    assert len(steps) == 142
    for s in steps:
        c = s['target']['certificate']
        assert s['cutoff'] < s['signal_date'] < s['order']['execution_date']
        assert c['turnover_cap'] == .5 and not c['turnover_relaxed']
        assert c['target_turnover'] <= .5+2e-6
        assert abs(sum(s['target']['weights'])-1) < 2e-6
        if c['controlled']: assert c['target_cvar'] <= c['budget']+2e-6
        weights = dict(zip(s['target_codes'],s['target']['weights']))
        basket = s['bond_basket']
        selected = c.get('selected_bond_weight', c['category_weights'][1])
        if basket:
            np.testing.assert_allclose([weights[x] for x in basket], selected/len(basket), rtol=0, atol=1e-9)
        if c.get('bond_transition') == 'old_holdings_reduce_only':
            raw = np.asarray(s['target']['weights'])
            assert np.max(raw[c['old_bond_indices']]-c['old_bond_previous_weights'], initial=0.) <= 2e-6
    result.update(initial_capital=initial_capital, final_nav=nav, profit=nav-initial_capital,
        max_ledger_residual=max_error, ledger_absolute_tolerance=tolerance, decisions=142,
        target_breaches=sum(s['target']['certificate']['target_cvar']>s['target']['certificate']['budget']+2e-6 for s in steps),
        execution_breaches=sum(s['execution_excess']>2e-6 for s in steps))
    return result, rows, steps


def evaluate(market, output, label, capital, states, policies):
    kind = {'full_q5':FullQ5Environment,'hmm_cvar':FrozenFiveStateHMM,'ppo_cvar':JointEnvironment}[label]
    cls = type('Capital'+kind.__name__, (CapitalMixin,kind), {'initial_capital':capital})
    folder = output/('capital_1m' if capital==1_000_000 else 'capital_100m')/label
    folder.mkdir(parents=True, exist_ok=False)
    kwargs = dict(five_states=states) if label=='hmm_cvar' else {}
    env = cls(market, BEGIN, END, label!='full_q5', record_dir=folder, **kwargs)
    obs = env.reset()
    assert len(env.signals)==142 and obs.shape==(62,)
    for n,i in enumerate(env.signals,1):
        action = np.zeros(3)
        if label=='ppo_cvar':
            policy,norm = policies[int(market.dates[i+1])//10000]
            with torch.inference_mode():
                z,_,_ = policy.act(torch.from_numpy(norm.transform(obs)), deterministic=True)
                action = z.detach().numpy()
        obs,_,_,_ = env.step(action)
        if n==1 or n%10==0 or n==142:
            status(output,'replay',model=label,capital=capital,completed=n,total=142,
                   date=int(market.dates[env.day]),nav=env.state.previous_nav)
    assert len(env.daily)==666
    expected=dict(full=metrics(env.daily),annual={})
    for year in YEARS:
        rows=[dict(d) for d in env.daily if d['date']//10000==year]
        wealth=np.cumprod([1+r['return_net'] for r in rows])
        dd=1-wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]
        for r,v in zip(rows,dd):r['maximum_drawdown']=float(v)
        expected['annual'][str(year)]=metrics(rows)
    report, rows, steps = account_audit(folder,capital,expected)
    save_json(folder/'complete.json', report)
    del env
    gc.collect()
    return report,rows,steps


def run(output):
    config=read(CONFIG)
    registry=read(REPO/'configs/course-report-models.json')
    old={k:REPO/v for k,v in registry['account_paths'].items()}
    status(output,'resource_check')
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,
                   free_disk_gib=psutil.disk_usage(str(REPO)).free/2**30)
    save_json(output/'resources.json',resources)
    if resources['available_memory_gib']<5 or resources['free_disk_gib']<3:
        raise RuntimeError('RESOURCE_BLOCKED: need 5 GiB available memory and 3 GiB disk after imports')
    save_json(output/'protocol.json',dict(**config,report_accounts=registry['account_paths'],resources=resources))
    paths=list((REPO/'src/cvar_portfolio').rglob('*.py'))
    paths += [Path(__file__),CONFIG,REPO/'scripts/report_joint_bond_selection.py',REPO/'scripts/report_three_methods.py',REPO/'scripts/run_treasury_reference.py']
    code={p.relative_to(REPO).as_posix():digest(p) for p in paths}
    save_json(output/'code.json',code)
    status(output,'verify_frozen_models_and_inputs')
    verified={str(p):verify_files(p) for p in set(v.parent for v in old.values())}
    save_json(output/'verified_sources.json',verified)
    sources=validate_market_sources()
    assert sources==read(old['full_q5'].parent/'market-source-check.json')
    save_json(output/'market-source-check.json',sources)
    base,bonds,gold,inputs=_inputs(CORRECTED,REPO.parent/'数据/02_国债资产.zip',REPO.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    for p in old.values():assert inputs==read(p.parent/'inputs.json')
    save_json(output/'inputs.json',inputs)
    market=JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    states=pd.read_csv(old['hmm_cvar'].parent/'five_states.csv').set_index('date')
    for item in read(old['hmm_cvar'].parent/'mapping-evidence.json'):
        assert item['fit_cutoff'] < item['cutoff'] < item['signal']
        states.loc[item['cutoff'],'frozen_preference']=item['mapped']
    policies={}
    for year in YEARS:
        policy,norm,_,payload=load_checkpoint(old['ppo_cvar'].parent/f'policy-{year}/checkpoint-20.pt',restore_rng=False)
        assert policy.observation_dim==62 and sum(p.numel() for p in policy.parameters())==32903
        policies[year]=(policy.eval(),norm)
    reports={}
    comparison={}
    for label in LABELS:
        reusable=REPO/'artifacts/joint-ppo/capital-100m-v2/capital_1m'/label
        if label in ('full_q5','hmm_cvar') and (reusable/'complete.json').is_file():
            # Reuse only fully completed, independently audited control accounts;
            # the stopped v2 batch itself remains failed and is never resumed.
            from shutil import copytree
            folder=output/'capital_1m'/label
            copytree(reusable,folder)
            previous=read(reusable/'complete.json')
            keys=('days','start','end','annual_return','volatility','sharpe','cvar95','maximum_drawdown','fees','risk_breach_days','average_categories')
            expected=dict(full={k:previous['full'][k] for k in keys},annual={y:{k:r[k] for k in keys} for y,r in previous['annual'].items()})
            before,rows0,steps0=account_audit(folder,1_000_000.,expected)
            save_json(output/f'{label}-control-reuse.json',dict(source=str(reusable),ledger_sha256=digest(reusable/'ledger.jsonl'),reason='completed_same_engine_control_from_stopped_batch'))
        else:
            before,rows0,steps0=evaluate(market,output,label,1_000_000.,states,policies)
        folder=output/'capital_1m'/label
        frozen=read(old[label]/'complete.json')
        delta={k:before['full'][k]-frozen['full'][k] for k in ('annual_return','sharpe','cvar95','maximum_drawdown')}
        # Historical floating-point paths are not assumed bitwise reproducible.
        # Disclose every delta; causal inputs, preferences, accounting and risk
        # conditions are checked independently instead of hiding small changes.
        assert all(np.isfinite(v) for v in delta.values()),delta
        original_steps=[json.loads(s) for s in (old[label]/'decisions.jsonl').open(encoding='utf-8')]
        assert [(s['signal_date'],s['cutoff'],s['bond_basket']) for s in steps0]==[(s['signal_date'],s['cutoff'],s['bond_basket']) for s in original_steps]
        if label=='hmm_cvar':
            np.testing.assert_array_equal([s['proposal'] for s in steps0],[s['proposal'] for s in original_steps])
        after,rows1,steps1=evaluate(market,output,label,100_000_000.,states,policies)
        assert [r['date'] for r in rows0]==[r['date'] for r in rows1]
        np.testing.assert_allclose([r['budget'] for r in rows0],[r['budget'] for r in rows1],rtol=0,atol=1e-12)
        for a,b in zip(steps0,steps1,strict=True):
            assert (a['signal_date'],a['cutoff'],a['bond_basket'])==(b['signal_date'],b['cutoff'],b['bond_basket'])
            assert abs(a['target']['certificate']['budget']-b['target']['certificate']['budget'])<1e-12
        reports[label]={'capital_1m':before,'capital_100m':after}
        comparison[label]=dict(frozen_metric_delta=delta,
            frozen_ledger_identical=digest(folder/'ledger.jsonl')==digest(old[label]/'ledger.jsonl'),
            metric_delta={k:after['full'][k]-before['full'][k] for k in ('cumulative_return','annual_return','volatility','sharpe','cvar95','maximum_drawdown','calmar','monthly_win_rate','annual_half_turnover')},
            max_daily_return_delta=max(abs(a['return_net']-b['return_net']) for a,b in zip(rows0,rows1)),
            max_weight_delta=float(np.max(np.abs(np.array([a['categories'] for a in rows0])-np.array([a['categories'] for a in rows1])))),
            fee_scale_ratio=after['full']['fees']/before['full']['fees'])
        save_json(output/'comparison.json',dict(accounts=reports,scale_comparison=comparison))
        del rows0,rows1,steps0,steps1
        gc.collect()
    flat=[]
    for name,arms in reports.items():
        for capital,a in arms.items():
            for period,r in {'full':a['full'],**a['annual']}.items():
                flat.append(dict(model=name,capital=capital,period=period,**{k:v for k,v in r.items() if np.isscalar(v)}))
    pd.DataFrame(flat).to_csv(output/'comparison.csv',index=False,encoding='utf-8-sig')
    for name,sha in code.items():assert digest(REPO/name)==sha,name
    status(output,'completed_research_unverified')
    save_json(output/'complete.json',dict(status='completed_research_unverified',files={p.relative_to(output).as_posix():digest(p) for p in sorted(output.rglob('*')) if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    try:run(args.output)
    except Exception as exc:
        save_json(args.output/'failed.json',dict(reason=repr(exc),time=datetime.now().isoformat()))
        raise
