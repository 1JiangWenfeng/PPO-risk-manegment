"""Change only category preferences against the frozen report PPO account."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import psutil
from cvar_portfolio.multiasset_ppo import joint_run as joint,joint_market as jm,environment as env_module
from cvar_portfolio.multiasset_ppo import joint_environment as joint_env,report_baselines
from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
from cvar_portfolio.multiasset_ppo import data as market_data
from cvar_portfolio.multiasset_ppo.data import validate_market_sources
from cvar_portfolio.multiasset_ppo.rule_preferences import rule_preference
from run_treasury_reference import read,save_json,digest,status
from run_joint_bond28_transition import StrictJoint,verify
from audit_joint_cost import account_audit
from run_report_capital_comparison import CapitalMixin

PRIOR=ROOT/'artifacts/joint-ppo/ten-bp-v4'
PPO=PRIOR/'retrained_ppo_10bp/capital_100m/ppo_cvar'
LABELS={'ppo':'报告PPO-CVaR','fixed25':'固定等权偏好＋CVaR','inverse_vol':'逆波动偏好＋CVaR','risk_parity':'风险平价偏好＋CVaR'}

def bind_market_cache(output):
    expected=read(PRIOR/'market-source-check.json')
    original=market_data.CACHE
    if (original/'manifest.json').exists():
        actual=validate_market_sources()
        assert actual==expected
        adopted=original
    else:
        # Existing E-drive copies are read-only; never fabricate the missing
        # production root manifest or treat a different manifest as identical.
        adopted=ROOT/'artifacts/q5-stock-bond-gold/research-stream-v3'
        manifest=read(adopted/'manifest.json')
        actual={name:digest(adopted/name) for name in expected}
        assert actual==expected,'alternate input bytes differ from report'
        for name,sha in expected.items():assert manifest['files'][name]==sha,name
        market_data.CACHE=adopted
        joint.CACHE=adopted
    save_json(output/'market-source-check.json',actual)
    save_json(output/'cache-location-verification.json',dict(original=str(original),adopted=str(adopted),
        original_root_manifest_present=(original/'manifest.json').exists(),
        original_root_manifest=read(PRIOR/'inputs.json')['stock_market_manifest'],
        adopted_root_manifest=digest(adopted/'manifest.json'),
        all_ten_consumed_files_exact_sha256_match=True,files=actual,
        scope='consumed market inputs only; no assertion about missing full historical cache'))
    return adopted,actual

class RuleEnvironment(CapitalMixin,StrictJoint):
    rule='fixed25'
    def allocation_preference(self,latent):
        scenarios,p,*_=self.market.context(self.day)
        preference,evidence=rule_preference(self.rule,scenarios,p)
        q,_=self.market.signal(self.day)
        basket=self.market.basket(self.day,{})
        evidence.update(signal=int(self.market.dates[self.day]),cutoff=int(self.market.dates[self.day-1]),
            preference=preference.tolist(),stock_q_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
            stock_count=int(np.count_nonzero(q)),canonical_bond_pool=basket,
            scenario_sha256=hashlib.sha256(scenarios.tobytes()+p.tobytes()).hexdigest())
        self._write('preference-evidence.jsonl',evidence)
        return preference

def base_metrics(report):
    keys=('days','start','end','annual_return','volatility','sharpe','cvar95','maximum_drawdown','fees','risk_breach_days','average_categories')
    return dict(full={k:report['full'][k] for k in keys},
        annual={y:{k:m[k] for k in keys} for y,m in report['annual'].items()})

def publish(output,results,failures):
    save_json(output/'results.json',results);save_json(output/'failures.json',failures)
    records=[]
    lines=['# 同资产池、同风险约束的配置方法对照','',
        '评价期2024-01-02至2026-09-30，每边10bp。复用报告ten-bp-v4的股票因子得分、28因子国债模型与当期优选池、Au99.99、现金、周频执行和风险层。',
        '三种规则仅替换配置偏好；固定等权偏好各25%，逆波动/风险平价先固定现金偏好25%，其余75%分给股、债、金。现金零波动，不参与等风险贡献求解。',
        '风险估计统一使用截至信息截止日的252日情景与原状态概率权重。共同CVaR预算、50%目标换手、个股桶优化、旧债只减不加均保持。实际权重由风险层调整，不等同于未经约束的固定权重或严格风险平价。',
        '为对应报告，本轮继承旧版账户时点口径；此前发现的时点问题未在本次单变量比较中修复。本结果为非盲历史研究，不自动晋升模型、不更新报告。','',
        '|方法|区间|累计收益|年化收益|年化波动|夏普|日CVaR95|最大回撤|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm,result in results.items():
        for period,m in [('full',result['full']),*result['annual'].items()]:
            records.append(dict(arm=arm,period=period,**{k:v for k,v in m.items() if isinstance(v,(int,float,str))}))
            lines.append(f"|{LABELS[arm]}|{period}|{m['cumulative_return']:.2%}|{m['annual_return']:.2%}|{m['volatility']:.2%}|{m['sharpe']:.4f}|{m['cvar95']:.4%}|{m['maximum_drawdown']:.2%}|")
    lines+=['','## 全期平均实际仓位','','|方法|股票|国债|黄金|现金|','|---|---:|---:|---:|---:|']
    for arm,result in results.items():
        lines.append('|'+LABELS[arm]+'|'+'|'.join(f'{v:.2%}' for v in result['full']['average_categories'])+'|')
    if failures:lines+=['','## 未完成账户','',json.dumps(failures,ensure_ascii=False,indent=2)]
    pd.DataFrame(records).to_csv(output/'metrics.csv',index=False,encoding='utf-8-sig')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def run(output,wait_memory_minutes=0):
    deadline=time.monotonic()+wait_memory_minutes*60
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    while resources['available_memory_gib']<5 and time.monotonic()<deadline:
        status(output,'waiting_for_memory',**resources)
        time.sleep(30)
        resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save_json(output/'resources.json',resources)
    if resources['available_memory_gib']<5 or resources['free_disk_gib']<6:
        raise RuntimeError('RESOURCE_BLOCKED: 5 GiB after imports and 6 GiB disk required')
    status(output,'verify_frozen_inputs',**resources)
    assert read(ROOT/'configs/report-current-evidence.json')['model_run']=='artifacts/joint-ppo/ten-bp-v4'
    frozen_code=read(PRIOR/'code.json')
    for name,sha in frozen_code.items():assert digest(ROOT/name)==sha,name
    baseline_sha=verify(PRIOR)
    protocol=dict(source=str(PRIOR),source_manifest=baseline_sha,original_protocol=read(PRIOR/'protocol.json'),
        arms=list(LABELS),only_change='category_preference',cash_preference=.25,
        historical_covariance_window=252,state_weighted_covariance=True,
        erc_diagonal_ridge_trace_scaled=1e-10,strict_turnover=.5,side_fee=.001,
        initial_capital=100000000,period=[20240102,20260930],historical_nonblind=True,
        inherited_report_timing=True,automatic_promotion=False)
    save_json(output/'protocol.json',protocol)
    paths=[Path(__file__),ROOT/'src/cvar_portfolio/multiasset_ppo/rule_preferences.py',ROOT/'scripts/audit_joint_cost.py']
    save_json(output/'code.json',{p.relative_to(ROOT).as_posix():digest(p) for p in paths})
    env_module.EXECUTION['cost_per_side']=.001
    assert joint_env.EXECUTION is env_module.EXECUTION is report_baselines.EXECUTION
    joint.BOND=ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input';jm._forward_bonds=forward_bonds
    adopted,market_hashes=bind_market_cache(output)
    status(output,'load_frozen_inputs')
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    original_inputs=read(PRIOR/'inputs.json')
    assert {k:v for k,v in inputs.items() if k!='stock_market_manifest'}=={k:v for k,v in original_inputs.items() if k!='stock_market_manifest'}
    assert inputs['stock_market_manifest']==digest(adopted/'manifest.json')
    save_json(output/'inputs.json',inputs)
    market=jm.JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    old,oldrows,oldsteps=account_audit(PPO,100000000.,base_metrics(read(PPO/'complete.json')),fee_rate=.001)
    pool_evidence=[]
    for step in oldsteps:
        day=int(np.flatnonzero(market.dates==step['signal_date'])[0])
        q,_=market.signal(day);equity=market.context(day)[2]
        stock_codes=[c for c in step['target_codes'] if c in market.base.stock_positions]
        ids=[market.base.stock_positions[c] for c in stock_codes]
        assert set(np.flatnonzero(q>0)).issubset(ids)
        np.testing.assert_allclose(step['target']['certificate']['reference_weights'][:len(ids)],equity*q[ids],rtol=0,atol=1e-12)
        canonical=market.basket(day,{})
        def issues(codes):
            return sorted(str(market.bonds.market.issues[market.bond_columns[c]]) for c in codes)
        assert issues(canonical)==issues(step['bond_basket'])
        pool_evidence.append(dict(signal=step['signal_date'],stock_q_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
            stock_count=int(np.count_nonzero(q)),canonical_bond_pool=canonical,bond_issues=issues(canonical),
            baseline_stock_reference_verified=True,baseline_bond_issues_verified=True))
    save_json(output/'shared-pool-verification.json',pool_evidence)
    results={'ppo':old};failures={};publish(output,results,failures)
    pd.DataFrame([{'date':r['date'],'return_net':r['return_net']} for r in oldrows]).to_csv(output/'ppo-daily.csv',index=False)
    for arm in ['fixed25','inverse_vol','risk_parity']:
        folder=output/arm;folder.mkdir()
        cls=type('Rule_'+arm,(RuleEnvironment,),{'rule':arm})
        env=cls(market,joint.BEGIN,joint.END,True,record_dir=folder)
        try:
            obs=env.reset();assert len(env.signals)==142 and obs.shape==(62,)
            for n,_ in enumerate(env.signals,1):
                env.step(np.zeros(3))
                if n==1 or n%10==0 or n==142:status(output,'replay',arm=arm,completed=n,total=142,date=int(market.dates[env.day]))
            assert len(env.daily)==666
            expected=dict(full=env_module.metrics(env.daily),annual={})
            for year in joint.YEARS:
                rows=[dict(d) for d in env.daily if d['date']//10000==year]
                wealth=np.cumprod([1+r['return_net'] for r in rows])
                dd=1-wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]
                for r,v in zip(rows,dd):r['maximum_drawdown']=float(v)
                expected['annual'][str(year)]=env_module.metrics(rows)
            report,rows,steps=account_audit(folder,100000000.,expected,fee_rate=.001)
            assert [r['date'] for r in rows]==[r['date'] for r in oldrows]
            np.testing.assert_allclose([r['budget'] for r in rows],[r['budget'] for r in oldrows],rtol=0,atol=1e-12)
            assert [(s['signal_date'],s['cutoff']) for s in steps]==[(s['signal_date'],s['cutoff']) for s in oldsteps]
            np.testing.assert_allclose([s['target']['certificate']['budget'] for s in steps],
                [s['target']['certificate']['budget'] for s in oldsteps],rtol=0,atol=1e-12)
            evidence=[json.loads(line) for line in (folder/'preference-evidence.jsonl').open(encoding='utf-8')]
            assert len(evidence)==142
            for actual,frozen in zip(evidence,pool_evidence):
                for key in ('signal','stock_q_sha256','stock_count','canonical_bond_pool'):
                    assert actual[key]==frozen[key],(arm,key,actual['signal'])
            save_json(folder/'complete.json',report);results[arm]=report
            pd.DataFrame([{'date':r['date'],'return_net':r['return_net']} for r in rows]).to_csv(output/f'{arm}-daily.csv',index=False)
        except Exception as exc:
            failures[arm]=dict(error=repr(exc),completed_decisions=len(env.decisions),traceback=traceback.format_exc())
            save_json(folder/'failed.json',failures[arm])
        finally:
            del env;gc.collect();publish(output,results,failures)
    for name,sha in frozen_code.items():assert digest(ROOT/name)==sha,name
    for name,sha in market_hashes.items():assert digest(adopted/name)==sha,name
    assert verify(PRIOR)==baseline_sha
    status(output,'completed' if not failures else 'completed_with_failures',successful=list(results),failed=list(failures))
    save_json(output/'complete.json',dict(baseline_unchanged=True,successful=list(results),failed=list(failures),
        files={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--wait-memory-minutes',type=float,default=0);args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    try:run(output,args.wait_memory_minutes)
    except Exception as exc:
        status(output,'failed',reason=repr(exc));save_json(output/'failed.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
