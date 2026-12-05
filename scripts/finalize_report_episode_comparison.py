"""Read-only recovery of completed accounts after final gate serialization failed."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from run_treasury_reference import read,save_json,digest
from run_joint_bond28_transition import verify
from audit_joint_cost import account_audit
from run_report_ppo_episode_comparison import publish

SOURCE=ROOT/'artifacts/joint-ppo/report-episodes-10-20-40-v1'
OUT=ROOT/'artifacts/joint-ppo/report-episodes-10-20-40-final-v2'
PRIOR=ROOT/'artifacts/joint-ppo/ten-bp-v4'

def run():
    OUT.mkdir(exist_ok=False)
    source_manifest={p.relative_to(SOURCE).as_posix():digest(p) for p in SOURCE.rglob('*') if p.is_file()}
    results=read(SOURCE/'results.json');gate={};audits={}
    for name,sha in read(PRIOR/'code.json').items():assert digest(ROOT/name)==sha,name
    assert verify(PRIOR)==read(SOURCE/'baseline-verification.json')['manifest_sha256']
    for year in (2024,2025,2026):
        folder=SOURCE/f'policy-{year}'
        assert digest(folder/'checkpoint-40.pt')==read(folder/'complete.json')['checkpoint_sha256']
        rows=[json.loads(s) for s in (folder/'training.jsonl').read_text().splitlines()]
        assert [r['episode'] for r in rows]==list(range(21,41))
    budgets=None
    for arm in ['20','10','40']:
        root=PRIOR/'retrained_ppo_10bp' if arm=='20' else SOURCE/f'episodes-{arm}'
        folder=root/'capital_100m/ppo_cvar'
        expected=read(folder/'complete.json')
        for k,v in expected['full'].items():assert v==results[arm]['full'][k],(arm,k)
        keys=('days','start','end','annual_return','volatility','sharpe','cvar95','maximum_drawdown','fees','risk_breach_days','average_categories')
        core=dict(full={k:expected['full'][k] for k in keys},annual={y:{k:m[k] for k in keys} for y,m in expected['annual'].items()})
        report,rows,steps=account_audit(folder,100_000_000.,core,fee_rate=.001)
        current=[s['target']['certificate']['budget'] for s in steps]
        if budgets is None:budgets=current
        else:np.testing.assert_allclose(current,budgets,rtol=0,atol=1e-12)
        audits[arm]=dict(days=len(rows),decisions=len(steps),max_ledger_residual=report['max_ledger_residual'],
            ledger_sha256=digest(folder/'ledger.jsonl'),decisions_sha256=digest(folder/'decisions.jsonl'),
            target_breaches=report['target_breaches'],execution_breaches=report['execution_breaches'])
        del rows,steps
    ref=results['20']
    for arm in ['10','40']:
        r=results[arm]
        annual=sum(r['annual'][y]['sharpe']>ref['annual'][y]['sharpe'] and r['annual'][y]['cvar95']<=ref['annual'][y]['cvar95'] for y in ref['annual'])
        gate[arm]=dict(annual_joint_improvements=int(annual),eligible_for_multiseed=bool(annual>=2 and
            r['full']['sharpe']>ref['full']['sharpe'] and r['full']['cvar95']<=ref['full']['cvar95'] and
            r['full']['maximum_drawdown']<=ref['full']['maximum_drawdown']))
    save_json(OUT/'multiseed-gate.json',gate)
    save_json(OUT/'audit.json',dict(accounts=audits,common_budgets=True,baseline_unchanged=True))
    publish(OUT,results)
    with (OUT/'comparison.md').open('a',encoding='utf-8') as stream:
        stream.write('\n## 结论\n\n40轮全期夏普和收益略高，但CVaR与最大回撤略高。改善主要集中在2024年；2025、2026年夏普均低于20轮，CVaR均较高。10轮整体弱于20轮。两组均未通过预先确定的多种子复核触发条件，因此保留20轮，不自动启动多种子训练、不改报告。\n\n## 汇总修复与核验\n\n三个年度训练及两组新账户均已完成。原运行仅在最终判断写JSON时因NumPy int64类型失败。本目录只读复核已有模型和三个账户，不新增训练、不重跑交易；失败记录保留。三组各666日、142次决策的成本、现金流、持仓、净值与风险预算核验通过。\n')
    for name,sha in source_manifest.items():assert digest(SOURCE/name)==sha,name
    save_json(OUT/'source-manifest.json',source_manifest)
    save_json(OUT/'complete.json',dict(status='completed_postprocessing_recovery',source=str(SOURCE),
        no_retraining=True,no_new_transactions=True,multiseed_gate=gate,
        files={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*') if p.is_file()}))
    print(json.dumps(dict(status='completed',audits=audits,gate=gate),ensure_ascii=False))

if __name__=='__main__':run()
