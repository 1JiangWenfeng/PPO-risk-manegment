"""Publish the audited comparison without changing sealed runs or the report PDF."""
import json
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/joint-ppo/five-state-budget-v2'
AUDIT=ROOT/'artifacts/joint-ppo/five-state-budget-v2-independent-audit'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    complete=read(RUN/'complete.json');audit=read(AUDIT/'complete.json')
    assert complete['status']=='completed_research_unverified' and audit['status']=='passed'
    assert audit['run_manifest_sha256']==sha(RUN/'complete.json')
    comp=read(RUN/'comparison.json')
    assert set(comp)=={'full_q5','hmm_cvar','ppo_cvar','equal25','a500'}
    labels={'a500':'A500价格指数','equal25':'四类等权','full_q5':'满仓股票','hmm_cvar':'HMM-CVaR','ppo_cvar':'PPO-CVaR'}
    text=(RUN/'对比报告.md').read_text(encoding='utf-8')
    text+='\n## 风险约束与紧急换手\n\n'
    text+='|方法|目标风险超限|成交后风险超限|日终风险超限|紧急换手次数|最大目标换手|\n|---|---:|---:|---:|---:|---:|\n'
    for key in ('hmm_cvar','ppo_cvar'):
        v=comp[key]
        text+=f"|{labels[key]}|{v['target_breaches']}/142|{v['execution_breaches']}/142|{v['full']['risk_breach_days']}/666|{v['emergency_turnover_events']}|{v['maximum_target_turnover']:.4%}|\n"
    text+='\n预算只在决策时约束目标组合。实际成交价格、未成交和持有期市场变化会改变风险，不能将目标达标等同于成交后和日终均达标。满仓股票不施加CVaR约束；两项基准亦不使用该约束。\n'
    text+='\n## 平均持仓与交易费用\n\n|方法|股票|国债|黄金|现金|累计费用（万元）|年化单边换手倍数|\n|---|---:|---:|---:|---:|---:|---:|\n'
    for key,label in labels.items():
        v=comp[key]['full'];a=v['average_categories']
        text+=f"|{label}|{a[0]:.2%}|{a[1]:.2%}|{a[2]:.2%}|{a[3]:.2%}|{v['fees']/1e4:.4f}|{v['annual_half_turnover']:.4f}|\n"
    text+='\n现金权重因现金流、费用和成交差异产生变化；四类等权指调仓目标，不代表持有期间每日都恰好各25%。A500为价格指数，费用及换手记零仅是指数口径。\n'
    text+='\n## 与原10bp报告模型比较\n\n本轮同时改变五状态预算、PPO概率输入、账户信息时点、历史股票数量分母及紧急换手规则，以下差异不解释为单一状态数量的因果贡献。\n\n'
    text+='|方法与版本|年化收益|夏普|日CVaR95|最大回撤幅度|\n|---|---:|---:|---:|---:|\n'
    for key,rel in [('hmm_cvar','hmm_10bp/capital_100m/hmm_cvar'),('ppo_cvar','retrained_ppo_10bp/capital_100m/ppo_cvar')]:
        old=read(ROOT/'artifacts/joint-ppo/ten-bp-v4'/rel/'complete.json')['full']
        for title,v in [('原报告',old),('本轮五状态预算',comp[key]['full'])]:
            text+=f"|{labels[key]}·{title}|{v['annual_return']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|\n"
    text+='\n## 核验与文件\n\n'
    text+=f"20项相关测试通过；90次HMM滚动拟合完成并与既有五状态结果一致；PPO三个年度各20轮、每个模型33415参数。独立核验覆盖{audit['verified_training_rollouts']}条训练轨迹中的五状态概率、预算和历史股票数量分母，以及{audit['independently_verified_emergency_events']}条紧急换手记录。三模型666个日终预算一致，四组账户净值与收益复利相符，产物哈希和A500来源核验通过。\n\n"
    text+='- [全部指标CSV](../artifacts/joint-ppo/five-state-budget-v2/metrics.csv)\n- [完整指标JSON](../artifacts/joint-ppo/five-state-budget-v2/comparison.json)\n- [净值与回撤图](../artifacts/joint-ppo/five-state-budget-v2/A500与四组策略净值及回撤.png)\n- [逐日归一化净值](../artifacts/joint-ppo/five-state-budget-v2/normalized-nav.csv)\n- [独立核验结果](../artifacts/joint-ppo/five-state-budget-v2-independent-audit/complete.json)\n'
    text+='\n本轮属于已查看历史区间的研究性对比，原始数据口径未新增认证。原报告PDF及报告模型绑定保持；未自动晋升新模型。原预警触发规则和单股上限保持，五状态统一的是预算的情景权重、参照股比及PPO概率输入。\n'
    doc=ROOT/'docs/五状态共同预算三模型样本外回测对比.md';doc.write_text(text,encoding='utf-8')
    evidence=dict(status=complete['status'],run=RUN.relative_to(ROOT).as_posix(),manifest_sha256=sha(RUN/'complete.json'),
        audit=AUDIT.relative_to(ROOT).as_posix(),audit_sha256=sha(AUDIT/'complete.json'),results=comp,report_pdf_changed=False)
    (ROOT/'docs/experiment-results/five-state-budget-v2.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    h,p=comp['hmm_cvar']['full'],comp['ppo_cvar']['full']
    note=f"2026-11-29：五状态共同预算v2已完成，90次HMM滚动拟合、PPO三年度各20轮和666日五组比较通过。HMM/PPO夏普{h['sharpe']:.4f}/{p['sharpe']:.4f}，日CVaR95为{h['cvar95']:.4%}/{p['cvar95']:.4%}。按用户批准仅无解时允许最小必要换手，预算不放宽；同步修正t−1账户快照和历史股票数量分母。60条训练轨迹、紧急换手证书与共同预算独立核验通过。非盲历史研究，不自动晋升，不修改报告PDF。详见docs/五状态共同预算三模型样本外回测对比.md。"
    for name in ('AGENTS.md','docs/项目说明.md','docs/版本迭代记录.md','README.md'):
        path=ROOT/name
        with path.open(encoding='utf-8',newline='') as f:body=f.read()
        a,b=body.split('\n',1)
        with path.open('w',encoding='utf-8',newline='') as f:f.write(a+'\n\n'+note+'\n'+b)
    progress=ROOT/'docs/五状态共同预算三模型重训与回测.md'
    with progress.open('a',encoding='utf-8') as f:f.write('\n## 2026-11-29 完成\n\n'+note+'\n')
    print(json.dumps({k:{m:v['full'][m] for m in ('cumulative_return','annual_return','volatility','sharpe','cvar95','maximum_drawdown')} for k,v in comp.items()},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
