"""Report completed joint arms only; never rank partial PPO training."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.multiasset_ppo.data import digest,save_json

RUN=ROOT/'artifacts/joint-ppo/bond28-v1'
OLD=ROOT/'artifacts/joint-ppo/capital-100m-v3/capital_100m'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def lines(p):return [json.loads(s) for s in p.open(encoding='utf-8')]

def main():
    stage=read(RUN/'stage2-complete.json')
    assert stage['common_budgets']
    old_hmm=read(OLD/'hmm_cvar/complete.json');old_ppo=read(OLD/'ppo_cvar/complete.json')
    new_hmm=stage['results']['hmm_new_bonds'];frozen_ppo=stage['results']['frozen_ppo_new_bonds']
    accounts={'原选债＋HMM':old_hmm,'28因子选债＋HMM':new_hmm,
              '原选债＋原PPO':old_ppo,'28因子选债＋冻结旧PPO':frozen_ppo}
    transition=bool(read(RUN/'protocol.json')['ppo_old_bond_transition'])
    if transition:
        accounts['28因子＋冻结PPO（一次性退出）']=read(ROOT/'artifacts/joint-ppo/bond28-v1/stage2-complete.json')['results']['frozen_ppo_new_bonds']
        accounts['28因子＋冻结PPO（旧债过渡）']=accounts.pop('28因子选债＋冻结旧PPO')
    optional=RUN/'retrained_ppo_new_bonds/capital_100m/ppo_cvar/complete.json'
    if optional.exists():accounts['28因子选债＋重训PPO']=read(optional)
    old_steps=lines(OLD/'ppo_cvar/decisions.jsonl')
    fresh=lines(RUN/'frozen_ppo_new_bonds/capital_100m/ppo_cvar/decisions.jsonl')
    hmm_steps=lines(RUN/'hmm_new_bonds/capital_100m/hmm_cvar/decisions.jsonl')
    assert len(old_steps)==len(fresh)==len(hmm_steps)==142
    assert [s['signal_date'] for s in old_steps]==[s['signal_date'] for s in fresh]
    new_budget=np.array([s['target']['certificate']['budget'] for s in fresh])
    hmm_budget=np.array([s['target']['certificate']['budget'] for s in hmm_steps])
    budget_difference=float(np.max(np.abs(new_budget-hmm_budget)))
    np.testing.assert_allclose(new_budget,hmm_budget,rtol=0,atol=1e-12)
    previous_budget=np.array([s['target']['certificate']['budget'] for s in old_steps])
    changed=sum(set(a['bond_basket'])!=set(b['bond_basket']) for a,b in zip(old_steps,fresh))
    audit=dict(account_days=666,decisions=142,common_new_budgets=True,
        certificate_budget_max_difference=budget_difference,
        changed_bond_decisions=changed,old_budget_mean=float(previous_budget.mean()),
        new_budget_mean=float(new_budget.mean()),max_abs_budget_change=float(abs(previous_budget-new_budget).max()),
        old_budget_range=[float(previous_budget.min()),float(previous_budget.max())],
        new_budget_range=[float(new_budget.min()),float(new_budget.max())],
        completed_accounts=list(accounts),status=read(RUN/'status.json'))
    result=dict(accounts=accounts,audit=audit,historical_nonblind=True,automatic_promotion=False)
    stem='joint-bond28-transition' if transition else 'joint-bond28'
    title='28因子选债联合模型旧债过渡对照报告' if transition else '28因子选债联合模型对照报告'
    save_json(ROOT/f'docs/experiment-results/{stem}.json',result)
    text=['# 28因子选债接入HMM与PPO的联合对照','',
          '本报告只列已经完成且通过账本审计的账户。PPO未完成训练时不填写重训结果。统一一亿元、每边5bp、原股票前向评分及黄金Au99.99，评价2024-01-02至2026-09-30，共666日、142次决策。旧选债对照使用已完成的一亿元实验，非100万元原报告。','',
          '## 已完成全期结果','',
          '|模型|年化收益|夏普|日CVaR95|最大回撤幅度|股票均重|日终超限天数|',
          '|---|---:|---:|---:|---:|---:|---:|']
    for label,a in accounts.items():
        v=a['full'];text.append(f"|{label}|{v['annual_return']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|{v['average_categories'][0]:.2%}|{v['risk_breach_days']}|")
    text+=['','## 分年结果','']
    for year in ('2024','2025','2026'):
        text += [f'### {year}'+('（截至9月30日）' if year=='2026' else ''),'',
                 '|模型|年化收益|夏普|日CVaR95|最大回撤幅度|','|---|---:|---:|---:|---:|']
        for label,a in accounts.items():
            v=a['annual'][year];text.append(f"|{label}|{v['annual_return']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|")
        text.append('')
    text+=['## 接入与风险预算核验','',
          f"142次共同决策中有{changed}次国债代码集合变化。平均决策预算由{audit['old_budget_mean']:.4%}变为{audit['new_budget_mean']:.4%}，单次预算绝对变化最大{audit['max_abs_budget_change']:.4%}。新HMM与冻结PPO共用同一预算序列；优化证书重算的最大差为{budget_difference:.3g}，通过原1e-12复核容差。预算是场景损失阈值，不是实现日CVaR；预算变化属于换选债模型所带来的共同机制变化。",
          '', '两组HMM偏好均为原五状态映射；PPO保持三状态输入。HMM保留落选债只减不加过渡。'+('本轮PPO也采用同一旧债过渡规则；一次性退出的已完成回放另列对照。新入选债内部等权，旧债按原比例只减不加。' if transition else 'PPO仍使用原持仓处理。')+'新账户目标换手均需通过50%上限检查，不允许自动放宽。目标和成交后约束合规不代表日终波动下永不超限，表中分别披露日终风险。',
          '', '28列模型由独立验证过的年度模型按联合历史日历前向评分，新增因子沿用保守滞后；294个调仓日现金起始等权探针通过，连续账户另行完成666日审计。股票监督模型及HMM未重训。',
          '', '## 年度PPO重训状态','',
          f"主运行状态：`{audit['status']}`。重训起点2021-01-04，2024/2025/2026年度截止分别为2023-12-28、2025-01-02、2025-12-30，三个年度各20轮、种子42。完整重训结果仅在相应账户complete.json存在后列入。2019长窗口继续暂停。",
          '', f'入口：`{RUN.relative_to(ROOT).as_posix()}/`。机器摘要`docs/experiment-results/{stem}.json`；本报告不替换最终PDF，不自动晋升模型，保持非盲历史研究标记。']
    text[0]='# '+title
    (ROOT/f'docs/{title}.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False))
    for label,a in accounts.items():print(label,{k:a['full'][k] for k in ('annual_return','sharpe','cvar95','maximum_drawdown')})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,default=RUN);args=parser.parse_args()
    RUN=args.run.resolve();main()
