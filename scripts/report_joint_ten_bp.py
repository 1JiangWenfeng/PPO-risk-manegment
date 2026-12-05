"""Summarize audited complete accounts for the current 10bp cost experiment."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LABELS={'full_q5_5bp':'满仓股票：5bp','hmm_5bp':'HMM：5bp','ppo_5bp':'PPO：5bp训练/5bp回测',
        'full_q5_10bp':'满仓股票：10bp','hmm_10bp':'HMM：10bp',
        'frozen_ppo_10bp':'PPO：5bp训练/10bp回测','retrained_ppo_10bp':'PPO：10bp训练/10bp回测'}

def write_report(run):
    run=Path(run).resolve()
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    results=read(run/'results.json');status=read(run/'status.json')
    payload=dict(run=run.relative_to(ROOT).as_posix(),status=status,accounts=results,historical_nonblind=True)
    (ROOT/'docs/experiment-results/joint-ten-bp.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text=['# 三模型每边10bp成本对照','',
          '交易费率统一每边10bp（0.1%），覆盖股票、直接国债和黄金Au99.99；现金不另收交易费。规模一亿元，评价2024-01-02至2026-09-30，666日、142次决策。新入选国债按28因子排名前20%等权，旧债按原比例只减不加；HMM五状态偏好，PPO三状态输入、128—64隐藏层。', '',
          '原5bp训练已完成三个年度各20轮。先冻结该政策按10bp重新回放，区分成本提高的影响；再在10bp环境从相同种子从头训练三个年度PPO。监督模型与HMM不重训，风险预算和换手约束保持，仅费用环境变化。表中只列已审计完成的账户，尚未完成的重训结果不提前填写。', '',
          '## 全期结果','', '|方法|年化收益|夏普|日CVaR95|最大回撤幅度|累计费用（万元）|','|---|---:|---:|---:|---:|---:|']
    for name,a in results.items():
        v=a['full'];text.append(f"|{LABELS[name]}|{v['annual_return']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|{v['fees']/10000:.2f}|")
    text+=['','累计费用来自真实逐笔研究账本，不是对原收益事后减去一个固定数；费用变化也会影响可买数量、后续净值与策略状态，因此不是简单把原费用乘二。', '', '## 分年结果','']
    for year in ('2024','2025','2026'):
        text+=[f'### {year}'+('（截至9月30日）' if year=='2026' else ''),'',
               '|方法|年化收益|夏普|日CVaR95|最大回撤幅度|','|---|---:|---:|---:|---:|']
        for name,a in results.items():
            v=a['annual'][year];text.append(f"|{LABELS[name]}|{v['annual_return']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|")
        text.append('')
    text+=['## 执行、核验与训练状态','',
           '三组10bp回测使用同一当前风险参照序列。满仓股票不受CVaR约束，风险预算仅作监测参照；HMM与PPO目标需满足CVaR和50%换手上限。订单预留、成交扣费、收益奖励及独立账本审计统一10bp；原冻结5bp配置、模型和数据不改写。', '',
           '独立审计核对逐笔费率、现金和数量、666日净收益、分年指标以及142次目标约束。训练起点仍为2021-01-04，年度训练决策数152/204/256，各20轮，种子42。前向评分、时间边界和预处理不变，不使用最终测试选择轮数。', '',
           f'当前状态：`{status}`。详情见运行目录`{run.relative_to(ROOT).as_posix()}/`中的status、年度training.jsonl、checkpoint及complete/failed文件。', '',
           '这是未认证数据口径下、已查看历史区间的研究比较，不自动改写最终PDF或宣称新模型已晋升。历史5bp满仓股票仅用于财务绩效对照，其旧风险监测预算不作为本轮共同预算。']
    (ROOT/'docs/三模型每边10bp训练与回测报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();write_report(args.run.resolve())
