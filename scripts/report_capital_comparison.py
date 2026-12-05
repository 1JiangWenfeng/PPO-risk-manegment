"""Write the Chinese capital-scale comparison from audited completed runs."""
import argparse
import csv
from pathlib import Path
from report_joint_bond_selection import read, verify_files

LABELS={'full_q5':'满仓股票','hmm_cvar':'五状态 HMM-CVaR','ppo_cvar':'加宽 PPO-CVaR'}


def build(source, target):
    verified=verify_files(source)
    data=read(source/'comparison.json')
    new={k:a['capital_100m'] for k,a in data['accounts'].items()}
    assert len(new)==3
    lines=['# 三模型一亿元初始资金回测结果','',
        '## 实验设置','',
        '初始资金统一为1亿元。评价区间2024-01-02至2026-09-30，共666个交易日、142次周度决策。复用报告选定的满仓股票、五状态HMM和三状态输入的128—64加宽PPO；每边费用5bp，风险预算、选股选债、国债持仓过渡规则和目标50%换手约束保持。无模型重训。',
        '', '先分别以100万元在同一引擎重放三个冻结模型，核对原指标；再从1亿元现金起始实际执行完整回测。以下结果不是旧账本按100倍换算。','',
        '## 全期指标','',
        '| 指标 | 满仓股票 | 五状态 HMM-CVaR | 加宽 PPO-CVaR |',
        '| --- | ---: | ---: | ---: |']
    fields=[('累计收益','cumulative_return','pct'),('年化收益','annual_return','pct'),
        ('年化波动','volatility','pct'),('夏普比率','sharpe','num'),('实现日CVaR95','cvar95','pct4'),
        ('最大回撤幅度','maximum_drawdown','pct'),('Calmar','calmar','num'),
        ('月胜率','monthly_win_rate','pct'),('最差单日收益','worst_daily_return','pct'),
        ('年化半双边换手/倍','annual_half_turnover','num'),('累计交易费用/万元','fees','money')]
    def fmt(v,f):
        return f'{v:.2%}' if f=='pct' else f'{v:.4%}' if f=='pct4' else f'{v/10000:,.2f}' if f=='money' else f'{v:.4f}'
    for title,key,f in fields:
        lines.append('| '+title+' | '+' | '.join(fmt(new[k]['full'][key],f) for k in LABELS)+' |')
    for title,key in [('期末资产/亿元','final_nav'),('净利润/亿元','profit')]:
        lines.append('| '+title+' | '+' | '.join(f'{new[k][key]/1e8:.6f}' for k in LABELS)+' |')
    lines+=['','最大回撤以正数表示损失幅度；CVaR越低表示尾部平均损失越小。夏普采用零无风险收益率。年化收益使用252个交易日，属于历史研究、非盲评价。','',
        '## 分年指标','',
        '| 年份 | 模型 | 区间收益 | 年化波动 | 夏普 | 日CVaR95 | 最大回撤幅度 | Calmar | 月胜率 | 费用/万元 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for y in ('2024','2025','2026'):
        for k,label in LABELS.items():
            r=new[k]['annual'][y]
            lines.append(f"| {y} | {label} | {r['cumulative_return']:.2%} | {r['volatility']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} | {r['calmar']:.4f} | {r['monthly_win_rate']:.2%} | {r['fees']/10000:.2f} |")
    lines+=['','2026年仅含1—9月，区间收益不是全年预测；分年回撤从各年起点计算。','',
        '## 持仓与风险复核','',
        '| 模型 | 平均股票 | 平均国债 | 平均黄金 | 平均现金 | 目标超参照次数 | 成交后超参照次数 | 日终超参照天数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for k,label in LABELS.items():
        a=new[k];r=a['full']
        lines.append('| '+label+' | '+' | '.join(f'{x:.2%}' for x in r['average_categories'])+f" | {a['target_breaches']} | {a['execution_breaches']} | {r['risk_breach_days']} |")
    lines+=['','满仓股票不施加CVaR约束，其超参照次数用于对照，不能解释为违反自身策略约束。','',
        '## 相对100万元同引擎对照的变化','',
        '| 模型 | 年化收益变化/百分点 | 夏普变化 | CVaR变化/百分点 | 最大日收益差 | 最大类别仓位差 | 费用倍数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for k,label in LABELS.items():
        a=data['scale_comparison'][k];d=a['metric_delta']
        lines.append(f"| {label} | {100*d['annual_return']:.9f} | {d['sharpe']:.9f} | {100*d['cvar95']:.9f} | {a['max_daily_return_delta']:.3e} | {a['max_weight_delta']:.3e} | {a['fee_scale_ratio']:.6f} |")
    lines+=['','### 原规模重放与报告冻结值的差异','',
        '| 模型 | 年化收益变化/百分点 | 夏普变化 | CVaR变化/百分点 | 最大回撤幅度变化/百分点 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for k,label in LABELS.items():
        d=data['scale_comparison'][k]['frozen_metric_delta']
        lines.append(f"| {label} | {d['annual_return']*100:.9f} | {d['sharpe']:.9f} | {d['cvar95']*100:.9f} | {d['maximum_drawdown']*100:.9f} |")
    lines+=['','HMM配置偏好与原142次决策逐项相等，原源码及数据未变。浮点求解和连续持仓递推仍可能产生微小数值路径差异；本轮不宣称历史账本逐字节一致，主要资金规模比较使用同引擎100万元回放。此前v1/v2严格历史指标一致性检查停止，失败记录保留，未改变CVaR、换手或账本的复核条件。',
        '', '## 解读与验收','',
        '当前模型按权重配置，费用按成交额比例计算，采用连续数量研究口径。资金放大首先改变持仓数量、盈利金额和费用金额；比例风险预算本身不随金额放大。百分比指标的具体变化以上表实际回测为准。',
        '', '这一实验没有新增市场冲击、成交参与率、整手交易或大额订单排队模型。因此，资金规模敏感性结果不能直接证明一亿元实盘具有相同成交表现。',
        '', f'完成制品哈希核验：{verified}项。三个一亿元账本均逐笔复算资金、合同现金流、持仓与收益，并核验日期、风险预算、换手及国债配置条件。原报告模型与PDF保持。',
        '', '逐日账本、决策及全精度指标：`'+str(source.resolve())+'`。']
    target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.source,a.output)
