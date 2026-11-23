"""实验二及两个已保留5bp研究对照的完整指标。"""
import json
import math

import numpy as np
import pandas as pd

from cvar_portfolio.q5_four_bucket.data import REPO, read, write, require
from cvar_portfolio.q5_multiasset.evaluation import summarize_returns


def report(folder,cfg):
    audit=read(folder/'audit.json')
    require(audit['passed'] and all(v['passed'] and v['days']==666 for v in audit['accounts'].values()),'complete independent audit')
    accounts,series={},{}
    actual_signal_dates=set()
    initial=read(folder/'initial_orders.json')
    actual_signal_dates.add(initial['C1']['signal_date'])
    for arm in cfg['arms']:
        returns,dates,navs,weights,fees,turnover=[],[],[],[],[],[]
        current,frozen,executed,signals,unfilled,rejected=0,0,0,0,0,0
        with (folder/f'{arm}.jsonl').open(encoding='utf-8') as stream:
            for value in stream:
                row=json.loads(value);l=row['ledger'];d=row['diagnostics']
                returns.append(l['daily_return']);dates.append(row['date']);navs.append(l['nav'])
                weights.append(d['category_weights']);fees.append(l['fees'])
                turnover.append(.5*math.fsum(f['notional'] for f in row['fills'])/l['previous_nav'])
                current+=d['current_excess']>cfg['risk_tolerance']
                frozen+=d['frozen_excess']>cfg['risk_tolerance']
                if l['order_id'] is not None:
                    signals+=1;executed+=d['frozen_excess']>cfg['risk_tolerance']
                if row['new_order']:
                    actual_signal_dates.add(row['new_order']['signal_date'])
                unfilled+=sum(f['unfilled_delta']!=0 for f in row['orders'])
                rejected+=sum(f['filled_delta']==0 for f in row['orders'])
        require(len(returns)==666 and signals==142,'complete history and execution count')
        stats=summarize_returns(np.asarray(returns))
        frame=pd.DataFrame(dict(date=dates,returns=returns,nav=navs))
        frame['month']=frame.date//100
        monthly=frame.groupby('month').returns.apply(lambda r:float(np.expm1(np.log1p(r).sum())))
        stats.update(calmar=stats['annualized_return']/abs(stats['max_drawdown']),
                     monthly_win_rate=float((monthly>0).mean()),positive_months=int((monthly>0).sum()),months=len(monthly),
                     fees=math.fsum(fees),annualized_half_gross_turnover=math.fsum(turnover)*252/666,
                     final_nav=navs[-1],average_category_weights=np.mean(weights,axis=0).tolist(),
                     current_exceedance_days=int(current),frozen_exceedance_days=int(frozen),
                     execution_exceedance_count=int(executed),executions=signals,
                     unfilled_requests=unfilled,rejected_requests=rejected,
                     yearly_returns={str(y):float(np.expm1(np.log1p(part.returns).sum())) for y,part in frame.groupby(frame.date//10000)})
        accounts[arm]=stats;series[arm]=frame
    gate_count,binding,active_binding=0,0,0
    budgets,base_risks,gold_shift=[],[],[]
    with (folder/'gate.jsonl').open(encoding='utf-8') as stream:
        for value in stream:
            row=json.loads(value);c1=row['targets']['C1'];gate_count+=1
            binding+=c1['binding'];active_binding+=c1['binding'] and row['snapshot']['date'] in actual_signal_dates
            budgets.append(c1['budget']);base_risks.append(c1['base_cvar'])
            gold_shift.append(c1['base'][2]-c1['weights'][2])
    reference=read(REPO/'docs/experiment-results/q5-5bp-511010-reference-v1.json')
    output=dict(accounts=accounts,C1_minus_N0={k:accounts['C1'][k]-accounts['N0'][k] for k in
                ('annualized_return','annualized_volatility','sharpe','realized_cvar95','max_drawdown')},
                gate=dict(potential_signals=gate_count,binding_potential_signals=binding,
                          actual_signals=len(actual_signal_dates),binding_actual_signals=active_binding,
                          budget_min=min(budgets),budget_max=max(budgets),
                          mean_gold_to_bond_shift=float(np.mean(gold_shift))),
                references=reference['accounts'],
                limitations=['historical nonblind','uncertified research units','no alpha retraining or model promotion',
                             'fixed HMM stock share, fixed Q5 basket; CVaR only adjusts defensive mix',
                             'four-bucket execution differs from original stock-priority execution and omits its turnover cap'])
    write(folder/'metrics.json',output)
    mapping={'total_return':'cumulative_return','annualized_return':'cagr','annualized_volatility':'volatility',
             'sharpe':'sharpe','realized_cvar95':'cvar95','max_drawdown':'max_drawdown','worst_day_return':'worst_day',
             'calmar':'calmar','monthly_win_rate':'monthly_win_rate','fees':'fees_rmb',
             'annualized_half_gross_turnover':'annualized_half_gross_turnover','final_nav':'final_nav'}
    rows=[]
    for key,old_key in mapping.items():
        rows.append(dict(metric=key,full_q5_5bp=reference['accounts']['full_q5'][old_key],
            original_hmm_cvar_5bp_511010=reference['accounts']['hmm_conditional_cvar'][old_key],
            experiment2_N0=accounts['N0'][key],experiment2_C1=accounts['C1'][key]))
    pd.DataFrame(rows).to_csv(folder/'comparison.csv',index=False,encoding='utf-8-sig')
    labels={'total_return':'累计净收益','annualized_return':'年化净收益','annualized_volatility':'年化波动',
            'sharpe':'夏普','realized_cvar95':'实现日CVaR95','max_drawdown':'最大回撤','worst_day_return':'最差单日',
            'calmar':'Calmar','monthly_win_rate':'月胜率','fees':'总费用（元）',
            'annualized_half_gross_turnover':'年化半双边换手','final_nav':'期末净值（元）'}
    percent={'total_return','annualized_return','annualized_volatility','realized_cvar95','max_drawdown','worst_day_return','monthly_win_rate'}
    lines=['# 实验二：HMM固定股票目标的四类配置回测','',
           '2026-11-23；历史非盲、数据未认证、不晋升。原模型冻结，无新增alpha训练。', '',
           '## 已冻结协议','',
           '用户确认固定Q5内部比例、HMM固定股票目标，CVaR只调整国债/黄金/现金；沿用原动态股债参照预算。'
           '评价区间2024-01-02至2026-09-30，666日，初始100万元。股票篮子、511010.SH、518880.SH和现金四类，每边5bp。',
           '', 'N0采用HMM股票目标e，余下1−e按债金最近60日样本逆波动分配。C1优先最少现金，再最小化相对N0的类别权重平方偏差；'
           'CVaR95预算取同日e×Q5＋(1−e)×511010的252日原条件情景风险。股票权重严格保持e，不再优化个股桶，也不把HMM改成股票上限。',
           '', '参照股债组合自身可行，因此最少现金必为0；C1只需沿债金权重线求最近可行边界。'
           'CVaR凸次水平集包含黄金0点，采用60次可行侧二分；这是明确固定股票与现金优先条件下的精确规约，不是股票选股alpha优化。',
           '', '## 全期扣费指标','', '|指标|满仓Q5 5bp|原HMM-CVaR 5bp＋511010|实验二N0|实验二C1|','|---|---:|---:|---:|---:|']
    for row in rows:
        key=row['metric'];scale=100 if key in percent else 1;suffix='%' if key in percent else ''
        values=[row[c] for c in ('full_q5_5bp','original_hmm_cvar_5bp_511010','experiment2_N0','experiment2_C1')]
        lines.append('|'+labels[key]+'|'+'|'.join(f'{v*scale:.6f}{suffix}' for v in values)+'|')
    lines+=['','夏普使用日净收益算术均值/样本标准差×√252，无风险率0；年化收益为几何复利。', '',
            '## 实验二平均实际仓位','', '|账户|股票|国债|黄金|现金|','|---|---:|---:|---:|---:|']
    for arm in cfg['arms']:
        lines.append('|'+arm+'|'+'|'.join(f'{v:.6%}' for v in accounts[arm]['average_category_weights'])+'|')
    lines+=['','## 分年净收益','', '|年度|N0|C1|','|---|---:|---:|']
    for year in accounts['N0']['yearly_returns']:
        lines.append(f'|{year}{"年1—9月" if year=="2026" else "年"}|{accounts["N0"]["yearly_returns"][year]:.6%}|{accounts["C1"]["yearly_returns"][year]:.6%}|')
    lines+=['','2026为部分年度，未年化。','', '## 可解性、风险与执行','',
            f'全667个潜在信号日（含首笔交易前2023-12-29）共1334目标可行性检查通过；实际142个信号。'
            f'CVaR在{binding}/667个潜在日、{active_binding}/142个实际信号上改变债金分配。预算范围{min(budgets):.6%}—{max(budgets):.6%}。',
            '', '|账户|当前情景超限日/666|冻结情景超限日/666|调仓成交后超限/142|完全拒单请求|',
            '|---|---:|---:|---:|---:|']
    for arm in cfg['arms']:
        a=accounts[arm]
        lines.append(f'|{arm}|{a["current_exceedance_days"]}|{a["frozen_exceedance_days"]}|{a["execution_exceedance_count"]}|{a["rejected_requests"]}|')
    lines+=['','目标可行不保证成交后或持有期间风险不超限。个股禁买卖在执行层处理，所有未成交和实际旧仓保留。', '',
            '本轮沿用四类配置工程的1e−8归一化研究单位、先卖后买、全部买单同比资金缩单；缺行情只用过去最后有效价格估值，缺失交易报价禁止成交。'
            '股票交易代理按原close/high/low/volume/amt/pct_chg规则重建，ETF采用绑定本地状态代理。'
            '相对原HMM桶式策略，新增黄金、固定股票篮子以及四类执行（替换原股票优先资金分配、不继承其50%换手上限）均为方法差异；'
            '故与两个旧对照的差异不能单独归因CVaR，实验二N0/C1才是本轮同协议风险层配对。', '',
            '## 因果时点与独立核验','',
            '原评价日期前一日起重建EMA15/Q5，142次股票篮子与已保存实验精确匹配。'
            '不使用新版风险mask股票篮子；保留原缺失股票情景同Q5同行均值/全缺0代理。'
            '首笔信号为2023-12-29，2024-01-02收盘执行，之后按原周历，信息不越过信号日。'
            '动态预算在142实际信号上与已保存5bp＋511010实验逐项核对，最大允许数值差1e−10。',
            '', '生成、审计、报告均在独立进程运行；审计不调用配置器或execute_order，重建条件概率、场景、固定股票/预算与边界最优性、冻结请求、实际成交、逐股数量现金及风险。'
            '来源与代码/配置/环境在阶段前后核验；原包、旧运行与固定对照指标均保持。', '',
            'ETF价格仍为归一化研究单位，未认证真实复权、分红、整手及真实执行；HMM与CVaR不能保证未来不超限。'
            '已查看历史不作盲测、选参或正式模型晋升。','', '![净值与回撤](nav-drawdown.png)']
    with (folder/'report.md').open('x',encoding='utf-8') as stream:
        stream.write('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for arm,frame in series.items():
        values=frame.nav.to_numpy()/cfg['initial_cash'];dates=pd.to_datetime(frame.date.astype(str),format='%Y%m%d')
        axes[0].plot(dates,values,label=arm)
        axes[1].plot(dates,values/np.maximum.accumulate(np.r_[1.,values])[1:]-1,label=arm)
    axes[0].set_ylabel('Net asset value / initial');axes[1].set_ylabel('Drawdown')
    for ax in axes:
        ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(folder/'nav-drawdown.png',dpi=150);plt.close(fig)
    return dict(published=True,days=666,accounts=['N0','C1'])
