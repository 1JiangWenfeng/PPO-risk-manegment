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
    from pathlib import Path
    targets=[]
    with (folder/'targets.jsonl').open(encoding='utf-8') as stream:
        targets=list(map(json.loads,stream))
    counts={}
    for arm in cfg['arms']:
        values=[r['targets'][arm] for r in targets]
        counts[arm]=dict(signals=len(values),lower_solved=sum(t['lower']['solver_status']=='Solved' for t in values),
            lower_almost_solved=sum(t['lower']['solver_status']=='AlmostSolved' for t in values),
            initial_references=sum(t['lower']['initial'] for t in values),fallbacks=sum(t['lower']['fallback']!='none' for t in values),
            lower_target_exceedances=sum(t['lower']['target_cvar']>t['lower']['budget']+cfg['risk_tolerance'] for t in values),
            upper_target_exceedances=sum(t['upper']['cvar']>t['upper']['budget']+cfg['risk_tolerance'] for t in values),
            upper_binding=sum(t['upper']['binding'] for t in values),numerical_endpoints=sum(t['upper']['numerical_endpoint'] for t in values))
    reference=read(REPO/'docs/experiment-results/q5-5bp-511010-reference-v1.json')
    previous=read(REPO/'docs/experiment-results/q5-hmm-four-experiment2-v2.json')
    mapping={'total_return':'cumulative_return','annualized_return':'cagr','annualized_volatility':'volatility','sharpe':'sharpe',
             'realized_cvar95':'cvar95','max_drawdown':'max_drawdown','worst_day_return':'worst_day','calmar':'calmar',
             'monthly_win_rate':'monthly_win_rate','fees':'fees_rmb','annualized_half_gross_turnover':'annualized_half_gross_turnover','final_nav':'final_nav'}
    rows=[]
    for key,oldkey in mapping.items():
        rows.append(dict(metric=key,full_q5_5bp=reference['accounts']['full_q5'][oldkey],
            original_hmm_cvar=reference['accounts']['hmm_conditional_cvar'][oldkey],
            fixed_N0=previous['accounts']['N0'][key],fixed_C1=previous['accounts']['C1'][key],N0=accounts['N0'][key],C1=accounts['C1'][key]))
    output=dict(accounts=accounts,targets=counts,references=reference['accounts'],previous_fixed_basket=previous['accounts'],
        C1_minus_N0={k:accounts['C1'][k]-accounts['N0'][k] for k in mapping},
        limitations=['historical nonblind; uncertified research units; no alpha retraining or promotion',
         'both accounts have original lower stock-bucket CVaR; N0 means no ADDITIONAL defensive-layer CVaR',
         'previous bond and gold aggregate into reference bond for lower turnover; actual execution unchanged',
         'independent constraint verification is not an independent optimizer optimality certificate'])
    write(folder/'metrics.json',output)
    pd.DataFrame(rows).to_csv(folder/'comparison.csv',index=False,encoding='utf-8-sig')
    labels=['累计净收益','年化净收益','年化波动','夏普','实现日CVaR95','最大回撤','最差单日','Calmar','月胜率','总费用（元）','年化半双边换手','期末净值（元）']
    percent={'total_return','annualized_return','annualized_volatility','realized_cvar95','max_drawdown','worst_day_return','monthly_win_rate'}
    lines=['# 原个股桶优化接入股债金配置：N0/C1回测对比','',
      '2026-11-23；2024-01-02至2026-09-30共666日、142周度信号；初始100万元，每边5bp。历史非盲、数据未认证、不晋升。','',
      '## 模型与对照含义','',
      '两账户均恢复原HMM＋CVaR股票桶优化：Q5按原缓冲排名分最多5桶，桶内保持Q5相对权重；旧非Q5持仓独立成桶且不得增持。'
      'HMM固定股票目标等式，原状态单股上限、0.5目标半L1换手及原评分－100×个股权重平方目标保持。'
      '初次建仓沿用原参照，不施加从全现金起步的换手限制；之后141次按各账户实际股票持仓重新求解。', '',
      'N0含股票层CVaR，只有上层债金配置不施加CVaR；C1在相同股票层方法后额外限制股债金整体CVaR。'
      '这比较的是额外债金风险层的边际效果，不是完全无CVaR与有CVaR的消融。两账户实际路径不同，故后续股票桶解也可能不同。', '',
      '原股票优化器只有股票、国债与现金。为接入黄金，上轮实际国债＋黄金在股票层合并为参照国债权重；实际现金单列，保留原50%目标换手约束。'
      '这一约束只对应折叠后的股票层目标，不等同于实际四类成交换手。执行仍是上一轮的固定研究单位、先卖后买、同比资金缩单、禁买卖留执行层，未恢复旧股票优先执行或旧成交换手上限。', '',
      '动态风险预算始终由原始Q5相对权重×HMM股票仓位＋剩余全部511010计算；不以优化后的股票篮子重算放宽预算。'
      '上层固定优化后股票内部比例与HMM总仓位，余下仓位以60日债金逆波动为基础，C1按最少现金、最小类别平方偏离选择最近可行债金组合。'
      '股票层可行的股债端点保证现金0可行；CVaR边界按可行侧二分。原股票层2e−6数值容差保持，极微小端点超额单独记录，不当作放宽金融预算。','',
      '## 扣费指标','', '|指标|满仓Q5 5bp|原HMM-CVaR 5bp＋511010|上轮固定篮子N0|上轮固定篮子C1|本轮N0|本轮C1|','|---|---:|---:|---:|---:|---:|---:|']
    for label,row in zip(labels,rows):
        key=row['metric'];suffix='%' if key in percent else '';scale=100 if suffix else 1
        lines.append('|'+label+'|'+'|'.join(f'{row[k]*scale:.6f}{suffix}' for k in ('full_q5_5bp','original_hmm_cvar','fixed_N0','fixed_C1','N0','C1'))+'|')
    lines+=['','夏普为日净收益均值/样本标准差×√252，无风险率0；年化收益为252日几何复利。实现CVaR为666日日净损失95%分数尾部均值，与每个信号的252日条件情景风险不同。','',
      '## 平均实际仓位与分年收益','', '|账户|股票|国债|黄金|现金|','|---|---:|---:|---:|---:|']
    for arm,a in accounts.items():lines.append('|'+arm+'|'+'|'.join(f'{v:.6%}' for v in a['average_category_weights'])+'|')
    lines+=['','|年度|N0|C1|','|---|---:|---:|']
    for y in accounts['N0']['yearly_returns']:
        lines.append(f'|{y}{"年1—9月" if y=="2026" else "年"}|{accounts["N0"]["yearly_returns"][y]:.6%}|{accounts["C1"]["yearly_returns"][y]:.6%}|')
    lines+=['','2026为部分年度累计收益。','', '## 求解、实际风险与执行','',
      '|账户|股票层Solved|AlmostSolved|初始参照|回退|股票目标超限|上层目标超限|上层调整次数/142|当前超限日/666|冻结超限日/666|成交后超限/142|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,c in counts.items():
        a=accounts[arm];lines.append('|'+arm+'|'+'|'.join(str(v) for v in [c['lower_solved'],c['lower_almost_solved'],c['initial_references'],c['fallbacks'],c['lower_target_exceedances'],c['upper_target_exceedances'],c['upper_binding'],a['current_exceedance_days'],a['frozen_exceedance_days'],a['execution_exceedance_count']])+'|')
    lines+=['',f'数值边界端点记录：{counts}。', '',
      '## 核验与限制','',
      '667潜在日原始Q5/HMM/动态预算数据检查，随后沿两条实际持仓路径预检284个股票目标、284个上层目标；'
      '完成后独立进程重放666日账户，与预检每日账户状态SHA逐项相同。独立审计不调用股票/上层配置器或执行器，'
      '重建桶内比例、旧仓不得增加、单股/股票仓位/目标换手/CVaR、概率、请求、资金缩单、数量现金及成交后风险。'
      '约束核验不代表独立最优性证明；原求解状态及所有失败均保留。', '',
      '原始三模型评分、EMA15、Q5缓冲、252条件情景与缺失股票同行均值代理保持；无新增alpha训练。'
      '信息不越过信号收盘，次交易日收盘执行；缺报价只以过去价格估值且禁交易。'
      'ETF为未认证归一化研究单位，复权、公司行为、真实整手、字段时点及原训练前向证据缺口保持。'
      '样本历史已查看，不用结果调参或晋升；目标可行不保证成交后和持有期风险始终合规。','',
      '![净值与回撤](nav-drawdown.png)']
    with (folder/'report.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for arm,frame in series.items():
        v=frame.nav.to_numpy()/cfg['initial_cash'];dates=pd.to_datetime(frame.date.astype(str),format='%Y%m%d')
        axes[0].plot(dates,v,label=arm);axes[1].plot(dates,v/np.maximum.accumulate(np.r_[1.,v])[1:]-1,label=arm)
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Net value / initial');axes[1].set_ylabel('Drawdown');fig.tight_layout()
    fig.savefig(folder/'nav-drawdown.png',dpi=150);plt.close(fig)
    return dict(published=True,days=666,accounts=cfg['arms'])
