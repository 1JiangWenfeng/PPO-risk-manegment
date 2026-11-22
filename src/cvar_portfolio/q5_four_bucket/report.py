"""Publish paired metrics only after both complete accounts pass independent audit."""
import json
import math

import numpy as np

from cvar_portfolio.q5_multiasset.evaluation import summarize_returns
from .data import read, require, write


def build_report(folder, cfg):
    audit = read(folder/'audit.json')
    require(audit['passed'] and all(audit['accounts'][a]['passed'] and
            audit['accounts'][a]['days']==cfg['days'] for a in cfg['arms']), 'complete paired audit required')
    metrics, series = {},{}
    for arm in cfg['arms']:
        returns,diagnostics,navs,fees,turnover = [],[],[],[],[]
        unfilled,rejected = 0,0
        with (folder/f'{arm}.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                r = json.loads(line)
                returns.append(r['ledger']['daily_return'])
                diagnostics.append(r['diagnostics'])
                navs.append(r['ledger']['nav']/cfg['initial_cash'])
                fees.append(r['ledger']['fees'])
                turnover.append(math.fsum(f['notional'] for f in r['fills'])/r['ledger']['pretrade_nav'])
                unfilled += sum(f['unfilled_delta']!=0 for f in r['orders'])
                rejected += sum(f['filled_delta']==0 for f in r['orders'])
        require(len(returns)==cfg['days'],'report account incomplete')
        returns = np.asarray(returns)
        metrics[arm] = {**summarize_returns(returns),
                       'fees':math.fsum(fees),
                       'actual_traded_turnover':math.fsum(turnover),
                       'average_category_weights':np.mean([d['category_weights'] for d in diagnostics],axis=0).tolist(),
                       'unfilled_requests':unfilled,
                       'rejected_requests':rejected,
                       'current_exceedance_days':sum(d['current_excess']>cfg['risk_tolerance'] for d in diagnostics),
                       'frozen_exceedance_days':sum(d['frozen_excess']>cfg['risk_tolerance'] for d in diagnostics),
                       'stock_cap_exceedance_days':sum(d['stock_cap_excess']>cfg['risk_tolerance'] for d in diagnostics),
                       'single_cap_exceedance_days':sum(d['single_cap_excess']>cfg['risk_tolerance'] for d in diagnostics),
                       'average_target_deviation_l1':float(np.mean([d['target_deviation_l1'] for d in diagnostics]))}
        series[arm] = np.asarray(navs)
    differences = {k:(metrics['C1'][k]-metrics['N0'][k] if metrics['C1'][k] is not None and metrics['N0'][k] is not None else None)
                   for k in ('annualized_return','annualized_volatility','sharpe','realized_cvar95','max_drawdown')}
    output = {'accounts':metrics,'C1_minus_N0':differences,
              'limitations':['historical nonblind','uncertified research data','no promotion or live execution',
                             'radial-family optimum only','exposure changes are not alpha improvement']}
    write(folder/'metrics.json',output)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,1,figsize=(10,7),sharex=True)
    for arm,values in series.items():
        axes[0].plot(values,label=arm)
        peak = np.maximum.accumulate(np.r_[1.,values])[1:]
        axes[1].plot(values/peak-1,label=arm)
    axes[0].set_ylabel('Net asset value / initial')
    axes[1].set_ylabel('Drawdown')
    axes[1].set_xlabel('Evaluation observation')
    for ax in axes:
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(folder/'nav-drawdown.png',dpi=150); plt.close(fig)
    lines = ['# Q5四类配置双账户比较','',
             '历史非盲、数据未认证；不晋升、不实盘。C1仅在固定基础组合的一维径向族内解析最优，不能称一般四维全局最优或端到端训练。',
             '仓位与现金变化会影响风险和收益，不能据此声称alpha增强。实际持仓、未成交及当前/冻结风险独立核验。','',
             '|指标|N0|C1|','|---|---:|---:|']
    for key in ('annualized_return','annualized_volatility','sharpe','realized_cvar95','max_drawdown','fees',
                'actual_traded_turnover','unfilled_requests','current_exceedance_days','frozen_exceedance_days'):
        lines.append(f'|{key}|{metrics["N0"][key]}|{metrics["C1"][key]}|')
    lines += ['', '平均股/债/金/现金仓位：', '',*(f'- {a}: {metrics[a]["average_category_weights"]}' for a in cfg['arms']),
              '', '![净值与回撤](nav-drawdown.png)']
    with (folder/'report.md').open('x',encoding='utf-8') as stream:
        stream.write('\n'.join(lines)+'\n')
    return {'published':True,'days':cfg['days']}
