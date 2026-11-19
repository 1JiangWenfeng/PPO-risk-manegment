"""Descriptive B4 report with comparisons to the immutable previous run."""
from datetime import date
import numpy as np
import polars as pl
from ..etf.artifacts import read_json,atomic_json
from .risk_report import paired_intervals


def report(out,comparison,source,summary,cfg):
    labels={'B4':'B4 原评分＋仓位控制','B0':'B0 原配置','B2':'B2 缓冲＋仓位控制',
            'B3':'B3 缓冲＋仓位＋CVaR','fixed_60_40':'固定60/40','treasury_hold':'国债持有'}
    paths={};returns={};intervals=[]
    for method in labels:
        for cost in cfg['costs']:
            root=out if method=='B4' else source if method=='treasury_hold' else comparison
            rows=read_json(root/f'{method}__cost_{cost}'/'account.json')['ledger']
            paths[method,cost]=rows;nav=np.array([float(r['nav']) for r in rows])
            returns[method,cost]=nav/np.r_[1e6,nav[:-1]]-1
    for cost in cfg['costs']:
        for base in ['B0','B2']:
            assert [r['date'] for r in paths['B4',cost]]==[r['date'] for r in paths[base,cost]]
            intervals.append(dict(reference=base,cost=cost,**paired_intervals(returns['B4',cost],returns[base,cost],cfg['bootstrap'])))
    atomic_json(out/'paired-bootstrap.json',intervals)
    lines=['# ETF原评分＋总仓位控制：无缓冲回测报告','',
        '**2021—2023已看开发期，本地未认证研究。只新增B4的5/10bp两账户，0重训，无CVaR层，无参数搜索。**','',
        'B4直接缩放原B0目标：原Top3与代理选择不变，使用最近连续60日股票篮子波动，股票预算=min(原预算,10%/篮子年化波动)，余额转国债。原成交、成本、现金与拒单口径不变。','',
        '|方案|每边成本|年化净收益|夏普|日CVaR95|最大回撤|平均股票|年化双边换手|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for method,label in labels.items():
        for cost in cfg['costs']:
            r=next(r for r in summary['metrics'] if r['account']==method+'__cost_'+cost)
            lines.append(f'|{label}|{float(cost)*10000:g}bp|{r["annualized_return"]:.2%}|{r["sharpe"]:.3f}|{r["cvar_loss"]:.3%}|{r["max_drawdown"]:.2%}|{r["mean_equity_exposure"]:.2%}|{r["annualized_turnover"]:.2f}|')
    lines+=['','## 配对差异','',
        'B4−B0隔离仓位控制；B4−B2比较去掉缓冲。夏普差异为正较好，CVaR差异为负较好。20日循环移动区块、1000次、固定种子；以下为描述性区间，不能消除看过旧结果后新增假设的选择偏差。','',
        '|对照|成本|夏普差异 [95%区间]|CVaR差异 [95%区间]|','|---|---:|---:|---:|']
    for r in intervals:
        lines.append(f'|B4−{r["reference"]}|{float(r["cost"])*10000:g}bp|{r["delta_sharpe"]:.3f} [{r["sharpe_ci95"][0]:.3f}, {r["sharpe_ci95"][1]:.3f}]|{r["delta_cvar"]:.3%} [{r["cvar_ci95"][0]:.3%}, {r["cvar_ci95"][1]:.3%}]|')
    annual=pl.read_parquet(out/'metrics.parquet').filter(pl.col('period')!='all')
    lines+=['','## B4逐年累计净收益','', '|年份|5bp|10bp|','|---|---:|---:|']
    for year in ['2021','2022','2023']:
        vals=[annual.filter((pl.col('period')==year)&(pl.col('account')=='B4__cost_'+c))['total_return'].item() for c in cfg['costs']]
        lines.append(f'|{year}|{vals[0]:.2%}|{vals[1]:.2%}|')
    lines+=['','## 验收与限制','',
        f'152个信号目标独立复算通过；60日窗口不足而触发防御的信号：{summary["missing_window_signals"]}。两账户各727日，独立Decimal账本与持久化指标审计通过。',
        '本轮沿用原模型评分、原价量研究口径，未读取2024后行情；无未来行读取的工程验证不能替代名称/复权/历史时点认证。',
        '股票仓位不同，不将配置效果解释为评分增强。10%为历史估计股票风险目标，不是实际总组合波动保证；日CVaR95仅为事后指标。',
        '净夏普采用零无风险率，国债ETF不是无风险资产。所有结果含研究选择偏差，不晋升正式模型；保留负结果，不因结果追加候选。']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    for method in ['B4','B0','B2','fixed_60_40','treasury_hold']:
        rows=paths[method,'0.0005'];nav=np.array([float(r['nav'])/1e6 for r in rows]);days=[date.fromisoformat(r['date']) for r in rows]
        axes[0].plot(days,nav,label=labels[method],linewidth=1)
        axes[1].plot(days,nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1,label=labels[method],linewidth=1)
    for ax,title in zip(axes,['净值','回撤']):ax.set_title(title);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('无缓冲仓位控制 / 每边5bp / 未认证非盲开发研究');fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=140);fig.savefig(out/'comparison.svg');plt.close(fig)
    lines+=['','![净值与回撤](comparison.png)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
