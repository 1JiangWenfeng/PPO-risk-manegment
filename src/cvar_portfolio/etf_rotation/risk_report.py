"""Paired descriptive uncertainty and plots; never selects a winning variant."""
from datetime import date
import json
import numpy as np
import polars as pl
from ..etf.artifacts import atomic_json
from .risk_overlay import tail_loss

LABELS={'B0':'B0 原评分配置','B1':'B1 行业缓冲','B2':'B2 波动仓位','B3':'B3 CVaR层',
        'fixed_60_40':'固定60/40','treasury_hold':'国债持有','all_industries':'行业等权','rotation':'规则A'}


def paired_intervals(a,b,settings):
    """Circular moving blocks with shared indices, preserving paired observations."""
    a,b=np.asarray(a),np.asarray(b);n=len(a)
    if len(b)!=n or n<2: raise ValueError('paired equal-length returns required')
    rng=np.random.default_rng(settings['seed']); block=settings['block']; values=[]
    def sharpe(x):
        sd=np.std(x,ddof=1)
        return float(np.mean(x)/sd*np.sqrt(252)) if sd>0 else np.nan
    for _ in range(settings['replicates']):
        starts=rng.integers(0,n,size=int(np.ceil(n/block)))
        idx=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        x,y=a[idx],b[idx]
        values.append([sharpe(x)-sharpe(y),tail_loss(-x)-tail_loss(-y)])
    values=np.array(values)
    return dict(delta_sharpe=sharpe(a)-sharpe(b),delta_cvar=tail_loss(-a)-tail_loss(-b),
        sharpe_ci95=np.nanquantile(values[:,0],[.025,.975]).tolist(),
        cvar_ci95=np.quantile(values[:,1],[.025,.975]).tolist(),
        finite_sharpe_replicates=int(np.isfinite(values[:,0]).sum()))


def report(out,source,summary,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    paths={};returns={};comparisons=[]
    for method in LABELS:
        for cost in cfg['costs']:
            root=out if method in cfg['arms'] else source
            account=json.loads((root/f'{method}__cost_{cost}'/'account.json').read_text(encoding='utf-8'))
            rows=account['ledger'];nav=np.array([float(r['nav']) for r in rows])
            paths[method,cost]=rows
            returns[method,cost]=nav/np.r_[1e6,nav[:-1]]-1
    for cost in cfg['costs']:
        for a,b in [('B1','B0'),('B2','B1'),('B3','B2')]:
            comparisons.append(dict(new=a,reference=b,cost=cost,**paired_intervals(returns[a,cost],returns[b,cost],cfg['bootstrap'])))
    atomic_json(out/'paired-bootstrap.json',comparisons)
    lines=['# ETF固定评分风险分层回测报告','',
        '**2021—2023已看开发期、本地未认证研究；模型不重训、不搜索参数、不读取2024后价格、不晋升。**','',
        'B0原评分；B1行业持仓留到第5名；B2股票篮子10%年化波动目标；B3训练期校准预算的CVaR约束。各组以自己实际持仓推进，同一成交与费用规则。',
        'B0两档净值均与旧LightGBM逐日字符串完全一致；新账户全部完成独立Decimal账本和保存指标审计，动态目标的前缀实际状态与最终账户核对通过。','',
        '|策略|每边费用|年化净收益|夏普|日CVaR95|最大回撤|平均股票|平均现金|年化双边换手|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['metrics']:
        arm,cost=r['account'].split('__cost_')
        lines.append(f'|{LABELS[arm]}|{float(cost)*10000:g}bp|{r["annualized_return"]:.2%}|{r["sharpe"]:.3f}|{r["cvar_loss"]:.3%}|{r["max_drawdown"]:.2%}|{r["mean_equity_exposure"]:.2%}|{r["mean_cash_exposure"]:.2%}|{r["annualized_turnover"]:.2f}|')
    lines+=['','## 相邻阶段差异与不确定性','',
            '净夏普差异为正较好；CVaR差异为负较好。20日循环移动区块、1000次、配对重采样；非盲开发结果的描述性区间，不能抹除历史研究选择偏差。','',
            '|对照|费用|夏普差异 [95%区间]|CVaR差异 [95%区间]|','|---|---:|---:|---:|']
    for r in comparisons:
        lines.append(f'|{r["new"]}−{r["reference"]}|{float(r["cost"])*10000:g}bp|{r["delta_sharpe"]:.3f} [{r["sharpe_ci95"][0]:.3f}, {r["sharpe_ci95"][1]:.3f}]|{r["delta_cvar"]:.3%} [{r["cvar_ci95"][0]:.3%}, {r["cvar_ci95"][1]:.3%}]|')
    lines+=['','## 年度与风险层','', '年度预算（日损失比例）只由各年首次信号之前的训练窗口计算：'+str(summary['budgets']),
            '', '目标风险与执行后权重在同一历史场景上的风险审计：', '```json',json.dumps(summary['risks'],ensure_ascii=False,indent=2),'```','',
            '目标约束不等于成交后或未来实现收益约束。拒单、价格变化和旧持仓偏离都可能导致实际风险超限；不会静默放宽预算。训练参考是动态可用行业60%＋固定国债40%的情景序列，不是可执行基准。','',
            '|策略（5bp）|2021累计净收益|2022累计净收益|2023累计净收益|','|---|---:|---:|---:|']
    full=pl.read_parquet(out/'metrics.parquet')
    for arm in cfg['arms']:
        yr=full.filter((pl.col('account')==arm+'__cost_0.0005')&(pl.col('period')!='all')).sort('period')
        lines.append('|'+LABELS[arm]+'|'+'|'.join(f'{x:.2%}' for x in yr['total_return'])+'|')
    for kind in ['nav','drawdown','exposure']:
        fig,axes=plt.subplots(1,2,figsize=(14,5))
        for ax,cost in zip(axes,cfg['costs']):
            for arm in ['B0','B1','B2','B3','fixed_60_40','treasury_hold']:
                rows=paths[arm,cost]; nav=np.array([float(r['nav'])/1e6 for r in rows])
                values=nav if kind=='nav' else nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1 if kind=='drawdown' else [float(r['actual_equity']) for r in rows]
                ax.plot([date.fromisoformat(r['date']) for r in rows],values,label=LABELS[arm],linewidth=1)
            ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_title(f'每边{float(cost)*10000:g}bp')
        fig.suptitle('ETF风险分层 / '+kind+' / 未认证非盲开发研究');fig.tight_layout()
        fig.savefig(out/f'{kind}.png',dpi=140);fig.savefig(out/f'{kind}.svg');plt.close(fig)
        lines+=['',f'![{kind}]({kind}.png)']
    lines+=['','## 解释边界','',
        '各组股票暴露不同，风险改善不能直接解释为选行业能力提高；固定60/40也不是事后等风险配比。夏普采用零无风险率，国债ETF不等于无风险资产。',
        '数据名称分类、复权与可得时点未认证；原始供应商历史修订、幸存者偏差仍可能存在。CVaR预算采用至少180/252共同完整历史日，缺失不填零，有限尾部样本可能不稳定。',
        '10%波动目标、排名5留仓、L1投影及0.1换手惩罚均为预登记先验；没有根据本轮结果改阈值。没有PPO或新增模型训练。',
        '配置与实现哈希见manifest.json；逐信号状态/目标/风险场景、实际账户、审计和年度指标均保留。原实验和失败记录不覆盖。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
