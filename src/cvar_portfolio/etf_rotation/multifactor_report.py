"""Descriptive, nonblind results of a fixed multifactor matrix."""
from datetime import date
import json
import numpy as np

LABELS={'factor_equal':'多因子等权','ridge':'Ridge','lightgbm':'LightGBM','rotation':'规则A',
        'all_industries':'行业等权','treasury_hold':'国债持有'}

def report(out,source,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    lines=['# ETF行业轮动多因子首轮结果','',
        '**本地未认证研究，2021—2023非盲开发评价；未读取2024后价格，无调参和晋升。**','',
        '仅改行业排序，其他资格、正动量过滤、组合预算和执行规则同A；CVaR为事后评价。',
        '两学习模型每年一次扩展窗口训练，标签出场严格早于年初拟合信号；模型当年冻结。等权多因子无需训练。','',
        '|评分/策略|每边成本|年化净收益|夏普|日CVaR95|最大回撤|平均股票|平均现金|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['metrics']:
        method,cost=r['account'].split('__cost_');s='未定义' if r['sharpe'] is None else f'{r["sharpe"]:.3f}'
        lines.append(f'|{LABELS[method]}|{float(cost)*10000:g}bp|{r["annualized_return"]:.2%}|{s}|{r["cvar_loss"]:.3%}|{r["max_drawdown"]:.2%}|{r["mean_equity_exposure"]:.2%}|{r["mean_cash_exposure"]:.2%}|')
    for kind in ['nav','drawdown','exposure']:
        fig,axes=plt.subplots(1,2,figsize=(13,4.8))
        for ax,cost in zip(axes,['0.0005','0.001']):
            for method,label in LABELS.items():
                root=source if method in ['rotation','all_industries','treasury_hold'] else out
                data=json.loads((root/f'{method}__cost_{cost}'/'account.json').read_text(encoding='utf-8'))
                ds=[date.fromisoformat(r['date']) for r in data['ledger']]
                nav=np.array([float(r['nav'])/1e6 for r in data['ledger']])
                values=nav if kind=='nav' else nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1 if kind=='drawdown' else [float(r['actual_equity']) for r in data['ledger']]
                ax.plot(ds,values,label=label,linewidth=1)
            ax.set_title(f'每边{float(cost)*10000:g}bp');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(f'多因子固定实验 / {kind} / 本地未认证研究 2021—2023');fig.tight_layout()
        fig.savefig(out/f'{kind}.png',dpi=140);fig.savefig(out/f'{kind}.svg');plt.close(fig)
        lines+=['',f'![{kind}]({kind}.png)']
    lines+=['','平均周截面Rank IC：']
    lines += [f'- {LABELS[r["method"]]}：{r["mean_rank_ic"]:.4f}（{r["dates"]}个有效日期）' for r in summary['rank_ic']]
    lines+=['','Rank IC衡量全部共同候选的排序；不等于Top3账户收益。比较包含实际股票/国债/现金暴露差异，未作显著性检验。',
            '全部新账户已通过独立账本及保存指标审计；逐年指标见comparison.csv，训练边界见fits.json，原始前向分数与标签见forward-predictions.parquet。',
            '历史名称、复权算法和可得时点未认证；代码因果测试不等于供应商无修订。后续研究不得将本轮开发结果称为盲测。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
