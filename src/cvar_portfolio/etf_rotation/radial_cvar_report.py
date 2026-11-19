"""Descriptive B6/B4 comparison; no parameter or model selection."""
from datetime import date
import numpy as np
import polars as pl
from ..etf.artifacts import read_json, atomic_json
from .risk_report import paired_intervals


def report(out,base,b5,comparison,source,summary,cfg):
    labels = {'B6':'B6 等比例降仓CVaR','B5':'B5 自由权重CVaR','B4':'B4 无缓冲＋仓位',
              'B0':'B0 原评分','B3':'B3 缓冲＋仓位＋CVaR',
              'fixed_60_40':'固定60/40','treasury_hold':'国债持有'}
    paths, returns, intervals = {}, {}, []
    for method in labels:
        for cost in cfg['costs']:
            root = out if method=='B6' else b5 if method=='B5' else base if method=='B4' else source if method=='treasury_hold' else comparison
            rows = read_json(root/f'{method}__cost_{cost}'/'account.json')['ledger']
            paths[method,cost] = rows
            nav = np.array([float(r['nav']) for r in rows])
            returns[method,cost] = nav/np.r_[1e6,nav[:-1]]-1
    for cost in cfg['costs']:
        for ref in ['B4','B5']:
            assert [r['date'] for r in paths['B6',cost]] == [r['date'] for r in paths[ref,cost]]
            intervals.append(dict(reference=ref,cost=cost,**paired_intervals(returns['B6',cost],returns[ref,cost],cfg['bootstrap'])))
    atomic_json(out/'paired-bootstrap.json',intervals)
    lines = ['# ETF等比例降仓CVaR回测报告（B6）','','日期：2026-11-20。', '',
        '**2021—2023已看开发期，本地未认证研究。新增两个账户、0重训、0搜索，不晋升模型。**','',
        '原LightGBM评分与B4总仓位目标保持，加入252日历史场景CVaR95约束，年度预算直接沿用先前训练期结果。可行目标原样保留；其余求最大可行股票缩放系数s，所有股票同步乘s，减仓全部配置国债。无主动现金配置、排名留仓或换手惩罚；若不可卖持仓使等比例目标不可行，则停止。','',
        '|方案|每边成本|年化净收益|夏普|日CVaR95|最大回撤|平均股票|年化双边换手|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method,label in labels.items():
        for cost in cfg['costs']:
            r = next(r for r in summary['metrics'] if r['account']==method+'__cost_'+cost)
            lines.append(f'|{label}|{float(cost)*10000:g}bp|{r["annualized_return"]:.2%}|{r["sharpe"]:.3f}|{r["cvar_loss"]:.3%}|{r["max_drawdown"]:.2%}|{r["mean_equity_exposure"]:.2%}|{r["annualized_turnover"]:.2f}|')
    lines += ['','## B6的配对差异','',
        '同日20日循环区块Bootstrap、1000次、种子20261119。夏普差异为正较好，CVaR差异为负较好；CVaR差异百分数表示百分点。区间为开发样本的描述性不确定性，不能消除自适应研究选择偏差。','',
        '|对照|每边成本|夏普差异 [95%区间]|CVaR差异 [95%区间]|','|---|---:|---:|---:|']
    for r in intervals:
        lines.append(f'|B6−{r["reference"]}|{float(r["cost"])*10000:g}bp|{r["delta_sharpe"]:.3f} [{r["sharpe_ci95"][0]:.3f}, {r["sharpe_ci95"][1]:.3f}]|{r["delta_cvar"]:.3%} [{r["cvar_ci95"][0]:.3%}, {r["cvar_ci95"][1]:.3%}]|')
    lines += ['','## 目标与成交后风险复核','',
        '成交后风险为实际成交权重在该次信号历史场景中的CVaR，不是未来实现损失。表中阈值容差1e−6。', '',
        '|成本|原样目标|投影目标|目标超限|成交后超限|最大成交后超限|','|---|---:|---:|---:|---:|---:|']
    for cost in cfg['costs']:
        name = 'B6__cost_'+cost; a=summary['audits'][name]; r=summary['risks'][name]
        lines.append(f'|{float(cost)*10000:g}bp|{a["identity_targets"]}|{a["projected_targets"]}|{r["target_violations"]}/{r["signals"]}|{r["actual_violations"]}/{r["signals"]}|{r["max_actual_excess"]*10000:.3f}bp|')
    annual = pl.read_parquet(out/'metrics.parquet')
    lines += ['','## B6逐年累计净收益','', '|年份|5bp|10bp|','|---|---:|---:|']
    for year in ['2021','2022','2023']:
        vals=[annual.filter((pl.col('period')==year)&(pl.col('account')=='B6__cost_'+c))['total_return'].item() for c in cfg['costs']]
        lines.append(f'|{year}|{vals[0]:.2%}|{vals[1]:.2%}|')
    lines += ['','## 审计与边界','',
        '两个账户均完成727日完整持久化指标/Decimal账本独立审计；真实历史持仓前缀与最终账户核对通过，风险场景日期不晚于信号日。',
        '实际成交仍可能受冻结数量、次日价格、费用与拒单影响；目标满足约束不代表实际成交后或未来收益满足预算。',
        'B6保持B4股票相对权重、只缩小总仓位；股票目标风险贡献按比例缩放，但不保证未来股债总组合波动上限。国债并非无风险，求解不假定风险随股票仓位单调。',
        '夏普以零无风险率计算。国债ETF存在风险，不是现金或无风险利率。仓位与持仓路径不同，不能把配置改善解释为评分alpha增强。',
        '历史名称、复权与可得时点等口径未认证；未新增读取原始行情或2024后价格，不宣称独立盲测或正式最优。']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    fig, axes=plt.subplots(1,2,figsize=(13,4.8))
    for method in ['B6','B5','B4','fixed_60_40','treasury_hold']:
        rows=paths[method,'0.0005']; nav=np.array([float(r['nav'])/1e6 for r in rows])
        days=[date.fromisoformat(r['date']) for r in rows]
        axes[0].plot(days,nav,label=labels[method],linewidth=1)
        axes[1].plot(days,nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1,label=labels[method],linewidth=1)
    for ax,title in zip(axes,['净值','回撤']):
        ax.set_title(title); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('等比例降仓CVaR / 每边5bp / 未认证非盲开发研究'); fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=140); fig.savefig(out/'comparison.svg'); plt.close(fig)
    lines += ['','![净值与回撤](comparison.png)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
