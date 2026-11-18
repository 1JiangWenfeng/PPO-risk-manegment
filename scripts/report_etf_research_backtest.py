"""Build the Chinese skip-missing sensitivity report from verified outputs."""
from pathlib import Path
import json
import sys
import numpy as np
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.etf.artifacts import sha256,atomic_json


def main():
    run=ROOT/'artifacts/etf-ranking/research-backtest-skip-missing-20261118-v2'
    prior=ROOT/'artifacts/etf-ranking/research-backtest-20261118-v1'
    out=run/'report';out.mkdir(exist_ok=True)
    summary=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    audit=json.loads((run/'audit/verification.json').read_text(encoding='utf-8'))
    assert summary['status']=='completed' and len(summary['completed'])==16 and audit['status']=='passed'
    for manifest,base in ((run/'delivery-manifest.json',run),(run/'audit/manifest.json',run/'audit')):
        for name,digest in json.loads(manifest.read_text(encoding='utf-8'))['files'].items():
            assert sha256(base/name)==digest,name
    for p in prior.glob('*/ledger.parquet'):
        a=pl.read_parquet(p);b=pl.read_parquet(run/p.parent.name/'ledger.parquet').head(a.height).select(a.columns)
        assert a.equals(b)
    assert pl.read_parquet(prior/'candidates.parquet').equals(pl.read_parquet(run/'candidates.parquet'))
    metrics=pl.read_csv(run/'metrics.csv');intervals=pl.read_csv(run/'paired-intervals.csv')
    stale=pl.concat([pl.read_parquet(p).with_columns(pl.lit(p.parent.name).alias('account'))
                    for p in run.glob('*/stale_valuations.parquet') if pl.read_parquet_schema(p)])
    stale.write_parquet(out/'all-stale-valuations.parquet')
    stale.group_by('ts_code','date').len().sort('date').write_csv(out/'stale-code-dates.csv')
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    names={'huber_raw':'Huber原始Q5','huber_buffered':'Huber缓冲Q5','mse_raw':'MSE原始Q5',
           'mse_buffered':'MSE缓冲Q5','lambdarank_raw':'LambdaRank原始Q5',
           'lambdarank_buffered':'LambdaRank缓冲Q5','all_pool':'同池等权','momentum20':'20日动量Q5'}
    shown=('huber_buffered','lambdarank_buffered','all_pool','momentum20')
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    for j,cost in enumerate((5,10)):
        for strategy in shown:
            frame=pl.read_parquet(run/f'{strategy}_{cost}bp'/'ledger.parquet')
            nav=frame['nav'].to_numpy()/1000000
            axes[0,j].plot(frame['date'],nav,label=names[strategy],lw=1.5)
            peak=np.maximum.accumulate(np.r_[1.,nav])[1:]
            axes[1,j].plot(frame['date'],100*(nav/peak-1),lw=1.3)
        axes[0,j].set_title(f'单边成本 {cost}bp');axes[0,j].legend(fontsize=9)
        axes[0,j].set_ylabel('净值（初始资金=1）');axes[1,j].set_ylabel('回撤（%）')
        for ax in axes[:,j]:ax.grid(alpha=.2)
    fig.suptitle('ETF组合：前值暂估敏感性版本｜数据未认证｜2021—2023')
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'nav-drawdown.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    y=np.arange(8)
    for offset,cost in ((-.18,5),(.18,10)):
        values=[metrics.filter((pl.col('period')=='development')&(pl.col('account_id')==f'{s}_{cost}bp')).to_dicts()[0] for s in names]
        axes[0].barh(y+offset,[v['sharpe'] for v in values],height=.34,label=f'{cost}bp')
        axes[1].barh(y+offset,[v['cvar_loss']*100 for v in values],height=.34,label=f'{cost}bp')
    for ax in axes:
        ax.set_yticks(y,list(names.values()));ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.legend()
    axes[0].set_title('年化夏普（越高越好）');axes[1].set_title('日收益损失CVaR95（%，越低越好）')
    fig.suptitle('全开发期净收益指标｜前值暂估敏感性版本');fig.tight_layout()
    fig.savefig(out/'sharpe-cvar.png',dpi=170);plt.close(fig)
    lines=['# ETF组合回测报告：缺失行情跳过版','',
      '> 2026-11-18｜16/16账户完成｜2021-01-04—2023-12-29，共727交易日｜data_certified=false','',
      '用户明确要求“缺失数据较少，跳过这些数据”。本版采用缺行日不交易、已有持仓按最近有效价格暂估的研究敏感性口径，沿用冻结年度模型和候选，完成全部16账户。Huber主模型未能在两个成本档同时改善夏普与CVaR；全部账户全期年化收益和夏普均为负，不晋升模型。','',
      '## 1. 缺行处理与比较边界','',
      '- 跳过缺失ETF当日交易，不删除整个市场日期、不事后剔除27只ETF、不丢弃已有持仓。缺失持仓保持单位数量，估值取截至当日最近已观测有效价格；恢复报价时计入累积价格变化。不使用未来报价补齐。','- 此方法在缺失日给该持仓暂记零价格变化，并将尚未观测的变动集中到报价恢复日，可能改变波动率、CVaR与夏普，偏差大小和方向无法在缺少真实估值时确定。不得称为真实缺失收益已恢复。','- 原始文件及训练输入不改；训练模型、232,764条前向评分及4,362个Q5快照不变，无重训、调参或主模型切换。前版16账户停机前账本与本版对应前缀逐值一致。','- 仅处理缺行。存在但被标记复权异常的行情继续按原规则阻断，不把异常数值当作缺失悄然跳过。实际本轮没有因此停机。','- 仍为close×factor的总回报计算单位账户，并非真实份额/分红/拆分现金账本；原历史名称、代理指数分组、单位、复权算法和时点证据仍未认证。','- t日收盘后固定交易数量、t+1收盘执行；每5交易日调仓；先卖后买，次日资金不足整单拒绝；只对实际成交计费，现金收益0。缓冲候选每日更新并跨年延续，实际持仓单独维护。','- 对前报告终点表述作精确补充：最后一天仍执行此前已生成、到期的订单并估值；不生成新订单、不强制清仓。这是既有执行代码行为，本轮没有改变。最终日买入的合成单位在下一交易日成熟，成熟日期只使用日历元数据，没有读取2024价格。','- 本轮尚无PPO或显式CVaR风险约束层，CVaR是评价指标。不能将当前排序组合与“有风险约束层模型”混称。','',
      '## 2. 全期结果','',
      '夏普采用日净收益、无风险收益0、样本标准差、252日年化；CVaR为日收益损失分布最差5%的均值，使用分数尾部权重，不年化。最大回撤含初始资金基准。','']
    for cost in (5,10):
        lines += [f'### 单边成本{cost}bp','', '| 策略 | 年化净收益 | 夏普 | 日CVaR95 | 最大回撤 | 平均ETF仓位 | 年化总换手 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for s,name in names.items():
            r=metrics.filter((pl.col('period')=='development')&(pl.col('account_id')==f'{s}_{cost}bp')).to_dicts()[0]
            lines.append(f"| {name} | {r['annualized_return']:.2%} | {r['sharpe']:.3f} | {r['cvar_loss']:.2%} | {r['max_drawdown']:.2%} | {r['mean_exposure']:.2%} | {r['annualized_gross_turnover']:.2f}倍 |")
        lines.append('')
    rel='../artifacts/etf-ranking/research-backtest-skip-missing-20261118-v2/report/'
    lines += [f'![净值与回撤]({rel}nav-drawdown.png)','',f'![夏普与CVaR]({rel}sharpe-cvar.png)','',
      'Huber缓冲Q5在5bp下的夏普−0.540优于等权−0.586，但日CVaR 2.904%高于等权2.505%；10bp下夏普−0.685低于等权−0.597，CVaR仍更高。主模型不满足收益风险共同改善。','',
      'LambdaRank缓冲Q5全期亏损较小（5bp年化−4.17%），但仍为负收益；对等权的CVaR点估计更高。对动量基准，两个成本档均表现为夏普提高、CVaR下降的点估计，但相应主置信区间跨零，不能称稳定显著改善，也不据已查看结果替换主模型。','',
      '换手是成本敏感性的直接背景：5bp下Huber缓冲总买卖换手约57.75倍/年，同池等权约3.66倍/年；Huber缓冲三年累计费用约70,419元，等权约4,773元。总换手为买卖成交额之和/前日净值，不是单边换手。提高成本会改变可用现金、数量和后续账户路径，因此使用独立账户，而不是统一事后扣点。','',
      '## 3. 逐年结果（5bp，代表账户）','',
      '| 策略 | 年份 | 年化净收益 | 夏普 | 日CVaR95 |','| --- | --- | ---: | ---: | ---: |']
    for s in shown:
        for year in ('2021','2022','2023'):
            r=metrics.filter((pl.col('period')==year)&(pl.col('account_id')==s+'_5bp')).to_dicts()[0]
            lines.append(f"| {names[s]} | {year} | {r['annualized_return']:.2%} | {r['sharpe']:.3f} | {r['cvar_loss']:.2%} |")
    lines += ['', '每年仅切片评价持续运行的账户，不在年初重置资金或调仓相位。样本天数2021/2022/2023分别243/242/242。表内为252日年化收益，日历年度实际累计收益另存metrics.csv。','',
      '## 4. 配对不确定性','',
      '同一完整日历上对所有账户配对抽样，固定种子20240101，1000次平稳块Bootstrap；主平均块长20，敏感性10/40，95%逐项百分位区间。全期及三个年度、30组配对、三个块长、两个指标，共720行；均达到样本/有效抽样门槛。formal只代表统计样本充分，不代表数据已认证；区间未作多重比较校正，不作为模型晋升证明。','',
      '以下为全期主块长20的差值及95%区间。差值统一“候选−基准”：夏普越大越好，CVaR越小越好；CVaR差值单位为**百分点**。','',
      '| 候选/成本 | 基准 | Δ夏普 [95%区间] | ΔCVaR百分点 [95%区间] |','| --- | --- | --- | --- |']
    for s in ('huber_buffered','lambdarank_buffered'):
        for cost in (5,10):
            for b in ('all_pool','momentum20'):
                block=intervals.filter((pl.col('period')=='development')&(pl.col('block_role')=='main')&
                                       (pl.col('candidate')==f'{s}_{cost}bp')&(pl.col('benchmark')==f'{b}_{cost}bp'))
                v={r['metric']:r for r in block.to_dicts()}; a,c=v['sharpe'],v['cvar_loss']
                lines.append(f"| {names[s]} / {cost}bp | {names[b]} | {a['observed']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}] | {100*c['observed']:+.3f} [{100*c['ci_low']:+.3f}, {100*c['ci_high']:+.3f}] |")
    lines += ['', 'Huber对等权的CVaR差值主区间均为正，显示在当前研究口径下尾部风险更高。LambdaRank缓冲相对等权5bp的夏普区间为正，但10bp跨零，且CVaR点估计更高，不满足两个成本档的联合改善。全套年度、缓冲对原始及块长敏感性见paired-intervals.csv。','',
      '## 5. 实际缺价持仓暴露','',
      '候选数据中的27代码/54条内部缺口并非都处于持仓期。本轮实际用到暂估的是14个不同代码—日期，16账户合计68个持仓—日；每次仅连续1个交易日。以下两个成本档的次数一致，最大仓位取5bp账户，其他档详见metrics.csv。','',
      '| 策略 | 涉及暂估的交易日数 | 最大连续暂估天数 | 单日最高暂估仓位 |','| --- | ---: | ---: | ---: |']
    for s,name in names.items():
        r=metrics.filter((pl.col('period')=='development')&(pl.col('account_id')==s+'_5bp')).to_dicts()[0]
        lines.append(f"| {name} | {r['stale_valuation_days']} | {r['max_stale_days']} | {r['max_stale_weight']:.2%} |")
    lines += ['', '涉及日期均保留在净值日历中，恢复报价时没有豁免累计损益。缺口天数少不能证明偏差可忽略，尤其主模型单日涉及的仓位最高约8.4%；目前只能量化暂估暴露，不能量化相对未知真实估值的指标误差。','',
      '## 6. 验证与制品','',
      '- 128项相关测试通过（4.63秒），覆盖严格停机、缺行持仓保留、暂估日禁交易、恢复报价追认累计损益、连续缺行计时、不可用未来报价、异常行仍阻断，以及原执行/账本/指标/Bootstrap。新增一例最初仅因Decimal文本尾零表示不同而失败，改为数值比较后通过，执行代码未因此改变。',
      f"- 16账户、{audit['order_records']:,}条成交/拒单记录独立重放；成交与估值逐项对原始开发段报价，暂估必须等于该代码最近已观测报价，且暂估日不成交；现金/单位/可卖量/费用/净值核对误差0。六项绩效指标采用独立公式重算，最大差异{audit['max_independent_metric_error']:.3g}。",
      '- 独立审计首轮在终点买入的次日成熟日期查询处报错：审计器过早截断日历，遗漏2024首个交易日的元数据。已修正为先建立下一交易日映射再截取评价日期；未读取2024价格，账户执行与净值未改动，复核通过。',
      f"- 回测及720行统计用时{summary['wall_seconds']:.2f}秒，不含独立审计与报告。原失败运行和训练运行保留，原主配置/锁定矩阵/认证协议不改；不晋升。",
      '- 研究配置：configs/etf-research-backtest-skip-missing.json；执行入口scripts/run_etf_research_backtest.py；审计scripts/audit_etf_research_backtest.py；本报告生成scripts/report_etf_research_backtest.py。',
      '- 产物根：artifacts/etf-ranking/research-backtest-skip-missing-20261118-v2/；含逐账户ledger/positions/orders/fills/stale_valuations、metrics.csv、paired-intervals.csv、aligned-returns.parquet、audit及report。大文件不入Git。',
      f"- 运行清单SHA256：`{audit['original_receipt_sha256']}`；报告交付清单另绑定图表、源码、独立审计和本报告。",
      '- 下一步优先检查候选换手来源与排名稳定性，再按独立预设协议评估风险约束层；本轮不自动追加调参或打开最终测试。','']
    report=ROOT/'docs/ETF组合回测报告_缺失行情跳过版.md'
    report.write_text('\n'.join(lines),encoding='utf-8')
    atomic_json(out/'delivery.json',dict(data_certified=False,report_sha256=sha256(report),
      script_sha256=sha256(Path(__file__)),audit_manifest_sha256=sha256(run/'audit/manifest.json'),
      run_manifest_sha256=sha256(run/'delivery-manifest.json'),prefix_replay_accounts=16,
      candidate_snapshots_identical=True,files={p.name:sha256(p) for p in out.iterdir() if p.is_file() and p.name!='delivery.json'}))
    print(report)


if __name__=='__main__':main()
