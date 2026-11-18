"""Render the frozen supervised-migration evidence without training or selection."""
from pathlib import Path
import sys,json
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.etf.artifacts import atomic_json,sha256
RUN=ROOT/'artifacts/etf-ranking/q5-supervised-20261118-v2'
BASE=ROOT/'artifacts/etf-ranking/research-backtest-skip-missing-20261118-v2'


def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    metrics=pl.read_csv(RUN/'backtest-metrics.csv');old=pl.read_csv(BASE/'metrics.csv');train=pl.read_csv(RUN/'training-summary.csv');registry=json.loads((RUN/'factor-registry.json').read_text());check=json.loads((RUN/'audit/verification.json').read_text());status=json.loads((RUN/'status.json').read_text());inputs=json.loads((RUN/'model-inputs.json').read_text())
    full=metrics.filter(pl.col('period')=='all');coverage=pl.read_csv(RUN/'factor-coverage.csv');ic=pl.read_csv(RUN/'audit/daily-rank-ic.csv').group_by('model_id').agg(pl.col('rank_ic').mean(),pl.len())
    tables=table(['组合','成本','年化收益','夏普','日CVaR95损失','最大回撤','年化双边总换手'],[[r['account'].rsplit('_',1)[0],r['account'].rsplit('_',1)[1],f"{r['annualized_return']:.2%}",f"{r['sharpe']:.3f}",f"{r['cvar_loss']:.3%}",f"{r['max_drawdown']:.2%}",f"{r['annualized_turnover']:.2f}倍"] for r in full.iter_rows(named=True)])
    comp=old.filter((pl.col('period')=='development')&pl.col('account_id').is_in(['all_pool_5bp','huber_buffered_5bp','lambdarank_buffered_5bp','momentum20_5bp']))
    comparison=table(['旧ETF对照（5bp）','年化收益','夏普','日CVaR95','最大回撤'],[[r['account_id'],f"{r['annualized_return']:.2%}",f"{r['sharpe']:.3f}",f"{r['cvar_loss']:.3%}",f"{r['max_drawdown']:.2%}"] for r in comp.iter_rows(named=True)])
    summaries=[]
    for year in (2020,2021,2022,2023):
        r=train.filter(pl.col('version')==year).to_dicts();d=r[0]
        summaries.append([year,d['fit_rows'],d['earlystop_rows'],d['forward_rows'],','.join(str(x['best_round']) for x in r)])
    splits=table(['截止年度','拟合样本','早停样本','次年评分样本/模型','选中轮数 LGB/XGB/MLP'],summaries)
    ict=table(['模型','日均Rank IC','有效日数'],[[r['model_id'],f"{r['rank_ic']:.4f}",r['len']] for r in ic.sort('model_id').iter_rows(named=True)])
    low=coverage.filter(pl.col('year')>=2021).group_by('factor').agg(pl.col('coverage').min()).sort('coverage').head(6)
    lowt=table(['因子','2021—2023最低年度覆盖率'],[[r['factor'],f"{r['coverage']:.2%}"] for r in low.iter_rows(named=True)])
    ci=pl.read_csv(RUN/'audit/paired-intervals.csv').filter((pl.col('mean_block')==20)&(pl.col('candidate')=='ensemble_raw_5bp'))
    cit=table(['对照','指标差（新−旧）','点估计','95%区间'],[[r['benchmark'].replace('old_',''),r['metric'],f"{r['observed']:.4f}",f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"] for r in ci.iter_rows(named=True)])
    figures=RUN/'report';figures.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,4.5))
    for name,label in [('ensemble_raw_5bp','迁移集成，未缓冲'),('ensemble_buffered_5bp','迁移集成，缓冲')]:
        f=pl.read_parquet(RUN/'backtest'/name/'ledger.parquet');ax.plot(f['date'],f['nav']/1e6,label=label)
    for name,label in [('all_pool_5bp','原全池等权'),('lambdarank_buffered_5bp','原LambdaRank缓冲')]:
        f=pl.read_parquet(BASE/name/'ledger.parquet');ax.plot(f['date'],f['nav']/1e6,label=label)
    ax.set(title='ETF监督模型迁移：开发期净值（5bp）',ylabel='净值 / 初始资金');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(figures/'nav.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for r in full.filter(pl.col('account').str.ends_with('_5bp')).iter_rows(named=True):
        ax.scatter(r['cvar_loss']*100,r['sharpe']);ax.annotate(r['account'].replace('_5bp',''),(r['cvar_loss']*100,r['sharpe']),xytext=(3,3),textcoords='offset points',fontsize=8)
    for r in comp.iter_rows(named=True):
        ax.scatter(r['cvar_loss']*100,r['sharpe'],marker='x',s=60);ax.annotate('原 '+r['account_id'].replace('_5bp',''),(r['cvar_loss']*100,r['sharpe']),xytext=(3,3),textcoords='offset points',fontsize=8)
    ax.set(xlabel='日CVaR95损失（%，越低越好）',ylabel='夏普（越高越好）',title='5bp下的收益风险表现');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(figures/'sharpe-cvar.png',dpi=170);plt.close(fig)
    doc=f'''# ETF监督模型迁移与首轮训练回测报告

更新：2026-11-18。状态：**真实本地数据研究训练已完成；数据口径未认证，开发期非盲，无模型晋升。**

## 1. 本轮结论与交付边界

用户要求“先迁移监督模型”。已将本地Q5集成包的因子计算、当日截面变换、LightGBM/XGBoost/MLP和固定37.5%/37.5%/25%集成迁到境内A股股票ETF。完成12个年度模型、310,352行前向评分（含三个单模型和集成）、16个连续727交易日的组合账户，以及独立账本和指标核验。

新集成未缓冲组合5bp年化−12.74%、夏普−0.612、日CVaR95 2.750%；10bp年化−15.21%、夏普−0.761、日CVaR95 2.759%。不优于既有全池等权或LambdaRank缓冲对照；也未同时改善旧Huber的夏普和CVaR。因此保留原有实验基线，本轮成果是可复核的监督迁移实现和负面研究证据，不能称为“最优策略”。

本轮没有接入HMM、CVaR约束或PPO。源包EMA15、2.25倍缓冲、分位边界分数权重及周频调仓未纳入本轮账户；继续使用现有ETF的未缓冲/30%缓冲、Q5向上取整等权和每5交易日调仓，以隔离监督模型更换。也没有迁用原A股模型权重或原项目2024—2026历史收益。

## 2. 数据、因子与监督目标

- 数据来源：只读 `E:/AI+风险管理/数据/ETF数据`，读取2016—2023；原始CSV哈希在读取前后验证。新增读取本地A500指数工作簿，只有截至2023年的收盘值进入因子；2024以后不计算评分、标签评价或收益。
- 使用原ETF日级共同候选池及样本键，233个代码曾入池，98,005个共同池行。233是存储轴，不能解释为每天可交易233只；当天截面只包含当时共同池成员。
- 继续采用名称代理分类/去重、252日历史、流动性过滤与原24因子完整度准入，未用未来成分股或全历史出现记录决定当日资格。名称代理的历史真实性仍未认证。
- OHLC乘本地复权因子；成交额按原适配器换算人民币，成交量手数×100为股数。未证实成交量拆分调整及复权算法。适配范围内211,400条观测中1条孤立异常全字段隔离，区别于原全量审计的7条异常。
- 原91项因子保留89项候选：缺少真实换手率，排除CAL_C23-205、CAL_C26-248。禁止拿成交量替代换手率。LightGBM原42列按因子ID映射后保留40列；XGBoost使用89列；MLP使用89数值＋89有效掩码，共178维。
- VWAP用成交额/成交股数推导，必须落在当日原始高低价内（绝对容差1e−5元），再乘复权因子；211,205条通过，194条越界保留缺失，不用收盘价或典型价格填补。
- 5项A500相关因子继续使用本地指数。指数最早183个ETF交易日无值，保留缺失；历史回溯可得性与点时性不作认证。
- 原全A截面百分位、截面Z分数、邻居描述符排名改为**当天ETF共同池**；单资产时间序列保留此前已观测历史，不把缺行压缩成连续交易日。
- 监督标签仍为 `P(t+6)/P(t+1)-1`：t日收盘后生成信号，t+1收盘进入，t+6收盘退出，持有5个收盘到收盘区间。直接核验原训练/验证样本键与标签逐值一致；没有换成同日收益或t+5/t+1。

89项是输入通道数量，不是89项始终完整有效。原树模型原生接收NaN；MLP数值缺失置0并保留缺失掩码。所有有效值变换只用当日横截面，无未来均值或全期拟合标准化。

{lowt}

CAL_C24-251需要长历史的合格截面排名，2017全缺失，2021覆盖35.46%、2022为42.22%、2023为56.73%。当前资格断续、上市时间与长窗口共同限制覆盖；这是直接迁移的实测瓶颈，不能通过未来回填消除。

## 3. 模型架构和训练口径

```text
本地ETF量价 + 本地A500历史
  → 原池/原标签/因果89因子
  → 当日截面变换
      ├─ LightGBM：40列、MSE回归
      ├─ XGBoost：89列、MSE回归
      └─ MLP：178→64→32→1，GELU、Dropout(0.1)、MSE
  → 原始预测收益按0.375/0.375/0.25加权
  → 原ETF Q5规则 → 次日收盘连续账户 → 夏普/CVaR等评价
```

三个模型都是收益回归，不是LambdaRank。树输入为 `2×平均秩/n−1`，MLP输入为当日总体标准差Z分数并截断到[−3,3]，掩码1代表观测有效。保留原始收益预测相加，不额外对三个模型输出再做排名或标准化。

| 项目 | 本轮冻结设置 | 来源/差异 |
| --- | --- | --- |
| LightGBM | 最多80轮；学习率0.045；深度6；25叶；叶最小1500；L1=0.01/L2=2；列采样0.85；行采样0.7 | 原包训练溯源参数，线程改为2 |
| XGBoost | 最多80轮；hist/CPU；深度5；eta=0.045；min_child_weight=512；alpha=0.01；lambda=2；列0.85、行0.793157869 | 原包参数，线程改为2 |
| MLP | 178→64→32→1；12轮；前8轮0.001、后4轮0.0005 | 原182输入减去两个因子及掩码，层宽/激活/Dropout沿用参考结构 |
| 优化器 | AdamW、weight_decay=1e−4、batch=512 | 原包未完整记录优化器与批量；本轮显式实现者默认 |
| 验证选轮 | 树按验证MSE/RMSE早停，耐心20；MLP选择12轮内最低验证MSE | 新增年度验证适配，不等于严格复现原固定80/12轮训练 |
| 随机性 | seed=42，单种子，串行模型，CPU | 没有多种子稳健性结论 |
| 集成 | 原始预测0.375 LGB＋0.375 XGB＋0.25 MLP | 权重沿用源包，未按ETF结果优化 |

### 年度前向拆分

{splits}

每年扩展训练窗，沿用原purge后拟合行、下半年早停行；所有拟合标签退出日严格早于早停起点，早停标签在年度截止前成熟。2020版本预测2021，2021版本预测2022，2022版本预测2023；2023版本只保存冻结模型，前向0行，未读取2024行情用于评价。候选池准入、年度切分与原ETF对照一致。

12个模型均验证序列化后预测逐值一致。详细选轮与MSE见training-summary.csv、各年度split.json和MLP逐轮历史。多数树选择1—3轮，2022年的LGB为15轮；可能与原包1500叶样本下限、512子节点权重及较小ETF样本有关，也可能是量价信号弱或验证期分布变化，当前不能把原因唯一归为欠拟合。

## 4. 连续账户与评估口径

- 评价2021-01-04至2023-12-29，共727日；逐年243/242/242日。每类评分跑未缓冲/原30%缓冲，各5/10bp买卖单边成本，共4×2×2=16账户。
- 100万元起始，现金收益0；没有国债ETF、防御资产或风险预算层。每5交易日决策，下一交易日收盘执行；用信号日价格预定单位数，先卖后买，资金不足整单拒绝，不用执行价事后重算理想权重。
- 复权价格被视为研究用总回报单位，每单位最小步长1e−8；不声称完成真实ETF整数份额、分红与拆分实盘账本。T+1可卖约束保留。
- 缺行延续用户批准规则：缺行日不交易，用最近有效报价暂估既有持仓，恢复报价时计入累计变化。已有异常行仍停机，不通过删除持仓或删日规避。新16账户共56个持仓—日暂估；不能据少量缺行宣称不存在指标偏差。
- 夏普为日净收益均值/样本标准差×√252，无风险收益0；CVaR95按最差5%日损失、分数尾权重计算，为**日损失比例，非年化指标**；最大回撤包含初始净值。
- 配对stationary bootstrap：1000次，主块20、敏感性10/40，seed20240101；同一完整日历，集成两规则×两成本对比4个既有对照，输出96行。`formal`仅为统计样本充分标签，不代表数据认证、显著性或模型晋升。

## 5. 实测结果

{tables}

{comparison}

![开发期净值](../artifacts/etf-ranking/q5-supervised-20261118-v2/report/nav.png)

![夏普与CVaR](../artifacts/etf-ranking/q5-supervised-20261118-v2/report/sharpe-cvar.png)

新集成未缓冲5bp比全池等权夏普低0.025、CVaR高0.246个百分点；相对旧Huber缓冲，CVaR低0.154个百分点，但夏普低0.072。10bp与缓冲版本也未带来夏普/CVaR联合改善。负收益、较高换手和大回撤应如实保留。

### 5.1 比较区间

下表仅列未缓冲集成5bp、块长20；完整两成本/两规则/三块长见audit/paired-intervals.csv。CVaR差按比例单位列出，例如0.00246=0.246个百分点。

{cit}

相对全池等权的CVaR差区间为正；其他多个区间跨零。不能用点估计宣称显著优于旧模型，亦不能把不显著解释为两者等效。这些是已查看开发期的描述性比较，没有多重比较调整，未用于重新选参。

### 5.2 评分质量诊断

{ict}

仅对成熟有效五日标签计算日截面Spearman相关，最后6个信号日未成熟而不计入；四类评分日均Rank IC均为负。全期原始预测标准差约LGB0.00132、XGB0.00091、MLP0.00561，意味着固定25%的MLP系数不等于25%的排序影响。这里只指出诊断现象，本轮未根据前向结果改集成权重。

## 6. 问题、修复与验证

1. 首次v1在LightGBM写入中文路径时报错；完成因子及切分准备，未形成完整模型交付。失败status/run与缓存保留。改为Python UTF-8模型文本写入/读取，XGBoost采用UBJ字节保存/读取；在新v2目录重跑，不覆盖失败记录。
2. 三项因子专项测试通过：89公式与参考包一致；时间前缀重算一致；池外资产扰动不影响合格ETF，并检查输入缺失掩码。实际本地数据另重算截至2020-12-01的完整因子前缀，一致。
3. 独立审计逐条核对{check['fill_or_reject_records']:,}条成交或拒单、T+1可卖数量、次日执行、原始价格、费用、缺行暂估时点、持仓和现金。16账户现金/净值/费用最大误差{check['max_cash_nav_fee_error']}；独立四绩效公式最大差异{check['max_metric_error']:.2e}。
4. 12模型保存恢复一致，31万余行评分仅使用上一年版本，集成计算逐值重算一致。原源包25项文件哈希与本地指数文件哈希运行前后保持。
5. v2训练与回测合计{status['elapsed_seconds']:.2f}秒，不含独立审计、测试和报告生成。相关ETF模块及年度训练、账户、最终修复集成测试共424项通过（56.89秒，含新增3项因子测试）；未将其他并行工作改动并入本轮。

## 7. 如何使用与后续边界

配置：configs/etf-q5-supervised.json。运行入口scripts/run_etf_q5_supervised.py，必须指定新的artifacts/etf-ranking子目录；审计入口scripts/audit_etf_q5_supervised.py；报告入口scripts/report_etf_q5_supervised.py。

复跑依赖外部只读本地包artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble（原压缩包SHA256：dab5064add79e7464e0b5e4fe7219e8c4d9b448e9e97eee08bb1e3be1b83e597），以及原ETF训练制品、清单与原始数据；这些不入Git。Git仅保存适配代码、测试、配置与中文研究文档。结果清单保存实际依赖版本、源文件与代码哈希。

下一轮监督研究可先冻结小样本参数适配与信号平滑对照，分别检验叶子样本下限、稳健目标/横截面超额标签、EMA15缓冲，以及缺失较多因子的增量价值；应使用新的合理开发验证安排，不能把已经看过的2021—2023结果反复优化后宣称独立有效。这些均为建议，未自动开始搜索。本轮不动原main.yaml、锁定矩阵和认证ETF协议，也不把未认证研究伪装成正式准入。

## 8. 制品与哈希

- 完成目录：artifacts/etf-ranking/q5-supervised-20261118-v2/。
- 模型：version-2020..2023/，每年lgb.txt、xgb.ubj、mlp.pt及切分/选轮记录。
- 输入与评分：tree.npy、mlp.npy、sample-keys.parquet、factor-registry.json、factor-coverage.csv、model-inputs.json、forward-scores.parquet。
- 账户：backtest/下16组ledger、positions、orders、fills、diagnostics、stale_valuations；另存daily-returns.parquet和candidates.parquet。
- 统计核验：backtest-metrics.csv、audit/verification.json、audit/accounts.csv、audit/paired-intervals.csv、audit/daily-rank-ic.csv。
- 训练回测交付清单SHA256：`{sha256(RUN/'delivery-manifest.json')}`；独立审计另有audit/manifest.json；报告图表另有report/manifest.json。
- 失败目录：artifacts/etf-ranking/q5-supervised-20261118-v1/，不可当作已完成成果。
'''
    path=ROOT/'docs/ETF监督模型迁移与首轮训练报告.md';path.write_text(doc,encoding='utf-8')
    atomic_json(figures/'manifest.json',dict(report_sha256=sha256(path),files={p.name:sha256(p) for p in figures.iterdir() if p.is_file() and p.name!='manifest.json'}))
    print(str(path))

if __name__=='__main__':main()
