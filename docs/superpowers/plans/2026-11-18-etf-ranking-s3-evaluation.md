# ETF S3 账户、风险评价与交付 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将固定候选接入连续账户，产出16分支、两档成本的Sharpe/CVaR比较及下游接口。

**Architecture:** 固定信号订单→次日收盘研究代理成交→原价/事件账本→日收益→独立ETF指标/配对统计→清单报告。任何真实估值缺口都可使账户不完整，不用前值填充掩盖风险。

**Tech Stack:** Python标准库Decimal/dataclasses/hashlib、NumPy、Polars、pytest；已有绘图库只在报告时使用，不安装新包。

## Global Constraints

- 继承[总计划](2026-11-18-etf-ranking-implementation.md)；前置[S1](2026-11-18-etf-ranking-s1-data.md)和[S2](2026-11-18-etf-ranking-s2-models.md)契约。
- 旧backtest/ledger.py持仓连续份额且含陈旧价逻辑，不能直接标为ETF份额/公司行为验收。旧risk/cvar.py及bootstrap指标也不能直接导入到新ETF评价。
- 本计划测试均合成；真实账户运行需历史规则与事件证据以及执行细则批准。最终评分和最终评价必须显式启用、保存非盲标记，不能触发重新拟合。

### T10：固定份额订单与连续事件账本

**Files:** 新建src/cvar_portfolio/etf/ledger.py、execution.py；tests/unit/etf/test_ledger.py、test_execution.py；tests/integration/test_etf_accounting.py。

**Interfaces:** ledger.py定义frozen dataclass Book(date:date,cash:Decimal,shares:dict[str,Decimal],sellable:dict[str,Decimal],receivables:dict[str,Decimal],applied_events:tuple[str,...],entitlements:dict[str,Decimal],unsettled:tuple[dict,...])；execution.py定义frozen dataclass Order(order_id:str,signal_date:date,execute_date:date,ts_code:str,side:str,quantity:Decimal)。字典在构造/返回时复制，不能因frozen误认为嵌套字典天然不可变。

函数：plan_orders(book:Book,candidates:tuple[str,...],quotes:dict[str,Decimal],rules:dict,cost:Decimal,signal:date,execute:date)->tuple[Order,...]；execute_orders(book:Book,orders:tuple[Order,...],quotes:dict[str,Decimal],rules:dict,cost:Decimal,day:date)->tuple[Book,list[dict]]；apply_events(book:Book,events:list[dict],day:date)->Book；mark_nav(book:Book,quotes:dict[str,Decimal])->Decimal。rules按代码提供can_buy/can_sell/buy_lot/odd_lot_rule/settlement_date/known_at，缺一项不得默认为可成交。

- [ ] 写实际成交价变动后拒单而不是重算份额的测试：

```python
from datetime import date, datetime, timezone
from decimal import Decimal as D
from cvar_portfolio.etf.ledger import Book
from cvar_portfolio.etf.execution import Order, execute_orders

def test_buy_is_not_resized_using_future_close():
    day = date(2021,1,5)
    book = Book(date=day,cash=D('100'),shares={},sellable={},receivables={},
                applied_events=(),entitlements={},unsettled=())
    order = Order('o1',date(2021,1,4),day,'A','buy',D('10'))
    rules = {'A':dict(can_buy=True,can_sell=True,buy_lot=D('1'),
                     odd_lot_rule='sell_all',settlement_date=date(2021,1,6),
                     known_at=datetime(2021,1,4,0,tzinfo=timezone.utc))}
    after, fills = execute_orders(book,(order,),{'A':D('10.1')},rules,D('.0005'),day)
    assert after.cash == D('100') and after.shares == {}
    assert fills[0]['reason'] == 'insufficient_cash'
```

测试规则仅是合成合约，不代表真实交易规则；known_at使用带时区datetime，交易日期使用date，不混用两个类型。

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_ledger.py tests/unit/etf/test_execution.py tests/integration/test_etf_accounting.py -q`。
- [ ] 构造账户不变量与成交核心：

```python
notional = order.quantity * quotes[order.ts_code]
fee = cost * notional
if order.side == 'buy' and notional + fee > book.cash:
    status, reason = 'rejected', 'insufficient_cash'
# 此分支必须保留原book，不能减小order.quantity或改选另一只ETF。
```

plan_orders只用signal日价格和账户，按等权可投资预算分配。将每只目标份额向下取整到历史buy_lot，不能卖出的锁定份额强制保留；费用预留按信号价估计买卖金额。用有界二分预算求满足“信号价目标总市值+预计费用≤当前净资产”的最大可行预算，停止条件为二分上下界的目标份额向量相同或64次；64次仍未稳定则返回明确planning_failure，不输出负现金订单。无法卖出的旧仓占用预算，输出偏离理由；不在执行价已知后重算预算。持续入选仅差额下单。

execute_orders验证day=execute_date和signal<execute；规则状态未知则拒绝。固定卖单先、买单按代码/订单id稳定排序；卖出不超过可卖份额，买入按规则在unsettled中记录quantity与可卖日，跨日到期才转入sellable；未成交当日失效。把成交、费用、拒单都保存，返回新Book而不修改旧快照。次日成交与估值顺序不能给新持仓计入成交前收益。

apply_events支持event_id幂等；分红登记日按distribution_id在entitlements保存享有分红份额快照、除息日按该快照确认应收、到账日应收转现金；折算按事件ratio转换持有/可卖/unsettled中锁定份额，相关未执行订单取消并记原因。相同事件再次处理不重复计入；缺登记数据不按当前份额猜应收。分析总回报仅作特征/标签，不进入现金账重复加分红。mark_nav=现金+应收+Σ份额×当日原价；任一持仓缺合法价则抛IncompleteAccount。

- [ ] 补首次成本：1000元买100份×5元、5bp，现金499.75、净值999.75；分红除息应收抵消价格变化、到账不增净值；2比1折算后份额翻倍/价格减半不增净值；T+1未可卖、拒单/年末/持续入选无虚构全卖全买、末日不清仓、缺估值必须失败。独立按现金流重建每日净值，残差≤批准容差；通过后精确提交 `feat: add causal ETF orders and corporate-action ledger`。

### T11：ETF专用Sharpe与分数尾部CVaR

**Files:** 新建etf/metrics.py、tests/unit/etf/test_metrics.py。

**Interfaces:** daily_net_returns(initial_nav:float,nav:np.ndarray)->np.ndarray；cvar_loss(returns:np.ndarray,alpha:float=.95)->float；sharpe(returns:np.ndarray)->float|None；summarize_returns(returns:np.ndarray,initial_nav:float)->dict；direction(delta_sharpe:float|None,delta_cvar:float|None,eps_sharpe:float,eps_cvar:float)->str。数值向量必须有限；收益≤−1在几何年化中报告破产/无定义，不自动clip。

- [ ] 写能区别旧算法的测试：

```python
import numpy as np
import pytest
from cvar_portfolio.etf.metrics import cvar_loss, sharpe, daily_net_returns

def test_fractional_tail_and_negative_cvar():
    r = np.array([-.10,-.05]+[.01]*23)
    assert cvar_loss(r,.95) == pytest.approx((.10+.25*.05)/1.25)
    assert cvar_loss(np.full(20,.01),.95) == pytest.approx(-.01)
    assert sharpe(np.zeros(20)) is None
    assert daily_net_returns(1000.,np.array([999.75]))[0] == pytest.approx(-.00025)
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_metrics.py -q`。
- [ ] 实现精确经验分数尾部，非整数k取下一损失的分数权重；整数附近按机器精度容差识别：

```python
losses = np.sort(-np.asarray(returns, dtype=float))[::-1]
k = (1-alpha)*len(losses)
if abs(k-round(k)) <= 1e-12*max(1.,k):
    k = float(round(k))
whole = int(np.floor(k))
fraction = k-whole
value = float(losses[:whole].sum())
if fraction > 0:
    value += fraction*losses[whole]
value /= k
```

校验0<alpha<1、N>0、全有限。Sharpe=sqrt252×mean/std(ddof1)，N<2或std=0返回None；不把None变0或无穷。日收益由concat([initial_nav],nav)相邻比值得到，不能把首笔费用消失于锚点。CVaR不年化、不截负；回撤从含初始净值路径计算；全期从连续日收益重算，不平均年度指标。

- [ ] 增加CVaR对RU函数候选eta=min各loss的独立枚举核对、25样本含并列边界、单样本、全正收益、缺值拒绝与两档成本direction联合判定；通过后精确提交 `feat: compute ETF realized risk with fractional CVaR tails`。

### T12：配对区块不确定性

**Files:** 新建etf/statistics.py、tests/unit/etf/test_statistics.py。

**Interfaces:** stationary_indices(n:int,mean_block:float,repeats:int,seed:int)->np.ndarray；paired_intervals(aligned:pl.DataFrame,pairs:list[tuple[str,str]],config:dict)->pl.DataFrame。aligned为date+各分支日收益列，相同完整日历，不能各臂独立dropna后拼接。输出observed、ci_low/high、valid_repeats、n_days、tail_weight、status。

- [ ] 测种子可复现与索引合法：

```python
import numpy as np
from cvar_portfolio.etf.statistics import stationary_indices

def test_reproducible_shared_blocks():
    a = stationary_indices(200,20,1000,20240101)
    b = stationary_indices(200,20,1000,20240101)
    assert a.shape == (1000,200)
    assert np.array_equal(a,b)
    assert a.min() >= 0 and a.max() < 200
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_statistics.py -q`。
- [ ] 每重复的起点均匀抽样，以1/mean_block概率跳到新点，否则环形延续：

```python
rng = np.random.default_rng(seed)
idx = np.empty((repeats,n),dtype=int)
for b in range(repeats):
    idx[b,0] = rng.integers(n)
    for t in range(1,n):
        idx[b,t] = (rng.integers(n) if rng.random() < 1/mean_block
                    else (idx[b,t-1]+1)%n)
```

将同一idx应用全部分支与两档成本，逐次调用T11重算差值；旧bootstrap算法可参考但不能导入其指标逻辑。主区块20、1000次/seed20240101及10/40敏感性来自待审配置；至少200日才进入正式方向表；退化Sharpe有效重复<950标不可靠，不补抽。分别输出开发整体/分年/最终期，不跨边界抽块。

- [ ] 对完全相同但非常量两臂验证差值及区间严格0；对含缺日期、只一臂缺收益拒绝；全常量臂退化记录；区块敏感性不选最佳值。通过后精确提交 `feat: add paired ETF time-dependent uncertainty reports`。

### T13：有限任务图、资源与可恢复清单

**Files:** 新建etf/pipeline.py、artifacts.py、scripts/run_etf_ranking.py；tests/unit/etf/test_artifacts.py、test_pipeline.py；tests/integration/test_etf_pipeline_resume.py。

**Interfaces:** build_fit_tasks(schedule:list[dict],models:tuple[str,...])->list[dict]；build_accounts()->list[dict]；fingerprint(payload:dict)->str；validate_manifest(root:Path,manifest:dict)->None；run_stage(stage:str,config:dict,input_paths:dict[str,Path],out:Path,mode:str)->dict。

stage仅audit/data/features/train/candidates/backtest/report。输出schema包含status=planned/running/completed/failed/blocked、输入哈希、输出哈希、依赖、错误、耗时和资源；completed只在所需产物存在且SHA匹配时设置。输出目录严格在仓库artifacts/etf-ranking，路径不得逃逸源/其他目录。

- [ ] 写矩阵计数测试：

```python
from cvar_portfolio.etf.pipeline import build_fit_tasks, build_accounts

def test_finite_task_matrix():
    versions = [dict(version_year=y,kind='final_frozen' if y==2023 else 'development')
                for y in (2020,2021,2022,2023)]
    tasks = build_fit_tasks(versions,('huber','mse','lambdarank'))
    assert len(tasks) == 12
    assert sum(t['kind']=='development' for t in tasks) == 9
    accounts = build_accounts()
    assert len(accounts) == 16
    assert {a['cost'] for a in accounts} == {.0005,.001}
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_artifacts.py tests/unit/etf/test_pipeline.py tests/integration/test_etf_pipeline_resume.py -q`。
- [ ] 任务为4年度×3模型笛卡尔积；账户为3模型×raw/buffered×2成本，加all_pool/momentum20×2成本。16是每个评价区间的策略分支，开发与最终是独立账户生命周期，不能错报总共只16个账户文件。

```python
import hashlib, json

def fingerprint(payload):
    raw = json.dumps(payload,ensure_ascii=False,sort_keys=True,
                     separators=(',',':'),allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()
```

指纹输入为配置批准内容、证据、源文件、代码、依赖版本、切分、模型身份与候选规则；耗时/绝对输出路径与运行时间不进入确定性业务哈希。临时输出写完后校验再原子rename；失败保留独立现场。恢复必须校验所有依赖和产物，缺文件/哈希变化不能沿用completed。候选状态与账户事件记录恢复，不能从当日空持仓重启。

CLI参数：--config、--stage、--mode synthetic/audit/real_train/real_backtest/final_score、--output、--resume；语义必须和T01一致。真实参数完整批准和证据通过前仅audit/synthetic；显式final_score只加载2023版模型。运行预算累计包含失败重试；没有搜索循环或“结果不优再试一次”。

- [ ] 合成集成依赖T01—T12，测试中断后恢复与不停运行产物等价；mock拟合调用数恢复不重复、final_score不拟合；单产物被改则拒绝恢复；主配置/lock.json哈希不变。通过后精确提交 `feat: orchestrate finite reproducible ETF research runs`。

### T14：报告、接口与维护验收

**Files:** 新建etf/report.py、export.py；tests/unit/etf/test_export.py、tests/integration/test_etf_report.py。更新README.md、AGENTS.md、docs/项目说明.md、docs/版本迭代记录.md及本计划进度；报告运行产物进artifacts，不覆盖计划。

**Interfaces:** export_observations(scores:pl.DataFrame,as_of:datetime)->pl.DataFrame；build_report(run_root:Path,manifest:dict)->Path。前者只选择明确白名单，不从传入表复制未知列：signal_date/ts_code/model_id/raw_score/score_unit/rank_percentile/model_version/training_cutoff/signal_as_of/quality_flags。score_as_of不得晚于调用决策时点。

- [ ] 测下游不获得标签列：

```python
from datetime import datetime, timezone, date
import polars as pl
from cvar_portfolio.etf.export import export_observations

def test_future_label_not_exported():
    stamp = datetime(2023,1,3,10,tzinfo=timezone.utc)
    x = pl.DataFrame({'signal_date':[date(2023,1,3)],'ts_code':['A'],
        'model_id':['huber'],'raw_score':[.01],'score_unit':['return_5d'],
        'rank_percentile':[.8],'model_version':['2022:huber'],
        'training_cutoff':[date(2022,12,30)],'signal_as_of':[stamp],
        'quality_flags':['ok'],'return_5d':[9.99]})
    out = export_observations(x,stamp)
    assert 'return_5d' not in out.columns
    assert out['raw_score'][0] == .01
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_export.py tests/integration/test_etf_report.py -q`。
- [ ] 实现白名单与时点过滤；future_as_of行明确拒绝，不静默导出。report先validate_manifest，再从账户产物调用T11/T12重建所有数字。报告包含年度/整体/最终非盲分表、16分支、两基准分别比较、同模型缓冲配对、现金/仓位/换手/拒单/因子覆盖、无效指标及失败原因；不以某臂排名领先改称正式最优。

```python
required = {'signal_date','ts_code','model_id','raw_score','score_unit',
            'rank_percentile','model_version','training_cutoff',
            'signal_as_of','quality_flags'}
if not required.issubset(scores.columns):
    raise InvalidData('missing observation contract columns')
if scores.filter(pl.col('signal_as_of') > as_of).height:
    raise InvalidData('future score is not observable')
return scores.select(sorted(required))
```

图表至少净值/回撤、Sharpe-CVaR对照、实际权益/现金暴露、两成本差异、年度表现及数据覆盖；所有图注明研究代理/非盲性质。尚未完成的分支在报告出现失败状态，不把空表/图误标结果。report清单包含图表和表格hash，不把外部原数据写入Git。

- [ ] 集成测试独立重算一个合成账户的成本/Sharpe/CVaR并对报告CSV，缺任一预期分支不得标completed；hash损坏报错、负结果保留、标签隔离。阶段完成运行全部新增ETF测试及必要旧配置/锁定矩阵回归测试，只有新失败才扩查，不为了多跑重复整仓。精确提交 `feat: deliver auditable ETF research report and score interface`。

## S3退出条件与真实执行清单

- [ ] 全部合成测试通过且证据化，不混入真实绩效。
- [ ] 真实训练细则获准、对应证据覆盖通过；先单开发版本资源预检，再完成9个开发拟合。
- [ ] 执行细则和账户证据通过，生成开发16分支连续账本及配对评价。
- [ ] 冻结2023截止的3个模型，显式运行2024—2026-09最终非盲评分/评价，不在其间重训。
- [ ] 完整清单/报告/版本记录交付，源快照与旧主配置/锁定结果保持原哈希；无论金融结果正负均结束该有限实验。

上述为计划检查项，当前没有任何一项因写入本文件而自动标为完成。
