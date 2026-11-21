# Q5股票＋国债ETF＋黄金ETF Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在冻结Q5评分之上实现股债金分层配置、独立条件CVaR约束与每日风险纠偏，完成八账户有限研究及可复核报告。

**Architecture:** 新增独立`q5_multiasset`包，通过只读适配调用原Q5因子、模型和HMM；分开处理同步市场数据、候选信号、固定预算、组合投影、数量账户和监测事件。共享不可变输入，各账户独立持仓；审计从持久化来源重新计算，不调用生产配置器自证。

**Tech Stack:** Windows PowerShell，现有`.venvs/q5-replay/Scripts/python.exe`，NumPy、pandas、Polars、SciPy、Clarabel、LightGBM、XGBoost、PyTorch、pytest、Matplotlib、openpyxl；不安装依赖，不重训alpha。

## Global Constraints

- 上游为[已批准设计v1.0](../specs/2026-11-21-q5-stock-bond-gold-design.md)。用户回复“接受”，批准D01—D19及补充工程规则；本文件是实施计划，当前12项任务全部未执行。
- 工作目录固定`E:/AI+风险管理/github-project`；原始数据、外部包及冻结模型只读。主`configs/main.yaml`、旧Q5、ETF各配置和结果保持。
- 模式`local_research_unverified`、`data_certified=false`、`promotion_allowed=false`、`live_execution=false`。2024-01-02至2026-09-30为已看非盲评价，不据此调参。
- 个股Q5＋511010.SH＋518880.SH；510300.SH仅校准。B0另用CBA00621指数代理；指数不是可下单资产。
- 模型权重37.5%/37.5%/25%，EMA15，集合缓冲2.25；冻结输入与预处理。新增风险准入在评分之后，252条完整同步收益，不用同伴均值或零补未知。
- 60日逆波动，ddof=1，标准差必须大于1e-8；CVaR95、252情景、至少50%均匀成分、单场景概率≤4/252。
- 校准使用2022预热及2023合格周频点，三ETF各1/3的条件CVaR中位数×1.0；整个评价期固定预算，不读取2024后绩效作预算选择。
- HMM仍月度因果拟合、日度过滤，504—756市场观察；股票比例上限及单股上限继承，取消强制60%股票下限；不设额外国债/黄金上限。
- 三类权重平方偏差最小化；满仓确证不可行时，先最少现金再最小偏离；现金零收益。新上层不继承50%硬换手上限。
- 初始100万元，买卖各5bp，研究数量步长1e-8；18:00为假设信息可得时点，次交易日收盘执行。数量在信号时冻结，买入只允许现金不足时缩单。
- 首评价日收盘生成初始信号，次日首次成交，首日现金收益纳入；首次建仓也经过约束。末日不强制清仓，无下一执行日的信号不成交。
- 旧仓实际数量、现金和风险不删除；真实交易状态/整手/T+1/公司行为未认证，输出不称真实执行验收。
- CVaR/权重复核容差2e-6，现金二阶段容差1e-8；每个数学问题最多一次同问题数值重解，不放宽预算或约束。
- 八账户固定为`T,G,S,B0,B1,R0,R1,R2`；R1只周频应用CVaR，R2增加每日监测触发最早次日纠偏。单资产参照不套策略股票上限。
- 指标年化252、无风险利率0；净夏普与实现日CVaR95联合评价。三项核心配对使用20日循环块、1000次、seed=20261121。
- 新目录独占、不覆盖失败记录；原始数据、外部源码/模型及运行产物不入Git。不得整体暂存工作区已有无关修改。

---

## 0. 已核对接口、来源和边界

### 0.1 现有接口及适配限制

以下外部文件位于`artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble/q5risk/`。通过核验后的只读导入调用，不复制外部源码进Git，不修改外部模块。

| 现有接口 | 可复用内容 | 必须处理的差异 |
|---|---|---|
| `predict.market(source)`、`load_quotes(scan, dates, codes, fields)` | 股票轴及行情读入 | 先按配置截止日期限制scan再确定轴；不得以全未来覆盖决定资格 |
| `predict.prepared_market(quote, dates)` | 原模型资格与市场预处理 | 会修改内存行情；其returns行t表示t→t+1，只给原市场特征函数，不直接当截至t的风险收益 |
| `predict.model_scores(root, selection, quote, eligible, benchmark, dates, rows, first, scratch)` | 冻结三个模型推理 | 返回三模型矩阵，scratch必须在新运行目录；不得训练或改输入列 |
| `model.q5_panel(scores, session_rows, span, buffer)` | 原同分、Q5集合缓冲 | EMA和缓冲耦合；先独立实现等价EMA，再对风险mask后的EMA调用span=1，避免提前mask改变EMA |
| `regime.market_features(dates, eligible, labels)` | 原三维市场特征 | 内部将起点收益移至终点日期；不能传已再次移位的收益 |
| `regime.rolling_probabilities(features, max_train=756, min_train=504)` | 因果HMM重拟合及过滤 | 保存完整fits记录；缺失首个有效状态不能补零 |
| `regime.rule_percentiles`、`alert_path(states, confirm=3, cap=.75)` | 规则预警及HMM股票上限 | 调用因果部分，不把`alert_quality`的未来事件标签接入决策 |
| `regime.scenario_weights(probabilities,row,252,.5,4.)` | 条件场景权重 | 使用252个区间起点概率和当前概率；归一化保护最终复核 |
| `allocator.cvar(returns, alpha, probabilities)` | 旧模型加权尾部参考实现 | 可作跨实现测试对照；新独立审计不能调用生产风险函数 |
| `allocator.allocate/scenario_panel` | 只作历史理解 | 不直接复用：固定股票比例、桶优化、填缺、动态预算、放宽预算均不同 |
| 原`execution.replay_treasury` | 执行规则参考 | 仅一只国债工具、原换手规则；新三资产与事件循环需独立实现 |

仓库内`multiasset_baselines.simulate/metrics`及其审计器硬编码三个ETF和固定目标，不直接调用它们回放Q5；可复用经过绑定的数据制品和单位/现金原则。`etf.artifacts.sha256/atomic_json/fingerprint/contained`可直接复用，无需改旧模块。

### 0.2 已读来源与绑定值

计划编写时只读取源码、配置、既有小型证据及环境元数据；没有重新扫描原股票全表或计算新预算。

| 来源 | 路径 | SHA256 |
|---|---|---|
| 原包清单 | `artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble/configs/files.sha256.json` | `540b0732d3de9df58e75ca1bc8052633f009c167b101ae93c613d1eb7a45d66f` |
| 原策略配置 | 同包`configs/strategy.json` | `1bbd3a5a065c976a5dc260163d37d706a37c48745f7272979a2f3ad1857cb2cd` |
| 股票原表 | `E:/AI+风险管理/数据/A股数据集.parquet` | 原验收登记`9a40491c6c71129a7ff5a23b700878d5e5f536a028e9ac49fb47805a18d00185`，实施预检重验 |
| A500 | `E:/AI+风险管理/数据/01_A500_Index_Daily.xlsx` | 原验收登记`d7eb36b40b36e151fa0b1b69b1ba91c8cecae318bbb8c0f256c51aea1062ff75`，实施预检重验 |
| 三ETF清单 | `artifacts/multiasset-baselines/unified-v1/manifest.json` | `ad39098df96a55f2b279d378d5d79c28844c8b897097534360d6818c2435c73a` |
| 三ETF研究价格 | 同目录`unit_prices.csv` | `10f9102b677e6768ae8c96cdbb00744fd794035dc7868c0e846e21062bfc146f` |
| ETF观察日历 | 同目录`calendar.csv` | `0743ea33d385957d625e79b1f471e82d80267648ada994c9a9b55bf2371bfa8b` |
| 国债长历史 | `artifacts/q5-source-acquisition/20261117-231821/history-audit-v1/treasury_aligned_stock_observed_dates.csv` | `9a892aab5f71ec394cb1518be5a71e6401f2b3b8e2e878e12b56bcb92baa05bc` |
| 国债来源清单 | 同目录`manifest.json` | `cbec360258255448546912e877ea580930adb0e2092204aa2f984c97689b8ff8` |

三ETF价格表字段为`date,510300.SH,511010.SH,518880.SH`；国债长历史字段为`date,close,return`。指数收益仍从相邻close复算并核对return，不拼接不一致端点。原包treasury_levels.csv的较短历史保留核对重叠区间，不覆盖它。

本机现有Q5环境已读取到：Python原验收3.12.4，NumPy2.2.6、SciPy1.13.1、Clarabel0.11.1、pandas2.3.3、Polars1.43.2、pytest9.1.1、torch2.11.0+cu128、LightGBM4.7.0、XGBoost3.2.0、Matplotlib3.10.1、openpyxl3.1.5。实施时重验并记录，不为匹配外部requirements安装或升级。

### 0.3 文件边界与依赖

| 任务 | 新增文件（包路径均在`src/cvar_portfolio/q5_multiasset/`） | 交付 |
|---|---|---|
| T01 | `__init__.py, contracts.py, sources.py`；`configs/q5-stock-bond-gold.json` | 配置、来源与共享类型 |
| T02 | `market.py` | 日期轴、风险收益、报价状态与准入 |
| T03 | `signals.py` | 冻结评分、EMA、风险mask后Q5 |
| T04 | `regime.py, risk.py, calibration.py` | 因果状态、条件情景与固定预算 |
| T05 | `allocation.py, solver.py` | 最小偏离、现金及锁仓投影 |
| T06 | `execution.py` | 冻结订单、先卖后买与连续账户 |
| T07 | `monitor.py, accounts.py` | 八账户政策与事件循环 |
| T08 | `audit_inputs.py, audit_accounts.py, audit_risk.py` | 独立验收 |
| T09 | `evaluation.py, report.py` | 指标、配对区间与中文报告 |
| T10 | `pipeline.py`；三个新CLI脚本 | 预检、准备、有限运行、封存 |
| T11 | 新集成测试与工程证据 | 合成整链路及未来扰动验收 |
| T12 | 研究产物与中文报告 | 八账户有限运行及维护更新 |

T01→T02→T03；T04依赖T01/T02、独立于股票alpha评分；T05依赖T01/T04；T06依赖T01/T02；T07集成T03—T06；T08/T09依赖输出契约；T10集成；T11全部工程通过后才进入T12。计划阶段不分派实施代理。

### 0.4 持久化文件契约

以下路径相对单次运行根目录；T02—T07生产，T08独立读取。日期字段统一YYYYMMDD整数，代码字符串；JSON的非有限指标写null并附原因，不输出NaN字面量。每个表有schema_version和排序键清单。

| 文件 | 必需内容 |
|---|---|
| `config.json,source_manifest.json,environment.json` | 冻结参数、来源/代码/模型SHA及环境，不包含API凭证 |
| `inputs/calendar.csv` | date、is_weekly_signal、execution_date、information_time、calendar_basis |
| `inputs/prices.parquet` | date、code、class、research_price、available_at、price_basis、source_sha256；缺失保持显式 |
| `inputs/quote_status.parquet` | date、code、can_buy、can_sell、reason、代理所用OHLC/量额/方向及verified=false |
| `inputs/scores.parquet` | date、code、三模型预测、raw_score、ema_score、risk_eligible、exclusion_reason、rank、q5_weight、warmup_only |
| `inputs/states.parquet,hmm_fits.json` | date、p_low/p_normal/p_stress、rule_score、hybrid_stock、single_cap、fit_cutoff及拟合记录 |
| `calibration/points.csv,budget.json` | 所有计划校准点、预热状态、各点CVaR及scenario_ref；固定B、日期与计算/来源哈希 |
| `accounts/<arm>/targets.jsonl` | signal_date、execution_date、q/base、逐资产目标、类别权重、active_cash、单股/股票边界、certificate_ref、risk_ref |
| `accounts/<arm>/risk/<date>.npz` | 订单决策时codes、区间起止日期、R、p、固定项及B，供成交后冻结情景复核 |
| `accounts/<arm>/monitor-risk/<date>.npz` | 当日监测所用codes/区间/R/p及实际权重，明确与订单情景不同 |
| `accounts/<arm>/orders.csv,fills.csv` | 日期、code、order_id、origin、requested_delta、filled_delta、unfilled_delta；成交价/额/fee、拒单原因及现金缩单比例 |
| `accounts/<arm>/positions.parquet,ledger.csv` | 每日实际units/value/weight，cash/nav/pretrade_nav/previous_nav/daily_return/fees，保留零成交日 |
| `accounts/<arm>/events.csv,solver.jsonl` | 事件ID、首次触发/持续/解除、两种excess、纠偏链；每次求解状态、残差、证书及重试参数 |
| `accounts/<arm>/status.json` | pending/running/completed/failed、截止日及失败原因；不能用截断结果冒充完成 |
| `audits/*.json,metrics.json,annual_metrics.csv,comparisons.json,report.md,manifest.json,status.json` | 独立核验、指标与状态、完整清单及最终完成证据 |

空成交/事件表也写入带列名的空文件。指向未知风险快照或存在未入清单的决定文件视为完整性失败。字段细分可以增加，但不得移除上述信息或在多个表中使用同名不同单位的字段。

## 1. 公共配置、数据类型与命令约定

T01创建的JSON至少固定以下内容；来源路径/哈希使用§0.2精确值逐项写入`sources`对象，不能留空或用运行时新哈希自动替换预期值。

```json
{
  "version": "q5_stock_bond_gold_v1",
  "mode": "local_research_unverified",
  "data_certified": false,
  "promotion_allowed": false,
  "live_execution": false,
  "start": "2024-01-02",
  "end": "2026-09-30",
  "calibration_start": "2023-01-01",
  "calibration_end": "2023-12-31",
  "etf_history_start": "2022-01-04",
  "initial_cash": 1000000.0,
  "cost_per_side": 0.0005,
  "unit_step": 0.00000001,
  "cash_return": 0.0,
  "available_time": "18:00:00+08:00",
  "ema_span": 15,
  "membership_buffer": 2.25,
  "vol_window": 60,
  "vol_ddof": 1,
  "vol_floor": 0.00000001,
  "risk_window": 252,
  "alpha": 0.95,
  "uniform_fraction": 0.5,
  "max_weight_multiple": 4.0,
  "budget_statistic": "median",
  "budget_multiplier": 1.0,
  "risk_tolerance": 0.000002,
  "cash_tolerance": 0.00000001,
  "turnover_cap": null,
  "single_stock_cap_anchors": [0.05, 0.04, 0.03],
  "arms": ["T", "G", "S", "B0", "B1", "R0", "R1", "R2"],
  "annualization": 252,
  "bootstrap": {"block": 20, "replicates": 1000, "seed": 20261121},
  "sources": {
    "q5_manifest": {"path": "artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble/configs/files.sha256.json", "sha256": "540b0732d3de9df58e75ca1bc8052633f009c167b101ae93c613d1eb7a45d66f"},
    "q5_strategy": {"path": "artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble/configs/strategy.json", "sha256": "1bbd3a5a065c976a5dc260163d37d706a37c48745f7272979a2f3ad1857cb2cd"},
    "stocks": {"path": "E:/AI+风险管理/数据/A股数据集.parquet", "sha256": "9a40491c6c71129a7ff5a23b700878d5e5f536a028e9ac49fb47805a18d00185"},
    "benchmark": {"path": "E:/AI+风险管理/数据/01_A500_Index_Daily.xlsx", "sha256": "d7eb36b40b36e151fa0b1b69b1ba91c8cecae318bbb8c0f256c51aea1062ff75"},
    "etf_manifest": {"path": "artifacts/multiasset-baselines/unified-v1/manifest.json", "sha256": "ad39098df96a55f2b279d378d5d79c28844c8b897097534360d6818c2435c73a"},
    "etf_prices": {"path": "artifacts/multiasset-baselines/unified-v1/unit_prices.csv", "sha256": "10f9102b677e6768ae8c96cdbb00744fd794035dc7868c0e846e21062bfc146f"},
    "etf_calendar": {"path": "artifacts/multiasset-baselines/unified-v1/calendar.csv", "sha256": "0743ea33d385957d625e79b1f471e82d80267648ada994c9a9b55bf2371bfa8b"},
    "treasury_levels": {"path": "artifacts/q5-source-acquisition/20261117-231821/history-audit-v1/treasury_aligned_stock_observed_dates.csv", "sha256": "9a892aab5f71ec394cb1518be5a71e6401f2b3b8e2e878e12b56bcb92baa05bc"},
    "treasury_manifest": {"path": "artifacts/q5-source-acquisition/20261117-231821/history-audit-v1/manifest.json", "sha256": "cbec360258255448546912e877ea580930adb0e2092204aa2f984c97689b8ff8"}
  }
}
```

配置中`null`专指批准取消换手硬上限，不表示遗漏。原模型权重、输入列、HMM常量从绑定原配置/源码读取并断言与设计一致，不复制成易漂移的第二套模型配置。

公共类型在T01定义。以下是核心字段的完整骨架，校验由contracts函数完成；数组为只读拷贝，编码排序固定，禁止对共享输入就地修改。

```python
from dataclasses import dataclass
from pathlib import Path
import numpy as np

class ResearchError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code

@dataclass(frozen=True)
class MarketPanel:
    dates: np.ndarray
    codes: tuple[str, ...]
    classes: tuple[str, ...]
    prices: np.ndarray
    can_buy: np.ndarray
    can_sell: np.ndarray
    metadata: dict

@dataclass(frozen=True)
class SignalPanel:
    dates: np.ndarray
    codes: tuple[str, ...]
    raw_scores: np.ndarray
    ema_scores: np.ndarray
    risk_eligible: np.ndarray
    ranks: np.ndarray
    q5: np.ndarray

@dataclass(frozen=True)
class RiskWindow:
    start_dates: np.ndarray
    end_dates: np.ndarray
    codes: tuple[str, ...]
    returns: np.ndarray
    probabilities: np.ndarray

@dataclass(frozen=True)
class AllocationProblem:
    codes: tuple[str, ...]
    classes: tuple[str, ...]
    base: np.ndarray
    mapping: np.ndarray
    fixed: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    scenarios: np.ndarray
    probabilities: np.ndarray
    equity_cap: float
    single_cap: float
    budget: float | None
    active_categories: tuple[bool, bool, bool]

@dataclass(frozen=True)
class AllocationResult:
    codes: tuple[str, ...]
    weights: np.ndarray
    category_weights: np.ndarray
    cash: float
    diagnostics: dict

@dataclass(frozen=True)
class AccountState:
    date: int
    units: dict[str, float]
    cash: float
    previous_nav: float

@dataclass(frozen=True)
class FrozenOrder:
    signal_date: int
    execution_date: int
    delta: dict[str, float]
    origin: str
    risk_ref: str
    active_cash_target: float

@dataclass(frozen=True)
class FillResult:
    state: AccountState
    fills: tuple[dict, ...]
    orders: tuple[dict, ...]
    ledger: dict
```

日期轴统一为整数YYYYMMDD；`MarketPanel.prices`是研究数量计价轴，不给原因子模型替换原报价。`classes`取`stock/treasury/gold/calibration`，510300只在校准子面板内，不允许进入交易映射。`mapping`为资产数×3，依次股票篮子/债/金；`fixed`是Q5外锁仓占净值权重，篮子内锁仓用lower/upper约束，禁止重复固定。

`RiskWindow`按区间终点排列，252行，无缺失；`AccountState.units`不得省略仍有正数量的旧仓。`FrozenOrder.delta`是信号时冻结的有符号申请量，不是用成交时价格重算的目标权重。

实施测试命令统一在仓库根目录执行；`artifacts/q5-stock-bond-gold-engineering`父目录由T01创建，pytest临时目录为其独占子目录，不清理其他任务目录：

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& ./.venvs/q5-replay/Scripts/python.exe -m pytest tests/unit/test_q5ma_contracts.py -q -p no:cacheprovider --basetemp artifacts/q5-stock-bond-gold-engineering/tmp-t01
```

后续任务更换测试文件与`tmp-tNN`，不要复用正在运行的目录。不向原包写`__pycache__`。本计划中的命令为实施步骤，当前没有执行这些测试或新CLI。

## T01：冻结配置、来源核验与共享契约

**Files:** 新建`configs/q5-stock-bond-gold.json`、`src/cvar_portfolio/q5_multiasset/{__init__,contracts,sources}.py`、`tests/unit/test_q5ma_contracts.py`。不修改旧数据入口。

**Interfaces:** `validate_config(cfg: dict) -> dict`返回校验后的副本；`bind_sources(cfg: dict, repo: Path) -> dict`返回来源路径/哈希/环境/原包核验记录；`load_reference(bundle: Path)`返回含`predict,model,regime,allocator`四个已核验子模块的`types.SimpleNamespace`；`reserve_run(root: Path, run_id: str) -> Path`只创建不存在的独占运行目录。使用§1所有公共类型。

- [x] **1. 写失败测试。** 从JSON读入配置，参数化修改费率、窗口、账户列表、模式及turnover_cap，分别断言拒绝；再测试源哈希不符、路径逃逸和已存在运行目录。

```python
import json
from pathlib import Path
import pytest
from cvar_portfolio.q5_multiasset.contracts import validate_config, ResearchError

def test_reject_changed_protocol():
    cfg = json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    cfg['risk_window'] = 251
    with pytest.raises(ResearchError, match='risk_window'):
        validate_config(cfg)
```

- [x] **2. 运行失败测试。** 使用§1命令，预期因新模块/函数未实现失败；不把环境缺依赖当成业务测试通过。
- [x] **3. 实现契约及绑定。** 创建§1配置/类型，来源清单SHA逐项对比；再遍历原包files.sha256.json核验模型和源码。原包导入前检查`sys.modules`中已加载的q5risk路径，冲突则报错；调用方临时增加包父目录，不永久改系统路径。使用以下边界与配置校验模式：

```python
from pathlib import Path
from .contracts import ResearchError

def reserve_run(root: Path, run_id: str) -> Path:
    root = root.resolve()
    if not run_id or Path(run_id).name != run_id or ':' in run_id:
        raise ResearchError('OUTPUT_PATH', 'invalid run_id')
    target = (root / run_id).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ResearchError('OUTPUT_PATH', 'output escapes root')
    target.mkdir(parents=True, exist_ok=False)
    return target
```

固定源路径不能由不可信清单中的`../`扩展，原包清单项使用已有`contained`校验。绑定环境版本、代码版本、配置哈希；没有数据认证证据时只允许未认证模式。原始表大文件SHA按流式读取；记录它与先前登记的关系，不因不符更新预期值。
- [x] **4. 运行通过检查。** 合法配置通过，任何固定金融参数变化失败；同一输出ID二次创建失败。输出路径根允许值只能来自仓库内固定`artifacts/q5-stock-bond-gold`。
- [x] **5. 提交。** 仅提交本任务四类文件及测试：`git commit -m "feat: bind Q5 multiasset research contract"`。产物与环境文件不提交。

## T02：同步市场数据、区间收益与风险准入

**Files:** 新建`market.py`和`tests/unit/test_q5ma_market.py`。

**Interfaces:** `load_market(cfg: dict, bindings: dict) -> tuple[MarketPanel, dict]`，第二项是原股票quotes/eligible/起点returns/dates/codes/benchmark的只读推理输入；`end_returns(prices: np.ndarray) -> np.ndarray`；`history_mask(returns: np.ndarray, window: int=252) -> np.ndarray`；`window_at(panel: MarketPanel, day: int, codes: tuple[str,...], probabilities: np.ndarray) -> RiskWindow`。

- [x] **1. 写失败测试。** 风险收益必须按终点对齐；未来扰动不改变前缀；缺日不能压缩窗口；252条收益需253个价格；已持仓缺价失败，未持仓不合格记录原因。

```python
import numpy as np
from cvar_portfolio.q5_multiasset.market import end_returns, history_mask

def test_endpoint_alignment_and_history():
    p = np.array([[100.], [110.], [99.]])
    r = end_returns(p)
    assert np.isnan(r[0, 0])
    np.testing.assert_allclose(r[1:, 0], [.1, -.1])
    mask = history_mask(r, window=2)
    assert mask[:, 0].tolist() == [False, False, True]
    r[1, 0] = np.nan
    assert not history_mask(r, window=2)[2, 0]
```

- [x] **2. 运行`test_q5ma_market.py`，预期新接口未实现失败。**
- [x] **3. 实现日期轴及收益。** ETF参考日历按绑定calendar读取；股票HMM保留2016起的既有观察轴，2022后与ETF日历逐项检查，不用inner join删日。股票原close用于研究价格，ETF采用绑定unit_prices；代码新增或全历史无效不影响过去资格。实现核心区间计算：

```python
import numpy as np

def end_returns(prices):
    p = np.asarray(prices, dtype=float)
    if p.ndim != 2:
        raise ValueError('prices must be date by asset')
    out = np.full(p.shape, np.nan)
    good = np.isfinite(p[1:]) & np.isfinite(p[:-1]) & (p[1:] > 0) & (p[:-1] > 0)
    np.divide(p[1:], p[:-1], out=out[1:], where=good)
    out[1:][good] -= 1.0
    return out

def history_mask(returns, window=252):
    valid = np.isfinite(returns)
    cs = np.vstack([np.zeros((1, valid.shape[1]), dtype=np.int64),
                    np.cumsum(valid, axis=0, dtype=np.int64)])
    out = np.zeros_like(valid)
    if len(valid) >= window:
        out[window-1:] = cs[window:] - cs[:-window] == window
    return out
```

实际风险区间终点t使用`returns[t-251:t+1]`，起点为对应价格日期前一日；首行NaN自然阻止不足历史。固定ETF/指数历史缺失直接失败。原`prepared_market`起点矩阵只传原HMM，不与新终点矩阵混用。只读当前OHLC/量额和原冻结一字板代理产生买卖方向标记；ETF沿已有正成交量/额代理，逐项标未认证；未知状态不能伪造成已认证停牌。
- [x] **4. 通过检查。** 保存`calendar_audit.json`、数据来源/单位/价格基准/available_at列及缺失原因；`window_at`要求全部请求资产完整，不删除旧仓列。测试含零真实收益、无效价格、乱序与重复代码日期。
- [x] **5. 提交。** `git commit -m "feat: align causal Q5 and ETF risk histories"`。

## T03：冻结推理与风险mask后的Q5成员

**Files:** 新建`signals.py`、`tests/unit/test_q5ma_signals.py`。

**Interfaces:** `infer_scores(reference, inputs: dict, rows: np.ndarray, scratch: Path) -> np.ndarray`；`ema_panel(scores: np.ndarray, session_rows: np.ndarray, span: int=15) -> np.ndarray`；`build_signals(reference, scores: np.ndarray, rows: np.ndarray, dates: np.ndarray, codes: tuple[str,...], eligible: np.ndarray) -> SignalPanel`。

- [x] **1. 写失败测试。** 所有股票通过新风险mask时，新EMA＋span=1 Q5必须与原`q5_panel(scores, rows, span=15, buffer=2.25)`同分数/成员/权重；某股历史不足期间，不能重置该股原EMA，再次合格时应保留原评分状态。

```python
import numpy as np
from cvar_portfolio.q5_multiasset.signals import ema_panel

def test_ema_is_computed_before_risk_filter():
    scores = np.array([[0., 2.], [8., 2.], [8., 2.]])
    ema = ema_panel(scores, np.array([10, 11, 12]))
    np.testing.assert_allclose(ema[:, 0], [0., 1., 1.875])
    mask = np.array([[False, True], [False, True], [True, True]])
    filtered = np.where(mask, ema, np.nan)
    assert filtered[2, 0] == 1.875
```

- [x] **2. 运行`test_q5ma_signals.py`确认失败。** 原参考比较使用T01核验后的包；合成评分测试不启动真实推理。
- [x] **3. 实现推理适配与信号。** 仅调用冻结`model_scores`，按原float类型和加权顺序融合，缓存每个模型原始输出及融合值。不把风险mask传给原模型预处理。EMA逐日更新有限评分、无效评分清该股EMA、日期断档清全部EMA；然后调用原Q5函数：

```python
import numpy as np

def ema_panel(scores, session_rows, span=15):
    values = np.asarray(scores, dtype=float)
    state = np.full(values.shape[1], np.nan)
    out = np.full_like(values, np.nan)
    alpha = 2.0 / (span + 1)
    for i, row in enumerate(values):
        if i == 0 or session_rows[i] != session_rows[i-1] + 1:
            state.fill(np.nan)
        valid = np.isfinite(row)
        old = state[valid]
        state[valid] = np.where(np.isfinite(old), alpha*row[valid]+(1-alpha)*old, row[valid])
        state[~valid] = np.nan
        out[i] = state
    return out
```

`build_signals`对EMA施加`eligible & isfinite(ema)`，调用`reference.model.q5_panel(masked_ema, rows, span=1, buffer=2.25)`并保存rank/q；空合格池报`EMPTY_POOL`。评分预热rows覆盖2022-01-04至评价末的已绑定股票观察日期；先计算原评分及EMA，再从ETF也具备252条历史的日期开始组合成员状态，不能把更早全空风险mask交给原q5_panel导致空池异常。预热评分及集合状态在2023可计算但仅初始化，绝不进入预算或前向业绩。不得把原运行`days-1`的默认请求直接照搬到新日度监测日期；每行score明确绑定其实际信号日。
- [x] **4. 通过检查。** 加入边界同分分数质量、断档、缺预测、某股恢复资格、未来新增代码及未来价格扰动测试。预热不足行标warmup_only、不生成目标；正式成员状态开始后确认新q权重和为1，且每个正权重股票具备完整252条风险历史。
- [x] **5. 提交。** `git commit -m "feat: preserve frozen alpha while filtering Q5 risk history"`。

## T04：HMM状态、条件风险与事前固定预算

**Files:** 新建`regime.py,risk.py,calibration.py`、`tests/unit/test_q5ma_risk.py`。

**Interfaces:** `build_states(reference, inputs: dict) -> tuple[pd.DataFrame,pd.DataFrame]`返回state/fits；`conditional_probabilities(reference, states: pd.DataFrame, dates: np.ndarray, day: int) -> np.ndarray`；`weighted_cvar(losses: np.ndarray, probabilities: np.ndarray, alpha: float=.95) -> float`；`inverse_vol(returns60: np.ndarray) -> np.ndarray`；`calibrate(panel: MarketPanel, states: pd.DataFrame, cfg: dict, reference) -> tuple[float,pd.DataFrame]`。

- [x] **1. 写失败测试。** 非均匀场景的分数尾部质量必须精确；校准日期不能延伸2024；2023早期历史不足可预热，内部缺失不能跳过。

```python
import numpy as np
import pytest
from cvar_portfolio.q5_multiasset.risk import weighted_cvar

def test_fractional_weighted_tail():
    assert weighted_cvar(np.array([.2,.1,0.]), np.array([.02,.04,.94])) == pytest.approx(.14)
```

- [x] **2. 运行`test_q5ma_risk.py`确认失败。**
- [x] **3. 实现状态适配和风险。** 调用原`market_features`时仅用原起点收益；接着原`rolling_probabilities`和规则逻辑，不使用`alert_quality`未来标签。保存每次拟合截止、所用种子、旧拟合保留标志和原概率。风险函数独立实现：

```python
import numpy as np

def weighted_cvar(losses, probabilities, alpha=.95):
    loss, p = np.asarray(losses, float), np.asarray(probabilities, float)
    if loss.ndim != 1 or p.shape != loss.shape or not 0 < alpha < 1:
        raise ValueError('invalid risk shape or alpha')
    if not np.isfinite(loss).all() or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('invalid risk values')
    if not np.isclose(p.sum(), 1., rtol=0., atol=1e-12):
        raise ValueError('probability sum')
    order = np.argsort(-loss, kind='stable')
    mass = 1-alpha
    tail = np.diff(np.minimum(np.r_[0., np.cumsum(p[order])], mass))
    return float(tail @ loss[order] / mass)
```

`inverse_vol`只接收60×活动类别收益，用ddof=1，任何std≤1e-8失败；不为未启用类别填零进入逆波动。校准三ETF固定1/3，遍历2023所有预定周频日期，预热期之外任一不完整即失败；记录合格点和每个CVaR，再计算`float(np.quantile(values,.5,method='linear'))`，须有限且>0。锁定预算与来源哈希后才允许评价指标阶段。
- [x] **4. 通过检查。** 扰动2024后行情/概率不得改变预算；截断HMM输入不得改变前缀已过滤状态；概率最终和1、至少均匀保护且每项≤4/252。对照原cvar验证正常随机小矩阵，独立手算验证极端例子。
- [x] **5. 提交。** `git commit -m "feat: calibrate causal conditional CVaR budget"`。

## T05：最小偏离配置、不可行证据与现金分支

**Files:** 新建`allocation.py,solver.py`、`tests/unit/test_q5ma_allocation.py`。

**Interfaces:** `make_problem(snapshot: dict, window: RiskWindow, state: AccountState, cfg: dict, arm: str) -> AllocationProblem`；`project(problem: AllocationProblem) -> AllocationResult`；`assemble_qp(problem: AllocationProblem, phase: str, cash_bound: float|None=None) -> dict`；`solve_qp(model: dict) -> dict`。model含`P,q,A,b,equality_rows`，全部float64及CSC矩阵；solve输出状态、x、z、primal/dual目标、残差和每次尝试。

- [x] **1. 写失败测试。** 已可行基础目标不变；股票帽/单股帽约束；纯国债也超预算时需现金；旧仓锁定不能重复计算；数值异常不能触发现金。下面是完整的三资产最少现金测试构造：

```python
import numpy as np
import pytest
from cvar_portfolio.q5_multiasset.contracts import AllocationProblem
from cvar_portfolio.q5_multiasset.allocation import project

def test_minimum_cash_when_all_invested_assets_exceed_budget():
    p = AllocationProblem(
        codes=('stock','bond','gold'), classes=('stock','treasury','gold'),
        base=np.array([.2,.6,.2]), mapping=np.eye(3), fixed=np.zeros(3),
        lower=np.zeros(3), upper=np.ones(3),
        scenarios=np.tile([-.02,-.005,-.01], (252,1)),
        probabilities=np.full(252,1/252), equity_cap=1., single_cap=1.,
        budget=.004, active_categories=(True,True,True))
    out = project(p)
    assert out.cash == pytest.approx(.2, abs=2e-6)
    assert out.weights[1] == pytest.approx(.8, abs=2e-6)
    assert out.diagnostics['full_infeasible_verified'] is True
```

- [x] **2. 运行`test_q5ma_allocation.py`确认失败。** 此任务只用合成情景，不读取实际评价绩效。
- [x] **3. 实现QP与证书。** 令可变类别配置v为3维，`x=Mv+f`为逐资产权重，C为3×资产数的类别求和矩阵，`w=Cx`。二次目标为`||CMv+Cf-base||²`，因此`P_v=2(CM)'(CM)`、`q_v=2(CM)'(Cf-base)`；其余变量目标系数为0。变量顺序为`v_stock,v_bond,v_gold,cash,eta,u_1..u_252`；无CVaR的R0/B0/B1不创建eta/u，避免无约束自由变量。

资金约束`sum(Mv+f)+cash=1`；未启用类别v=0；lower≤Mv+f≤upper；股票总和≤equity_cap；逐股票x_i≤single_cap。旧仓在Q5外放f，在Q5内仅限制lower/upper。原持仓还可卖但退出Q5时目标为0；不能用旧桶缓冲隐式改变当期q。

每条风险行：`-(R_s M)v - eta - u_s <= R_s f`，`-u_s<=0`；`eta + p'u/.05 <= B`。先cash=0求正常QP；经证据确认满仓不可行后，解除cash=0、目标改为min cash；获得c*后加`cash<=c*+1e-8`恢复二次目标。风险预算始终为B。使用本机Clarabel标准形`Ax+s=b`：等式用ZeroCone，其余≤约束用NonnegativeCone。

```python
import numpy as np

def verified_farkas(A, b, z, equality_rows, tolerance=2e-6):
    z = np.asarray(z, float)
    if not np.isfinite(z).all() or np.linalg.norm(z) == 0:
        return False
    z = z / np.linalg.norm(z)
    return bool(np.max(np.abs(A.T @ z)) <= tolerance
                and np.min(z[equality_rows:], initial=0.) >= -tolerance
                and float(b @ z) < -tolerance)
```

证书函数必须与`PrimalInfeasible`状态及已绑定模型矩阵共同使用；同时记录归一尺度和残差。可另做满仓最小风险线性问题：只有合格dual lower bound>B+容差且残差通过才认定风险不可行，不能只看某个primal候选风险值。数值首轮设置`max_iter=200,tol_gap_abs=tol_gap_rel=tol_feas=1e-9`，同问题一次重解改为400/1e-10；两次均不改金融约束。可行解的独立风险仍按2e-6复核；`AlmostSolved`不能只凭状态通过。
- [x] **4. 通过检查。** 明确区分`DATA_ERROR/NUMERICAL_FAILURE/FULL_INFEASIBLE/CASH_INFEASIBLE`；最少现金验证原目标两阶段顺序；风险层不能增加active_categories以求可行。测试100%国债、零黄金、锁仓超过股票帽、同股固定项重复计入、概率无效和错误Farkas证书。
- [x] **5. 提交。** `git commit -m "feat: project multiasset weights with verified CVaR constraints"`。

## T06：冻结数量订单与跨日账户

**Files:** 新建`execution.py`、`tests/unit/test_q5ma_execution.py`。

**Interfaces:** `make_order(state: AccountState, result: AllocationResult, prices: dict[str,float], can_buy: dict[str,bool], can_sell: dict[str,bool], execution_date: int, origin: str, risk_ref: str, cfg: dict) -> FrozenOrder`；`execute_order(state: AccountState, order: FrozenOrder|None, prices: dict[str,float], can_buy: dict[str,bool], can_sell: dict[str,bool], day: int, cfg: dict) -> FillResult`；`mark_weights(state: AccountState, prices: dict[str,float]) -> tuple[float,dict[str,float]]`。make_order的交易状态仅为信号时已知值，execute_order使用执行当日值，禁止将后者提前传入前者。

- [x] **1. 写失败测试。** 同一信号订单不因次日价格变化而改变申请量；无法卖出不提供资金；买入现金不足只能缩单；费用后NAV守恒；原旧仓哪怕目标为0仍在未成交账户中。

```python
from cvar_portfolio.q5_multiasset.contracts import AccountState, FrozenOrder
from cvar_portfolio.q5_multiasset.execution import execute_order

def test_unsold_stock_cannot_fund_gold():
    s = AccountState(20240102, {'stock': 100.}, 0., 100.)
    o = FrozenOrder(20240102, 20240103, {'stock': -100., 'gold': 100.},
                    'weekly', 'risk/20240102.npz', 0.)
    cfg = {'cost_per_side': .0005, 'unit_step': 1e-8}
    r = execute_order(s, o, {'stock':1.,'gold':1.},
                      {'stock':False,'gold':True}, {'stock':False,'gold':True},
                      20240103, cfg)
    assert r.state.units['stock'] == 100.
    assert r.state.units.get('gold',0.) == 0.
    assert r.state.cash == 0.
```

- [x] **2. 运行`test_q5ma_execution.py`确认失败。**
- [x] **3. 实现先卖后买。** 信号时以NAV×目标权重/当日研究价格得到理想数量；根据可卖下界保护锁仓，单位变化向零截断到步长。先用信号价进行一次机械费用/资金模拟，减少超现金买量后冻结delta；不凭模拟价重选q或修改已批准风险预算。执行时只能按已冻结delta卖出、买入，缺少某持仓估值先报错，不依赖NaN矩阵乘法漏计。

```python
import numpy as np

def capped_buys(requested, prices, cash, fee, step):
    requested = np.asarray(requested, float)
    required = float(requested @ prices) * (1+fee)
    scale = min(1., max(0., cash) / required) if required > 0 else 1.
    actual = np.floor(requested * scale / step) * step
    return actual, scale
```

逐笔计`fee=abs(quantity)*price*.0005`。记录`pretrade_nav,nav,cash,fees,daily_return`以及每笔申请/成交/未成交量、方向代理原因、信号/执行日期。未成交指令本次到期，不暗中延续；后续纠偏可生成新订单。实际数量保留正的微小残余，不静默删除；若清除数值残差，须作为显式金额/数量调整记录并守恒。核心恒等式：`post_nav=pre_nav-fees`且`cash>=-1e-7`，金额核验容差`max(1e-6,abs(nav)*1e-12)`。
- [x] **4. 通过检查。** 下一日大幅涨跌、部分卖单拒绝、锁仓不被统一缩放、无订单估值、首次建仓费用、交易最后一天和终止清仓全部覆盖。现金收益固定0，任何已有股票未入选也继续逐日估值。
- [x] **5. 提交。** `git commit -m "feat: execute frozen multiasset research quantities"`。

## T07：每日监测、事件状态机与八账户策略

**Files:** 新建`monitor.py,accounts.py`、`tests/unit/test_q5ma_monitor.py`。

**Interfaces:** `observe_event(previous: dict|None, day: int, order_excess: float|None, current_excess: float, tolerance: float) -> dict`；`decision_reason(arm: str, weekly: bool, event: dict) -> str|None`；`run_account(arm: str, panel: MarketPanel, signals: SignalPanel, states: pd.DataFrame, budget: float, cfg: dict, output: Path) -> dict`。

- [x] **1. 写失败测试。** R2的无成交日超限可触发次日纠偏；R1/R0只记录；周频和纠偏合并一份订单；未解除事件不得每天换新ID或重复累计成多次独立触发。

```python
from cvar_portfolio.q5_multiasset.monitor import decision_reason

def test_only_r2_responds_between_weekly_dates():
    event = {'active': True, 'triggered_today': True}
    assert decision_reason('R2', False, event) == 'risk'
    assert decision_reason('R1', False, event) is None
    assert decision_reason('R0', False, event) is None
    assert decision_reason('R2', True, event) == 'weekly_and_risk'
```

- [x] **2. 运行`test_q5ma_monitor.py`确认失败。**
- [x] **3. 实现事件与日序。** 使用已批准顺序：执行昨日订单→冻结场景成交复核→当日资料/状态更新→实时点风险复核→周频信号更新→最多一份新目标。事件保存首次触发日、两类excess、最大幅度、持续天数、纠偏订单ID及解除日。

```python
def decision_reason(arm, weekly, event):
    risk = arm == 'R2' and event['active']
    if weekly and risk:
        return 'weekly_and_risk'
    if weekly:
        return 'weekly'
    if risk:
        return 'risk'
    return None
```

纯T/G/S的目标分别为单资产或当前q，诊断不触发策略风控。B0/B1仅两活动类别，逆波动和投影都以对应二类目标为准，缺黄金不是一个零波动输入。R0也做非CVaR约束投影；R1仅周频加B；R2在普通日沿用最近q/base，使用当日风险情景和HMM限制纠偏。股票单股帽超限与CVaR超限分别记录；本版额外日常调仓触发仅由CVaR事件决定，不暗增第二套日频上限择时。

监测场景列必须包含实际旧仓与目标q的并集，必要时还包括订单决策场景的存档代码。初始现金账户可直接得到风险0；非零持仓缺历史则失败。冻结场景复核超限而新情景已合规则保留事件证据，新目标无有效数量变化时记录`no_trade_needed`。事件解除以当日当前风险合规且本日无新的冻结场景超限为准，历史违规不能删除。
- [x] **4. 通过检查。** 前缀价格扰动不影响过去订单；三账户共享signals但一个账户拒单不改变其他账户；信号后交易限制不回写旧目标；风险失败时保存截止真实账本，不强制清仓。调仓时HMM/单股上限参与可行性，冻结场景与更新场景标签始终区分。
- [x] **5. 提交。** `git commit -m "feat: add daily risk events and paired allocation accounts"`。

## T08：从持久化证据独立审计

**Files:** 新建`audit_inputs.py,audit_accounts.py,audit_risk.py`、`tests/unit/test_q5ma_audit.py`。

**Interfaces:** `audit_inputs(run: Path) -> dict`；`audit_account(account: Path, inputs: Path, cfg: dict) -> dict`；`audit_risk(account: Path, inputs: Path, cfg: dict) -> dict`。三个模块不得导入生产`allocation,solver,execution,risk,monitor`函数。

- [x] **1. 写失败测试。** 生成小型已知账户文件后篡改费用、持仓、概率、预算或信号日期，即使更新外层文件哈希，也必须由独立语义审计发现。

```python
import numpy as np
import pytest

def independent_tail(losses, p, alpha=.95):
    remaining, value = 1-alpha, 0.
    for i in sorted(range(len(losses)), key=lambda j: (-losses[j], j)):
        amount = min(remaining, p[i])
        value += amount * losses[i]
        remaining -= amount
        if remaining <= 1e-15:
            break
    assert remaining <= 1e-12
    return value / (1-alpha)

def test_audit_tail_reference():
    assert independent_tail(np.array([.2,.1,0]), np.array([.02,.04,.94])) == pytest.approx(.14)
```

- [x] **2. 运行`test_q5ma_audit.py`，先观察篡改文件未被检出的失败。** 不能只写上述手算通过测试而缺实际审计篡改测试。
- [x] **3. 实现独立重算。** 审计直接读取价格、期初数量、订单和成交，逐日重建现金与NAV；使用上述排序累积尾部算法校验CVaR，不调用生产向量化实现。独立验证当前q的历史情景、预算校准全部日期和中位数、条件权重公式、单股/类别/现金与锁仓限制。Q5审计从持久化原评分独立按定义更新EMA/缓冲，不能仅检查权重和。

审计输入须含：日期/代码顺序、原评分和mask、每期q/base、所有HMM概率及fit_cutoff、每份风险R/p、配置目标、求解证书、主动现金、逐日units/cash、请求与成交、事件链、完整来源和输出SHA。重建HMM因果时点及保存拟合参数的过滤结果；不要求审计重新选参数来“证明”相同似然结果。
- [x] **4. 通过检查。** 篡改原始来源、输出清单、内部文件内容和状态转换都被识别；数值容差不能隐藏超限。工程完整与金融约束是否始终满足分别输出，不把真实超限当作审计器错误或直接抹掉。
- [x] **5. 提交。** `git commit -m "feat: independently audit Q5 multiasset ledgers and risk"`。

## T09：评价、配对统计及中文报告

**Files:** 新建`evaluation.py,report.py`、`tests/unit/test_q5ma_evaluation.py`；输出报告目标`docs/Q5股债金分层配置回测报告.md`由T12才填结果。

**Interfaces:** `summarize_returns(returns: np.ndarray, annualization: int=252) -> dict`提供净收益核心指标，返回键含`realized_cvar95`；`evaluate(ledger: pd.DataFrame, positions: pd.DataFrame, fills: pd.DataFrame, events: pd.DataFrame, cfg: dict) -> dict`增加账户/暴露/事件指标；`paired_intervals(a: pd.DataFrame, b: pd.DataFrame, cfg: dict) -> dict`；`build_report(run: Path, out: Path) -> dict`。

- [x] **1. 写失败测试。** 零波动夏普为null而非无穷大；样本长度不整除尾部质量时CVaR正确；不同日期/失败截断账户不能自动inner join配对；几何年化与算术夏普分开。

```python
import numpy as np
from cvar_portfolio.q5_multiasset.evaluation import summarize_returns

def test_fractional_tail_expected_value():
    losses = np.r_[.10, .05, np.zeros(28)]
    mass = .05 * len(losses)
    expected = (.10 + .5*.05) / mass
    actual = summarize_returns(-losses)['realized_cvar95']
    assert np.isclose(actual, expected)
```

将该期望与`evaluate`的`realized_cvar95`比较；构造ledger时净值用`1000000*np.cumprod(1-losses)`、日收益为`-losses`，测试不能直接调用生产CVaR生成期望。
- [x] **2. 运行`test_q5ma_evaluation.py`确认接口与日期拒绝测试失败。**
- [x] **3. 实现统计与报告。** 日夏普`mean/std(ddof=1)*sqrt(252)`；实现CVaR为实际扣费日收益损失尾部；年化按完整期n日几何。配对循环区块索引两账户共用：

```python
import numpy as np

def paired_draws(n, block=20, repetitions=1000, seed=20261121):
    if n < 2:
        raise ValueError('insufficient paired observations')
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        starts = rng.integers(0, n, size=(n+block-1)//block)
        yield ((starts[:,None] + np.arange(block)) % n).ravel()[:n]
```

只报告R1−R0/R2−R1/R2−R0三项预定区间；Bootstrap样本零方差时记录无效计数，不补成0或反复抽到显著。提供全期/分年绩效、仓位分布、费用换手、超限与锁仓、预算校准、桥接归因、数据限制。图包括净值、回撤、股债金/现金仓位、预测CVaR对预算、纠偏与费用；逐资产收益贡献按实际期初数量×价格变化核算，费用另列，与总损益守恒。
- [x] **4. 通过检查。** 假数据夏普一升CVaR一坏时结论为权衡；两者改善但区间跨零不能写显著。失败账户只显示截止诊断及原因，不参加完整期排名。导出CSV/JSON及中文Markdown，工作簿/图表保留在artifacts。
- [x] **5. 提交。** `git commit -m "feat: report paired multiasset risk and return effects"`。

## T10：独占流水线、恢复边界和三个CLI

**Files:** 新建`pipeline.py`、`scripts/run_q5_multiasset.py`、`scripts/audit_q5_multiasset.py`、`scripts/report_q5_multiasset.py`、`tests/unit/test_q5ma_pipeline.py`。

**Interfaces:** `preflight(config: Path, out: Path) -> dict`；`prepare(out: Path) -> dict`；`run_matrix(out: Path) -> dict`；`audit_run(out: Path) -> dict`；`transition_allowed(before: str, after: str) -> bool`。CLI run接受`--phase preflight|prepare|run`及`--out`；只有preflight接受并冻结`--config`，后两阶段只读取已冻结副本，不接受改参数。

- [x] **1. 写失败测试。** 状态不能从preflight直跳completed，配置或预算SHA变化必须拒绝run；第二个进程不能共享同一运行目录；外部历史目录不得作为新out。

```python
from cvar_portfolio.q5_multiasset.pipeline import transition_allowed

def test_no_false_completion():
    assert not transition_allowed('preflight_passed', 'completed')
    assert not transition_allowed('failed', 'completed')
```

- [x] **2. 运行`test_q5ma_pipeline.py`确认状态封存测试失败。**
- [x] **3. 实现流水线。** preflight独占创建目录，核验来源/依赖/内存并写配置副本；prepare生成统一输入、冻结评分、因果状态和预算，一次共用；run按T,G,S,B0,B1,R0,R1,R2依次运行，逐账户独立状态。生产写文件使用原子临时文件＋replace，入口持有独占锁，输出清单路径受控。

```python
ALLOWED = {
    'preflight_passed': {'prepared', 'failed'},
    'prepared': {'running', 'failed'},
    'running': {'audited', 'failed'},
    'audited': {'completed', 'failed'},
    'completed': set(),
    'failed': set(),
}

def transition_allowed(before, after):
    return after in ALLOWED.get(before, set())
```

prepare前估算原报价数组、因子缓存和输出资源，记录可用内存及预计峰值；不足则先报资源失败，不偷偷缩股票池。八账户顺序处理、逐日持仓流式落盘，避免八份大行情副本。同一个运行的失败态不可改成成功；技术修复使用新run_id并关联原失败目录。已完成阶段可只读复用，前提是配置、代码、输入及完整输出哈希一致，不续写部分失败阶段。

run内部先独立审计账户与风险，再生成报告和最终清单，最后再次核对来源SHA并标completed。完成态只读审计允许验证；封存后报告重导出使用单独目录，不修改封存产物。报告生成失败也不能提前宣称完整交付。
- [x] **4. 通过检查。** 两次锁竞争、输出目录逃逸、伪造prepared状态、预算变更、用户中断与报告失败留痕都覆盖；原始数据/模型源码SHA前后相同。
- [x] **5. 提交。** `git commit -m "feat: seal finite Q5 multiasset experiment pipeline"`。

## T11：合成整链路与未来信息验收

**Files:** 新建`tests/integration/test_q5ma_end_to_end.py`、`tests/integration/test_q5ma_causality.py`及`tests/fixtures/q5ma/README.md`。合成数据在pytest临时目录生成，不提交大二进制文件。

**Interfaces:** 使用T01—T10已定义接口；测试夹具注入确定性评分/状态，不伪装真实本地模型结果。运行根配置标记`synthetic_engineering`仅作为测试夹具元数据，生产模式仍锁定未认证真实研究。

- [x] **1. 写失败测试。** 生成至少900个观察日、足够分散的20只合成股票、3个ETF和指数历史，包含Q5切换、黄金风险上升、国债也超预算、旧仓受限和跳价。小股票池合成q须满足单股上限，不能通过调低测试风险要求绕过约束。

```python
import numpy as np

def synthetic_prices(days=900, assets=24, seed=71):
    if assets != 24:
        raise ValueError('fixture requires 20 stocks and four reference assets')
    rng = np.random.default_rng(seed)
    scale = np.r_[np.full(20, .012), .01, .001, .013, .0012]
    ret = rng.normal(.0002, scale, size=(days-1, assets))
    return np.vstack([np.ones(assets), np.cumprod(1+ret, axis=0)])
```

20只股票指整个合成池，最高五分位可能仅4只，原单股帽将限制股票总仓位；应接受这一正确行为，不在集成测试中强行要求股票满仓。
- [x] **2. 运行新集成测试，观察遗漏行为导致的失败。** 准备合成评分与HMM状态单元之外，另安排一次原HMM在足够长合成市场特征上的技术拟合测试，不统计为金融alpha训练。
- [x] **3. 补齐跨模块接线。** 同一夹具跑八账户，比较截断输入与未来大幅扰动后的截点前候选、q、预算、过滤概率、订单和账本；run输入以固定日历为准，截断测试保留相同已知日程元数据，避免将最后一周标记变化误判为价格泄漏。改变未来样本不得重置历史EMA/Q5状态。

```python
def assert_prefix_equal(left, right, through):
    import pandas as pd
    a = left.loc[left.date <= through].reset_index(drop=True)
    b = right.loc[right.date <= through].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
```

浮点求解结果需要容差时另列专门断言并说明，不能对订单日期、代码和实际数量使用宽松相似度。对账和篡改审计必须调用独立入口，从落盘重建而非复用内存结果。
- [x] **4. 通过整体验收。** 运行`tests/unit/test_q5ma_*.py`、两个集成测试及既有`test_multiasset_baselines.py`相关回归；再运行合理范围的原Q5组件检查。记录真实命令、通过/失败数和资源，不写未执行的全仓全绿。源码变更后重验受影响部分；所有工程闸门通过再进入T12。
- [x] **5. 提交。** `git commit -m "test: verify causal multiasset execution and risk events"`，附工程证据索引，不提交临时目录。

## T12：一次有限本地研究、独立审计与成果交付

**Files:** 生产写入`artifacts/q5-stock-bond-gold/research-v1/`；新报告`docs/Q5股债金分层配置回测报告.md`、进度`docs/Q5股债金实施进度.md`；更新本计划、`AGENTS.md`、`README.md`、`docs/项目说明.md`、`docs/版本迭代记录.md`及计划索引。

**Interfaces:** 只调用T10冻结CLI与T08/T09独立入口，不在Notebook临时调整参数；真实源输入与八账户的完成状态逐一保存。

- [x] **1. 预检（已执行，资源阻断）。** 在T11通过且开始实施本计划后执行下列命令；如果research-v1已存在，先检查其状态，不能覆盖。新技术重试必须另取v2并记录与v1的关系。

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& ./.venvs/q5-replay/Scripts/python.exe scripts/run_q5_multiasset.py --phase preflight --config configs/q5-stock-bond-gold.json --out artifacts/q5-stock-bond-gold/research-v1
```

预期：来源与环境匹配、输出模式未认证、无参数搜索、无alpha训练；预检失败只产诊断。生产不改依赖、不变更数据/风险协议来绕过失败。
- [ ] **2. 准备并锁定预算。** 真实推理允许调用冻结模型，不调用fit；HMM按设计实际月度拟合。保存完整预测与成员流、因果情景、2023全部校准点和固定B。

```powershell
& ./.venvs/q5-replay/Scripts/python.exe scripts/run_q5_multiasset.py --phase prepare --out artifacts/q5-stock-bond-gold/research-v1
```

预期：prepared状态和只读预算证据。若数据缺口阻止完成，记录具体日期/资产/字段，不缩短评价区间或修改252日要求来生成结果。
- [ ] **3. 运行八账户。**

```powershell
& ./.venvs/q5-replay/Scripts/python.exe scripts/run_q5_multiasset.py --phase run --out artifacts/q5-stock-bond-gold/research-v1
```

依次T/G/S/B0/B1/R0/R1/R2。一个账户出现真实不可行时保存失败和截止账本，可继续不依赖该账户的其他冻结账户；总体结果为部分完成，失败账户不得参加完整期配对。若为代码或共享数据错误，停止依赖该问题的所有账户，修复后另开技术运行，不把失败算成新金融候选。
- [ ] **4. 完成态只读验收与导出。**

```powershell
& ./.venvs/q5-replay/Scripts/python.exe scripts/audit_q5_multiasset.py --out artifacts/q5-stock-bond-gold/research-v1
& ./.venvs/q5-replay/Scripts/python.exe scripts/report_q5_multiasset.py --run artifacts/q5-stock-bond-gold/research-v1 --out artifacts/q5-stock-bond-gold-reports/research-v1-report
```

核对来源未变、全期连续账本、所有风险超限/纠偏和现金记录、费用及归因守恒。目视检查净值/回撤/仓位/CVaR图与中文表格；确认三组核心配对及两个桥接比较没有混用旧费率、旧时间段或旧股票池。CVaR未触发或改善失败都是有效结果，不追加候选直至胜出。
- [x] **5. 交付并提交文档（交付阻断报告，不代表实证完成）。** 报告写明方法、数据假设、完整八账户状态、全期/年度指标、差异区间、暴露与费用归因、瓶颈及真实前向缺口；同步四份维护文档，逐项更新本计划勾选及证据路径。`git commit -m "docs: report finite Q5 stock bond gold research"`；无正式晋升，不推送/合并，不启动后台自动化。

## 2. 自审覆盖与执行交接

| 设计要求 | 对应任务 |
|---|---|
| 原模型保持、风险mask不改变原预处理 | T01/T03 |
| 同步端点、完整252日、历史Q5与实际收益区分 | T02/T03/T04/T08 |
| 因果HMM、2023固定预算、概率保护 | T04/T08/T11 |
| 60日逆波动、股票及单股上限、最小偏离 | T04/T05 |
| 最少现金、锁仓、证书、无放宽预算 | T05/T06/T08 |
| 次日固定数量、每边5bp、首日与末日规则 | T06/T07/T11 |
| 日常事件、无同价事后纠偏、对照不误触发 | T07/T08/T11 |
| 三核心＋五参照、统一账本及有限运行 | T07/T09/T10/T12 |
| 夏普/实现CVaR、费用暴露归因与非盲披露 | T09/T12 |
| 来源只读、原包不修改、失败证据不覆盖 | T01/T10/T12 |

计划自审检查：接口与公共类型跨任务一致；每个代码任务含可运行测试例子、实现核心算法及具体拒绝条件；代码块做语法静态检查，不能称新模块测试通过。源接口存在性及本机环境只读核对完成。计划交付时全部任务尚未执行、真实运行数0；当前进度以文末执行记录为准。

2026-11-21计划交付检查：22段Python示例通过AST解析，1份JSON示例解析并核对八账户/每边5bp/九项绑定来源，12任务及60步骤计数一致，计划与设计/讨论共11处本地链接有效。已确认新实现包及生产配置尚未创建；这些是文档检查，不是策略测试或实证验收。

执行方式可选：逐任务子代理实施并分阶段审查，或当前会话按任务顺序实施并设置检查点。只有开始执行后才应用对应执行技能；本轮不创建工作树、启动代理或运行训练/回测。


## 当前执行状态（2026-11-22）

T01—T11已逐项实施并经独立审查通过，377项限定相关检查通过。T12已真实预检但`research-v1`资源阻断，步骤2—4未执行，真实研究任务仍未完成；步骤5交付为现状/阻断报告，没有新金融指标。当前需求38.60 GiB可用内存及112.71 GiB磁盘，实测2.34/85.44 GiB，总内存15.73 GiB。不得缩池、缩窗口或降低门槛绕过失败。上文计划交付状态仅历史记录。详细证据见[实施进度](../../Q5股债金实施进度.md)及[研究状态报告](../../Q5股债金分层配置回测报告.md)。保留当前分支、失败制品和交接记录，不推送/合并，不启动自动化。

最终整合修复补记：`afb4912`补齐来源子依赖闭环、极值统计、目标换手/最差日与部分失败诊断；限定复审通过，四项全部闭合、无新增Critical/Important。修复后的159不同测试节点通过记录与原377项验收分开，不改T12资源阻断及未完成状态，不重跑旧真实预检。
