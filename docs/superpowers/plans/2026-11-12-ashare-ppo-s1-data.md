# S1：A 股 PPO 数据与状态实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 输出可审计、因果对齐的股债市场步骤、股票集合和状态特征，不训练模型。

**Architecture:** 新建 `cvar_portfolio.rl`，用显式数据契约控制真实输入；所有测试仅用合成数据，真实数据由独立 prepare 命令读取。

**Tech Stack:** Python、NumPy、Polars/PyArrow、PyYAML、pytest。

## Global Constraints

继承[总计划](2026-11-12-ashare-ppo-implementation.md)全部约束。所有下列路径相对 `github-project/`；命令在该目录执行。这里列出的文件尚未创建，代码块用于指导后续实现。

## Task 1：协议、类型与独立路径

**Files:** 新建 `src/cvar_portfolio/rl/__init__.py`、`contracts.py`、`config.py`；新建 `configs/rl/ppo-fixed-daily.yaml`；测试 `tests/unit/rl/test_config.py`、`test_contracts.py`。

**Interfaces:** `load_rl_config(path: Path) -> dict`、`assert_run_allowed(cfg: dict, phase: str) -> None`、`fingerprint(cfg: dict) -> str`；共享类型定义如下。数值数组在构造时复制并设只读，拒绝错维度和重复代码；状态/权重/有效风险矩阵拒绝非有限值。MarketStep 的执行期价格可在对应 valid=false 时保存 NaN 作为显式缺失，执行器不能据此成交或生成假收益；valid=true 的价格必须有限且为正。日期使用 ISO `YYYY-MM-DD` 字符串并验证。

```python
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PortfolioState:
    codes: tuple[str, ...]  # securities only; final security is bond ETF
    units: np.ndarray      # continuous proxy units, not certified real shares
    cash: float
    last_prices: np.ndarray
    nav: float
    peak: float
    mdd: float
    date: str

@dataclass(frozen=True)
class MarketStep:
    signal_date: str
    execution_date: str
    codes: tuple[str, ...]
    signal_close: np.ndarray
    next_open: np.ndarray
    next_close: np.ndarray
    can_buy: np.ndarray    # signal-time information only
    can_sell: np.ndarray
    open_valid: np.ndarray # execution-only; never included in observation
    close_valid: np.ndarray
    scenarios: np.ndarray # S x (len(codes)+1), final column cash=0

@dataclass(frozen=True)
class RiskRequest:
    codes: tuple[str, ...] # includes final CASH; securities match MarketStep
    target: np.ndarray
    pre_weights: np.ndarray
    returns: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alpha: float
    budget: float
    tolerance: float

@dataclass(frozen=True)
class RiskResult:
    status: str            # OPTIMAL, INFEASIBLE, SOLVER_FAILED, AUDIT_FAILED
    weights: np.ndarray | None
    cvar: float | None
    max_residual: float
    elapsed_s: float

@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    raw_action: np.ndarray
    old_log_prob: float
    reward: float
    value: float
    next_value: float
    terminated: bool
    truncated: bool
    asset_ids: tuple[str, ...]
```

- [ ] 写失败测试，确保训练授权不能由配置默认值隐式开启，三个成本/风险单位不会混淆。

```python
from pathlib import Path
import pytest
from cvar_portfolio.rl.config import load_rl_config, assert_run_allowed

def test_plan_cannot_start_real_training():
    cfg = load_rl_config(Path('configs/rl/ppo-fixed-daily.yaml'))
    assert cfg['cost_per_side'] == 0.0005
    assert cfg['alpha'] == 0.95
    with pytest.raises(PermissionError):
        assert_run_allowed(cfg, 'train')
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_config.py -q`，预期因新模块不存在而失败，确认没有读取真实数据。
- [ ] 实现配置与类型，按总计划复制已确认数值；增加以下执行字段。`false/UNSELECTED` 是有意的禁止执行状态，不允许默默变为默认股票池。

```yaml
schema_version: rl-v1
allow_real_training: false
allow_final_evaluation: false
universe: {mode: UNSELECTED, accepted: false}
data_contract_path: artifacts/rl/data_contract.json
stock_path: 'E:\AI+风险管理\数据\A股数据集.parquet'
bond_path: null
output_root: artifacts/rl
cost_per_side: 0.0005
alpha: 0.95
scenarios: 252
seed_list: [7, 17, 27]
numerical_tolerance: 0.000001
```

`load_rl_config` 只校验配置结构，不读取数据文件。`assert_run_allowed` 按 phase 检查训练/最终评估权限；prepare 检查池、数据契约及 bond_path。输出解析后必须位于 `artifacts/rl`，拒绝覆盖旧运行。fingerprint 覆盖配置内容、代码版本和数据契约哈希，授权变更也留痕。
- [ ] 运行 `python -m pytest tests/unit/rl/test_config.py tests/unit/rl/test_contracts.py -q`；增加路径穿越、重复证券、错误数组长度、未来日期边界和无效成本测试。
- [ ] 仅提交本任务文件，建议提交信息 `feat: 建立独立RL协议与执行入口校验`，同时追加版本记录。

## Task 2：股债代理数据契约与时间切分

**Files:** 新建 `src/cvar_portfolio/rl/data.py`；测试 `tests/unit/rl/test_data.py`、`tests/integration/rl/test_causality.py`。

**Interfaces:** `validate_evidence(evidence: dict) -> None`；`causal_prefix(frame: pl.DataFrame, as_of: str) -> pl.DataFrame`；`build_market_steps(frame: pl.DataFrame, codes: tuple[str, ...], start: str, end: str, scenarios: int) -> list[MarketStep]`。输入 canonical panel 列为 `date,code,open,high,low,close,volume,amt,turn` 及对应有效性列；只有 data.py 可读取原始列名并转换。

- [ ] 写失败测试，验证因果截断不受未来价格扰动影响。

```python
import polars as pl
from cvar_portfolio.rl.data import causal_prefix, validate_evidence
import pytest

def test_future_row_is_not_visible():
    frame = pl.DataFrame({'date':['2020-01-02','2020-01-03'],
                          'code':['A','A'], 'close':[10.,999.]})
    assert causal_prefix(frame, '2020-01-02')['close'].to_list() == [10.]

def test_missing_bond_evidence_fails_closed():
    with pytest.raises(ValueError, match='BOND_CONTRACT'):
        validate_evidence({'stock_proxy_ohlc_consistent':True})
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_data.py -q`，确认失败来自新接口。
- [ ] 实现切分和审计。用严格白名单读取列，先过滤开发日期≤2023-12-31，再构造特征；不把 `y_ret_1d` 读入训练面板。文件 SHA 可覆盖整文件字节，但开发阶段不对最终区间做统计/标签/指标计算。

```python
def causal_prefix(frame, as_of):
    return frame.filter(pl.col('date') <= as_of).sort(['date', 'code'])

def validate_evidence(evidence):
    if evidence.get('bond_contract_status') != 'verified_proxy':
        raise ValueError('BOND_CONTRACT')
    if evidence.get('stock_proxy_ohlc_consistent') is not True:
        raise ValueError('STOCK_RETURN_CHAIN')
    if evidence.get('return_source') != 'consistent_ohlc_ratio':
        raise ValueError('RETURN_SOURCE')
```

`verified_proxy` 必须由证据记录支持，不能代码自动勾选：含来源说明、产品身份、字段语义、日期范围、分红处理、文件哈希和审计人/步骤。股票同口径代理指数不等于认证真实价格；同一证券日内 OHLC 必须可比，跨日收益异常逐条记录。ETF 若使用总回报代理指数，开收盘必须同口径且不得再重复入账分红。没有可核验数据时返回明确失败，不合成替代。

场景来自同一日历的连续收盘收益，保留 252 个已知场景；不能跳过停牌后把跨多日收益冒充单日收益。仅预热阶段可以延迟首个有效步骤；从有效起点后必须保留每个交易日，不能跳过风险不完整的日子再拼成连续绩效。如果已有持仓失去可验证估值/风险场景，记录运行失败并停止；尚未持有的不可用资产按选池资格规则禁止新增，不能把无效场景填零后纳入优化。模型年度边界按既定三折，训练步骤的 execution_date 必须≤训练末日。
- [ ] 验证 `python -m pytest tests/unit/rl/test_data.py tests/integration/rl/test_causality.py -q`：增加未来高低价/成交量污染、分红重复计数、252 日不足延迟起点、数据文件读前读后哈希一致测试。
- [ ] 只提交新数据模块/测试及版本记录，建议 `feat: 增加股债收益链与因果数据校验`。

## Task 3：集合接口、固定池建议与持仓并集

**Files:** 新建 `src/cvar_portfolio/rl/universe.py`；测试 `tests/unit/rl/test_universe.py`。

**Interfaces:** `select_fixed_universe(frame: pl.DataFrame, cutoff: str, n: int=50, min_days: int=200) -> tuple[str,...]`；`asset_union(candidates: tuple[str,...], held: tuple[str,...], bond: str) -> tuple[str,...]`。固定选择函数只是一种可选适配器，正式 prepare 仍检查 `universe.accepted`。

- [ ] 写失败测试，保证退出候选的旧持仓仍进入风险/账本集合。

```python
from cvar_portfolio.rl.universe import asset_union

def test_incumbent_survives_candidate_exit():
    assert asset_union(('A','B'), ('Z','A'), 'BOND') == ('A','B','Z','BOND')
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_universe.py -q`。
- [ ] 实现确定性集合及只基于 cutoff 的选择。股票按代码排序，ETF 唯一放在最后，现金不属于该证券列表。

```python
def asset_union(candidates, held, bond):
    stocks = sorted((set(candidates) | set(held)) - {bond, 'CASH'})
    return tuple(stocks) + (bond,)
```

固定池建议：2016-12-31 截止，valid 为有限正 OHLC/volume/amt；每证券≥200 valid 日；按 valid 日成交额中位数降序、code 升序取 50。若不足 50 则报 `INSUFFICIENT_UNIVERSE`，不向未来取数、不降低门槛。成交额跨证券单位不可比时不允许执行流动性排序。上市/退市/行业标签缺失不伪造过滤；披露本地历史覆盖偏差。该建议未被用户选定，合成单测通过也不赋予正式选池权限。
- [ ] 加入 cutoff 后金额改成极大值仍不改变名单、并列确定性、候选外旧持仓禁止新增、相同输入乱序输出不变的测试；运行同一测试文件。
- [ ] 建议提交 `feat: 建立点时股票集合与旧持仓保留规则`。

## Task 4：日历对齐特征、标准化与状态

**Files:** 新建 `src/cvar_portfolio/rl/features.py`；新建 `configs/rl/features.yaml`；测试 `tests/unit/rl/test_features.py`。

**Interfaces:** `compute_daily_features(panel: pl.DataFrame) -> pl.DataFrame`；`fit_scaler(train_values: np.ndarray) -> dict`；`apply_scaler(values: np.ndarray, scaler: dict) -> tuple[np.ndarray,np.ndarray]`；`assemble_observation(stock_values, stock_masks, bond_values, bond_masks, market_values, market_masks, weights, account, permissions) -> np.ndarray`，所有输入为 NumPy 数组，拼接顺序见下。

- [ ] 写失败测试：验证集异常不得改变训练预处理，缺失值有独立掩码。

```python
import numpy as np
from cvar_portfolio.rl.features import fit_scaler, apply_scaler

def test_frozen_scaler_and_explicit_mask():
    scaler = fit_scaler(np.array([[1.,2.],[3.,4.],[5.,6.]]))
    before = repr(scaler)
    values, mask = apply_scaler(np.array([[1e9,np.nan]]), scaler)
    assert repr(scaler) == before
    assert np.isfinite(values).all()
    assert mask.tolist() == [[1.,0.]]
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_features.py -q`。
- [ ] 实现训练段每列 finite 值 1%/99% 缩尾界、缩尾后均值/总体标准差，零方差尺度取 1；推理使用冻结边界和参数，标准化后截到±5；缺失值在标准化后置 0 并令 mask=0，整列无训练值则报错。

```python
def apply_scaler(values, scaler):
    x = np.asarray(values, dtype=float)
    mask = np.isfinite(x)
    z = (np.clip(x, scaler['lo'], scaler['hi']) - scaler['mean']) / scaler['scale']
    return np.where(mask, np.clip(z, -5., 5.), 0.).astype('float32'), mask.astype('float32')
```

实施提案：股票值为旧 29 项去掉 `reversal_5` 后 28 项，再加 MACD DIF/close、DEA/close、RSI14/100、CCI20/100、BB20 %B/带宽，共34。公式采用主设计 §9，窗口必须按交易日日历；非完整窗口产生缺失，不挤掉缺失日来缩短时间。ETF 单独用 ret1/5/20、vol20、mdd20、上述6技术指标＝11，不伪造换手率。市场9项按每日当时可用截面先计算日统计再滚动。MACD/RSI初始化使用明确有限预热，不从未来倒推。

状态顺序：股票值/掩码→ETF值/掩码→市场值/掩码→实际证券及现金权重→账户4项〔log(nav/初始nav)、nav/peak、当前DD、历史MDD〕→每证券can_buy/can_sell。固定50股时提案维度为 `50×34×2 + 11×2 + 9×2 + 52 + 4 + 51×2 = 3598`；注册表算出维度并断言，不将该数作为动态池常数。该去重/维度为本次实施细化，不声称已物化或已单独获用户确认。
- [ ] 增加未来扰动不变、列顺序/证券顺序身份一致、常数价格 RSI=50、CCI/BB退化带 mask、ETF 缺少股票专有字段不伪填的测试；运行 `python -m pytest tests/unit/rl -q`，此时仅覆盖已创建 S1 测试。
- [ ] 提交建议 `feat: 增加因果日频特征与显式缺失状态`，在 docs 记录实际计算维度，未运行时不填指标。
