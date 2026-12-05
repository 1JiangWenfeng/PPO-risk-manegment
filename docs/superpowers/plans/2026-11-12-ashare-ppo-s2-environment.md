# S2：开盘代理账本与 CVaR 风险层实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用独立账本核对净收益，以精确经验 CVaR 复核每个目标和实际持仓，正确记录风险不可行与拒单。

**Architecture:** 先建立数学参照，再建立信号时点投影和次日开盘执行；环境仅协调这两个模块，不用求解器成功状态替代实际账本验收。

**Tech Stack:** NumPy、SciPy optimize、pytest；本计划不要求安装 CVXPY。

## Global Constraints

继承[总计划](2026-11-12-ashare-ppo-implementation.md)。依赖 S1 `contracts.py` 的五个共享类型。所有文件/测试为未来实施内容，以下代码只写在计划文档中。

## Task 5：精确经验 CVaR、预算和独立参照

**Files:** 新建 `src/cvar_portfolio/rl/tail.py`；测试 `tests/unit/rl/test_tail.py`。

**Interfaces:** `cvar_loss(losses: np.ndarray, alpha: float) -> float`；`calibrate_budget(windows: list[np.ndarray], reference: np.ndarray, alpha: float) -> float`。losses 是损失，不是收益；windows 元素为 S×资产数的收益矩阵。所有列包含 ETF 与最后 CASH。

- [ ] 写失败测试，覆盖非整数尾部质量与全正收益，不仅测试整数尾部。

```python
import numpy as np
import pytest
from cvar_portfolio.rl.tail import cvar_loss

def test_fractional_tail_matches_ru():
    assert cvar_loss(np.array([0., .1, .2]), .5) == pytest.approx(1/6)

def test_profitable_tail_is_not_silently_floored():
    assert cvar_loss(np.array([-.03,-.02,-.01]), .5) < 0
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_tail.py -q`，确认新模块尚未实现。
- [ ] 实现精确尾部公式。尾部质量 q=(1−α)S，最差 floor(q) 个损失全权，下一项取小数权；q<1 时退化为最大损失。不要重复使用旧 `empirical_cvar` 的非负截断。

```python
def cvar_loss(losses, alpha):
    x = np.asarray(losses, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not 0 < alpha < 1:
        raise ValueError('INVALID_CVAR_INPUT')
    ordered = np.sort(x)[::-1]
    q = (1. - alpha) * len(x)
    k = int(np.floor(q))
    frac = q - k
    return float((ordered[:k].sum() + (frac * ordered[k] if k < len(x) else 0.)) / q)

def calibrate_budget(windows, reference, alpha):
    values = [cvar_loss(-r @ reference, alpha) for r in windows]
    if not values or not np.isfinite(values).all():
        raise ValueError('INVALID_CALIBRATION')
    budget = float(np.median(values))
    if budget <= 0:
        raise ValueError('NONPOSITIVE_BUDGET')
    return budget
```

用 `scipy.optimize.linprog(method='highs')` 独立最小化 z+sum(u)/q 建立测试参照：变量 z 无界、u≥0，约束 −z−u_s≤−loss_s。随机有限向量、并列、252×95%均与排序算法误差≤1e-10。场景零现金列保留，预算参照最后现金权重0、股票总0.6、ETF0.4；只传训练期窗口，保存每个校准窗口日期和哈希。
- [ ] 运行 `python -m pytest tests/unit/rl/test_tail.py -q`；加入收益符号颠倒、NaN、空输入、α边界和预算≤0的失败断言。
- [ ] 提交建议 `feat: 统一RL风险预算与独立尾部计算`；说明这与旧统计口径差异，旧代码保持原状。

## Task 6：基本约束映射和不放宽预算的投影

**Files:** 新建 `src/cvar_portfolio/rl/risk.py`；测试 `tests/unit/rl/test_risk.py`。

**Interfaces:** `build_request(raw_target: np.ndarray, state: PortfolioState, step: MarketStep, budget: float, cfg: dict) -> RiskRequest`；`project(request: RiskRequest, use_cvar: bool) -> RiskResult`；`audit_weights(request: RiskRequest, weights: np.ndarray, use_cvar: bool) -> tuple[float,float]`，返回最大约束残差与精确 CVaR。

- [ ] 写失败测试，验证纯股票一定超限时输出应减少风险暴露；ETF 本身超限且不可卖时无解。

```python
import numpy as np
from cvar_portfolio.rl.contracts import RiskRequest
from cvar_portfolio.rl.risk import project

def test_budget_is_not_relaxed_for_locked_asset():
    req = RiskRequest(('BOND','CASH'), np.array([1.,0.]), np.array([1.,0.]),
        np.array([[-.02,0.],[-.02,0.]]), np.array([1.,0.]), np.array([1.,0.]),
        .95, .001, 1e-6)
    result = project(req, True)
    assert result.status == 'INFEASIBLE'
    assert result.weights is None
    assert req.budget == .001
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_risk.py -q`。
- [ ] 实现线性可行性门＋带解析梯度的目标投影。目标为 `0.5*sum((w-target)^2)`；基本约束 long-only、sum(w)=1 和上下界；硬风险增加 z/u 线性约束。无风险臂只去掉 CVaR，其余约束相同。

```python
def objective(x, target):
    d = x[:len(target)] - target
    return .5 * float(d @ d)

def objective_grad(x, target):
    g = np.zeros_like(x)
    g[:len(target)] = x[:len(target)] - target
    return g
```

用 HiGHS 求零目标可行点，返回明确 infeasible 时不尝试放宽；可行点作为 SLSQP 初值，SLSQP 上限300迭代；失败可单次转 trust-constr 上限300迭代。每次调用由进程/runner监督30秒上限，不能仅靠 callback 声称强制中断底层求解器。尝试顺序、用时和消息均记录，超时不无限重试。

现金目标固定在 `δ=1−1/(1+2c)`，即 lower_cash=upper_cash=δ；因此风险层不能通过主动囤现金替代国债，实际执行留下的现金仍如实保留。股票默认上限0.1，ETF上限1−δ；不可卖证券 lower≥pre_weight，不可买证券 upper≤pre_weight，两者均受限则固定。漂移后与单票上限冲突时保留“不可行”事实，不改旧上限。初始全现金仅为账户起始状态，不是投影输出目标。

审计独立计算 sum、上下界、现金和 CVaR 残差，容差1e-6。禁止通过负权重截断后归一化悄悄改变解。求解器失败即使返回可行初值也不得标 OPTIMAL；返回 SOLVER_FAILED，让环境按明确无交易应急规则记录，而不是冒充最优。
- [ ] 验证独立 RU vs解、基础上限、可行但低精度、故意污染权重、不可卖持仓、现金不能吸收风险等测试；运行 `python -m pytest tests/unit/rl/test_tail.py tests/unit/rl/test_risk.py -q`。
- [ ] 提交建议 `feat: 增加不放宽风险预算的动作投影`，记录数值容差及超时方案。

## Task 7：下一开盘代理执行和现金守恒

**Files:** 新建 `src/cvar_portfolio/rl/ledger.py`；测试 `tests/unit/rl/test_ledger.py`、`tests/integration/rl/test_accounting.py`。

**Interfaces:** `initial_state(codes: tuple[str,...], prices: np.ndarray, date: str, nav: float=1_000_000.) -> PortfolioState`；`execute_open(state: PortfolioState, step: MarketStep, target: np.ndarray | None, cost: float) -> tuple[PortfolioState,dict]`。target 最后一列 CASH；None 明确表示无交易，不是清仓。返回状态日期为 execution_date、以 next_close 估值，日志含逐笔 requested/filled/rejected、费用和卖买缩放。

- [ ] 写失败测试：不交易时必须由旧持仓承担隔夜与日内收益，不能让新权重赚隔夜收益。

```python
import numpy as np
import pytest
from cvar_portfolio.rl.contracts import PortfolioState, MarketStep
from cvar_portfolio.rl.ledger import execute_open

def test_no_trade_keeps_overnight_exposure():
    state = PortfolioState(('A','BOND'), np.array([10.,0.]), 0.,
        np.array([10.,1.]), 100., 100., 0., '2020-01-02')
    step = MarketStep('2020-01-02','2020-01-03',state.codes,
        np.array([10.,1.]),np.array([12.,1.]),np.array([13.,1.]),
        np.ones(2,dtype=bool),np.ones(2,dtype=bool),
        np.ones(2,dtype=bool),np.ones(2,dtype=bool),np.zeros((2,3)))
    new, log = execute_open(state, step, None, .0005)
    assert new.nav == pytest.approx(130.)
    assert log['cost'] == 0
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_ledger.py -q`。
- [ ] 按以下顺序实现：信号收盘用 `target_assets*state.nav/signal_close−units` 生成固定单位订单；到下一开盘执行，不利用 open 重算最优目标；先卖后买，无有效 open/无资格拒单。卖出所得扣卖出成本后计现金，买单按买入含费金额等比例缩小到可用现金，不产生负现金或卖出超持仓。

```python
buy_total = float(buy_units @ open_prices)
scale = min(1., cash_after_sells / (buy_total * (1. + cost))) if buy_total > 0 else 0.
filled_buy = buy_units * scale
cash_after_buys = cash_after_sells - float(filled_buy @ open_prices) * (1. + cost)
```

计算收益时旧单位先按 open 重估；成交改变单位和现金；最后按 next_close 重估。`new.nav = new.cash + new.units @ next_close`，`new.peak=max(old.peak,new.nav)`，MDD按新净值更新。费用一次入账；浮点负现金容差1e-9以内可显式记录修正，超过则失败。无有效 close 的已持有资产直接 `BLOCKED_VALUATION`，保存故障当天原始订单/价格和最近有效账本，不返回可用于训练的伪收益。

数据使用连续代理单位，不宣称为认证股数或整手成交。ETF 数据适配层若已经输出总回报指数，则账本不再加同一分红。没有可信企业行为调整时不伪造拆股/分红事件。
- [ ] 测试平价往返只损失费用、无现金买单缩放、未成交卖单不得给买单融资、ETF拒单保留现金、非法价格、未来 volume 不影响 open 成交；运行 `python -m pytest tests/unit/rl/test_ledger.py tests/integration/rl/test_accounting.py -q`。
- [ ] 提交建议 `feat: 实现开盘执行与代理持仓现金核对`。

## Task 8：环境、风险失败与三种奖励

**Files:** 新建 `src/cvar_portfolio/rl/environment.py`；测试 `tests/unit/rl/test_environment.py`、`tests/integration/rl/test_env_replay.py`。

**Interfaces:** `PortfolioEnv(steps: list[MarketStep], observations: dict[str,np.ndarray], cfg: dict, arm: str)`；`reset(seed: int) -> np.ndarray`；`step(raw_action: np.ndarray) -> tuple[np.ndarray,float,bool,bool,dict]`；`snapshot() -> dict`；`restore(snapshot: dict) -> None`。reset 仅用于独立 episode，不在 rollout 边界调用。observations 只含静态因果特征，实际权重和账户字段在每次 step 前重建。

- [ ] 写失败测试，回撤恢复不返还历史罚项，rollout 接续不重置峰值。

```python
import pytest
from cvar_portfolio.rl.environment import reward_from_nav

def test_mdd_increment_only():
    base, penalized = reward_from_nav(100., 98., .10, .12, 1.)
    assert penalized == pytest.approx(base - .02)
    base, penalized = reward_from_nav(98., 100., .12, .12, 1.)
    assert penalized == pytest.approx(base)
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_environment.py -q`。
- [ ] 实现 `reward_from_nav(old_nav,new_nav,old_mdd,new_mdd,penalty) -> tuple[float,float]` 和环境调用链。

```python
def reward_from_nav(old_nav, new_nav, old_mdd, new_mdd, penalty):
    if old_nav <= 0 or new_nav <= 0 or new_mdd < old_mdd - 1e-12:
        raise ValueError('INVALID_REWARD_STATE')
    base = float(np.log(new_nav / old_nav))
    return base, base - penalty * max(0., new_mdd - old_mdd)
```

raw_action 为51维潜变量，softmax生成证券偏好，乘1−δ后补现金δ；先基础映射，再 E2 风险投影。E0/E1 使用相同基础映射；E1取 penalized，其余取base。风险投影不可行/超时/审计失败时 target=None，账本照常推进损益、info标 `risk_unresolved=true`，不返回“已满足约束”。验证完整保留该日；训练若连续3次 unresolved 或前100步失败>5%，停止该运行并报技术失败，不扩预算调参。阈值为本次实施建议，需进入协议哈希。

每个step先风险求解，执行时独立复核实际权重同一场景风险；实际超限不被目标合规掩盖。数据/估值断裂直接失败，不给 PPO 注入假奖励。到训练窗口末日 terminated=true；人为短测试截断 truncated=true 且提供实际 next_observation。固定 rollout 末尾仅切缓冲区，不触发环境 reset。评估连续一个折不重置，E3独立实例推进。
- [ ] 验证 E0/E1同动作下净值一致仅reward不同、E2真实投影改变动作、拒单后风险复核、同snapshot续步逐位一致、episode不跨fold末端；运行 `python -m pytest tests/unit/rl/test_environment.py tests/integration/rl/test_env_replay.py -q`。
- [ ] 提交建议 `feat: 接通PPO环境与显式风险失败记录`，同步版本文档，尚无真实数据结果时只报告合成验收。
