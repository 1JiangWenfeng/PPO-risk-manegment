# ETF 规则趋势与配对 CVaR Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 实现已确认的规则趋势评分，在原执行口径下运行 T0/T1 两个每边 5bp 账户，并分别评价评分、CVaR 增量与整套方案。

**Architecture:** 新增纯评分模块、独立实验入口和报告；复用已有行业代理、选券、波动仓位、等比例风险求解与账本。旧 B4/B6 源码和制品保持只读，通过适配层对接新账户，所有新产物保存到独占目录。

**Tech Stack:** Windows PowerShell，已有 `D:/python/python.exe`，NumPy、Polars、SciPy、pytest、Matplotlib；不安装依赖、不使用 GPU、不拟合模型。

## Global Constraints

- 上游：[已批准 A 阶段设计](../specs/2026-11-20-etf-rule-trend-design.md)，用户于 2026-11-20 要求“进入代码实施计划”。本文件保留批准的实施要求并追踪完成状态；最终证据见末尾验收记录。
- 新账户仅 `T0__cost_0.0005`、`T1__cost_0.0005`；买卖各 5bp，初始资金 100 万元。
- 开发区间 `2021-01-04` 至 `2023-12-29`，727 日、152 个既有周信号；保留前一年末的首个信号，不按信号年份删行。
- 仅绑定的历史派生数据及必要预热；不新增读取原始行情或 2024 年后价格。
- SMA5/10/20/60；六对排列、三对相邻间距均值、四条均线相对前一日方向；分别截面平均秩转换再等权平均。
- 原候选、正 60 日动量过滤、Top3、代理选择、逆波动/50% 上限、周频、次日收盘冻结数量执行保持。
- 60 日篮子年化波动目标 10%；T1 的 CVaR95 使用 252 日窗口、至少 180 联合场景、既有精确年度预算、容差 `1e-6`。
- T1 保持股票相对权重，减仓余额配置 `511010.SH`；无排名缓冲、换手惩罚或主动现金回退。
- 无训练、参数搜索、PPO、聚类、资金流或行业穿透；B/C 独立设计，B7 暂缓。
- `local_research_unverified`、`data_certified=false`、`promotion_allowed=false`；先分层，再综合；点估计改善不等于稳定有效。
- 不修改旧绑定模块、配置、清单或账户；新增模块采用直接导入，不改旧 `__init__.py`。如确需修复旧代码，单独说明根因与重锁影响，不绕过哈希校验。
- 全部步骤在 `E:/AI+风险管理/github-project` 执行。当前有用户未提交修改，禁止 `git add .`、整体暂存既有脏文档或回滚其他修改。

---

## 0. 复用发现、文件边界与任务依赖

### 已核对的复用接口

| 现有文件 | 接口 / 用途 | 注意事项 |
| --- | --- | --- |
| `etf_rotation/signals.py` | `SCORE_SCHEMA`、`industry_returns` | 读取既有 returns；不重新读取原始数据 |
| `allocation.py` | `choose_proxies(eligible, day)`、`build_targets(scores, eligible, schedule, treasury_code, arm)` | 使用 arm=`rotation`；排名同分按 group_id，代理同分按代码 |
| `vol_only.py` | `build_vol_targets(base, history, treasury, cfg)` | 新篮子重算，不能使用旧 B4 的数值目标 |
| `risk_policy.py` | `PriceHistory(prices, dates)`、`decimal_weights` | 当前硬截断到2023年底，只用于本轮开发，不能直接接前向服务 |
| `radial_cvar.py` | `RadialTargets(...)`、`radial_projection(...)` | 构造函数锁定 arm=`B6`，需显式内部适配，外部账户标为 T1 |
| `account.py` | `simulate_rotation(...)` | 每账户独立状态，T1 用自己的前缀账本 |
| `risk_run.py` | `verify_states(result, targets)`、`audit_risk(result, targets, dest, cfg)` | 再增加从持久化文件独立重算的审计 |
| `audit.py` | `audit_run(dest)` | 直接读取落盘账户、输入与指标 |
| `evaluation.py` | `evaluate_account(ledger, initial_cash, *, fills, positions, diagnostics)` | 不另改夏普/CVaR算法 |
| `risk_report.py` | `paired_intervals(a, b, settings)` | 同日20日循环块、1000次、种子20261119 |
| `etf/artifacts.py` | `contained`、`sha256`、`read_json`、`atomic_json`、`fingerprint` | 路径包含性、原子状态和证据绑定 |

表中未写目录的文件均位于 `src/cvar_portfolio/etf_rotation/`。旧 `vol_only_run.run`、`radial_cvar_run.run` 固定两档费用及 B4/B6 编号，**不调用这两个运行入口生成新账户**。沿用底层方法，不放松旧入口契约。

### 新增文件分工

| 任务 | 新增文件 | 职责 |
| --- | --- | --- |
| T01 | `configs/etf-rotation-rule-trend.json`；`src/cvar_portfolio/etf_rotation/trend_contract.py` | 固定配置、绑定来源、只读输入与输出路径边界 |
| T02 | `src/cvar_portfolio/etf_rotation/trend_features.py` | 因果原始趋势特征 |
| T03 | `src/cvar_portfolio/etf_rotation/trend_scores.py` | 共同候选、截面秩、既有评分表适配 |
| T04 | `src/cvar_portfolio/etf_rotation/trend_targets.py` | 新基础权重、波动缩放、T1 风险适配 |
| T05 | `src/cvar_portfolio/etf_rotation/trend_accounts.py` | 两个账户的运行和失败持久化 |
| T06 | `src/cvar_portfolio/etf_rotation/trend_audit.py` | 独立公式、候选、账本、风险与清单验收 |
| T07 | `src/cvar_portfolio/etf_rotation/trend_report.py` | 配对比较、分层结论、图表 |
| T08 | `src/cvar_portfolio/etf_rotation/trend_run.py`；`scripts/run_etf_rotation_rule_trend.py`；`scripts/audit_etf_rotation_rule_trend.py` | 预检、冻结、有限运行、最终审计与交付 |

每个任务都有对应新测试文件，见下文。依赖：T01→T02→T03→T04→T05；T06依赖T01—T05；T07依赖T05—T06；T08集成全部。不为并行而拆分共享状态。计划编写阶段不分派执行代理。

### 配置公共常量

配置文件的实际内容采用以下结构；来源清单 SHA 已在计划编写时只读获取，实施时核验，不能自动改成新值：

```json
{
  "version": "etf_rule_trend_pair_v1",
  "mode": "local_research_unverified",
  "arms": ["T0", "T1"],
  "costs": ["0.0005"],
  "ma_periods": [5, 10, 20, 60],
  "ma_kind": "sma",
  "direction_lag": 1,
  "rank_method": "average",
  "component_weights": [1, 1, 1],
  "start": "2021-01-04",
  "end": "2023-12-29",
  "expected_days": 727,
  "expected_signals": 152,
  "vol_window": 60,
  "annual_vol_target": 0.10,
  "risk_window": 252,
  "min_joint_scenarios": 180,
  "alpha": 0.95,
  "group_cap": 0.5,
  "tolerance": 0.000001,
  "turnover_penalty": 0.0,
  "bootstrap": {"replicates": 1000, "block": 20, "seed": 20261119},
  "search": false,
  "retrain": false,
  "buffer": false,
  "data_certified": false,
  "promotion_allowed": false,
  "sources": {
    "source": {"path": "artifacts/etf-industry-rotation/local-research-20261119-r2", "manifest_sha256": "7900b4af3b59225ae93746d13735428a216fb2ff30b522064645bb3432f7c1d6"},
    "scores": {"path": "artifacts/etf-industry-rotation/multifactor-20261119-r1", "manifest_sha256": "a40046ff1b3bd93538862e3bf2d797f50c341f2c42851f74f3f08e9457a2ed4c"},
    "risk": {"path": "artifacts/etf-industry-rotation/risk-ablation-20261119-r1", "manifest_sha256": "3f0ec51b8111c96881475252b70296b98f2cebffd407d93ed50e56d76f05e44e"},
    "b4": {"path": "artifacts/etf-industry-rotation/vol-only-20261119-r1", "manifest_sha256": "70ec2bab366ef3201c25f345c0bc61472545a2093d6fef88108b5ab054285014"},
    "b6": {"path": "artifacts/etf-industry-rotation/radial-cvar-20261120-r1", "manifest_sha256": "0b49ec28c9dee946e978e685cc569b45f317ad73e4a4c968a15e39d7173cfd71"}
  }
}
```

## T01：配置、来源与可读输入契约

**Files:** 新增配置、`trend_contract.py`；测试 `tests/unit/etf_rotation/test_trend_contract.py`。

**Interfaces:**
- `load_config(path: Path) -> dict`：严格固定上述参数及来源键，未知键、重复 JSON 键、非法类型/NaN、窗口或费用漂移均报错。
- `verify_bound_manifest(run_root: Path, digest: str, repo_root: Path) -> dict`：先验清单哈希，再验完成状态、每个 outputs 和旧 implementation 哈希，不写来源文件。
- `verify_sources(cfg: dict, repo_root: Path) -> dict[str, dict]`：核验五组及 source/scores/risk/b4/b6 身份链；读取预算校准端点严格早于 fit_as_of；检验旧配置除历史 costs 外的风险、波动与 Bootstrap 口径一致。
- `load_inputs(cfg: dict, repo_root: Path) -> dict`：返回 `returns, calendar, eligible, base_scores, reference_scores, schedule, prices` 七个 Polars 表，以及 `treasury: str, budgets: dict[int,float], frozen: dict, roots: dict[str,Path]`。

- [x] **1. 写失败测试：固定费用与来源篡改。**

```python
import json
from pathlib import Path
import pytest
from cvar_portfolio.etf_rotation.trend_contract import load_config, verify_bound_manifest
from cvar_portfolio.etf.artifacts import atomic_json, sha256

def test_cost_change_rejected(tmp_path):
    cfg = json.loads(Path('configs/etf-rotation-rule-trend.json').read_text())
    cfg['costs'] = ['0.001']
    p = tmp_path/'bad.json'; p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='fixed_config'):
        load_config(p)

def test_changed_output_rejected(tmp_path):
    r = tmp_path/'source'; r.mkdir(); (r/'value.txt').write_text('old')
    atomic_json(r/'manifest.json', dict(status='completed', outputs={'value.txt': sha256(r/'value.txt')}, identity={'implementation': {}}))
    digest = sha256(r/'manifest.json'); (r/'value.txt').write_text('new')
    with pytest.raises(ValueError, match='output_changed'):
        verify_bound_manifest(r, digest, tmp_path)
```

- [x] **2. 确认失败。** `D:/python/python.exe -m pytest tests/unit/etf_rotation/test_trend_contract.py -q`，初始应因新增模块缺失失败，而非真实行情或权限失败。
- [x] **3. 实现严格配置及来源验签。** 校验核心如下；配置要求逐字段精确核对上述固定值，来源路径通过 `contained`。

```python
def verify_bound_manifest(run_root, digest, repo_root):
    if sha256(run_root/'manifest.json') != digest:
        raise ValueError('manifest_changed')
    m = read_json(run_root/'manifest.json')
    if m['status'] != 'completed':
        raise ValueError('source_incomplete')
    for rel, expected in m['outputs'].items():
        if sha256(contained(run_root, rel)) != expected:
            raise ValueError('output_changed:' + rel)
    for rel, expected in m['identity']['implementation'].items():
        if sha256(contained(repo_root, rel)) != expected:
            raise ValueError('implementation_changed:' + rel)
    return m
```

`source` 读 `returns/calendar/eligible/scores/schedule/prices.parquet`、`treasury.json`；`scores` 只读 `scores-lightgbm.parquet`，不读取训练标签/权重；`risk` 读 `budgets.json`；`b4/B4__cost_0.0005/audit-inputs.json` 为交易输入。所有行情日期≤2023-12-31；frozen 的费用、100万元、日程与日期逐位核对源文件。读日期上界用全表断言，不能用 `filter` 隐藏越界数据。新候选若不在 frozen 的市场报价集合中，报错而不偷偷补数据。

- [x] **4. 验证边界。** 补充 `../` 路径逃逸、清单未完成、预算泄漏、未来行情、错误日程、来源链断裂测试。保持 T01 单元测试用临时小文件，不能调用真实数据流水线补缺文件。
- [x] **5. 提交独立交付。**

```powershell
git add -- configs/etf-rotation-rule-trend.json src/cvar_portfolio/etf_rotation/trend_contract.py tests/unit/etf_rotation/test_trend_contract.py
git commit -m 'feat: 固定趋势实验成本与历史来源契约'
```

## T02：因果趋势原始特征

**Files:** 新增 `trend_features.py`；测试 `tests/unit/etf_rotation/test_trend_features.py`。

**Interfaces:** `trend_window(history: list[float | None]) -> dict | None`；`build_trend_features(returns: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame`。输出键为 `date, group_id, order_raw, gap_raw, direction_raw, ma5, ma10, ma20, ma60, prev_ma5, prev_ma10, prev_ma20, prev_ma60, valid, reason`，数值列 Float64、valid Boolean、其余按 date/String。每个日历位置保留，无效特征为 null。

- [x] **1. 写手算失败测试。**

```python
import numpy as np
import pytest
from cvar_portfolio.etf_rotation.trend_features import trend_window

def test_linear_prices_have_known_means_and_signs():
    p = np.arange(1., 62.)
    f = trend_window(list(p[1:]/p[:-1]-1))
    assert f['ma5'] == pytest.approx(59.)
    assert f['ma60'] == pytest.approx(31.5)
    assert f['prev_ma60'] == pytest.approx(30.5)
    assert f['order_raw'] == 6 and f['direction_raw'] == 4
    assert f['gap_raw'] == pytest.approx(((59/56.5-1)+(56.5/51.5-1)+(51.5/31.5-1))/3)

def test_flat_and_missing_are_distinct():
    f = trend_window([0.]*60)
    assert [f[k] for k in ['order_raw','gap_raw','direction_raw']] == [0.,0.,0.]
    assert trend_window([0.]*59) is None
    assert trend_window([None]+[0.]*59) is None
```

- [x] **2. 运行确认失败。** `D:/python/python.exe -m pytest tests/unit/etf_rotation/test_trend_features.py -q`。
- [x] **3. 实现纯窗口内核，日历迭代时用 None 保留缺日。**

```python
from itertools import combinations
import numpy as np

def trend_window(history):
    r = np.asarray(history[-60:], dtype=float)
    if len(r) != 60 or not np.isfinite(r).all() or np.any(r <= -1):
        return None
    p = np.r_[1., np.cumprod(1+r)]
    periods = (5,10,20,60)
    now = {n: float(p[-n:].mean()) for n in periods}
    prev = {n: float(p[-n-1:-1].mean()) for n in periods}
    if not all(np.isfinite(v) and v > 0 for v in [*now.values(), *prev.values()]):
        return None
    out = {f'ma{n}': now[n] for n in periods}
    out.update({f'prev_ma{n}': prev[n] for n in periods})
    out.update(order_raw=float(sum(np.sign(now[a]-now[b]) for a,b in combinations(periods,2))),
               gap_raw=float(np.mean([now[a]/now[b]-1 for a,b in zip(periods[:-1],periods[1:])])),
               direction_raw=float(sum(np.sign(now[n]-prev[n]) for n in periods)))
    return out if all(np.isfinite(v) for v in out.values()) else None
```

`build_trend_features` 按组、完整有序日历取当日 valid 行，否则 history.append(None)；长度不足 reason=`insufficient_history`，有无效日=`invalid_window`，数值异常=`nonfinite_feature`，成功=`valid`。拒绝重复(date,group_id)、日历重复和收益日期不在日历。不丢失中间缺日，不把未来 group 的首次出现以前计作已上市候选。

- [x] **4. 验证未来扰动与截断一致。** 构造90日单组 `.01,-.004` 交替收益，把第76日之后改成5，比较前75日输出；再截断日历与输入比较同段。补下降、混合排列、−100%收益、重复键及缺日重获60日预热的用例。
- [x] **5. 提交。**

```powershell
git add -- src/cvar_portfolio/etf_rotation/trend_features.py tests/unit/etf_rotation/test_trend_features.py
git commit -m 'feat: 实现仅依赖历史窗口的三维趋势特征'
```

## T03：候选一致与评分表适配

**Files:** 新增 `trend_scores.py`；测试 `tests/unit/etf_rotation/test_trend_scores.py`。

**Interfaces:** `rank_components(raw_day: pl.DataFrame) -> pl.DataFrame` 增加 `order_rank,gap_rank,direction_rank,score`；`build_trend_scores(raw, base_scores, eligible, schedule, reference_scores) -> tuple[pl.DataFrame,pl.DataFrame,dict]` 返回兼容 SCORE_SCHEMA 的评分表、候选逐项明细、候选审计摘要。

- [x] **1. 写并列与单成员失败测试。**

```python
import polars as pl
import numpy as np
from cvar_portfolio.etf_rotation.trend_scores import rank_components

def test_average_ranks_and_single_member():
    rows = pl.DataFrame(dict(group_id=['a','b','c'],order_raw=[1.,1.,3.],gap_raw=[1.,1.,3.],direction_raw=[1.,1.,3.]))
    ranked = rank_components(rows)
    np.testing.assert_array_equal(ranked['score'].to_numpy(),[-.25,-.25,.5])
    assert rank_components(rows.head(1))['score'].item() == 0.
    assert rank_components(rows.head(0)).height == 0
```

- [x] **2. 确认失败。** `D:/python/python.exe -m pytest tests/unit/etf_rotation/test_trend_scores.py -q`。
- [x] **3. 实现同日候选和秩转换。**

```python
from scipy.stats import rankdata
import numpy as np
import polars as pl

def rank_components(raw_day):
    fields = ['order_raw','gap_raw','direction_raw']
    names = ['order_rank','gap_rank','direction_rank']
    x = raw_day.select(fields).to_numpy(); n = len(x)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite_rank_input')
    z = np.column_stack([rankdata(x[:,j],method='average') for j in range(3)]) if n else np.empty((0,3))
    z = (z-1)/(n-1)-.5 if n > 1 else np.zeros((n,3))
    return raw_day.with_columns([pl.Series(k,z[:,i]) for i,k in enumerate(names)] + [pl.Series('score',z.mean(axis=1))])
```

每个 schedule.signal_date：`choose_proxies` 的 group 与原 base_scores.valid 的交集是 expected；与该日 reference_scores.valid 的键集合比较，禁止用标签或未来可交易性筛选。expected 中任何 raw 缺失/无效均报 `candidate_drift`，不删行。转换后保留原 return60、vol60，仅替换 score/valid/reason；不在共同候选的行 score=null、valid=false。共同候选内有负60日收益的组仍参加秩转换；正动量过滤留给 allocation。输出原始特征、排名、代理代码和 eligible/excluded 原因。

- [x] **4. 验证过滤顺序。** 使用 `tests/unit/etf_rotation/test_multifactor.py` 中的 Polars SCHEMA 构造方式，建立两个组：负动量组获得最高新分、正动量组较低；断言负动量参加标准化但不会进入 `build_targets(...,'rotation')`。另测并列按 group_id、无代理、缺特征报错、前一年末信号和不依赖参考预测数值（仅键/有效性一致性审计）。
- [x] **5. 提交。**

```powershell
git add -- src/cvar_portfolio/etf_rotation/trend_scores.py tests/unit/etf_rotation/test_trend_scores.py
git commit -m 'feat: 保持共同候选和过滤顺序接入趋势评分'
```

## T04：基础目标与 T1 适配

**Files:** 新增 `trend_targets.py`；测试 `tests/unit/etf_rotation/test_trend_targets.py`。

**Interfaces:** `build_reference_targets(scores, eligible, schedule, history, treasury, cfg) -> tuple[dict,dict,pl.DataFrame,list]` 返回原始 Decimal 目标、T0 波动目标、配置明细、波动明细。`make_t1_targets(base,cfg,history,treasury,budgets,days,schedule,market,initial,cost,step,next_date,account_id) -> RadialTargets`。

- [x] **1. 写等比例风险与预算转移失败测试。**

```python
import numpy as np
import pytest
from cvar_portfolio.etf_rotation.radial_cvar import radial_projection

def test_known_risk_solution():
    R=np.tile([[-.1,-.05,0.]],(200,1))
    w,d=radial_projection(R,[.4,.2,.4],2,[1,1,0],np.zeros(3),np.ones(3),{},.02)
    assert d['scale'] == pytest.approx(.4)
    np.testing.assert_allclose(w,[.16,.08,.76],atol=1e-12)
```

上述是既有求解器的已知解回归；新增失败测试必须直接调用尚不存在的 `build_reference_targets` 与 `make_t1_targets`，核验 T1 的 `.arm=='T1'`、`account_id` 独立、首次风险可行时 Decimal 目标逐位相等。构造历史与基础权重可直接复用 `tests/unit/etf_rotation/test_radial_cvar.py` 的 fixture 结构，在新测试文件复制小型构造，不调用真实入口。

新增适配器失败测试如下（构造函数实际参数名以此为准）：

```python
from datetime import date, timedelta
from decimal import Decimal as D
import polars as pl
from cvar_portfolio.etf_rotation.risk_policy import PriceHistory
from cvar_portfolio.etf_rotation.trend_targets import make_t1_targets

def test_new_policy_has_own_identity_and_preserves_feasible_target():
    days=[date(2020,1,1)+timedelta(days=i) for i in range(270)]
    rows=[dict(trade_date=d,ts_code=c,unit_price=float(np.exp(rate*i)))
          for c,rate in [('a',.001),('b',.0005),('bond',.0001)]
          for i,d in enumerate(days)]
    history=PriceHistory(pl.DataFrame(rows),days); signal=days[260]
    base={signal:{'a':D('.4'),'b':D('.2'),'bond':D('.4')}}
    cfg=dict(buffer=False,turnover_penalty=0,alpha=.95,group_cap=.5,
             risk_window=252,min_joint_scenarios=180,tolerance=1e-6)
    schedule=pl.DataFrame(dict(signal_date=[signal],execute_date=[days[261]]))
    quotes={c:dict(observed=True,valid=True,tradable=True,group_id=c)
            for c in ['a','b','bond']}
    policy=make_t1_targets(base,cfg,history,'bond',{2020:.1},[],schedule,
        {signal:quotes},D(1000000),D('.0005'),D('1e-8'),{},'T1__cost_0.0005')
    assert policy.arm=='T1' and policy.account_id=='T1__cost_0.0005'
    assert policy[signal]==base[signal]
```

- [x] **2. 确认新增接口测试失败。** `D:/python/python.exe -m pytest tests/unit/etf_rotation/test_trend_targets.py -q`。
- [x] **3. 用薄适配层复用，不修改旧源码。**

```python
from .allocation import build_targets
from .local_research import decimal_targets
from .vol_only import build_vol_targets
from .radial_cvar import RadialTargets

def build_reference_targets(scores,eligible,schedule,history,treasury,cfg):
    frame,allocation = build_targets(scores,eligible,schedule,treasury,'rotation')
    raw = decimal_targets(frame)
    sized,details = build_vol_targets(raw,history,treasury,cfg)
    return raw,sized,allocation,details

def make_t1_targets(base,cfg,history,treasury,budgets,days,schedule,market,initial,cost,step,next_date,account_id):
    engine_cfg = dict(cfg,arm='B6')
    policy = RadialTargets(base,engine_cfg,history,treasury,budgets,days,schedule,market,initial,cost,step,next_date,account_id)
    policy.arm = 'T1'
    return policy
```

内部 B6 只表示复用已有引擎契约，清单写 `risk_engine=radial_cvar.B6` 与 `arm=T1`，不可将 T1 标为旧 B6 结果。每次创建独立 policy，无外部账户持仓注入。

- [x] **4. 验证不偷换风险处理。** 运行新增目标测试及 `test_vol_only.py/test_radial_cvar.py/test_cvar_only.py`；覆盖全债、保持比例、s=1恒等、不可卖旧持仓无解、缺场景停止、国债也有风险及非单调情形。比较原模块 SHA 未改变。
- [x] **5. 提交。**

```powershell
git add -- src/cvar_portfolio/etf_rotation/trend_targets.py tests/unit/etf_rotation/test_trend_targets.py
git commit -m 'feat: 用独立账户适配已有等比例CVaR引擎'
```

## T05：两个账户与失败留痕

**Files:** 新增 `trend_accounts.py`；测试 `tests/integration/test_etf_trend_accounts.py`。

**Interfaces:** `decode_frozen(frozen: dict) -> dict` 返回 `days,schedule,market,next_date,initial,cost,step`（日期转 date，资金/价格转 Decimal）；`run_accounts(out: Path, cfg: dict, base: dict, history: PriceHistory, treasury: str, budgets: dict, frozen: dict) -> dict`，返回 accounts 状态映射、completed_accounts 和 completed_fits=0。失败抛错前持久化对应账户状态，不写全实验 completed。

- [x] **1. 写最小合成集成测试。** 新测试中定义 `make_case()`：300个连续测试日期从2020-01-01开始，a/b/bond价格分别为 `exp(.001*i)`、`exp(.0005*i)`、`exp(.0001*i)`，全部 observed/valid/tradable；a/b 的 group_id 各自独立，asset_type=equity，bond 为 treasury；signal 日为索引290、295，execute 为291、296；账户 days=291..299，历史保留全部300日；基础权重 a=.4,b=.2,bond=.4，初始100万元、step=1e−8、cost=.0005，预算 `{2020:.1}`。纯内核测试使用合成日期，不放宽生产区间闸门。

```python
from datetime import date, timedelta
from decimal import Decimal as D
import numpy as np
import polars as pl
from cvar_portfolio.etf_rotation.risk_policy import PriceHistory

def make_case():
    dates=[date(2020,1,1)+timedelta(days=i) for i in range(300)]
    rates={'a':.001,'b':.0005,'bond':.0001}
    rows=[dict(trade_date=d,ts_code=c,unit_price=float(np.exp(rate*i)))
          for c,rate in rates.items() for i,d in enumerate(dates)]
    history=PriceHistory(pl.DataFrame(rows),dates)
    cfg=dict(buffer=False,turnover_penalty=0,alpha=.95,group_cap=.5,
             risk_window=252,min_joint_scenarios=180,tolerance=1e-6,
             arms=['T0','T1'],costs=['0.0005'])
    base={dates[i]:{'a':D('.4'),'b':D('.2'),'bond':D('.4')} for i in [290,295]}
    market=[dict(date=d.isoformat(),quotes={c:dict(price=str(np.exp(rate*i)),
        observed=True,valid=True,tradable=True,group_id=c,
        asset_type='treasury' if c=='bond' else 'equity') for c,rate in rates.items()})
        for i,d in enumerate(dates) if i>=290]
    frozen=dict(days=[d.isoformat() for d in dates[291:]],market=market,
        schedule=[dict(signal_date=dates[i].isoformat(),execute_date=dates[i+1].isoformat())
                  for i in [290,295]],
        next_date=[dict(date=d.isoformat(),next_date=(d+timedelta(days=1)).isoformat())
                   for d in dates[290:]],
        initial_cash='1000000',cost='0.0005',unit_step='0.00000001')
    return cfg,base,history,frozen

def test_two_accounts_have_own_identity_and_persisted_audit(tmp_path):
    from cvar_portfolio.etf_rotation.trend_accounts import run_accounts
    cfg,base,history,frozen = make_case()
    result=run_accounts(tmp_path,cfg,base,history,'bond',{2020:.1},frozen)
    assert result['completed_accounts']==2 and result['completed_fits']==0
    for arm in ['T0','T1']:
        dest=tmp_path/f'{arm}__cost_0.0005'
        assert (dest/'account.json').exists()
        assert (dest/'audit.json').exists()
```

- [x] **2. 确认缺模块失败。** `D:/python/python.exe -m pytest tests/integration/test_etf_trend_accounts.py -q`。
- [x] **3. 实现每账户流程，注意异常顺序。**

```python
# 在 run_accounts 的每个 arm 循环内，p=decode_frozen(frozen)。
policy = base if arm=='T0' else make_t1_targets(base,cfg,history,treasury,budgets,
    p['days'],p['schedule'],p['market'],p['initial'],p['cost'],p['step'],p['next_date'],name)
result = simulate_rotation(p['days'],p['schedule'],p['market'],policy,
    p['initial'],p['cost'],p['step'],p['next_date'],account_id=name)
atomic_json(dest/'account.json',result)
atomic_json(dest/'audit-inputs.json',frozen)
if result['failure']:
    raise ValueError('account_failed:'+str(result['failure']))
metrics=evaluate_account(_typed(result['ledger']),float(p['initial']),
    fills=_typed(result['fills']),positions=_typed(result['positions']),diagnostics=_typed(result['diagnostics']))
metrics.write_parquet(dest/'metrics.parquet')
audit=audit_run(dest)
if audit.get('metrics_audit')!='passed':
    raise ValueError('persisted_audit_failed')
atomic_json(dest/'audit.json',audit)
```

循环前写账户 `status.json=running`。try/finally 无论成功或异常均保存已生成的 targets、decisions、states；T1 调 `verify_states/audit_risk` 并保存 risk-contracts，逐次场景用 `.npz`；异常保存错误类别、traceback 和最后决策，不依赖 `simulate_rotation` 必然返回 failure。若 T1 失败保留已完成 T0，停止有限矩阵，不删除目录重跑。

- [x] **4. 验证失败而非“部分成功”。** 将上例预算改为无法满足的股债损失情景、或 monkeypatch 新模块的 make_t1_targets 抛 ValueError；断言 T0 产物保留、T1 status=failed、没有完整比较结果。追加未来报价扰动及自身前缀状态对账测试，时间截断后历史目标必须一致。
- [x] **5. 提交。**

```powershell
git add -- src/cvar_portfolio/etf_rotation/trend_accounts.py tests/integration/test_etf_trend_accounts.py
git commit -m 'feat: 运行独立趋势配对账户并保存失败证据'
```

## T06：独立持久化审计

**Files:** 新增 `trend_audit.py`；测试 `tests/integration/test_etf_trend_audit.py`。

**Interfaces:** `audit_trend_run(out: Path, cfg: dict, repo_root: Path) -> dict`，只读新产物与绑定来源，返回 checks/results；任何账本、公式或哈希不一致抛错。纯辅助 `empirical_cvar(losses: np.ndarray, alpha: float) -> float` 不调用策略 tail_loss。审计不能修改生产目标或预算。

- [x] **1. 写独立尾部公式及篡改失败测试。**

```python
import numpy as np
import pytest
from cvar_portfolio.etf_rotation.trend_audit import empirical_cvar

def test_fractional_tail_mass():
    assert empirical_cvar(np.array([1.,2.,3.]),.5)==pytest.approx(8/3)
```

分两层测试：T05 合成构造用于账户和风险审计内核；完整 `audit_trend_run` 的测试还需保存合成 returns/calendar/eligible、趋势评分、基础目标、来源清单和配置，不能把只有账户文件的目录当作完整实验。完整合成包使用内核审计参数，不经过生产727日闸门。随后在已保存目标中改一个股票权重并保持权重和为1，审计仍必须发现等比例或来源哈希不符。此测试验证真实产物变化，不能只检查函数被调用次数。

- [x] **2. 确认失败。** `D:/python/python.exe -m pytest tests/integration/test_etf_trend_audit.py -q`。
- [x] **3. 实现独立重建。**

```python
def empirical_cvar(losses,alpha):
    x=np.sort(np.asarray(losses,dtype=float))[::-1]
    if len(x)==0 or not np.isfinite(x).all() or not 0<alpha<1:
        raise ValueError('invalid_tail_sample')
    mass=len(x)*(1-alpha); whole=int(np.floor(mass)); fraction=mass-whole
    total=x[:whole].sum() + (fraction*x[whole] if whole<len(x) else 0.)
    return float(total/mass)
```

从行业 returns 与日历重新构造61点，在审计模块独立用直接区间平均计算 O/G/D，不调用 trend_window；秩可由两两比较的 `1 + count(x<xi) + .5*(count(x==xi)-1)` 复算。逐个信号核对候选/代理、原值、排名、Top3、波动目标；已有 `vol_only_run.audit_targets` 可作附加证据，但不能代替独立评分重算。

从源 prices 及该次 codes/dates 重建相邻日收益，不能直接相信保存的 R；与 risk npz 比较后重算目标与实际 CVaR、约束残差、国债余额及统一 s。独立重建含 s/eta/z 的线性规划以检验最大 s，不调用 `radial_projection`；另用已知解/非单调合成用例确认，不用稀疏网格扫描冒充最优证书。运行 `audit_run` 核对 Decimal 账本与指标，并核对 T1 前缀持仓。

- [x] **4. 验证篡改检测。** 分别改未来日期、候选键、排名、单一股票目标、国债余额、风险场景、成本或成交后权重，应被对应检查拒绝。浮点误差沿用设计容差，资金对账沿用原 Decimal 审计，不临时放宽。
- [x] **5. 提交。**

```powershell
git add -- src/cvar_portfolio/etf_rotation/trend_audit.py tests/integration/test_etf_trend_audit.py
git commit -m 'feat: 独立重建趋势信号和成交风险证据'
```

## T07：分层报告与图表

**Files:** 新增 `trend_report.py`；测试 `tests/integration/test_etf_trend_report.py`。

**Interfaces:** `classify_delta(delta_sharpe: float, delta_cvar: float, comparison: str) -> str`；`report(out: Path, cfg: dict, roots: dict[str,Path]) -> dict` 返回三个配对比较和结论，不改变策略。

- [x] **1. 写结论方向失败测试。**

```python
from cvar_portfolio.etf_rotation.trend_report import classify_delta

def test_tradeoff_is_not_joint_improvement():
    assert classify_delta(.1,.001,'score')=='tradeoff'
    assert classify_delta(-.1,-.001,'risk')=='tradeoff'
    assert classify_delta(.1,0.,'score')=='point_improvement'
    assert classify_delta(0.,-.001,'risk')=='point_improvement'
```

- [x] **2. 确认失败。** `D:/python/python.exe -m pytest tests/integration/test_etf_trend_report.py -q`。
- [x] **3. 实现固定三对比较及报告。**

```python
def classify_delta(delta_sharpe,delta_cvar,comparison):
    if not np.isfinite([delta_sharpe,delta_cvar]).all():
        return 'undefined'
    if comparison not in {'score','risk'}:
        raise ValueError('unknown_comparison')
    passed=(delta_sharpe>0 and delta_cvar<=0) if comparison=='score' else (delta_cvar<0 and delta_sharpe>=0)
    if passed: return 'point_improvement'
    if (delta_sharpe>0 and delta_cvar>0) or (delta_sharpe<0 and delta_cvar<0): return 'tradeoff'
    return 'not_joint_improvement'
```

固定 pairs=`[('T0','B4'),('T1','T0'),('T1','B6')]`，只读5bp账户。各 ledger 日期逐位相等后，日收益按 `nav / concatenate([initial_cash], nav[:-1]) − 1` 构造，再调 `paired_intervals`。每组记录有限夏普重抽样次数；不能丢掉无穷/未定义情形冒充全部有效。点估计与区间分开解释，最终方案不覆盖模块结论。

报告必须包含：全期及逐年指标、三组区间、费用与仓位、两账户选券差异、T1触发次数/s分布、目标和成交后风险超限、已看开发期及数据未认证声明。图表固定为净值/回撤、股票仓位、T1缩放和风险预算；PNG/SVG 保存忽略目录。费用前后归因从账本收益与费用字段计算/解释，不把“净收益简单加总费用”误写成独立零成本可交易路径。

- [x] **4. 验证样例报告。** 用相同日期、可手算净值的四账户小样例生成报告，核对比较方向和百分数/百分点，拒绝少一天的参照、错误成本、未完成账户；图文件存在且非空。不得运行本地行情来测试报告模板。
- [x] **5. 提交。**

```powershell
git add -- src/cvar_portfolio/etf_rotation/trend_report.py tests/integration/test_etf_trend_report.py
git commit -m 'feat: 分层报告评分变化与CVaR增量效果'
```

## T08：入口、冻结、有限实证与文档交付

**Files:** 新增 `trend_run.py`、两个 scripts 入口、`tests/integration/test_etf_trend_run.py`；运行完成后新增 `docs/ETF规则趋势配对回测报告.md`，仅追加本轮内容到 AGENTS、项目说明、版本记录和 README。

**Interfaces:** `preflight(config_path: Path, out: Path) -> dict` 写不可覆盖的身份快照；`run(config_path: Path, out: Path, freeze_path: Path) -> dict` 验证当前身份与快照相同后运行。新 CLI 的默认模式为预检，真正运行要求 `--execute --freeze <文件>`；此开关用于防误操作，不产生新的对话审批要求。

- [x] **1. 写入口闸门失败测试。**

```python
def test_existing_output_is_never_overwritten(tmp_path):
    import pytest
    from cvar_portfolio.etf_rotation.trend_run import preflight
    out=tmp_path/'existing'; out.mkdir(); (out/'keep.txt').write_text('keep')
    with pytest.raises(ValueError, match='new_isolated_output'):
        preflight('configs/etf-rotation-rule-trend.json',out)
    assert (out/'keep.txt').read_text()=='keep'
```

另测默认CLI不调用 run_accounts、freeze变化阻断、失败状态不标completed。临时目录不放入有效来源目录；禁止调用旧 data prepare 为测试生成源数据。

- [x] **2. 确认失败。** `D:/python/python.exe -m pytest tests/integration/test_etf_trend_run.py -q`。
- [x] **3. 实现独立状态机与入口。**

```python
# scripts/run_etf_rotation_rule_trend.py
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf_rotation.trend_run import preflight, run
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=Path('configs/etf-rotation-rule-trend.json'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--freeze',type=Path)
    a=p.parse_args()
    if a.execute and a.freeze is None: p.error('--execute requires --freeze')
    result=run(a.config,a.out,a.freeze) if a.execute else preflight(a.config,a.out)
    print(result['status'])
```

preflight/run 的 out 都必须在 ROOT/artifacts/etf-industry-rotation 内且为新子目录；拒绝父目录、已存在目录、指向根外的链接。预检先创建自身目录并写 running 状态，绑定 config、设计、运行脚本、所有相关 Python 源文件、五来源清单和环境版本；核验来源及全候选报价覆盖后写 `freeze.json`、`preflight.json`。身份不包含 out 路径，使预检与执行目录不同；身份同时包含目标固定版本而不依赖可变文档尾注。执行开始前重新比较 fingerprint，漂移即停止。

run 顺序：验冻结→load_inputs→构建趋势特征与共同候选评分→基础/波动目标→保存输入与逐信号证据→run_accounts→独立审计→report→完成清单。独立审计须验证生产727日/152信号，合成内核测试无此要求。进度实时记录 stage、arm、completed_accounts、completed_fits=0；T1保留每个已完成信号诊断。异常保存 traceback，finally 对所有已经生成的文件重建 outputs 哈希并写 manifest，完成条件是两个账户与全部必需审计均通过；任何失败不能发出completed。

`audit_trend_run` 内核用于封存前验收，不要求 manifest 已是 completed；来源哈希和输出内容仍须验证。完整生产日数/信号数闸门由 run 执行并写入审计结果。独立审计CLI参数 `--run <目录>`，从该目录 config.json 读取设置，先验完成清单及全部 outputs，再调用 audit_trend_run，并重新核验727日/152信号；结果输出到 stdout 或目录外另一个验证文件，不能修改已封存 manifest 的目录。由此避免“必须先completed才能审计、又必须先审计才能completed”的循环。

- [x] **4. 先通过定向检查及受影响回归。**

```powershell
D:/python/python.exe -m pytest tests/unit/etf_rotation tests/integration/test_etf_trend_accounts.py tests/integration/test_etf_trend_audit.py tests/integration/test_etf_trend_report.py tests/integration/test_etf_trend_run.py tests/integration/test_etf_rotation_accounting.py tests/integration/test_etf_rotation_audit.py tests/integration/test_etf_rotation_causality.py -q
```

将新测试中的未来扰动验证扩展至评分、目标、账户前缀；只跑一次所需全仓回归 `D:/python/python.exe -m pytest -q`，若有未解决失败先定位，不虚报旧有1383项为本轮测试数。依赖缺失时报告实际环境问题，不自动安装。

- [x] **5. 冻结并只运行一次有限实证。** 以下输出名是本计划预定名称，若已存在必须停止核查，不能删除重用或自动加后缀反复试验。

```powershell
D:/python/python.exe scripts/run_etf_rotation_rule_trend.py --out artifacts/etf-industry-rotation/rule-trend-preflight-v1
D:/python/python.exe scripts/run_etf_rotation_rule_trend.py --execute --freeze artifacts/etf-industry-rotation/rule-trend-preflight-v1/freeze.json --out artifacts/etf-industry-rotation/rule-trend-v1
D:/python/python.exe scripts/audit_etf_rotation_rule_trend.py --run artifacts/etf-industry-rotation/rule-trend-v1
```

若预检或运行失败，停止金融实验并记录根因；工程修复后的新尝试需单独版本与新目录，不能修改风险预算使之跑通。若金融结果较差，照样交付，不运行额外候选。无任何真实训练调用。

- [x] **6. 验收必要输出和完整性。**

```text
config.json / manifest.json / progress.log / source-verification.json
trend-features.parquet / trend-candidates.parquet / scores-trend.parquet
candidate-audit.json / allocation.parquet / base-targets.json / vol-targets.json / vol-decisions.json
budgets.json / independent-audit.json
T0__cost_0.0005/{status.json,account.json,audit-inputs.json,targets.json,metrics.parquet,audit.json}
T1__cost_0.0005/{status.json,account.json,audit-inputs.json,targets.json,decisions.json,states.json,
                risk-contracts.json,risk-audit.json,risk-*.npz,metrics.parquet,audit.json}
metrics.parquet / comparison.csv / paired-bootstrap.json / summary.json / report.md
comparison.png / comparison.svg / exposure.png / exposure.svg / risk.png / risk.svg
```

所有账户外部标识均 T0/T1，旧B4/B6只作引用。失败目录允许缺少尚未产生的文件，但必须有failed状态与原因，不能验收为完整交付。独立审计覆盖评分、候选、冻结数量费用、实际风险及最大缩放；三个比较次序固定。

- [x] **7. 同步中文报告与项目知识。** 报告正文按 T0/B4→T1/T0→T1/B6 排列，给出点估计与区间，解释费用/仓位，不把相对改进写成 alpha 增强。文档图链接指向真实产物；主main/lock和旧配置不变，注明未来数据未读取、数据未认证、0训练、无晋升。B/C仍未实施，前向尚未启动。
- [x] **8. 提交。**

```powershell
git add -- src/cvar_portfolio/etf_rotation/trend_run.py scripts/run_etf_rotation_rule_trend.py scripts/audit_etf_rotation_rule_trend.py tests/integration/test_etf_trend_run.py docs/ETF规则趋势配对回测报告.md
git diff --cached --check
git status --short
git commit -m 'feat: 交付固定趋势配对实验入口与审计结果'
```

四份已脏维护文档只暂存本轮追加片段，不按整文件加入上述提交。日志、模型、数据和 artifacts 均不入 Git。若本轮尚未运行完成，提交标题与报告必须据实写“入口实现/运行失败”，不能使用完成结果的表述。

## 完成定义、计划自查与交接

| 设计要求 | 对应任务 |
| --- | --- |
| 固定费用、来源、非盲开发区间、无训练 | T01、T08 |
| 61点因果窗口、SMA和三维公式 | T02 |
| 共同候选、截面秩、正动量顺序、同分 | T03 |
| 新篮子仓位与保持相对权重的风险层 | T04 |
| 自有前缀账本、不可行失败、费用 | T05 |
| 独立持久化与最大可行性证据 | T06 |
| 分层再综合、区间、图表与负结果 | T07 |
| 冻结后有限运行、文档、边界与状态 | T08 |

本计划已核对接口签名、来源文件名、五份清单摘要以及旧引擎的硬编码边界。没有将旧回测数值当成本轮结果。实施期若发现真实数据和已批准设计冲突，记录冲突再处理，不静默改变候选或成功标准。

本次不实现 B/C、B7、未来数据采集或自动交易。尤其 `PriceHistory` 的2023年截断必须在未来前向独立设计中处理，不能把本轮历史执行入口直接当作上线系统。

用户选择在本会话逐任务代理实施并审阅。T01—T08已完成；复选框表示要求经实施或等价验收满足，命令和示例保留为原计划。实际路径、技术失败和分批测试证据见下文。


## 2026-11-20 最终实施与验收记录

| 任务 | 结果 | 主要提交 |
| --- | --- | --- |
| T01 来源与配置 | 严格绑定五来源、费用、年度预算和候选 | 8f33460 |
| T02 趋势特征 | 因果61点净值、三分量、缺日保留 | 6b48a5f |
| T03 排名 | 同候选平均秩、正动量后置、稳定并列 | d4fab0f |
| T04 目标 | 新篮子总仓位与自身前缀T1适配 | 657be24 |
| T05 账户 | 两独立账本、持久化失败留痕 | cf1215d |
| T06 审计 | 源数据重建、实际风险、最大缩放证书 | bf64374、4685671 |
| T07 报告 | 三组配对、分年、区间、费用与图表 | 8d843d7 |
| T08 交付 | 预检、冻结、执行、封存、CLI审计与中文维护 | 7f382cb、2e8bf6d、be905d0；最终报告见文档历史 |

实施澄清：来源日期元数据延伸至2026-11-16，用于核验既有next_date后明确派生截至2023年底的开发日历；行情类表仍全表拒绝2024年后数据，不能先过滤隐藏。以原B4冻结市场为执行口径，5,560次共同候选/国债信号与执行报价检查通过。

最终审查修复了晚出现组预热、NumPy float64均值归约、恒等目标的容差上界证书及完成状态提前发布。27,533特征行、3,476评分/候选行均精确一致；维持独立公式/排名重建，没有调整策略或放宽离散符号比较。

v1预检通过，两个账户和封存前独立审计通过，但报告将旧Windows反斜杠输出键按正斜杠查询而失败；184输出保留，未标completed。实际旧文件SHA一致。be905d0仅修复新报告路径兼容和冲突拒绝，范围复核通过后在rule-trend-preflight-v2 / rule-trend-v2重跑；账户目录171文件跨两轮SHA相同，最终完成封存和只读CLI审计。明确两种策略各两次技术执行，不是只运行了一次，也不是四种金融候选。

测试依据：首次全仓1,445通过/40路径策略失败；后三文件在允许目录50项复验通过，新增未来前缀测试另验。最终工程修复130个不同用例分批通过，路径兼容报告/契约49项通过。没有将分批结果表述为一次全仓全绿；原始失败与修复日志归档于artifacts/etf-industry-rotation/rule-trend-engineering-evidence-v1。新建/恢复审查代理曾触发工具线程上限，最后纯报告兼容修复由运行代理完成、控制代理独立范围复核，未自行改写其实现。

结果见[实证报告](../../ETF规则趋势配对回测报告.md)：T0/T1夏普−0.685/−0.709，日实现CVaR95为1.3602%/1.3716%；三组比较均未共同改善。T1目标0次超限，成交后1次小幅超限。未晋升，原B4保留研究对照；数据未认证、开发区间非盲。B/C、B7和真正前向仍不在已完成范围。
