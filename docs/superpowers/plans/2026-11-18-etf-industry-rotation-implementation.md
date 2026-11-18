# 本地ETF行业轮动策略A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用本地ETF构建无未来信息的周频行业轮动研究工程，输出可独立重放的账户与扣费后夏普对比。

**Architecture:** 独立的点时证据与数据适配、行业收益链、风险调整动量、ETF代理及逆波动配置、固定数量交易、审计与报告模块。共享旧工程的只读行情读取、Decimal账本和已定义指标，不沿用旧等权候选及每5日调仓入口。先完成合成工程，再通过证据准入运行开发段，最后冻结并评价后段。

**Tech Stack:** Windows PowerShell；已有Python≥3.11（当前D:/python/python.exe）、NumPy、Polars、PyArrow、pytest及现有Matplotlib；不新增依赖，不需要GPU或模型拟合。

**批准与状态：** 用户2026-11-18回复“A”批准[完整设计](../specs/2026-11-18-etf-industry-rotation-design.md)，包括整合稿执行默认值。本文件为实施计划，所有任务尚未执行。编写计划没有读取新行情或运行回测。目录中的新代码、测试、配置和制品路径均为计划创建，不能当成已存在。

## Global Constraints

- “先完成规则策略A，机器学习策略B另立设计”；本轮不接PPO、HMM、监督训练或显式CVaR层。
- “主指标为扣费后夏普；严格禁止未来信息。”
- “60个日收益需要61个收盘端点”；行业动量及交易ETF波动窗口均60日，ddof=1。
- “截至t日累计至少252个有效收盘观测”；近20日完整成交额均值≥10,000,000元。
- “行业第d日的收益，使用d−1收盘后已确定的合格成员”，全部等权，不按指数去重。
- “选最多3个不同组”；R60>0；股票总目标k/3，按交易代理逆波动分配，单组≤50%，其余固定国债ETF。
- “t日收盘后计算信号，t+1交易日收盘执行”；按事先已公布日历的周末交易日生成信号。
- “初始资金100万元，无借贷和做空，现金收益率0”；“主成本买卖各5bp，敏感性买卖各10bp”。
- “缺行日该ETF不交易”；持仓过去有效价暂估，异常已观测价格仍阻断，暂估不得入信号。
- 2021—2023开发；冻结后2024-01..2026-09非盲评价；不得依据后段调参。
- 原始数据、参考项目只读；已锁main.yaml、artifacts/runs/lock.json及旧ETF配置保持；不删除失败运行。
- 数据口径仍未认证。历史分类、退市覆盖、收益时点缺口未闭合时，真实严格回测输出blocked_evidence，而非降级名称代理。账本工程验收不等于可实盘交易认证。
- 所有任务遵循中文AGENTS.md、项目说明、版本迭代记录；当前没有正式晋升模型。

## 0. 代码现状、文件职责与推进次序

### 0.1 已核对的复用边界

| 已有文件 | 可复用接口 | 不可直接继承的部分 |
|---|---|---|
| src/cvar_portfolio/etf/data.py | read_quotes(source,manifest,start,end)、amount_to_cny | 不凭名称判行业；不以文件日期集合代替已公布交易日历 |
| src/cvar_portfolio/etf/ledger.py | Book、apply_events、mark_nav | 研究总回报单位不能再叠加现金分红，避免重复计息 |
| src/cvar_portfolio/etf/execution.py | Order、execute_orders（单笔适配，保持新排序） | plan_orders_with_diagnostics是等权候选入口，需新建加权计划器 |
| src/cvar_portfolio/etf/metrics.py | daily_net_returns、sharpe、cvar_loss | 不能把行业合成收益当账户收益 |
| src/cvar_portfolio/etf/artifacts.py | sha256、fingerprint、atomic_json、contained | 新清单必须绑定新模块和证据，不能伪造旧训练依赖 |
| src/cvar_portfolio/research_etf_backtest.py | 连续账本/缺行审计思路、既有回归夹具 | simulate按每5日与等权执行；run绑定旧模型和2021—2023，不直接调用 |

已确认旧execute_orders按代码排序且Order不含权重；新模块使用WeightedOrder扩展权重，先按新规则排序，再逐笔调用旧execute_orders，保留其资金、费用和结算校验。不改共享执行器，不全盘复制旧训练流水线。

### 0.2 拟新增文件

统一代码包：src/cvar_portfolio/etf_rotation/。

| 文件 | 职责 | 任务 |
|---|---|---|
| __init__.py、protocol.py | 独立协议、表契约、冻结参数校验 | T01 |
| evidence.py、data.py | 时点身份、日历/收益/覆盖证据、只读适配 | T02 |
| universe.py | 252/20准入、代理61端点资格及原因 | T03 |
| signals.py | 前日成员行业收益、60日评分 | T04 |
| allocation.py | 代理选择、行业排名、逆波动封顶及对照权重 | T05 |
| schedule.py | 周信号/下一日执行、固定国债选择 | T06 |
| orders.py | 信号时点费用预算、冻结数量、确定性执行 | T07 |
| account.py | 日账本、暂估、两段独立起账 | T08 |
| evaluation.py、audit.py | 指标、独立订单重放与因果检查 | T09 |
| pipeline.py、synthetic.py | 阶段入口、身份绑定、冻结、恢复及人工夹具 | T10 |
| report.py | 覆盖/策略报告、图表及非盲标签 | T11 |

另建configs/etf-industry-rotation.json；configs/etf-industry-rotation.evidence.json只放来源/证据索引和空缺状态，不伪造历史映射。脚本check_etf_rotation_evidence.py、run_etf_industry_rotation.py、audit_etf_industry_rotation.py与report_etf_industry_rotation.py位于scripts/。

测试位于tests/unit/etf_rotation/与tests/integration/test_etf_rotation_*.py；测试夹具只用人工数据，不加载大原件。产物唯一根artifacts/etf-industry-rotation/（现有忽略规则覆盖）。证据原文及大表也放制品目录，只提交来源索引、摘要和审计记录。

### 0.3 依赖与检查点

T01 → T02 → T03 → T04 → T05；T02/T03 → T06；T01 → T07；T05/T06/T07 → T08 → T09 → T10 → T11。

- 检查点C1：T01—T06，合成点时池与权重可验收，真实证据缺口独立列出。
- 检查点C2：T07—T10，合成账户、独立审计、范围隔离和恢复通过。
- 检查点C3：T11，证据充分则运行开发6账户、冻结后段6账户；不足则交付工程及明确阻断记录，不能报告真实绩效成功。

每任务测试通过后按列出的文件选择性提交。已有用户在途修改不纳入提交，不运行git add .。步骤通常为2—5分钟工程动作；历史证据核查按单证券/单来源逐条记录，不承诺固定完成时间。

## T01：独立协议与数据契约

**Files:** 新增configs/etf-industry-rotation.json；src/cvar_portfolio/etf_rotation/__init__.py、protocol.py；tests/unit/etf_rotation/test_protocol.py。

**Interfaces:** load_protocol(path: Path) -> dict；validate_protocol(config: dict) -> None。后续表均用Polars，日期为Date、可得时间为带Asia/Shanghai时区Datetime；按date/code唯一键校验，未知不得补成verified。

最小协议正文如下；路径仅用于未来执行，本轮不创建该JSON：

```json
{
  "schema_version": 1,
  "strategy": "industry_rotation_a",
  "source_root": "E:/AI+风险管理/数据/ETF数据",
  "source_manifest": "artifacts/etf-audit/20261117-v2/source_manifest.csv",
  "source_manifest_sha256": "fa47d9ef70e5acae2cfd116e0c064fac20eb468499c9e54f500d33b8e8b1e35f",
  "history_observations": 252,
  "liquidity_days": 20,
  "min_amount_cny": 10000000,
  "momentum_days": 60,
  "volatility_ddof": 1,
  "max_industries": 3,
  "max_industry_weight": 0.5,
  "positive_momentum": true,
  "index_deduplication": false,
  "rebalance": "last_published_market_day_of_week",
  "execution": "next_market_close_fixed_units",
  "signal_time": "18:00:00+08:00",
  "initial_cash": "1000000",
  "unit_step": "0.00000001",
  "costs": ["0.0005", "0.001"],
  "cash_return": 0,
  "missing_policy": "past_quote_valuation_no_trade_no_signal_fill",
  "warmup_start": "2016-01-04",
  "development": ["2021-01-01", "2023-12-31"],
  "evaluation": ["2024-01-01", "2026-09-30"],
  "accounts": ["rotation", "all_industries", "treasury_hold"],
  "data_certified": false,
  "final_is_blind": false,
  "promotion_allowed": false
}
```

18:00只定义研究决策时间，不证明供应商日线在18:00已可得。quote_known_at超出边界时不能使用当天行情。

表契约：Quotes含trade_date/ts_code/close/adj_factor/amount_cny/volume_lots及源路径/哈希；Admitted含trade_date/ts_code/group_id/asset_type（industry或treasury）/unit_price/amount_cny/quote_known_at/return_valid/observed/tradable；unit_price是有收益证据绑定的合成总回报单位，不能标成真实份额价格。Evidence含kind、ts_code（或全局*）、effective_from/to、published_at、collected_at、source、sha256、status、payload。后续模块每个结果均带valid/reason，禁止以空输出默默成功。

- [ ] 写失败测试：固定字段改动必须拒绝；未知策略、负成本、NaN、缺列、重复日期代码拒绝。

```python
import json
from pathlib import Path
import pytest
from cvar_portfolio.etf_rotation.protocol import load_protocol, validate_protocol

def test_strategy_requires_weekly_next_close():
    c = load_protocol(Path("configs/etf-industry-rotation.json"))
    c["execution"] = "same_close"
    with pytest.raises(ValueError):
        validate_protocol(c)
```

- [ ] 运行D:/python/python.exe -m pytest tests/unit/etf_rotation/test_protocol.py -q，确认因缺新接口失败。
- [ ] 实现完整字段集合校验；固定枚举与设计值不符抛ValueError；所有JSON数字禁止非有限值；保留独立配置，不调用旧主配置validate去改锁。

```python
import json
from pathlib import Path

def load_protocol(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_protocol(config)
    return config
```

- [ ] 重跑该测试；增加正确协议通过及两个成本生成6个唯一账户ID的断言。
- [ ] 只提交本任务文件，提交说明feat(etf-rotation): freeze independent strategy protocol。

## T02：证据适配与开发范围读取

**Files:** 新增evidence.py、data.py、configs/etf-industry-rotation.evidence.json、scripts/check_etf_rotation_evidence.py、tests/unit/etf_rotation/test_evidence.py、tests/integration/test_etf_rotation_data.py。

**Interfaces:** evidence_at(records: list[dict], code: str, kind: str, as_of: datetime) -> dict | None；admit_panel(quotes: pl.DataFrame, evidence: list[dict], calendar: pl.DataFrame, config: dict) -> tuple[pl.DataFrame,pl.DataFrame]（Admitted/排除记录）；check_admission(panel: pl.DataFrame, exclusions: pl.DataFrame, evidence: list[dict], phase: str) -> dict（checks、blocked、source_hashes）。load_panel(config: dict, evidence_path: Path, phase: str, freeze: dict | None) -> tuple[pl.DataFrame,pl.DataFrame]（Admitted/Calendar），phase仅development/evaluation。冻结验证由T10负责，在调用evaluation读取器之前执行。

Calendar列trade_date/known_at/source_sha256，排除未公布日期；有覆盖证明的休市记录另存闭市表。上市、分类变更和终止交易以证据生效时间和公开时间共同约束，不用today名称。

- [ ] 写失败测试，阻止事后公开分类被回填，并测试同一天重叠冲突证据抛错。

```python
from datetime import datetime, timezone, timedelta
from cvar_portfolio.etf_rotation.evidence import evidence_at
TZ = timezone(timedelta(hours=8))

def test_late_publication_cannot_reclassify_past():
    record = dict(ts_code="510001.SH", kind="industry", status="verified",
                  effective_from="2021-01-01", effective_to="2021-12-31",
                  published_at="2021-06-01T12:00:00+08:00", payload={"group_id":"G1"})
    assert evidence_at([record], "510001.SH", "industry",
                       datetime(2021,3,1,18,tzinfo=TZ)) is None
```

- [ ] 运行对应新测试确认失败；用monkeypatch拦截read_quotes，断言development始终end≤2023-12-31，evaluation无冻结清单时read_quotes调用数0。
- [ ] 实现时间过滤：published_at≤as_of且effective_from≤as_of.date≤effective_to；全局与证券证据冲突时拒绝，不能靠排序选择最近一条掩盖矛盾。只有verified支持严格准入。

```python
from datetime import date, datetime

def evidence_at(records, code, kind, as_of):
    hits = [r for r in records if r["ts_code"] in (code, "*")
            and r["kind"] == kind and r["status"] == "verified"
            and datetime.fromisoformat(r["published_at"]) <= as_of
            and date.fromisoformat(r["effective_from"]) <= as_of.date()
            <= date.fromisoformat(r["effective_to"])]
    if len(hits) > 1:
        raise ValueError("conflicting historical evidence")
    return hits[0] if hits else None
```

- [ ] 建立证据检查表：身份/行业、上市与终止、交易日历、成交额单位、日收益/复权/可得时间、已退市覆盖。先检查既有本地审计资料；不足时从交易所、基金公司历史公告补来源与快照，不按收益选择要核验的ETF。每条存证据原文位置和支持的具体断言；未经核验保持missing，不把“已发请求”写为verified。完整数据覆盖不能由日线代码列表自行证明。
- [ ] 适配行业ETF和国债身份后再核验相关行情，非目标记录列排除原因；不沿用local_research.classify_name。只将已核验的收益换算为合成单位：每只ETF首个可得有效点锚定1，后续只连乘当时可得的每日总回报。不得以最终价格或未来复权基数归一化历史绝对单位价；缺行恢复需核验跨缺口累计收益，不能先补零连乘。缺行保留缺失，已观测异常标invalid并溯源。对纳入观察的标的出现异常，后续持仓估值必须停止。
- [ ] 运行两文件测试；检查原件SHA读前/读后相同。证据不全也可完成合成测试，但真实阶段必须标blocked_evidence。
- [ ] 提交本任务代码/证据索引，来源快照与大表保留在忽略目录；提交说明feat(etf-rotation): add point-in-time admission and scoped reads。

## T03：逐日准入与ETF代理资格

**Files:** 新增universe.py、tests/unit/etf_rotation/test_universe.py。

**Interfaces:** eligibility(panel: pl.DataFrame, calendar: pl.DataFrame, config: dict) -> pl.DataFrame。输出date/ts_code/group_id/asset_type/history_count/amount20/vol60/member_eligible/proxy_eligible/reason。只在当日身份已知且有有效价格、20日完整金额、≥252有效历史时member_eligible；proxy_eligible另外要求连续61有效价格和正波动。

- [ ] 写失败测试，验证不把缺行当零、不压缩日期窗口；直接测试滚动核心函数window_stats(prices: list[float | None], amounts: list[float | None]) -> dict。

```python
from cvar_portfolio.etf_rotation.universe import window_stats

def test_gap_cannot_be_compressed_out_of_rolling_window():
    p = [100 + i * .1 + (i % 2) * .01 for i in range(300)]
    a = [10_000_000.] * 300
    p[-2] = None
    s = window_stats(p, a)
    assert s["history_count"] == 299
    assert s["vol60"] is None
    a[-2] = None
    assert window_stats(p, a)["amount20"] is None
```

- [ ] 运行D:/python/python.exe -m pytest tests/unit/etf_rotation/test_universe.py -q确认失败。
- [ ] 实现按完整日历左连接每只已出现证券的历史，累计有效close只计真实观测；金额20/价格61使用日历位置切片，遇null不drop_nulls后重算。

```python
import numpy as np

def window_stats(prices, amounts):
    finite_positive = lambda x: x is not None and np.isfinite(x) and x > 0
    history = sum(finite_positive(p) for p in prices)
    a = amounts[-20:]
    avg = float(np.mean(a)) if len(a)==20 and all(
        v is not None and np.isfinite(v) and v >= 0 for v in a) else None
    p = prices[-61:]
    vol = None
    if len(p)==61 and all(finite_positive(v) for v in p):
        x = np.asarray(p, dtype=float)
        value = float(np.std(x[1:]/x[:-1]-1, ddof=1))
        vol = value if np.isfinite(value) and value > 0 else None
    return {"history_count": history, "amount20": avg, "vol60": vol}
```

- [ ] 加入251/252边界、金额刚好1,000万/略低、金额零与缺失不同、未知身份、已退市、零波动、证券输入乱序结果不变的测试；实际批量实现可用分组滚动，但与以上独立核心结果一致。
- [ ] 测试通过后提交，说明feat(etf-rotation): implement causal eligibility windows。

## T04：前日成员行业链与60日评分

**Files:** 新增signals.py、tests/unit/etf_rotation/test_signals.py。

**Interfaces:** industry_returns(panel: pl.DataFrame, eligible: pl.DataFrame, calendar: pl.DataFrame) -> tuple[pl.DataFrame,pl.DataFrame]（日期行业收益/前日成员审计）；score_industries(returns: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame（date/group_id/return60/vol60/score/valid/reason）。核心equal_return(members: tuple[str,...], previous: dict, current: dict) -> float | None；score_window(returns: list[float | None]) -> dict。

- [ ] 写失败测试：不能因当天新成员暴涨而把它纳入当天合成；预定成员缺行不能移除并重权。

```python
import pytest
from cvar_portfolio.etf_rotation.signals import equal_return

def test_previous_membership_and_no_survivor_renormalization():
    assert equal_return(("a", "b"), {"a":100,"b":100},
                        {"a":110,"b":90,"new":10000}) == pytest.approx(0)
    assert equal_return(("a", "b"), {"a":100,"b":100}, {"a":110}) is None
```

- [ ] 运行该文件测试确认失败。
- [ ] 实现以下核心，按Calendar的前一个交易日定位成员，不能按groupby后的上一有效记录定位。

```python
import numpy as np

def equal_return(members, previous, current):
    if not members:
        return None
    if len(set(members)) != len(members):
        raise ValueError("duplicate ETF member")
    if any(c not in previous or c not in current for c in members):
        return None
    p = np.array([previous[c] for c in members], dtype=float)
    q = np.array([current[c] for c in members], dtype=float)
    if not np.isfinite(p).all() or not np.isfinite(q).all() or min(p.min(),q.min()) <= 0:
        return None
    return float(np.mean(q/p-1))

def score_window(returns):
    x = np.array(returns[-60:], dtype=float)
    if len(x)!=60 or not np.isfinite(x).all() or np.any(x<=-1):
        return {"return60":None,"vol60":None,"score":None,"valid":False}
    total = float(np.expm1(np.log1p(x).sum()))
    vol = float(x.std(ddof=1))
    valid = bool(np.isfinite(total) and np.isfinite(vol) and vol>0)
    return {"return60":total,"vol60":vol,"score":total/vol if valid else None,"valid":valid}
```

- [ ] 加入60完整/59不足、零波动、负动量评分仍计算但选池排除、行业变更只影响后续区间测试。成员审计存member_date/return_date/code/weight，权重总和1，缺价留记录。
- [ ] 运行测试并提交，说明feat(etf-rotation): build prior-member industry momentum。

## T05：代理选择、行业权重与对照

**Files:** 新增allocation.py、tests/unit/etf_rotation/test_allocation.py。

**Interfaces:** choose_proxies(eligible: pl.DataFrame, day: date) -> pl.DataFrame；capped_inverse_vol(vols: dict[str,float], equity: float, cap: float=.5) -> dict[str,float]；target_weights(scores: pl.DataFrame, proxies: pl.DataFrame, treasury_code: str, arm: str) -> dict[str,float]。返回代码权重，同时保存每个行业选入/跳过原因及原始权重；完整诊断由build_targets(scores: pl.DataFrame, eligible: pl.DataFrame, schedule: pl.DataFrame, treasury_code: str, arm: str) -> tuple[pl.DataFrame,pl.DataFrame]汇总。

- [ ] 写失败测试，确认k=2股票总和2/3并非封顶后降低仓位。

```python
import pytest
from cvar_portfolio.etf_rotation.allocation import capped_inverse_vol

def test_cap_redistributes_without_changing_equity_budget():
    w = capped_inverse_vol({"a":.01,"b":.04},2/3)
    assert w["a"] == pytest.approx(.5)
    assert w["b"] == pytest.approx(1/6)
    assert sum(w.values()) == pytest.approx(2/3)
```

- [ ] 运行该文件测试确认失败。
- [ ] 实现水位分配，不使用数值优化器；输入不正/非有限或equity>n×cap立即报错，零行业只允许equity=0。

```python
import math

def capped_inverse_vol(vols, equity, cap=.5):
    if not math.isfinite(equity) or not math.isfinite(cap) or cap<=0 or equity<0:
        raise ValueError("invalid budget")
    if any(not math.isfinite(v) or v<=0 for v in vols.values()):
        raise ValueError("invalid volatility")
    if equity > len(vols)*cap + 1e-12:
        raise ValueError("infeasible cap")
    active = dict(vols); result = {}; remaining = equity
    while active:
        scale = min(active.values())
        inv = {c:scale/v for c,v in active.items()}
        proposed = {c:remaining*x/sum(inv.values()) for c,x in inv.items()}
        over = [c for c,w in proposed.items() if w>cap]
        if not over:
            result.update(proposed); break
        for c in over:
            result[c]=cap; remaining-=cap; del active[c]
    return result
```

- [ ] choose_proxies先filter(proxy_eligible)，再按amount20降序/代码升序；target_weights对有效行业按score降序/group_id升序，过滤return60>0取3组。空行业返回{treasury:1}。all_industries使用全部有效行业代理且不做正动量筛选，组内一只、组间等权；该对照不受主策略最多3组/50%上限约束。treasury_hold只固定国债。
- [ ] 补k=0/1/3、最高流动性但无效vol跳过、同分/同额、输入乱序、当期掉榜退出、负动量不进主策略却进对照测试；assert权重非负且和为1。
- [ ] 通过后提交，说明feat(etf-rotation): add proxy selection and capped risk weights。

## T06：已公布日历、周度调仓和固定国债

**Files:** 新增schedule.py、tests/unit/etf_rotation/test_schedule.py。

**Interfaces:** week_end_dates(known_dates: list[date]) -> set[date]仅为已验证完整周日历的内部核心；weekly_schedule(calendar: pl.DataFrame, start: date, end: date) -> pl.DataFrame（signal_date/execute_date）；select_treasury(eligible: pl.DataFrame, as_of: date) -> dict（code/selection_date/amount20/evidence_ids）；scope_dates(calendar: pl.DataFrame, phase: str, config: dict) -> list[date]。

- [ ] 写失败测试：周五休市则周四信号、下周一收盘执行；不能因评价终点恰为周三而把周三当周末。

```python
from datetime import date, datetime, timezone
import polars as pl
from cvar_portfolio.etf_rotation.schedule import weekly_schedule

def test_week_endpoint_comes_from_calendar_not_sample_tail():
    days=[date(2021,2,8),date(2021,2,9),date(2021,2,10),date(2021,2,18),date(2021,2,19),date(2021,2,22)]
    cal=pl.DataFrame({"trade_date":days,"known_at":[datetime(2020,12,1,tzinfo=timezone.utc)]*len(days),
                      "source_sha256":["synthetic"]*len(days)})
    s=weekly_schedule(cal,date(2021,2,8),date(2021,2,18))
    assert s.select("signal_date","execute_date").rows()==[(date(2021,2,10),date(2021,2,18))]
```

- [ ] 运行该文件测试确认失败。
- [ ] 按ISO年/周分组预先已公布交易日历，检查整周开放/休市覆盖证据再取周末；次日来自完整日历后按执行区间筛选。不能先截行情或end日期再groupby周末。已知日历变更只从公告时点影响后续信号，若不知未来一周安排输出calendar_unavailable。

```python
from collections import defaultdict

def week_end_dates(known_dates):
    groups=defaultdict(list)
    for d in known_dates:
        groups[d.isocalendar()[:2]].append(d)
    return {max(group) for group in groups.values()}
```

- [ ] 国债选择只看首段开始前最后已知交易日，过滤treasury身份/member_eligible，不加行业正动量条件，按amount20降序/代码升序。无候选抛EvidenceMissing并输出诊断；不能使用2021之后数据选代理。冻结结果供后段原样读取。
- [ ] 加测试：一年首周跨年、信号在期初前但执行在期初、假期、数据缺失不改交易日历、无国债阻断、后续更高成交额不改固定代码、终点不发区间外订单。
- [ ] 通过后提交，说明feat(etf-rotation): schedule weekly decisions and freeze treasury proxy。

## T07：带费用预算的权重订单与确定性执行

**Files:** 新增orders.py、tests/unit/etf_rotation/test_orders.py。

**Interfaces:** plan_weighted_orders(book: Book, weights: dict[str,Decimal], signal_quotes: dict[str,Decimal], tradable: set[str], cost: Decimal, signal_date: date, execute_date: date, unit_step: Decimal) -> tuple[tuple[WeightedOrder,...],list[dict]]；fill_weighted_orders(book: Book, orders: tuple[WeightedOrder,...], observed_quotes: dict[str,Decimal], tradable: set[str], cost: Decimal, day: date, settlement_date: date, unit_step: Decimal) -> tuple[Book,list[dict]]。下一结算日由T06完整日历提供，即使评价最后一天也传入下一交易日期元数据，无需读取该日价格。WeightedOrder保留旧Order验证并增加target_weight；order_id由账户ID/信号日/代码/方向稳定生成。

```python
from dataclasses import dataclass
from decimal import Decimal
from cvar_portfolio.etf.execution import Order

@dataclass(frozen=True)
class WeightedOrder(Order):
    target_weight: Decimal

    def __post_init__(self):
        super().__post_init__()
        if not self.target_weight.is_finite() or not 0 <= self.target_weight <= 1:
            raise ValueError("invalid target weight")
```

- [ ] 依据已核对的旧Order构造签名及execute_orders排序，写失败测试固定信号数量和资金不足整单拒绝。

```python
from datetime import date
from decimal import Decimal as D
from cvar_portfolio.etf.ledger import Book
from cvar_portfolio.etf_rotation.orders import plan_weighted_orders, fill_weighted_orders

def test_fixed_quantity_does_not_look_at_next_close():
    t,u=date(2021,1,8),date(2021,1,11)
    book=Book(t,D(100),{},{},{},(),{},())
    orders,_=plan_weighted_orders(book,{"a":D(1)},{"a":D(10)},
                                 {"a"},D(0),t,u,D(".00000001"))
    low,fl=fill_weighted_orders(book,orders,{"a":D(9)},{"a"},D(0),u,date(2021,1,12),D(".00000001"))
    high,fh=fill_weighted_orders(book,orders,{"a":D(11)},{"a"},D(0),u,date(2021,1,12),D(".00000001"))
    assert orders[0].quantity==D(10)
    assert low.cash==D(10) and high.cash==D(100)
    assert fl[0]["status"]=="filled"
    assert fh[0]["reason"]=="insufficient_cash"
```

- [ ] 运行D:/python/python.exe -m pytest tests/unit/etf_rotation/test_orders.py -q确认失败。
- [ ] 信号日先按NAV×目标权重÷信号价算目标数量；从已有持仓减目标算卖量，目标减已有持仓算买量；缺行/不可交易标的不产生订单但持仓保留。所有sell只用信号时可卖数量，禁止借入。
- [ ] 在信号时预留费用，避免全仓目标在平价情况下也必然资金不足：用计划卖出净收入加现金计算可买预算，按同一比例缩小所有计划买量，向下取unit_step整倍数。下一日不能重算该比例。该工程细节遵守已批准的信号时冻结数量、无借贷口径，并记录fee_budget_scaling。

```python
from decimal import Decimal as D, ROUND_FLOOR

def budget_buys(desired, prices, cash, sale_notional, cost, step):
    available=cash+sale_notional*(D(1)-cost)
    need=sum((q*prices[c]*(D(1)+cost) for c,q in desired.items()),D(0))
    ratio=min(D(1),available/need) if need else D(0)
    return {c:((q*ratio/step).to_integral_value(rounding=ROUND_FLOOR)*step)
            for c,q in desired.items()}
```

- [ ] 执行先卖（代码升序）再买（target_weight降序/代码升序），只允许day=execute_date；拒绝缺价、异常价、不可交易、超可卖数量或现金不足订单，每笔失败费用0。成交费用=quantity×成交价×cost；所有订单日终到期，禁止自动顺延。fill函数按上述顺序逐笔调用execute_orders，传入仅当前观察价格和tradable形成的研究交易规则（can_buy/can_sell、buy_lot=unit_step、odd_lot_rule=allow、settlement_date、当日研究可得时点）；逐笔调用保留旧函数的apply_events(book,[],day)单位成熟行为；本策略周频下已买单位应在下一周可卖，保留成熟记录，但不将研究结算视为真实规则认证。
- [ ] 补测试：5bp平价全仓能成交且留非负现金；买卖均扣费；卖单失败后的买单按实际现金拒绝；权重大者先买；过期订单不执行；信号日缺价不能凭暂估生成交易；不修改book输入；数量为0不生成单。
- [ ] 通过后提交，说明feat(etf-rotation): add weighted fixed-unit orders with causal fees。

## T08：连续账户、期初入场与缺行处理

**Files:** 新增account.py、tests/unit/etf_rotation/test_account.py、tests/integration/test_etf_rotation_accounting.py。

**Interfaces:** simulate_rotation(days: list[date], schedule: pl.DataFrame, market: dict[date,dict[str,dict]], targets: dict[date,dict[str,Decimal]], initial_cash: Decimal, cost: Decimal, unit_step: Decimal, next_date: dict[date,date]) -> dict。market单条含price:Decimal、observed:bool、valid:bool、tradable:bool、terminated_unsettled:bool。输出ledger/positions/orders/fills/diagnostics/stale_valuations/failure，字段包括日期、现金、净值、原始报价时点、目标/实际股债暴露；不在失败时返回完整metrics。

- [ ] 写失败测试，首次入场不赚取成交前涨幅，持仓缺价维持数量并在恢复日补累计变化。夹具放本测试文件，避免依赖未定义的神奇fixture。

```python
from datetime import date
from decimal import Decimal as D
import polars as pl
from cvar_portfolio.etf_rotation.account import simulate_rotation

def test_missing_valuation_and_first_close_execution():
    s=date(2021,1,8)
    days=[date(2021,1,11),date(2021,1,12),date(2021,1,13)]
    def quote(p):
        return dict(price=D(p),observed=True,valid=True,tradable=True,
                    terminated_unsettled=False)
    market={s:{"a":quote("10")},days[0]:{"a":quote("9")},
            days[1]:{},days[2]:{"a":quote("12")}}
    schedule=pl.DataFrame({"signal_date":[s],"execute_date":[days[0]]})
    result=simulate_rotation(days,schedule,market,{s:{"a":D(1)}},D(100),D(0),D(".00000001"),
                             {s:days[0],days[0]:days[1],days[1]:days[2],days[2]:date(2021,1,14)})
    assert result["failure"] is None
    assert [D(str(x["nav"])) for x in result["ledger"]]==[D(100),D(100),D(130)]
    assert result["stale_valuations"][0]["price_as_of"]==days[0]
```

此例信号10元冻结10单位，首日9元成交留10元现金，首日净值100；缺价仍100；恢复12元净值130，避免误写成120或把首日跌幅计入持仓收益。

- [ ] 运行两个新测试文件确认失败。
- [ ] 实现循环：用期初前最后有效信号生成第一批订单（虚拟100万元现金状态，不回填期前收益）；逐交易日更新观察报价缓存→已有持仓估值检查→到期订单执行→净值及成交/拒单记录→若周信号日生成下一日订单。日期不中断、不按年度重置开发段。

```python
from decimal import Decimal as D

def value_positions(units, last_valid, day_index):
    total=D(0); stale=[]
    for code,quantity in units.items():
        if quantity<=0:
            continue
        if code not in last_valid:
            raise ValueError("held ETF has no past observed price")
        price,as_of,index=last_valid[code]
        total+=quantity*price
        if index<day_index:
            stale.append({"ts_code":code,"price_as_of":as_of,
                          "stale_days":day_index-index,"units":str(quantity)})
    return total,stale
```

- [ ] observed异常不能用cache覆盖；缺行不交易；terminated_unsettled持仓停止账户。first_signal和每一执行日所需next_date必须存在，缺少下一结算日期时明确阻断，不能按自然日猜测。恢复日用新价格直接估值原数量。每个持仓日保留Decimal字符串；CSV/Parquet绘图用float不反写账本。
- [ ] 两段独立现金起账；首日前周信号只有当其预定执行日落在段内才执行，不把过期订单挪到首日。固定国债持有对照仅在首个合法执行日尝试建立一次仓位，后续周度仅对尚未买足的目标重新计划，已建仓不主动交易；明确拒单可能导致现金等待且报告次数。结束只执行此前到期订单并估值，不强平或生成到期在段外的订单。
- [ ] 测试持仓缺行、待卖ETF缺行、国债买单失败、异常持仓停止、退出行业后继续待售、假期、不额外终点费用、两段重置和目标/实际偏离；与旧账户在单ETF/同信号条件下核对金额而非直接调用旧simulate。
- [ ] 通过后提交，说明feat(etf-rotation): add weekly continuous accounts and stale valuation。

## T09：指标与独立审计

**Files:** 新增evaluation.py、audit.py、scripts/audit_etf_industry_rotation.py、tests/unit/etf_rotation/test_evaluation.py、tests/integration/test_etf_rotation_audit.py。

**Interfaces:** evaluate_account(ledger: pl.DataFrame, initial_cash: float) -> pl.DataFrame（全段及逐年）；replay_account(orders: pl.DataFrame, fills: pl.DataFrame, positions: pl.DataFrame, ledger: pl.DataFrame, initial_cash: Decimal, cost: Decimal, market: dict[date,dict[str,dict]], schedule: pl.DataFrame) -> dict；audit_run(run_root: Path) -> dict。生产指标复用现有metrics；审计独立重算，不能只比对同一个函数两次输出。

- [ ] 写失败测试：日净收益包括第一日费用；39天样本5%尾部需要1.95个观测而非取整。

```python
import numpy as np
import pytest
from cvar_portfolio.etf.metrics import cvar_loss, sharpe

def test_fractional_tail_and_zero_volatility():
    returns=np.array([-.20,-.10]+[0.]*37)
    assert cvar_loss(returns)==pytest.approx((.20+.95*.10)/1.95)
    assert sharpe(np.zeros(39)) is None
```

上例检验已复用接口，本身预计通过；本任务的新增失败测试应针对evaluate_account导入和故意篡改成交费用/数量/估值时点时audit_run拒绝。不可把已经通过的旧函数测试称为新增功能的失败证据。

- [ ] 建造T08的小账户保存夹具，改变一笔fee使其与quantity×price×cost不一致，断言replay_account抛ValueError；改变price_as_of至未来也必须失败。运行新测试确认失败。
- [ ] 实现Decimal重放，从每笔订单核对执行日期、顺序、冻结数量、买入全单可负担性和卖出可卖数量，不接受仅相信fills.status；拒单原因需要用当日报价/交易状态重建，因此audit_run加载冻结market与对应schedule输入，不只读账本。独立现金公式如下。

```python
from decimal import Decimal as D

def replay_filled(fills, initial_cash, cost):
    cash=initial_cash; units={}
    for row in fills:
        if row["status"]!="filled":
            if D(str(row["fee"]))!=0:
                raise ValueError("rejected order charged fee")
            continue
        c=row["ts_code"]; q=D(str(row["quantity"])); p=D(str(row["price"]))
        fee=q*p*cost
        if fee!=D(str(row["fee"])):
            raise ValueError("incorrect fee")
        sign=D(1) if row["side"]=="buy" else D(-1)
        cash-=sign*q*p+fee; units[c]=units.get(c,D(0))+sign*q
        if cash<0 or units[c]<0:
            raise ValueError("borrowing or shorting")
    return cash,units
```

- [ ] 独立逐日检查现金+单位×估值=净值，Decimal账本差异≤1e-6元；净值/指标float重算绝对误差≤1e-10，极小分母导致夏普不稳定时明确记录，不硬凑通过。验证代码级持仓不删除、暂估只有缺行、恢复累计变动完整、末日未强平。
- [ ] 报告年化收益/波动/夏普、最大回撤、分数尾部CVaR95、gross双边成交金额/NAV的年化换手、费用、三类资产实际暴露及偏离、行业数、代理切换、暂估暴露；逐年第一日收益继续使用上年最后净值，不把每年重置为100万。无完整账户不生成排名，部分结果只作故障诊断。
- [ ] 补审计篡改测试：调换两笔资金紧张买单、将成交日改成信号日、增加未有订单成交、删除拒单、全现金零波动。通过后提交，说明feat(etf-rotation): independently audit accounts and Sharpe metrics。

## T10：阶段入口、冻结、恢复和因果集成

**Files:** 新增pipeline.py、synthetic.py、scripts/run_etf_industry_rotation.py、tests/integration/test_etf_rotation_pipeline.py、tests/integration/test_etf_rotation_causality.py。

**Interfaces:** synthetic_inputs(config: dict) -> dict在synthetic.py定义，返回panel/evidence/calendar/market/next_date；run_stage(stage: str, config_path: Path, inputs: dict[str,Path], out: Path, mode: str) -> dict；stage仅admit/signals/backtest/audit/freeze/report，mode仅synthetic/development/evaluation。freeze_run(development_root: Path, config_path: Path, output: Path) -> dict；verify_freeze(freeze: dict, config: dict, inputs: dict[str,Path]) -> None。

- [ ] 写失败测试：未冻结不能读评价价格；冻结之后修改策略参数、代码、国债代码或已绑定证据均拒绝；synthetic上游不得接真实入口。

```python
from pathlib import Path
import pytest
from cvar_portfolio.etf_rotation.pipeline import run_stage

def test_evaluation_without_freeze_is_blocked_before_read(tmp_path):
    with pytest.raises(ValueError,match="freeze"):
        run_stage("admit",Path("configs/etf-industry-rotation.json"),{},
                  tmp_path/"run","evaluation")
```

这里先检查freeze再检查输出路径；集成测试同时monkeypatch行情读取器，断言调用数0。synthetic测试根可为tmp_path，真实产物必须在正式artifacts/etf-industry-rotation/，测试模式不得写真实已认证标记。

- [ ] 运行新集成文件确认失败。
- [ ] 阶段清单绑定config、设计、源清单、Calendar、全部证据/分类字典、上游清单、新模块及所有实际复用文件哈希、依赖版本和模式。真实根新建唯一run目录，目录存在则拒绝覆盖；恢复只允许同身份通过清单验签的completed阶段，running/failed阶段保留现场并新建attempt。失败写异常和最后成功日期，未完整的账户不能缓存为completed。

```python
from cvar_portfolio.etf.artifacts import fingerprint

def stage_identity(stage, mode, config_hash, input_hashes, implementation_hashes):
    return fingerprint({"stage":stage,"mode":mode,"config":config_hash,
                        "inputs":input_hashes,"implementation":implementation_hashes})
```

- [ ] freeze条件：开发6账户全部完整、独立审计通过、代码/参数未按评价期选择、证据准入通过。保存开发证据和完整源文件清单哈希（可以哈希后段文件字节，不解析后段价格），固定国债和分组规则；状态final_is_blind=false/promotion_allowed=false。
- [ ] 证据版本可预先包含后段历史公告，但点时查询必须过滤published_at；开发资格不能因后段资料的存在改变。若冻结后补充后段所需证据，写新输入版本及“补证重跑”记录，不能回写旧清单为原先已经充分；方法参数保持，结果按重复非盲评价披露。
- [ ] synthetic_inputs按2019-01-01开始的420个工作日建立明确标注为人工的日历（不是现实交易日历），4行业各2ETF及1国债。全部身份在首日前已知；每ETF成交额2,000万元以上、每日正负变化、确定性无随机种子搜索；人工证据有synthetic标签，只能走synthetic模式。证券价格生成核心如下，其余日期/行业/金额按固定代码顺序创建，既有状态字段全部显式提供。

```python
import numpy as np

def synthetic_prices(n, code_index):
    day=np.arange(n,dtype=float)
    ret=.0003+.002*np.sin(day/7+code_index)
    return 100*np.exp(np.cumsum(np.log1p(ret)))
```

- [ ] 因果测试从人工420交易日/4行业/国债构造：对截点t之后的价格、金额、行业变更和上市状态大幅改写，重跑admit→targets→orders；逐表比较t及之前内容相同。前缀截断测试仍提供事先公布的整周日历，避免把最后观察日误当周末。
- [ ] 对未来实际成交不要求相同，只核对t信号订单；对同一已成交历史续跑必须与一次性结果一致。中断重启、产物篡改、前后路径逃逸、错误模式串用、两账户成本污染均需失败测试。
- [ ] 跑新单元/集成及相关旧模块回归；不运行真实训练。通过后提交，说明feat(etf-rotation): add frozen staged runs and causality checks。

## T11：真实准入、有限回测及最终交付

**Files:** 新增report.py、scripts/report_etf_industry_rotation.py、tests/integration/test_etf_rotation_report.py、docs/ETF行业轮动实施进度.md、docs/ETF行业轮动数据证据与准入报告.md、docs/ETF行业轮动策略报告.md；同步README.md、AGENTS.md、docs/项目说明.md、docs/版本迭代记录.md。

**Interfaces:** build_report(run_root: Path, audit: dict) -> Path。只消费被清单绑定且审计通过的制品；读取失败/阻断制品时生成状态报告，不生成貌似完整的绩效图。

- [ ] 写失败测试，使用T08人工账户制品：无audit或账本哈希不一致拒绝成功报告；blocked_evidence只输出缺口；图表/指标必须带synthetic或非盲标签。
- [ ] 运行D:/python/python.exe -m pytest tests/integration/test_etf_rotation_report.py -q确认失败。
- [ ] 实现八表：证据准入、逐日覆盖及排除原因、行业成员/代理、目标与实际暴露、全期及逐年指标、成交与费用、缺行与拒单、协议/代码/数据身份。五图：累计净值、回撤、股债现金暴露、滚动60日年化波动、行业权重。图中无数据区间留空，不连线跨越缺口；图标题写费用及评价段。

```python
from cvar_portfolio.etf.artifacts import validate_manifest

def report_label(mode, complete, evidence_passed):
    if mode=="synthetic":
        return "合成工程验收，不能解释为金融绩效"
    if not evidence_passed:
        return "数据证据未闭合，真实严格评价未运行"
    if not complete:
        return "账户不完整，仅故障诊断"
    return "冻结协议的非盲历史研究；非实盘成交认证"
```

- [ ] 工程验收一次：运行新单元/集成测试；全链路合成admit→signals→backtest→audit→report及同身份恢复。核对期初费用、6账户和冻结拒绝路径；检查五图可读、八表齐全。审计通过后才进入真实阶段。
- [ ] 真实证据核查：执行T02的清单并形成准入报告。若历史分类/收益可得时点/退市覆盖/日历/国债任一必要证据缺失，保存blocked_evidence及已完成工程，列明具体代码/日期/缺的文件；不自动放松252历史、20日金额、正动量或固定国债条件。可以继续完成不依赖缺口的工程，不宣称真实回测已经成功。
- [ ] 准入通过后仅跑开发段3策略×2成本=6账户。若发生程序错误，保存失败目录，修复后新版本有限重跑；不按夏普搜索60日、3行业、金额门槛或权重上限。完整开发结果与覆盖同时报告，即使夏普为负也保留。
- [ ] 开发审计通过后生成冻结清单，再运行评价段同样6账户，2024起重新100万元，国债代码沿用2021前选择。共12个完整账户为目标，不是12个模型，也不是已完成数量。执行阶段得到用户整体实施授权后，不为设计中已批准的区间/费用再索取许可。
- [ ] 生成报告时用同日同成本对照，说明夏普差异包含仓位作用；不要用风险下降宣称alpha提升。保留数据认证/执行假设、重复ETF隐含权重、信号与代理跟踪差异、缺行估值及非盲限制。
- [ ] 同步四份维护文档和实施进度，列任务完成/阻断、运行ID、审计结果、真实账户数、实际耗时及资源；没有运行则写0，不预写测试通过数量或绩效。只提交源码/配置/方法报告和清单摘要，大制品忽略；提交说明docs(etf-rotation): deliver audited strategy evidence and results。

## 12. 执行命令与资源边界

以下命令在T10入口实现后才可运行；当前仅为接口约定。工作目录为E:/AI+风险管理/github-project，脚本应提供这些参数并校验互斥关系。

```powershell
D:/python/python.exe -m pytest tests/unit/etf_rotation tests/integration/test_etf_rotation_data.py tests/integration/test_etf_rotation_accounting.py tests/integration/test_etf_rotation_audit.py tests/integration/test_etf_rotation_pipeline.py tests/integration/test_etf_rotation_causality.py tests/integration/test_etf_rotation_report.py -q
D:/python/python.exe scripts/check_etf_rotation_evidence.py --config configs/etf-industry-rotation.json --evidence configs/etf-industry-rotation.evidence.json --output artifacts/etf-industry-rotation/admission-v1
D:/python/python.exe scripts/run_etf_industry_rotation.py --config configs/etf-industry-rotation.json --evidence configs/etf-industry-rotation.evidence.json --mode synthetic --stage all --output artifacts/etf-industry-rotation/synthetic-v1
D:/python/python.exe scripts/run_etf_industry_rotation.py --config configs/etf-industry-rotation.json --evidence configs/etf-industry-rotation.evidence.json --mode development --stage all --output artifacts/etf-industry-rotation/development-v1
D:/python/python.exe scripts/audit_etf_industry_rotation.py --run artifacts/etf-industry-rotation/development-v1
D:/python/python.exe scripts/run_etf_industry_rotation.py --config configs/etf-industry-rotation.json --stage freeze --development-run artifacts/etf-industry-rotation/development-v1 --output artifacts/etf-industry-rotation/freeze-v1
D:/python/python.exe scripts/run_etf_industry_rotation.py --config configs/etf-industry-rotation.json --evidence configs/etf-industry-rotation.evidence.json --mode evaluation --stage all --freeze artifacts/etf-industry-rotation/freeze-v1/freeze.json --output artifacts/etf-industry-rotation/evaluation-v1
D:/python/python.exe scripts/report_etf_industry_rotation.py --run artifacts/etf-industry-rotation/evaluation-v1
```

all是CLI调度器宏，依次调用admit/signals/backtest/audit/report，不是run_stage新增合法stage；evaluation须先verify_freeze。freeze命令不读评价行情；检查脚本与审计脚本返回非零状态代表阻断/失败，不能继续当成通过。多个命令分步执行并检查返回值，不无条件连跑。

既有回归至少覆盖tests/unit/etf/test_data.py、test_ledger.py、test_execution.py、test_metrics.py和tests/unit/test_research_etf_backtest.py；只有新增共享模块修改时才扩展对应回归范围。无需运行旧45模型/16股票实验矩阵。

工程按日期分块处理、每块记录耗时和峰值内存；先做单一合成小样本验证。只执行固定6账户/段，无参数扫描，无后台自动循环、无GPU训练。执行时在实际资源日志出现异常后定位原因，不预设无依据的成功用时，也不无限重试。

## 13. 完成定义与自审映射

| 设计要求 | 实施任务 | 可核验产物 |
|---|---|---|
| D01/D11：A股行业、无指数去重、历史身份 | T02/T03/T04 | 证据、点时成员、重复产品暴露说明 |
| D02：先规则后ML | T01/T11 | 独立规则配置，无模型拟合 |
| D03/D04/D05：60日动量/波动与正收益 | T04/T05 | 连续窗口端点、评分、过滤原因 |
| D06/D07/D09/D15/D16：3行业/k÷3/逆波动/封顶 | T05/T09 | 目标权重审计及实际偏离 |
| D08/D17：周频次收盘、无缓冲 | T06/T07/T08 | 日历、信号、订单、成交 |
| D10/D12：合成信号与流动性交易代理 | T04/T05/T11 | 两种收益分离、代理变更及差异 |
| D13/D14：252历史、20日金额门槛 | T03 | 有效计数、完整窗口及排除原因 |
| D18：预先固定国债 | T06/T10 | 选择时点、证据和冻结代码 |
| D19：开发→冻结→非盲后段 | T10/T11 | 范围读取日志、冻结清单、两段报告 |
| 固定数量/费用/缺价/期初期末 | T07/T08/T09 | 连续账本与独立重放 |
| 防未来函数与资料偏差区别 | T02/T10 | 证据报告与未来扰动测试 |
| Git/中文知识与版本维护 | 每任务/T11 | 选择性提交与维护文档 |

工程完成与实证完成分别验收。证据未闭合时，计划状态为“工程完成/真实回测阻断”，不能把T11整体勾选完成；正式金融模型晋升不属于本计划自动动作。

自审要求：代码块语法可解析、任务接口一致、文档链接存在、上述覆盖表无空项；表中计划产物不要求在计划阶段已创建。实施每完成一项勾选并记录测试证据；不得把本文示例代码静态校验写成真实工程测试通过。

执行交接：可以选择superpowers:executing-plans在当前会话逐任务执行，或选择superpowers:subagent-driven-development按任务委派和复核。两种方式均遵循上述检查点及同一数据准入规则。
