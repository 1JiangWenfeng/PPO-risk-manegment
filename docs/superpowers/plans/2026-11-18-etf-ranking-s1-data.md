# ETF S1 数据、因子与年度切分 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立独立ETF数据/证据契约、因果因子、五日标签和四年度版本清单。

**Architecture:** 原文件只读→规范面板→历史证券证据/代表池→因子→训练段处理器→标签/年度切分。所有标签留在独立表，任何过去资格不得依据未来标签过滤。

**Tech Stack:** 已有Python、Polars、NumPy、PyArrow、PyYAML、pytest；版本和权限以[总计划](2026-11-18-etf-ranking-implementation.md)为准。

## Global Constraints

- 总计划Global Constraints及pending_decisions表是每任务共同约束；不修改main.yaml，不运行真实训练。
- 公共异常在T01定义；公共输入用Polars表、datetime.date和带时区datetime。代码中的类型名称来自标准库或本节定义，不引入旧股票Dataset类型。
- 每次改动先运行所属测试；阶段结束仅再运行tests/unit/etf和tests/integration/test_etf_data.py。下面命令均为将来执行，不是本轮检查结果。

### T01：协议、错误类型与批准状态

**Files:** 新建src/cvar_portfolio/etf/__init__.py、contracts.py、config.py；configs/etf-ranking.yaml、configs/etf-ranking.evidence.json；tests/unit/etf/test_config.py。

**Interfaces:** contracts.py定义EtfError(ValueError)、ProtocolPending(EtfError)、EvidenceMissing(EtfError)、InvalidData(EtfError)、IncompleteAccount(EtfError)。config.py提供load_protocol(path:Path,mode:str)->dict、require_decisions(config:dict,groups:tuple[str,...])->None；mode仅synthetic/audit/real_train/real_backtest/final_score。

- [ ] 写失败测试，真实入口在提案尚未批准时必须拒绝：

```python
from pathlib import Path
import pytest
from cvar_portfolio.etf.config import load_protocol
from cvar_portfolio.etf.contracts import ProtocolPending

def test_proposed_protocol_cannot_train():
    with pytest.raises(ProtocolPending):
        load_protocol(Path('configs/etf-ranking.yaml'), mode='real_train')
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_config.py -q`，初次应因模块不存在失败。
- [ ] 建立严格键schema并复制设计已确认参数；提案放proposed子树且保留decision_group/status/source。配置固定年度cutoff_years=[2020,2021,2022,2023]、development_years=[2021,2022,2023]、final_start/end、costs=[0.0005,0.001]、model_ids=[huber,mse,lambdarank]、features维度48、真实开关false。证据JSON写schema_version、source_root、entries空列表，不伪造verified。

```python
def require_decisions(config, groups):
    missing = [g for g in groups
               if config['decisions'].get(g, {}).get('status') != 'approved']
    if missing:
        raise ProtocolPending(','.join(sorted(missing)))
```

批准记录必须包含source、decided_at、被批准配置指纹；正式运行时核对内容哈希，不能只改status字符串。synthetic只能消费合成输入，不能通过mode改名绕过真实证据校验；audit只读输出诊断。

- [ ] 增加未知键、非法成本、cutoff_year≥2024、只有一个批准标记但无来源、日期类型和输出越界测试；运行上述测试通过后，用精确路径提交 `feat: add isolated ETF protocol contracts`。不得暂存其他配置。

### T02：只读数据适配与业务证据

**Files:** 新建etf/data.py、etf/evidence.py、tests/unit/etf/test_data.py、test_evidence.py、tests/integration/test_etf_data.py。

**Interfaces:** normalize_quote(row:dict,column_map:dict)->dict；read_quotes(source:Path,manifest:Path,start:date,end:date)->pl.DataFrame；build_analysis_prices(panel:pl.DataFrame,evidence:pl.DataFrame)->pl.DataFrame；validate_evidence(entries:pl.DataFrame,requirements:pl.DataFrame)->pl.DataFrame。后者按(code,date,requirement)返回status、reason、source_ref，不以一个全局verified覆盖所有代码/日期。

规范行情列为trade_date、ts_code、name_snapshot、open/high/low/close/pre_close、change、pct_chg、volume_lots、amount_cny、adj_factor。来源行与文件SHA另存；信号可得时点来自证据或明确模拟假设，不用文件mtime充当历史时点。金额转换写成独立函数amount_to_cny(value:float)->float。

- [ ] 写失败测试：

```python
import pytest
from cvar_portfolio.etf.data import amount_to_cny
from cvar_portfolio.etf.contracts import InvalidData

def test_amount_unit_and_nonfinite():
    assert amount_to_cny(10000.0) == 10000000.0
    with pytest.raises(InvalidData):
        amount_to_cny(float('nan'))
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_data.py tests/unit/etf/test_evidence.py -q`，确认失败后实现：

```python
import math

def amount_to_cny(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise InvalidData('invalid amount in thousand CNY')
    return 1000.0 * value
```

CSV头必须按既有审计13列完整核对，不凭名称猜供应商。读取只选择协议日期文件，拒绝重复(date,code)、非正价格/因子、OHLC不一致；缺日保留空位，零量额不默认为可交易。read_quotes校验manifest文件相对路径在源根目录内，读取前后比SHA；派生目录禁止位于源根目录。adj_factor只输出原值，未认证时不创建total_return_close。build_analysis_prices仅对已认证口径/事件覆盖区间物化total_return_close及price_available_at；按证据登记的复权算法执行（如已认证price_times_factor才允许close×factor），未知算法直接EvidenceMissing，不能自行挑内部一致性最好的公式。

证据项包括分类/index_id、生效区间、known_at、价格/金额单位、日历、复权、交易状态、份额规则、公司行为。规范：effective_from≤date<effective_to、known_at≤signal_as_of；未知或交叠身份返回失败，证据截止只能覆盖明确区间。已知9条异常作为事件输入，不能因其全历史已知就倒推过去资格。

- [ ] 为临时合成CSV实现源哈希不变、缺日期不补、列映射错误、证据未来才发布、重叠身份、无交易状态仅训练门可过测试；通过后精确提交 `feat: add read-only ETF data and evidence adapters`。不重新跑全量审计证明已经证明过的哈希。

### T03：历史资格与同指数代表

**Files:** 新建etf/universe.py、tests/unit/etf/test_universe.py。

**Interfaces:** eligibility(panel:pl.DataFrame,calendar:Sequence[date],master:pl.DataFrame,policy:dict)->pl.DataFrame；representative_step(rows:list[dict],state:dict,weekly_check:bool,signal_date:date,previous_market_date:date)->tuple[list[str],dict]。rows是同一信号日已通过资格产品，每行ts_code/index_id/avg_amt_20；state按index_id存incumbent、challenger、streak、last_date及各挑战者的streaks；单个challenger/streak为诊断摘要。输出每日U_t及全部排除原因。

- [ ] 写失败测试，初始化金额同分用代码解并列：

```python
from datetime import date
from cvar_portfolio.etf.universe import representative_step

def test_initial_representative_tie():
    rows = [dict(ts_code='B', index_id='IDX', avg_amt_20=20e6),
            dict(ts_code='A', index_id='IDX', avg_amt_20=20e6)]
    selected, state = representative_step(rows, {}, weekly_check=True,
        signal_date=date(2021,1,4),previous_market_date=date(2020,12,31))
    assert selected == ['A']
    assert state['IDX']['incumbent'] == 'A'
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_universe.py -q`。
- [ ] 将资格判定拆成可审计布尔列；252有效单日收益必须两个相邻市场日价格/事件都可比，不能跨缺口计1日；20日≥18、5日≥4，均额≥1e7且信号日量额正。过去253日不是自动等于252有效收益，计数按完整历史合法单日收益登记。仅使用截止信号日历史。

```python
rows_sorted = sorted(rows, key=lambda x: (-x['avg_amt_20'], x['ts_code']))
# 对每个index_id单独执行，不能全池只留一个代表。
```

按已确认D04b，对每一个挑战者独立更新连续5有效日≥1.2倍的计数，普通切换只在周末交易日；该挑战者中断则重置其计数，多个达标者按当日均额及代码选取；代表更换后全部挑战计数重新开始；state.last_date不等于previous_market_date时不能延续连续天数，previous_market_date由已核验日历提供。当前代表失格可日内规则检查后更换，无合格同指数产品则移除代表；不同基金历史不拼接。

- [ ] 补连续4/5日、周末/节假日、失格、历史名称泄漏与未来行情扰动测试。只比较不应变化的过去输出，必须包含本来可导致未来代表改变的扰动。通过后精确提交 `feat: build point-in-time ETF representative universe`。

### T04：24因子与原始有效性

**Files:** 新建etf/features.py、tests/unit/etf/test_features.py；contracts.py增加唯一FEATURE_NAMES。

**Interfaces:** daily_returns(prices:np.ndarray)->np.ndarray；compute_features(panel:pl.DataFrame,universe:pl.DataFrame,calendar:Sequence[date],policy:dict)->pl.DataFrame。输入需包含已核验total_return_close；每日输出24原值、valid_count及各窗口有效数，不在此填补。

FEATURE_NAMES顺序：ret_1/5/10/20/60，ma_gap_5/20/60，vol_20/60，downside_20/60，mdd_20/60，range_mean_5/20，close_position，log_amt_20，amt_ratio_5_20，amt_ratio_20_60，amt_today_ratio_20，illiq_20，ret_rank_20/60。完整公式复制设计D06c到函数文档与注册表，不能增加raw价格通道。

- [ ] 写缺口不能压缩成单日收益的测试：

```python
import numpy as np
from cvar_portfolio.etf.features import daily_returns

def test_gap_is_not_one_day_return():
    out = daily_returns(np.array([100., np.nan, 121., 133.1]))
    assert np.isnan(out[:3]).all()
    assert np.isclose(out[3], 0.1)
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_features.py -q`。
- [ ] 先按市场日历重建各代码价格轴再计算：

```python
out = np.full(len(prices), np.nan)
valid = np.isfinite(prices[1:]) & np.isfinite(prices[:-1])
valid &= (prices[1:] > 0) & (prices[:-1] > 0)
out[1:] = np.divide(prices[1:], prices[:-1],
                    out=np.full(len(prices)-1, np.nan), where=valid) - 1
```

收益端点使用确切市场偏移；均值类按4/8/18/54提案参数，std ddof1、下行含有效正收益的0，回撤n+1价格全有效；日内振幅用同日原价比，收盘位置H=L→null。相对排名先在U_t对应原始收益有效集合计算平均秩，再筛22/24得到S_t；C_t规则由T09应用。不得用标签可用性过滤U_t。

- [ ] 独立手算单调上涨回撤0、含负收益的下行波动、成交额单位、全同动量平均百分位、零振幅、未来公司行为变更不改过去因子；通过后精确提交 `feat: implement causal ETF factor registry`。

### T05：拟合段处理器

**Files:** 新建etf/preprocessing.py、tests/unit/etf/test_preprocessing.py。

**Interfaces:** fit_processor(frame:pl.DataFrame,feature_names:tuple[str,...],bounded:tuple[str,...])->dict；transform(frame:pl.DataFrame,processor:dict)->pl.DataFrame。processor存特征顺序、raw中位数、Q01/Q25/Q75/Q99、尺度/退化原因及拟合键哈希。transform增加missing_<feature>，48输入列顺序为24数值后24掩码；保持索引列，不改变标签。

- [ ] 用单列最小接口测试“变换不重新拟合”，完整24列测试另加：

```python
import polars as pl
from cvar_portfolio.etf.preprocessing import fit_processor, transform

def test_processor_is_frozen():
    train = pl.DataFrame({'x':[1.,2.,3.,4.]})
    p = fit_processor(train, ('x',), ())
    before = repr(p)
    out = transform(pl.DataFrame({'x':[None, 1000.]}), p)
    assert out['missing_x'].to_list() == [1,0]
    assert repr(p) == before
    assert out['x'][1] <= (p['x']['upper']-p['x']['median'])/p['x']['scale']
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_preprocessing.py -q`。
- [ ] 仅有效原值估计quantile(method='linear')；21数值缩尾再用原训练中位数/IQR变换，有界3项仅填补，mask保持0/1。

```python
q01, q25, median, q75, q99 = np.quantile(valid, [.01,.25,.5,.75,.99], method='linear')
scale = q75-q25
if scale == 0:
    scale = float(np.max(valid)-np.min(valid))
if scale == 0:
    scale = 1.0
```

全缺失训练列抛InvalidData；22/24门槛在填补前验证，不靠transform补救失格样本。processor顶层元数据与列参数分命名空间，测试中p['x']访问的是列参数，元数据用保留键__meta__。

- [ ] 测24+24形状、全缺列阻断、bounded不缩尾、常量/零IQR与跨年处理器不变；通过后精确提交 `feat: freeze ETF preprocessing per annual fit`。

### T06：五日标签、purge与四年度版本

**Files:** 新建etf/labels.py、etf/splits.py、tests/unit/etf/test_labels.py、test_splits.py。

**Interfaces:** forward_label(calendar:Sequence[date],prices:Mapping[date,float],signal:date)->dict；build_labels(panel:pl.DataFrame,calendar:Sequence[date],evidence:pl.DataFrame)->pl.DataFrame；annual_schedule(calendar:Sequence[date])->list[dict]；split_samples(labels:pl.DataFrame,version:dict,as_of:datetime,policy:dict)->dict[str,pl.DataFrame]。version字段version_year、cutoff、earlystop_start、score_start、score_end、kind；kind=development/final_frozen。

- [ ] 标签测试：

```python
from datetime import date
import pytest
from cvar_portfolio.etf.labels import forward_label

def test_next_close_to_sixth_close():
    cal = [date(2023,1,d) for d in [2,3,4,5,6,9,10]]
    prices = dict(zip(cal, [10.,20.,21.,22.,23.,24.,30.]))
    y = forward_label(cal, prices, cal[0])
    assert y['entry_date'] == cal[1]
    assert y['exit_date'] == cal[6]
    assert y['return_5d'] == pytest.approx(.5)
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_labels.py tests/unit/etf/test_splits.py -q`。
- [ ] 标签按交易日历索引i+1/i+6，尾部超范围返回label_valid=false、原因horizon_truncated，不能读取2026-10；正价且事件完整才能标总回报标签。forward_label只实现已认证输入上的端点算术；build_labels从T02的分析价格/证据表验证期间事件覆盖，再汇总端点算术及available_at（退出数据与事件证据所需最晚可得时点），不从纯日期凭空推断可得时间。

```python
mature = (labels['exit_date'] < version['cutoff']) & (labels['available_at'] <= as_of)
# 拟合还需signal_date < earlystop_start且exit_date早于早停首个市场日。
```

annual_schedule选每年最后市场日为2020/21/22/23的cutoff；前3个score_start为次年首个市场日、score_end为该年末；2023版本score_end固定2026-09末。earlystop_start为cutoff年份7月首个市场日，signal_date≥该日划早停。四版本均要求拟合起点2017；日历不覆盖必要边界则明确InvalidData，不用自然日假冒交易日。

- [ ] 用明确标注“仅测试用”的工作日日历测4版本、每年一模型、2024+无cutoff；给两条同signal_date但exit分别在cutoff前/当天的样本，确认后者排除。补拟合与早停区间重叠、某日同组ETF整体切分、未来标签扰动测试；通过后精确提交 `feat: add purged annual ETF walk-forward splits`。

## S1退出条件

T01—T06测试通过、manifest和准入缺项可重建、24因子/标签与四年度版本接口明确。真实证据不足保持失败清单，不把S1合成通过写成真实数据可训练。下一阶段读取[S2](2026-11-18-etf-ranking-s2-models.md)。
