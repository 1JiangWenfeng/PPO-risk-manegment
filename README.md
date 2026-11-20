# 机器学习辅助的资产配置风险管理：基于 CVaR 的尾部风险控制

本仓库是“机器学习辅助的资产配置风险管理——基于 CVaR 的尾部风险控制”的可复核研究流水线。研究在 A 股周频信号、日频估值的设定下，用三状态 HMM 识别市场风险状态、用 CVaR95 约束组合尾部风险、用 LambdaRank 进行个股排序，并通过三折滚动验证与锁定矩阵比较不同风险控制方法。

> 项目起源于课堂报告，不是已确认的比赛项目；不宣称实盘可交易。最终测试区间 2024-01..2026-09 **非盲**，历史上已被查看，本轮未用于选择参数。

## 课程小组交付

本项目用于《风险管理中的数学方法》三人小组作业。详见[三人分工与交付计划](docs/课程小组三人分工与交付计划.md)：研究背景与CVaR数学方法、模型与实证取证、风险解释与展示分别牵头，三人共同完成报告和PPT。建议以已完成的Q5复现为课堂主案例；本计划尚不代表报告或PPT已制作完成，也不改变主工程研究协议。

## 四个要素

| 要素 | 实现 |
| --- | --- |
| AI 风险状态识别 | 三状态对角高斯 HMM，过滤概率，月度重训，经济含义映射 low/normal/stress |
| CVaR 尾部风险度量 | 95% / 252 日历史情景，Rockafellar–Uryasev，状态动态预算 |
| ML 动态调权 | LambdaRank 评分 + 带 CVaR、现金、单票、换手、旧持仓约束的组合优化 |
| 不同方法风险控制效果 | 硬约束 vs 静态预算 vs 固定因子 vs 软惩罚 vs 回归 vs 规则状态，加五组稳健性 |

## 五阶段流水线

```text
data → features → regime → alpha → backtest → evaluate
```

- 每个阶段内容寻址：配置投影 + 代码 SHA-256 决定 key，上游变化自动失效下游；
- 共享阶段产物 `artifacts/runs/_stages/`，运行清单 `artifacts/runs/<run_id>/manifest.json`；
- `lock.json` 冻结 16 条实验矩阵，`--write-lock` 后配置不可改；
- 报告 10 表 7 图，附 SHA-256 清单，`--verify-only` 逐字节复核。

## 快速开始

```bash
pip install -r requirements.txt          # 需要用户批准后执行
python scripts/run_experiment.py --mode validate
python scripts/run_experiment.py --mode test
python scripts/build_report.py
python scripts/build_report.py --verify-only
python scripts/run_experiment.py --mode verify-manifest --all
```

`configs/main.yaml` 是唯一事实来源；消融与稳健性通过 `configs/ablations/*.yaml`、`configs/robustness/*.yaml` 叠加。

## 当前状态（2026-11-06）

- 代码、配置、测试与 16 条锁定矩阵已实现；测试套件覆盖数据契约、泄漏断言、HMM、Alpha、CVaR、优化器、账本、报告与恢复。
- 锁定矩阵运行与报告：见 `docs/项目说明.md` §9 与 `docs/版本迭代记录.md` 最新条目。
- **未晋升任何模型**；`gamma` 与 `rho` 为 `provisional_prior` 先验值，不是验证选择结果。
- 数据口径（复权、单位、停牌/涨跌停/ST、行业、公司行为、历史费用）仍未认证。

## 文档入口

| 文档 | 内容 |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | 项目规则、目录边界、冻结口径、维护约定；开始任务前必读 |
| [`docs/项目说明.md`](docs/项目说明.md) | 主题、数据审计、五阶段方法、特征、模型、风险层、执行、评价与结果 |
| [`docs/版本迭代记录.md`](docs/版本迭代记录.md) | 各版本目标、方法、问题、改进、结果与结论 |
| [`Q5真实执行首轮验收`](docs/Q5真实执行首轮验收报告.md) | 两组666日账本数值通过；10项真实准入仍缺证据，新候选未执行，635项测试通过 |
| [`Q5来源证据补充与国债历史接入`](docs/Q5来源证据补充与国债历史接入.md) | 官方2002年起国债历史与原919日全量一致；原训练/前向记录仍缺，614项全仓测试通过 |
| [`Q5真实前向与交易数据接入验收`](docs/Q5真实前向与交易数据接入验收.md) | 证券轴结构与映射通过；前向合格0/52、业务数据未认证，595项全仓测试通过 |
| [`Q5执行风险四阶段实施报告`](docs/Q5执行风险四阶段实施报告.md) | P0—P3独立工程与合成验收；24项专项/582项全仓通过，真实校准及接线待闭合 |
| [`Q5执行风险改进方案`](docs/Q5执行风险改进方案.md) | 费用一致、执行缓冲、可交易约束与后续纠偏的设计依据；原冻结策略保留 |
| [`Q5成交后CVaR超预算归因`](docs/Q5成交后CVaR超预算归因.md) | 142×16单步诊断：原超限风险增量价格占91.64%，目标贴边且执行后无纠偏 |
| [`Q5集成项目架构拆解`](docs/Q5集成项目架构拆解.md) | 数据、91因子、三模型、HMM预警、条件CVaR、执行与工程模块的源码拆解 |
| [`Q5集成包本地复现记录`](docs/Q5集成包本地复现记录.md) | 已完成666日冻结集成回放并匹配参考指标；披露76/142次成交后CVaR超预算，非盲、不晋升 |
| [`docs/端到端风险约束层开源项目清单.md`](docs/端到端风险约束层开源项目清单.md) | 10个风险层/金融端到端候选、许可证、CVaR适配边界与后续审计顺序（仅调研） |
| [`docs/superpowers/specs/2026-11-05-cvar-ml-portfolio-design.md`](docs/superpowers/specs/2026-11-05-cvar-ml-portfolio-design.md) | 用户批准的设计规范（研究设定与实现者默认） |

## 目录结构

```text
github-project/
├── AGENTS.md                 # 项目规则与冻结口径
├── README.md
├── configs/                  # main.yaml、ablations/、robustness/
├── scripts/                  # run_experiment.py、build_report.py、run_stage.py
├── src/cvar_portfolio/       # data/features/regime/alpha/risk/portfolio/backtest/evaluation/pipeline
├── tests/                    # unit/ 与 integration/
├── docs/                     # 项目说明、版本记录、设计规范
└── artifacts/                # 运行产物（Git 忽略）
```

## 数据位置

原始数据不在本仓库内，只读使用：

- `E:\AI+风险管理\数据\A股数据集.parquet`
- `E:\AI+风险管理\数据\00_数据来源与数据说明.docx`

## 关键披露

1. 最终测试 2024-01..2026-09 非盲，结果只能作描述性证据；
2. `gamma`/`rho` 为先验值，不是验证选择；
3. 实现 CVaR 的滚动窗口等于情景数，不同稳健性臂之间不可直接横比；
4. 模型与账本未接入真实复权、停牌/涨跌停、行业、公司行为与历史费用；
5. 未晋升任何模型，当前基线仍以设计文档与配置为准。

<!-- ETF_IMPLEMENTATION_20261118_START -->
## ETF年度排序模块（2026-11-18）

已完成独立ETF排序模块的14项实现、逐项及最终独立审查；修复后486项测试通过（433＋53两个不重叠套件）；[实施进度与边界](docs/ETF年度排序实施进度.md)记录运行范围、修复、报告位置和实际验收。

功能包含24因子＋24缺失标记、Huber/MSE/LambdaRank年度训练、Q5/缓冲候选、16条独立成本账户、Sharpe/CVaR与配对统计、六类图表及无标签评分接口。当前只完成合成技术验收；真实数据准入及剩余细则未通过，没有ETF真实绩效或正式晋升模型。

最新本地合成报告：`artifacts/etf-ranking/implementation-final-20261118/report/研究报告.md`；6图10表，20人工评价日。审查修复覆盖报价时点、固定计算口径和跨阶段研究语义。

合成报告入口：`D:/python/python.exe scripts/run_etf_ranking.py --config configs/etf-ranking.yaml --stage report --mode synthetic --output artifacts/etf-ranking/NEW_RUN`。已存在运行可用`--resume`校验恢复；不要用新源码覆盖旧业务身份的产物。
<!-- ETF_IMPLEMENTATION_20261118_END -->

<!-- ETF_LOCAL_RESEARCH_20261118_START -->
## ETF本地年度研究训练（2026-11-18）

已在用户明确接受未认证研究口径后完成12个本地数据年度模型、232,764条开发前向评分及4,362条原始/缓冲Q5候选快照。[训练报告](docs/ETF本地年度研究训练报告.md)列出实际切分、Rank IC、代理分类/复权限制与交付路径。当前没有账户回测/Sharpe/CVaR改善结论，没有模型晋升；2024年以后价格本轮未读取。入口为`scripts/run_etf_local_research.py`，独立复核和候选导出为`scripts/verify_etf_local_research.py`，原认证协议保持。
<!-- ETF_LOCAL_RESEARCH_20261118_END -->

<!-- ETF_RESEARCH_BACKTEST_20261118_START -->
## ETF组合回测（2026-11-18）

已执行16账户研究回测，完整区间0/16，均因持有ETF原始行情缺行停止；27个候选代码共54条内部缺行。124项测试通过，停机前2,468条成交/拒单记录独立重放对账通过。当前没有完整2021—2023夏普/CVaR对比，不晋升模型；详见[ETF组合回测执行与缺口报告](docs/ETF组合回测执行与缺口报告.md)。
<!-- ETF_RESEARCH_BACKTEST_20261118_END -->

<!-- ETF_SKIP_MISSING_20261118_START -->
## ETF完整研究回测（2026-11-18，跳过缺行版）

用户确认跳过缺失数据后，采用缺行禁交易、持仓前值暂估的敏感性版本，16账户完成2021—2023共727日。128项测试、98,700条成交/拒单独立对账通过。Huber未同时改善夏普/CVaR，不晋升；无PPO/显式风险层、数据未认证。结果与图表见[ETF组合回测报告：缺失行情跳过版](docs/ETF组合回测报告_缺失行情跳过版.md)。原缺价停机版本保留。
<!-- ETF_SKIP_MISSING_20261118_END -->

<!-- ETF_Q5_SUPERVISED_20261118_START -->
## ETF监督模型迁移实验

[首轮迁移报告](docs/ETF监督模型迁移与首轮训练报告.md)：89因子适配、年度LightGBM/XGBoost/MLP及固定集成已完成真实本地训练，12模型、16账户、424项测试通过。5bp集成未缓冲年化−12.74%、夏普−0.612、日CVaR95 2.750%，没有晋升模型；数据未认证，2021—2023开发期非盲。

配置configs/etf-q5-supervised.json；scripts/run_etf_q5_supervised.py需指定新的输出目录；scripts/audit_etf_q5_supervised.py进行独立核验。原只读Q5包与数据/历史训练制品须在本地存在，均不入Git。源包信号平滑、HMM/CVaR和PPO留待后续独立实验。
<!-- ETF_Q5_SUPERVISED_20261118_END -->

<!-- ETF_Q5_LOSS_DIAGNOSIS_20261118_START -->

[ETF负收益原因排查](docs/ETF监督模型负收益原因排查.md)：冻结模型诊断和3个零费用反事实完成。主要证据为股票池下跌、高股票仓位、2023排序失效及换手费用；未发现标签错位或Q5选反。原模型和实验结果保留，无新训练或晋升。

<!-- ETF_Q5_LOSS_DIAGNOSIS_20261118_END -->


<!-- ETF_SECTOR_DESIGN_20261118_START -->
## ETF行业轮动设计

[完整设计与19项选择](docs/superpowers/specs/2026-11-18-etf-industry-rotation-design.md)：60日风险调整动量、最多3行业、逆波动配置及固定国债防御，主看扣费后夏普。完整稿待整体审阅，尚未实现或回测；历史身份与行情时点证据仍待核验。
<!-- ETF_SECTOR_DESIGN_20261118_END -->


<!-- ETF_SECTOR_PLAN_20261118_START -->
## ETF行业轮动实施入口

完整设计已获用户批准。[11任务实施计划](docs/superpowers/plans/2026-11-18-etf-industry-rotation-implementation.md)覆盖点时证据、60日行业信号、逆波动配置、周频账本及独立审计。开发与冻结后评价各6账户；尚未实施，数据证据缺口仍需闭合。
<!-- ETF_SECTOR_PLAN_20261118_END -->

## ETF行业轮动工程交付（2026-11-19）

本段更新上文“尚未实施”的历史状态：规则策略A的T01—T11工程已实现，合成六账户完成独立审计、八表五图与恢复；真实开发/评价均0账户，证据准入blocked_evidence，不晋升、不替换主工程。见[实施进度](docs/ETF行业轮动实施进度.md)、[证据准入](docs/ETF行业轮动数据证据与准入报告.md)、[策略报告](docs/ETF行业轮动策略报告.md)。

可运行`D:/python/python.exe scripts/report_etf_industry_rotation.py --mode synthetic --out artifacts/etf-industry-rotation/<新的唯一运行ID>`完成全链路。已有最终合成产物在`artifacts/etf-industry-rotation/t11-final-synthetic-v3-20261119/`；development入口只生成真实证据缺口报告，不能把合成指标当实证。


## 2026-11-19 ETF行业轮动最终审查修复（当前v4）

当前工程入口更新为artifacts/etf-industry-rotation/t11-final-synthetic-v4-20261119/report/attempt-0001/report.md；v1/v2/v3与失败历史保留。六个人工账户各105日，六个实际metrics.parquet完整独立审计通过，八表五SVG/五PNG及同身份恢复通过。账本单独通过不再授权报告/冻结，必须full_persisted_metrics；收益、风险、费用/换手、暴露/偏离、行业/代理/陈旧估值/拒单汇总及全部唯一年度行均独立核验，保留零波动与年化overflow状态。

真实当前入口t11-final-development-v4-20261119仍blocked_evidence，reader0/真实账户0/冻结0；证据索引指向已入库准入报告。127项定向回归通过（55.09秒、无警告），本轮未跑全仓，最终全仓验收待控制器执行。v3/v4六份account.json逐字节一致、六张指标表内容一致；未改策略、原数据、主配置/lock/旧ETF，不训练、不晋升。详细修复、运行身份与历史见docs/ETF行业轮动实施进度.md及docs/ETF行业轮动策略报告.md。


### ETF行业轮动最终工程验收（2026-11-19）

`c5044c7`集中修复经独立限定复审通过；隔离目录全仓1320通过、3项因本地Q5参考缺失跳过、2项旧面板夹具告警。v4六组合成账户含持久化指标的完整审计通过，真实账户仍0、证据阻断、未晋升。详见`docs/ETF行业轮动实施进度.md`及`docs/ETF行业轮动策略报告.md`；后续正式目录验证以实施进度追加记录为准。


### ETF行业轮动本地研究回测（2026-11-19）

[完整结果与局限](docs/ETF行业轮动本地研究回测报告.md)：2021—2023六个未认证真实行情账户已完成并通过独立审计。5bp行业轮动年化−5.83%、夏普−0.149、日CVaR95 3.293%；相较等权夏普较好但尾部风险更高，不晋升。新增独立研究入口，严格认证入口保持阻断；1,345项全仓测试通过。


### ETF行业轮动多因子首轮（2026-11-19）

[实验协议](docs/ETF行业轮动多因子首轮实验协议.md)与[结果报告](docs/ETF行业轮动多因子首轮回测报告.md)：九价格因子、等权/Ridge/LightGBM三方法；六年度拟合和六个研究账户已完成。5bp LightGBM年化−7.18%、夏普−0.314、日CVaR95 2.730%，相对规则A尾部风险下降但夏普更弱，不晋升。年度训练严格排除未成熟标签，保留未认证与非盲标记；1,352项测试通过。


### ETF固定评分风险分层实验（2026-11-19）

[回测报告](docs/ETF固定评分风险分层回测报告.md)与[事前协议](docs/ETF固定评分风险分层实验协议.md)：评分冻结，B0→缓冲→波动仓位→CVaR，含固定60/40共10账户。B1降换手但变差，B2改善最明显但收益仍负，B3进一步减回撤而夏普下降；不晋升。全仓1,362项测试及10份账本审计通过；目标CVaR全通过，成交后仍有2/3次超限。未认证、非盲开发结果，2024后价格未读取。


### 2026-11-19：原评分＋总仓位控制，无交易缓冲（B4）

已完成两档成本研究回测，详见[回测报告](docs/ETF原评分加仓位控制回测报告.md)。5bp下年化+0.12%、夏普0.058、日CVaR95 1.275%、最大回撤−12.61%；10bp年化−1.32%、夏普−0.101。相对有缓冲版本点估计改善，但统计差异未稳定、国债基准更好。两账户独立审计及全仓1,366测试通过；本地未认证、已看开发期，无重训、无CVaR层、不晋升模型。


### 2026-11-20：无缓冲CVaR增量测试（B5）

已完成[回测报告](docs/ETF无缓冲CVaR增量回测报告.md)。5bp下B5年化−0.55%、夏普−0.015、日CVaR95 1.281%，未改善B4的+0.12%/0.058/1.275%。152次目标中仅6次投影，目标全部满足约束，成交后5/10bp仍有3/4次小幅超限。两账户独立审计及全仓1,373测试通过；数据未认证、已看开发期，保留B4研究对照，不晋升或追加选参。


### 2026-11-20：保持股票比例的CVaR降仓测试（B6）

已完成[等比例降仓报告](docs/ETF等比例降仓CVaR回测报告.md)。5bp年化−1.15%、夏普−0.084、日CVaR95 1.275282%，未改善B4；10bp年化−2.54%、夏普−0.242。6次降仓、146次原样，目标及成交后检查均无超限；此项合规结果不保证未来风险。两账户独立审计及全仓1,383测试通过，保留B4研究对照、不晋升；数据未认证、开发期已查看。


## 2026-11-20 后续ETF实验费用统一为每边5bp

用户明确要求费用统一为每边5bp：买入和卖出均按成交金额×0.0005计费，后续本系列ETF实验不再默认运行10bp分支；除非用户后续另行指定。历史B0—B6已完成账户、费率标记、绑定配置及清单保持真实记录，不把10bp结果改标为5bp。

下一轮B7双周调仓计划见`docs/ETF双周调仓测试计划.md`及`configs/etf-rotation-biweekly.proposed.json`：对照B4周频5bp账户，两个双周起始偏移均采用5bp，预计新增两个账户，不挑最优起始偏移。本次仅更新费用与计划，B7代码/回测尚未实施，无新绩效结果、无训练或晋升。


### 2026-11-20：华西趋势与资金流 ETF 研报对照

已完成[方法与项目适配分析](docs/华西趋势资金流ETF研报与本项目对照.md)，拆解聚类去重、双因子评分、行业穿透与指数增强约束；说明可用行情支持的趋势研究，以及资金流、规模、历史成分数据缺口。仅新增研究设计，没有启动回测或改变 B7 计划。


### 2026-11-20：规则趋势 ETF 设计待审阅

已汇总 [A 阶段设计稿](docs/superpowers/specs/2026-11-20-etf-rule-trend-design.md)及 [D01—D13 决策记录](docs/superpowers/specs/2026-11-20-etf-huaxi-discussion.md)：规则趋势评分配对有无等比例 CVaR，两账户均每边 5bp；先开发期分层比较，再冻结前向。后续顺序 A→B→C，B7 暂缓。本轮仅设计，未实施或回测。


### ETF规则趋势A阶段实施入口（2026-11-20）

已完成[代码实施计划](docs/superpowers/plans/2026-11-20-etf-rule-trend-implementation.md)：8项任务实现趋势评分、总仓位T0和等比例CVaR T1，并分层比较既有B4/B6。仅每边5bp、2021—2023已看开发区间，0训练，独立审计后交付。当前状态为**计划完成、代码与新回测尚未执行**；后续B/C与真实前向另行推进。
