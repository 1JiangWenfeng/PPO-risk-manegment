# 股票类ETF年度前向排序 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现年度前向的股票ETF Huber/MSE/LambdaRank评分、候选与扣费评价，交付可追溯研究产物。

**Architecture:** 在src/cvar_portfolio/etf内独立实现，按数据→特征/标签→年度拟合/评分→候选→账本→评价推进。训练数据与账户执行证据分别准入；旧股票主配置、月度入口和锁定结果保持不动。本文件保留实施计划与验收约定；截至2026-11-18已完成T01—T14代码及逐项复核，统一431项测试通过。当前状态与实际测试见[实施进度](../../ETF年度排序实施进度.md)，尚未启动真实ETF训练。

**Tech Stack:** 已有Python3.12.4、Polars1.43.2、NumPy2.2.6、PyArrow25.0.0、LightGBM4.7.0、SciPy1.13.1、pytest9.1.1、PyYAML6.0.2；不安装依赖。

## Global Constraints

- 工作目录：E:/AI+风险管理/github-project。所有后续命令从该目录运行，使用D:/python/python.exe。
- 权威设计：[年度ETF设计](../specs/2026-11-17-equity-etf-ranking-design.md)，D01—D10h及§13年度替换已确认；§9—§12其他细则仍为提案。本次用户明确要求进入代码实施计划，不能将此记为对每一提案数值的单独确认。
- 2016预热；2017固定训练起点；开发2021/2022/2023三个年度折；各留历史末六个月早停；2023年底另拟合最终冻结模型。2024-01—2026-09非盲、只评分不拟合；2026-10以后不读入本轮训练/绩效。
- 标签C_TR(t+6)/C_TR(t+1)−1；严格exit_date<cutoff与信息可得；拟合/早停标签重叠清除。年度模型/处理器/Huber阈值固定，每日评分，每5交易日调仓、次日收盘执行。
- 24数值+24缺失标记；至少22项有效；只用拟合段填补、缩尾与尺度参数。Huber主模型、MSE及LambdaRank独立对照；统一日均Rank IC早停，不合并早停重训。
- 单种子4版本×3模型=12次拟合（开发9、最终3），不是参数搜索；12模型组合+4基准=16条回测分支，两档成本5bp/10bp、各初始100万元、现金收益0。
- Sharpe以日收益sqrt(252)年化、rf=0；日损失CVaR95分数尾部加权且不截负值；两档成本均Sharpe提升且CVaR下降才称相对该对象跨成本方向改善，不等于晋升。
- 原数据/外部资料只读；产物进artifacts/etf-ranking/且Git忽略；不得新建另一套“最终项目”。不接入PPO/实盘下单、不新增月度比较。
- 当前工作树含其他在途修改。禁止git add -A、复位、清理或提交其他任务；只暂存本任务明确拥有的文件。

## 1. 阅读与执行顺序

| 文件 | 任务 | 可独立验收的交付 |
| --- | --- | --- |
| [S1 数据与年度切分](2026-11-18-etf-ranking-s1-data.md) | T01—T06 | 协议、证据、日历、池、24因子、处理器、五日标签与四年度版本 |
| [S2 训练与候选](2026-11-18-etf-ranking-s2-models.md) | T07—T09 | 三损失、年度前向与冻结评分、两候选状态机 |
| [S3 账本与研究交付](2026-11-18-etf-ranking-s3-evaluation.md) | T10—T14 | 原价事件账本、指标、配对统计、16分支恢复与报告/接口 |

每任务按“失败测试→最小实现→边界验证→明确路径提交”执行；不需要为文档排版写测试。代码示例为测试起点和关键算法，不是声称源码已存在。所有计划接口都在所属任务定义；同名接口不得在不同模块另造口径。

## 2. 文件职责与数据类型

新建包src/cvar_portfolio/etf/；公共类型使用datetime.date、带时区datetime、pathlib.Path、numpy.ndarray和polars.DataFrame。持久化字段按设计§10；列名集中在contracts.py声明。计算函数接受显式参数，研究配置由config.py单一入口读取，不隐含借用旧main.yaml。

| 文件 | 单一职责 | 任务 |
| --- | --- | --- |
| __init__.py / contracts.py / config.py | ETF公共约定、严格schema与运行模式 | T01 |
| data.py / evidence.py | 只读CSV适配、证据时效/来源验收 | T02 |
| universe.py | 历史资格与同指数代表状态 | T03 |
| features.py / preprocessing.py | 24因子、拟合段变换 | T04/T05 |
| labels.py / splits.py | 标签与年度时间边界 | T06 |
| models.py / ranking.py | 三损失、query、早停 | T07 |
| walkforward.py | 三折年度训练与最终冻结评分 | T08 |
| candidates.py | 原始/缓冲Q5及每日状态 | T09 |
| ledger.py / execution.py | 不可变账户、事件及固定订单 | T10 |
| metrics.py / statistics.py | ETF专用风险指标及配对区块统计 | T11/T12 |
| pipeline.py / artifacts.py / account_runner.py / synthetic.py | 有限任务图、恢复、指纹、资源、逐日账户连接与显式合成夹具 | T13 |
| report.py / export.py | 报告和禁止标签的下游接口 | T14 |

新增configs/etf-ranking.yaml及configs/etf-ranking.evidence.json；首次落盘记录mode=synthetic、real_training_enabled=false、final_evaluation_enabled=false及pending_decisions。它们是运行控制，不是把提案伪装成正式批准。测试夹具与CLI合成器明确标注generated_fixture，CLI合成器位于synthetic.py；不把fixture当真实业务来源。

## 3. 未确认细则如何进入计划

配置明确记录以下待审组及§9建议值。可用这些值写参数化合成测试；真实研究执行前必须具备同一配置哈希的决定记录。不得通过脚本自动将pending清空。

| 决定组 | 当前建议值/契约 | 受影响任务 |
| --- | --- | --- |
| pool_rules | C=S且ret_20原始有效；N≥10；ceil(20%N)/ceil(30%N)；代码解并列 | T03/T09 |
| feature_edges | 4/8/18/54最少观测；回撤完整；IQR→极差→1 | T04/T05 |
| split_edges | 六个月具体月界；拟合252日/2520行、早停60日/600行；18:00模拟时点 | T06/T08 |
| model_details | seed7、4线程、日等权、排序截断10、恒定预测早停贡献0 | T07/T08 |
| execution_rules | 各评价段重开账户；固定份额、卖先买后、资金不足整笔拒单；历史规则表 | T10 |
| statistics_rules | 200日门槛；区块20/1000次/seed20240101，10/40敏感性；数值容差 | T11/T12 |
| resource_limits | 每拟合15分钟、累计8小时、8GiB内存、串行三模型 | T08/T13 |
| output_contract | 设计§10表键/字段，标签与下游观测隔离 | T14 |

这些有具体建议值及验收方法，不是实现者自由填空。遇到不确认的细则只阻断依赖它的真实阶段；仍可完成独立纯函数、合成测试与证据检查。最终评价开关只控制执行阶段，不改变既有最终期用途。

## 4. 阶段门与运行顺序

- G0：T01—T06合成测试及只读证据诊断；不需真实训练。
- G1：训练协议决定记录齐全，身份/指数/日历/单位/总回报及历史时点证据合格；才进入真实特征和训练。证据不足返回具体缺项与代码日期范围，不能降级关键词池。
- G2：T07—T09合成模型、恢复和年度时序通过；单开发版本资源预检成功后缓存复用，继续其余开发版本，总共9次开发拟合。
- G3：账户证据与T10—T12账本/指标测试通过；16分支开发回测，逐日费用/份额/现金对账。
- G4：冻结协议、代码、证据指纹，完成2023年底三模型；最终仅评分2024—2026-09，无后续拟合。历史非盲标签必须出现在摘要。
- G5：清单、全部预期分支、失败和统计报告完整，才标工程completed；不要求绩效胜出，不自动模型晋升。

阶段门不是互相替代的布尔总开关。模型训练数据合格但执行证据不足时，评分可以独立交付，账户绩效保持不可验收。

## 5. 规格覆盖映射与完成判据

D01/02/04→T02/T03；D03/05/08/§13→T06/T08；D06→T04/T05；D07→T07；D09→T09/T10；D10→T10/T11/T12；D11→T13/T14。R01—R08均通过配置决定状态、证据门及所属任务落实，不复用旧CVaR截负/经验分位尾均值、不复用旧最终期月度训练。

所有单元测试用手算、未来扰动或独立账本恒等式验证；集成测试覆盖从合成行情到16分支报告及续跑，最终评分入口用fit-spy证明没有拟合调用。现有主配置和lock.json执行前后哈希不变；每个任务记录实际通过数与失败，不把计划中的命令写成已运行。

## 6. 执行方式

2026-11-18用户授权“开始实施”后，按subagent-driven-development逐任务委派实施与独立审查；修复先复核，再推进依赖阶段。任务交接以实际输入输出契约和测试证据为准，不共享写同一模块。具体提交、缺陷与边界见实施进度。

## 实施验收状态（2026-11-18）

- [x] S1 T01—T06：实现、合成测试、独立审查。
- [x] S2 T07—T09：实现、原生合成拟合、隔离/恢复测试、独立审查。
- [x] S3 T10—T14：实现、16账户与报告合成闭环、六图目视验收、独立审查。
- [x] 统一431项测试、原主配置/锁定结果保护、最终报告递归校验。
- [ ] 最终全分支审查和维护文档收尾。

原各任务详细checkbox与代码片段保留为初始验收约定，实际执行数量、修复和未准入事项以上述实施进度为准。
