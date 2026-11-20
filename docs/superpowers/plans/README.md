# CVaR 机器学习组合项目：实施计划包

本文件夹集中保存已批准设计对应的总实施路线图与五个阶段计划。外层目录中的原文件继续保留，避免已有链接失效。

## 推荐阅读与执行顺序

1. `2026-11-05-cvar-ml-portfolio-implementation.md`：总体架构、全局约束、文件结构和阶段门。
2. `2026-11-05-stage-1-data-contracts.md`：数据审计、交易日历、点时股票池和执行对齐标签。
3. `2026-11-05-stage-2-features-regimes.md`：个股/市场特征、三状态 HMM 和规则状态基线。
4. `2026-11-05-stage-3-alpha-models.md`：固定因子、LightGBM LambdaRank、回归消融与滚动验证。
5. `2026-11-05-stage-4-portfolio-backtest.md`：历史情景、CVaR 优化、VWAP 执行和持仓账本。
6. `2026-11-05-stage-5-evaluation-reporting.md`：核心消融、区块 Bootstrap、稳健性与报告产物。

## 规模

- 5 个实施阶段；
- 17 个可独立测试任务；
- 每个任务均包含文件边界、接口、失败测试、实现、验证与提交步骤。

## 上游设计

完整设计规范位于：`../../specs/2026-11-05-cvar-ml-portfolio-design.md`。


<!-- ETF_SECTOR_PLAN_20261118_START -->
## ETF行业轮动策略A（2026-11-18）

[完整设计](../specs/2026-11-18-etf-industry-rotation-design.md)已获用户整体批准。[11任务实施计划](2026-11-18-etf-industry-rotation-implementation.md)含72步骤、精确文件/接口、失败测试与验收：T01—T06数据/信号/配置，T07—T10订单/账户/审计/冻结，T11有限实证及交付。规则A先行，机器学习B另立设计。

当前完成计划编写及文档自审，尚未新增策略代码或运行回测。先合成工程，真实证据闭合后开发6账户→冻结→非盲后段6账户。
<!-- ETF_SECTOR_PLAN_20261118_END -->


- [2026-11-20 ETF规则趋势与配对CVaR代码实施计划](2026-11-20-etf-rule-trend-implementation.md)：A阶段8项任务；T0/T1、每边5bp、无训练；计划完成，尚未实施或回测。


- 2026-11-20实施更新：ETF规则趋势A阶段T01—T08已完成，v1报告技术失败保留，v2同参数重试封存及独立审计通过；结果未改善、不晋升。详见[最终验收](2026-11-20-etf-rule-trend-implementation.md)与[实证报告](../../ETF规则趋势配对回测报告.md)。此前“尚未实施”是计划编写时状态。


## 2026-11-20 ETF趋势特征 LightGBM B阶段完成（未认证、不晋升）

[实施计划](2026-11-20-etf-trend-ml-implementation.md)完成3项任务：12特征年度训练、研究入口与独立审计、有限实证与交付。3次真实拟合、2个每边5bp账户；[回测报告](../../ETF趋势特征LightGBM回测报告.md)记录负结果及不晋升结论。
