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
