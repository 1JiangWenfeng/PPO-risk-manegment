# ETF滚动聚类去重 C1 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 完成固定聚类去重候选的两账户回测和独立审计，记录真实正负结果。
**Architecture:** 独立cluster_*模块保留原九因子评分，聚类仅用于选券；复用冻结执行/径向风险工具，不修改旧依赖。
**Tech Stack:** 现有Python/NumPy/Polars/SciPy/matplotlib；不装依赖。

## Global Constraints
- 权威细则为docs/superpowers/specs/2026-11-20-etf-cluster-design.md；用户已授权尝试C1，不重复请求执行许可。
- 仅一个固定候选，60交易日含信号日、Pearson、complete linkage、相关阈值0.80及数值容差1e−12、每周重算、每簇最多一组、最多3组；不搜索。
- 原九因子评分不重训不重排，completed_fits=0；G0/G1两账户映射内部T0/T1，费用每边5bp；727日/152信号/2021—2023。
- 原始数据、旧源码/配置/制品及用户未提交修改不变；仅读取旧绑定派生数据，不读取2024后行情。
- 开发非盲、数据未认证、不晋升；缺资金流/成分资料的C2/C3不执行。
- 复用纯函数与已有独立账本风险审计；新增聚类/选券/目标需独立重建验证，不调用生产实现自证。
- 保留当前feat/cvar-ml-portfolio checkout及本地制品路径；测试临时目录在tmp下，工程证据在本计划.superpowers独立目录，交付整树保留归档，不删除。
- 仅提交各任务新文件；维护旧文档由控制器按事前字节快照追加，保留用户dirty。提交信息用中文。

## Task 1: 因果聚类与原评分去重选券
**Files:** 新建configs/etf-rotation-cluster.json、src/cvar_portfolio/etf_rotation/cluster.py、tests/unit/etf_rotation/test_cluster.py。
**Interfaces:** load_config(path)->dict；load_inputs(cfg,root)->dict；build_cluster_selection(data,cfg)->(masked_scores:pl.DataFrame,evidence:dict)。data以trend_contract.load_inputs旧固定配置生成，cfg.sources严格相同；reference_scores为原评分，masked_scores保留所有行/数值但将未选组valid=False并记录reason，以供原build_reference_targets。
- [ ] 写合成测试：60日窗口、未来扰动/前缀与输入顺序不变、缺失/零方差/重复键失败、负相关不合并、complete-link链例与并列、同簇跳过继续补位、正动量、0/1/2组及原分数不变。
```python
assert output.filter(pl.col('valid')).height <= 3
assert before.select('date','group_id','score').equals(after.select('date','group_id','score'))
# chain: corr(A,B)>=.8, corr(B,C)>=.8, corr(A,C)<.8 must not all merge.
```
- [ ] 实现严格配置、输入绑定与窗口/合并/扫描，保存全期可JSON序列化证据（每期候选代表、window_dates、correlations、merges、clusters、selected、reasons、原Top3差异）；复用原代理选择，不改旧源码。
- [ ] 只跑合成定向测试、自查、中文提交并写task-1-report.md。此任务不跑真实账户。

## Task 2: 独立审计、冻结入口与分层报告
**Files:** 新建cluster_run.py、cluster_audit.py、cluster_report.py（在etf_rotation包）；scripts/run_etf_rotation_cluster.py、scripts/audit_etf_rotation_cluster.py；tests/integration/test_etf_cluster_run.py、test_etf_cluster_audit.py。
**Interfaces:** preflight(config_path,out)->dict；run(config_path,out,freeze_path)->dict；audit_completed(out)->dict；audit_cluster_run(out,cfg,root)->dict；report(out,cfg,roots)->dict。
- [ ] 写合成集成与负向审计测试：未来数据泄漏、篡改相关/成员/选中顺序/目标、未封存状态、缺输出、错误槽位计数、来源/身份变化拒绝、失败留痕。复用旧工具时跑相关回归，不反复全仓。
```python
assert manifest['completed_fits']==0
assert manifest['execution_slots']=={'T0':'G0','T1':'G1'}
assert manifest['completed_accounts']==2
```
- [ ] 新入口复用trend_run.verify_freeze/_outputs/_save_failure及trend_ml_run.production_counts/quote_coverage等纯工具（显式绑定依赖）；生成masked scores/cluster evidence，build_reference_targets→run_accounts，只适配account_cfg arms。实现新输出目录保护、预检冻结、原子封存。
- [ ] 新独立审计用单独公式/循环从来源重建候选、窗口、相关、层次合并和扫描；完整证据/目标比较，再调用trend_audit.audit_accounts。生产算法错误注入必须被独立审计发现；不能调用build_cluster_selection或共享聚类器。
- [ ] 报告直接使用G0/G1/B4/B6，复用trend_report._load/_clean/classify_delta、risk_report.paired_intervals；不复制大段旧报告再改标题。输出全期逐年指标、三比较/区间、仓位费用拒单、聚类诊断、风险与净值/仓位/风险图。实际旧仓同簇重复按最近信号的可分类组记录，未知不冒称无重复。
- [ ] 测试通过、自查、中文提交、task-2-report记录。整体实现审查通过前不做真实生产。

## Task 3: 有限实证与中文交付
**Files:** 新建docs/ETF滚动聚类去重回测报告.md；控制器更新AGENTS.md、README.md、项目说明、版本记录、计划。
- [ ] 审查关闭后执行：
```powershell
D:/python/python.exe scripts/run_etf_rotation_cluster.py --config configs/etf-rotation-cluster.json --output artifacts/etf-industry-rotation/cluster-preflight-v1 --preflight
D:/python/python.exe scripts/run_etf_rotation_cluster.py --config configs/etf-rotation-cluster.json --output artifacts/etf-industry-rotation/cluster-v1 --freeze artifacts/etf-industry-rotation/cluster-preflight-v1/freeze.json
D:/python/python.exe scripts/audit_etf_rotation_cluster.py --run artifacts/etf-industry-rotation/cluster-v1
```
- [ ] 有限两个真实账户、0训练；真实失败先保留报告，技术修复审查后新目录同配置重试。独立完成态CLI只读，日志在工程记录目录。
- [ ] 读取实际绩效、聚类诊断和风险，检查图；写中文报告并审查。披露净夏普与CVaR共同改善/取舍、置信区间、拒单、仓位、数据口径。不得预设改善或追加候选。
- [ ] 同步知识方法版本及README，核对本轮追加与原dirty字节；工程证据整树SHA核验归档至artifacts/etf-industry-rotation/cluster-engineering-evidence-v1/，完整保留；核验链接、保留现有分支，不推送合并。

## 验收记录
计划自查完成：输入、集合、失败边界、风险、3固定比较与交付覆盖齐全。任务1—3待实施。用户执行授权已在本轮给出。

