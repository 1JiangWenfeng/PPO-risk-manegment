# ETF 趋势特征 LightGBM B 阶段实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 完成一个12特征监督候选的三次年度训练、两账户回测和独立审计，交付可复核中文报告。

**Architecture:** 独立新增trend_ml_*模块，复用已冻结的因果趋势、目标、账户与风险审计函数。旧来源源码、清单与产物不可修改；新的研究清单显式区分模型训练与T0/T1执行槽位。

**Tech Stack:** 现有Python、Polars、NumPy、LightGBM、SciPy、joblib、matplotlib；不安装依赖。

## Global Constraints

- 全部数值与口径以 `docs/superpowers/specs/2026-11-20-etf-trend-ml-design.md` 为准；用户已授权实施训练与回测，无需重复确认。
- 只新增12特征候选、3次年度拟合、2账户、每边5bp；不搜索、不重训旧对照、不读取2024后行情。
- 原3485条样本及九特征/标签/证券键原样保留；训练成熟边界严格 `<fit_as_of`。
- 不修改旧绑定源码/产物、main.yaml或已有用户修改；新配置、脚本、测试、报告单独命名。
- M0/M1业务名称与T0/T1内部执行槽位必须显式映射；根清单completed_fits=3。
- 有限失败保留，原始数据只读，开发非盲，数据未认证，不晋升。
- 使用当前既有feature分支和本地绑定制品，不迁移路径、不新建项目副本。证据保存到本计划独立忽略目录，交付后完整保留归档，不删除嵌套记录。
- 测试临时目录只能在仓库允许的 `tmp/` 下，先创建父目录；不使用有效实验目录作为basetemp。

## Task 1: 样本契约与年度训练

**Files:** Create `configs/etf-rotation-trend-ml.json`, `src/cvar_portfolio/etf_rotation/trend_ml.py`, `tests/unit/etf_rotation/test_trend_ml.py`。

**Interfaces:** `load_config(path)->dict`; `load_data(cfg,root)->dict`（复用trend_contract加载基础数据并追加绑定原样本/旧训练证据）；`augment_samples(samples,raw_features)->pl.DataFrame`; `fit_annual(samples,cfg,out)->(predictions,fits)`。导出12项FEATURES。模型结果保存forward-predictions.parquet及fits.json。

- [x] 先写测试覆盖同日秩/并列/单候选、键重复/缺失拒绝、标签不筛预测、成熟边界与执行年分折。

```python
assert enriched.select(original.columns).equals(original)
assert train['label_exit'].max() < fit_as_of
assert list(FEATURES[-3:]) == ['order_rank','gap_rank','direction_rank']
```

- [x] 实现严格配置与绑定输入，年度拟合固定参数及权重；保存切片、恢复预测、重要性和边界。读取旧样本而非重新解释标签，预测不使用当期标签。
- [x] 测试未来特征/标签扰动不会影响此前拟合与预测，缺失追加特征必须失败。仅合成小规模测试，不在本任务运行真实三年度训练。
- [x] 定向测试通过、自查并仅提交本任务新文件；报告明确结果与未执行项。

## Task 2: 端到端研究入口、独立审计与报告

**Files:** Create `src/cvar_portfolio/etf_rotation/trend_ml_run.py`, `trend_ml_audit.py`, `trend_ml_report.py`（可按职责增拆新文件）, `scripts/run_etf_rotation_trend_ml.py`, `scripts/audit_etf_rotation_trend_ml.py`, `tests/integration/test_etf_trend_ml_run.py`, `test_etf_trend_ml_audit.py`。

**Interfaces:** `preflight(config_path,out)->dict`; `run(config_path,out,freeze_path)->dict`; `audit_completed(out)->dict`。CLI使用 `--config --output --preflight`，正式运行使用 `--freeze`；独立审计 `--run`。

- [x] 先写测试：冻结改变拒绝、重复输出拒绝、失败保留、缺模型或输出篡改不能封存成功、根计数3拟合2账户、映射正确。
- [x] 预检验证样本补充/候选/训练切片一致、来源SHA和报价覆盖；冻结完整身份与环境。生产阶段调用Task1三次拟合，将预测转为与旧base_scores同schema的评分。

```python
scores = score_table(data['base_scores'], predictions, 'lightgbm')
raw, sized, allocation, vol = build_reference_targets(scores, data['eligible'], data['schedule'], history, data['treasury'], account_cfg)
accounts = run_accounts(out, account_cfg, sized, history, data['treasury'], data['budgets'], data['frozen'])
```

- [x] 通过显式account_cfg适配现有T0/T1槽位；不修改旧模块，不猴子补丁旧全局变量。两账户用各自真实前缀，审计可复用trend_audit.audit_accounts；新增评分/训练审计必须独立，不可调用旧规则趋势整体audit_trend_run冒充。
- [x] 独立重建三趋势/截面秩和目标权重；原样本逐行比较；模型加载重新预测；成熟标签和年度键集合断言。恢复预测不重新拟合，因此正式训练总数始终3。
- [x] 新报告使用M0/M1并明确槽位映射，对照B4/B6；不得直接输出旧规则趋势标题。固定3组配对区间、全期/逐年绩效、风险、费用、暴露、IC描述与净值/风险图；所有完成态输出封存哈希。
- [x] 运行有意义的合成集成测试及受影响旧工具回归，自查提交；本任务不执行正式真实训练，交Task3冻结后运行。

## Task 3: 有限实证、复核与交付

**Files:** Create `docs/ETF趋势特征LightGBM回测报告.md`；维护AGENTS.md、README.md、docs/项目说明.md、docs/版本迭代记录.md及本计划验收记录。

**Interfaces:** 使用Task2正式CLI，不自写旁路训练；生产目录 `artifacts/etf-industry-rotation/trend-ml-preflight-v1` 与 `trend-ml-v1`，失败保留，技术修复需审查后使用新版本目录。

- [x] 先完成整个新增实现的代码审查与必要修复，再预检冻结并运行。

```powershell
D:/python/python.exe scripts/run_etf_rotation_trend_ml.py --config configs/etf-rotation-trend-ml.json --output artifacts/etf-industry-rotation/trend-ml-preflight-v1 --preflight
D:/python/python.exe scripts/run_etf_rotation_trend_ml.py --config configs/etf-rotation-trend-ml.json --output artifacts/etf-industry-rotation/trend-ml-v1 --freeze artifacts/etf-industry-rotation/trend-ml-preflight-v1/freeze.json
D:/python/python.exe scripts/audit_etf_rotation_trend_ml.py --run artifacts/etf-industry-rotation/trend-ml-v1
```

- [x] 独立CLI通过后读取实测指标和3组配对比较、查看图表，写中文报告，精确披露训练/候选数、技术失败、风险超限与不确定性；不因结果追加候选。
- [x] 同步项目知识、方法与版本；只提交本轮新增内容，不提交既有用户修改。文档链接核验、工程证据完整归档，保留现有分支，不推送或合并。

## 验收记录

初始计划状态（留档）：任务1—3当时待执行、无B阶段结果；范围、标签、年度切分、费用与风险对照已完成设计自查。以下为实际交付验收。


### 2026-11-20 实际交付验收

- Task1：9532ba9实现，5项合成测试通过；原3485样本所有旧列原样保留，27533行趋势特征独立重建。
- Task2：67c8942实现，首版115项测试通过；334c446修复训练审计独立性及报告重复，修复后62项相关测试与19项旧工具回归分批通过。两项审查问题关闭，整体实现审查READY；不表述为单次全仓全绿。
- Task3：预检trend-ml-preflight-v1通过；trend-ml-v1生产完成，3次真实拟合、2账户，209项输出封存，无真实运行失败或重试。2021/2022/2023训练846/1399/2278行，预测555/889/1184行；3份模型恢复预测一致。
- 独立完成态CLI通过，152组目标、场景、最大缩放和实际前缀检查，10455项秩核验；两账户各727日、771条订单/回执记录，账本最大误差约1.49e−21元。未重新拟合模型或改写封存目录。
- M0/M1年化净收益−2.968%/−2.962%，夏普−0.2878/−0.2892，实现日CVaR95为1.3018%/1.2924%；未达到相对B4/B6的共同改善，不晋升、不追加参数候选。M1降仓8次，目标/成交后历史场景超限0/152。
- 控制器查看净值/回撤、仓位及风险三图，数值对应且可读；详细报告为docs/ETF趋势特征LightGBM回测报告.md。项目规则、说明、版本与README已追加本轮记录，既有用户未提交修改保留。
- 工程证据整树保留在artifacts/etf-industry-rotation/trend-ml-engineering-evidence-v1/，含审查、测试、运行/独立审计日志及维护快照；按文件SHA核验迁移，未删除证据。交付复核记录与归档清单保存其中。
- 保持当前feature分支，不推送、不合并；数据仍未认证，2021—2023为已看开发区间，未读取2024后行情。C方向与真正前向验证未实施。
