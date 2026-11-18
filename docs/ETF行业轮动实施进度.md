# ETF行业轮动实施进度

更新：2026-11-19（计划批准于2026-11-18）。用户已批准完整设计并选择多代理逐任务实施。当前在隔离分支codex/etf-industry-rotation开发，完成验收后整合回正式项目；原始数据只读。

## 当前状态

- 工作区准备完成；相关基线106项测试通过。
- T01独立协议与数据契约完成，提交25381b8；47项专项、389项含既有ETF单元回归通过。独立设计与质量审查通过，1项非阻断测试隔离建议留待最终审查。
- T02证据适配与开发范围读取完成，提交8c0b376、e50ef89、9f6e23f；修复身份优先筛选及经核验缺口累计收益恢复。425项相关测试通过，独立复审通过。真实证据CLI返回blocked_evidence，未读后段行情。
- T03逐日准入完成，提交22d1d63；60项选择性回归通过，独立设计与质量审查通过。累计有效观测与完整滚动窗口分开处理。
- T04前日成员行业收益及60日评分完成，提交bac9b9a；10项专项及70项相关回归通过，独立审查通过。
- T05代理选择与逆波动封顶权重完成，提交9768e17；20项专项及90项相关回归通过，独立审查通过。1项非阻断重复组测试建议留待最终审查。
- T06日历及固定国债完成，提交a5dbe2b、c01d824；支持公告时点日历版本。修复期初前信号证据缺失静默跳过问题，19项专项测试及独立复审通过。
- T07权重订单与执行完成，提交d63eb8e；13项专项及相关账本回归共81项通过，独立审查通过。
- T08连续账户完成，提交5871b71；21项新增及相关回归共121项通过，独立审查通过。
- T09指标及独立重放审计完成，提交eb2ee24；20项新增及相关回归共65项通过，独立审查通过。极短账户年化溢出的一项非阻断建议留待最终审查。
- T10全链路正在整合，合成六账户已首次跑通并重放通过；恢复/篡改/因果边界继续验收。T11报告待执行。新策略真实回测0账户，无绩效或晋升结论。

## 数据证据

只读审计发现历史行业映射、本地来源绑定、收益/复权算法及历史可得时点、退市覆盖仍缺证据。511010有2021年前历史上市资料，但不能据单只产品替代固定国债全候选核验。SSE开发期日历已有独立核验，SZSE2016—2018完整年度来源仍缺。

这些缺口不阻止合成工程实施；未闭合前严格真实回测须明确blocked_evidence，不能自动改用名称代理或把因果测试当作数据认证。

## 接续

计划：docs/superpowers/plans/2026-11-18-etf-industry-rotation-implementation.md。
详细审查与恢复账本：.superpowers/sdd/2026-11-18-etf-industry-rotation-implementation/progress.md（仅本计划）。
实施分支起点0b788b4；旧main/lock与已有ETF配置不改变。

## 最终工程验收（2026-11-19）

本节替代上文T10“正在整合”及T11待执行的当前状态；上文保留任务过程。T01—T11代码工程完成，控制器仍将执行最终整分支审查。真实证据准入未通过，开发0账户、评价0账户、真实冻结0；人工六账户不计入12真实账户目标。

| 任务 | 交付与修复 | 提交/验证证据 |
| --- | --- | --- |
| T01 | 独立协议及表契约 | 25381b8，47新增/389相关通过 |
| T02 | 点时证据适配；身份优先；未知身份排除与退市覆盖不放宽；认证缺行累计恢复 | 8c0b376/e50ef89/9f6e23f，425相关通过 |
| T03 | 252累计观察与完整20日/61端点窗口分别判定 | 22d1d63，60相关通过 |
| T04 | 前日成员固定、全体成员等权、60日评分 | bac9b9a，10专项/70相关通过 |
| T05 | 确定代理、正动量最多3组、逆波动与50%上限 | 9768e17，20专项/90相关通过 |
| T06 | 发布时点日历版本、固定国债；修复期初前信号缺证据静默跳过 | a5dbe2b/c01d824，19专项通过 |
| T07 | 费用预算、冻结数量、卖出/买入优先序和账户命名空间 | d63eb8e，13新增/81相关通过 |
| T08 | 连续数量现金账本、缺行暂估与禁交易、独立起账 | 5871b71，21新增/121相关通过 |
| T09 | 全期/逐年净指标、独立高精度订单/现金/数量重放 | eb2ee24，20新增/65相关通过 |
| T10 | 内容绑定、完成恢复、失败attempt保留、真实冻结及非盲评价闸门；数值尾差与日历缺口分类修复 | 9327eb6/1103936，最终214相关通过（187+26，后新增1个日历回归包含在T11总219中） |
| T11 | 审计绑定报告、八表五图、成功/阻断/故障分发、四入口文档追加；行业图排除国债 | 5项新增报告测试；219受影响通过，行业图修正后5专项通过 |

各任务测试集合重叠，不能相加声称全仓测试数。T06曾误启全仓后中断且当时有未诊断错误，不作通过结论；本轮只启动一次完整全仓诊断，日志保留在下述验证目录。未修改其他路线的配置/测试。

最终运行：

- `artifacts/etf-industry-rotation/t11-final-synthetic-v3-20261119/`：人工420工作日含预热，示范2020-03-17至2020-08-10共105日；三策略×两费用六账户全passed。backtest递归完成admit/signals，再audit/report；重复report同身份resumed=true，合成freeze拒绝。
- `artifacts/etf-industry-rotation/t11-final-development-v3-20261119/`：真实证据records=0、calendar=0，admit和report均blocked_evidence；reader探针调用0，没有account.json、真实指标或图。
- `artifacts/etf-industry-rotation/t11-validation-v3-20261119/validation.json`：真实步骤与实现身份、依赖版本；4.518秒墙钟、6.641秒CPU、213.30MiB进程采样峰值。不是完整任务工时或硬资源上限。
- 图语义修正前的`t11-final-synthetic-20261119`和`t11-final-development-20261119`均保留，不覆盖历史运行。最终交付以v3为准。实现者检查净值和v2行业图，控制器检查v2暴露与行业图，中文标签清晰；国债持有面板明确“无股票行业持仓”。

报告根为合成运行下`report/attempt-0001/`：八CSV表、五SVG图与五PNG预览，全部被manifest.outputs绑定；audit和递归上游清单亦绑定。无audit、篡改账本/报告图、传入审计不匹配即拒绝成功；blocked和failed仅状态。更换代码/绑定用新运行ID，不覆盖旧身份目录。

新增/受影响验证命令：

```powershell
D:/python/python.exe -m pytest tests/unit/etf_rotation tests/integration/test_etf_rotation_pipeline.py tests/integration/test_etf_rotation_causality.py tests/integration/test_etf_rotation_audit.py tests/integration/test_etf_rotation_accounting.py tests/integration/test_etf_rotation_data.py tests/integration/test_etf_rotation_report.py tests/unit/etf/test_metrics.py -q
```

结果219 passed in 29.66s；之后仅行业图语义修正，报告专项5 passed in 10.51s。源清单元数据SHA256仍为`fa47d9ef70e5acae2cfd116e0c064fac20eb468499c9e54f500d33b8e8b1e35f`，没有原始价格解析、训练、安装依赖或模型晋升。真实必要文件和范围见[准入报告](ETF行业轮动数据证据与准入报告.md)，完整报告及运行命令见[策略报告](ETF行业轮动策略报告.md)。

### 最终一次全仓诊断与状态标签自审

在v2代码上执行一次`D:/python/python.exe -m pytest -q`：**1287 passed, 3 skipped, 2 warnings, 6 errors in 136.75s**（进程墙钟137.69秒，退出1）。完整日志`artifacts/etf-industry-rotation/t11-validation-v2-20261119/full-pytest.log`与同目录`full-pytest-result.json`保留。六错误全部来自旧`tests/integration/test_etf_pipeline_resume.py:27`的module fixture：对worktree不存在的忽略文件`artifacts/runs/lock.json`计算哈希，FileNotFoundError，未进入该模块六项主体。这不是新行业轮动回归；未复制锁、改旧测试或修主配置，更没有声称全仓通过。

两个警告均为既有`tests/integration/test_panel_build.py:63`人工vwap非正诊断；三个跳过为`tests/unit/test_etf_q5_features.py`本地只读Q5参考不在worktree。日志保留了全部原因。

全仓结束后自审只修正一个报告语义：真实账户程序failed应标“账户不完整，仅故障诊断”，只有blocked_evidence标证据缺口；用纯失败元数据测试，不伪造真实账户。最终报告专项**6 passed in 11.44s**，这是最终v3代码的验证；全仓数字属于修正前v2，未再运行全仓。

代码身份改变后生成上述唯一v3运行并恢复成功，v1/v2全部保留。v3六合成账户、真实0、reader0、八表五图与验证资源均已重记；v2暴露/行业图经控制器目视检查，v3只改失败标签，成功图语义未变。提交前选择性diff检查，不纳入任何原始数据、忽略制品或用户在途文件。


## 2026-11-19 最终审查集中修复：v4为当前行业轮动工程交付

此前v1/v2/v3、失败运行及原测试记录全部保留；本追加条目取代此前“最终v3”的当前入口描述，不追改历史结果。真实证据继续blocked_evidence，真实开发/评价账户与冻结均为0，未训练、不晋升。

本次闭合报告实际读取的metrics.parquet审计：完整审计用Decimal独立重放的NAV路径与已核验成交/持仓/诊断，独立计算收益、年化、波动、夏普、回撤、CVaR、费用、换手、股债现金暴露及目标偏离、行业数、代理切换、陈旧估值暴露和拒单数；要求all与全部年度行集合唯一且完整，并核对状态、起止日期和天数。拒单诊断还与已核验拒单回执逐项对齐。未调用生产evaluate_account作为预期值。零波动夏普为None，极小分母用缩放方差核验，年化对数超过浮点上限时保留geometric_status=overflow与年化None，继续检查其他指标。

低层replay_account只核账本时返回audit_scope=ledger_only、metrics_audit=not_performed；audit_run读取实际持久化表后才返回full_persisted_metrics/passed。流水线、报告和冻结均要求完整指标审计，单独账本通过不能授权绩效。证据索引audit_reference现指向已入库的docs/ETF行业轮动数据证据与准入报告.md；该文附录继续保存来源和忽略制品方向，不依赖scratch。

本轮定向回归最终**127 passed in 55.09s，无警告**（五个相关测试文件；与此前219项有重叠，不能相加）。包含15种生产表写盘前篡改、由正常流程绑定新哈希的拒绝用例，以及正确多年度/极端增长/零波动/极小分母表通过、完整审计授权闸门、有效配置Infinity专因拒绝和同日不同证券重复代理组拒绝。本轮未跑全仓，最终全仓验收由控制器另行执行；不提前声明全仓通过。

当前权威运行（以下均在artifacts/etf-industry-rotation/下）：

- t11-final-synthetic-v4-20261119：六个人工账户各105日，六个full_persisted_metrics审计passed；report/attempt-0001/有八CSV表、五SVG及五PNG，报告同身份resumed=true，合成freeze仍拒绝。
- t11-final-development-v4-20261119：真实records=0/calendar=0，准入及报告blocked_evidence；raw reader探针调用0，真实账户0，无真实绩效图表。
- t11-validation-v4-20261119/validation.json：实际步骤、实现/依赖身份和计数；4.605秒墙钟、6.531秒CPU、213.95MiB进程采样峰值（20ms采样，非硬上界）。同目录run_validation.py为忽略目录技术验收辅助。

v3与v4的六份account.json逐字节一致，六张metrics.parquet表内容一致，说明本次审计接线修复没有改变已有策略输出；不是新的金融收益证据。主配置、锁文件、旧ETF配置/源码、批准策略与数据政策均未改，未解析原始价格或安装依赖。


## 最终工程验收补记（2026-11-19）

- 整分支审查发现的持久化指标审计接线问题及四项测试/路径问题已在`c5044c7`修复，限定复审全部通过，无新增阻断。完整审计独立核对实际保存的指标表，报告和冻结均要求`full_persisted_metrics`。
- 修复后隔离工作目录全仓测试：**1320 passed、3 skipped、2 warnings，193.28秒，退出码0**。三项跳过因本地只读Q5参考包缺失；两项告警来自旧面板测试主动保留非正vwap的夹具。日志：`artifacts/etf-industry-rotation/final-full-worktree-20261119.log`。此前缺旧lock元数据的六项错误已通过复制SHA一致的原元数据解决，未修改旧源码。
- 当前工程运行仍为v4：六个合成账户均通过完整持久化指标审计；账本及指标与v3一致，五张PNG逐字节相同。真实开发/评价账户仍0，证据门保持阻断，无金融模型晋升。正式目录集成验证另在实施进度记录。


## 正式目录集成验收与交付（2026-11-19，最终）

- 已将经审查的实现及文档合入正式`feat/cvar-ml-portfolio`，完整提交历史保留；原有22个在途文件内容逐字节保留（四维护文档仅在末尾追加），未提交用户原有改动。main.yaml、原lock.json及旧ETF配置SHA均未变。
- **正式目录最终全仓：1323 passed、0 failed、2 warnings，205.06秒，退出码0**。隔离目录跳过的三项本地Q5参考检查在正式目录已执行；两条告警仍是旧面板测试保留非正vwap的预期诊断。完整日志：`artifacts/etf-industry-rotation/final-full-primary-v3-20261119.log`。
- 正式目录第一次复验因既有`.pytest_tmp`权限报316个准备错误（1007通过）；第二次改用策略输出区下临时目录，导致一个“应拒绝越界路径”测试前提不成立（1322通过、1失败）。将临时目录移出策略输出区并单独配置缓存后，边界专项1项通过，最终全仓全部通过。未为通过测试更改策略代码；两次失败日志均保留，勿与策略运行v1/v2/v3编号混淆。
- 最终验证命令：`D:/python/python.exe -m pytest -q --basetemp=artifacts/pytest-primary-final-20261119 -o cache_dir=artifacts/pytest-cache-primary-final-20261119`。后续复验使用新的测试目录，放在策略输出根`artifacts/etf-industry-rotation/`之外；避开旧临时目录/缓存权限问题。
- v4合成报告在正式目录实际CLI运行返回`completed,resumed=true`，账本及指标未重算替换。六组合成账户完整审计、八表五图与真实阻断报告已逐文件复制校验；全部281份工作树策略制品保留。真实开发0、评价0、冻结0，数据缺口与不晋升结论保持。
- 61份实施/审查记录已归档到`artifacts/etf-industry-rotation/implementation-review-20261119/`，附SHA清单；预存用户文件备份、集成校验位于`integration-snapshot-20261119/`。已安全移除本轮开发worktree及其已合入临时分支，正式目录是唯一交付入口；原始数据未修改。
