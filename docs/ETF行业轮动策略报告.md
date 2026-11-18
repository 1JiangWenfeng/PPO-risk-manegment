# ETF行业轮动策略报告

日期：2026-11-19。状态：**合成工程验收完成；真实严格评价被证据阻断**。本报告不作金融模型晋升或真实交易认证。

## 已实现规则与边界

独立配置`configs/etf-industry-rotation.json`冻结规则策略A：252累计有效收盘、20日完整均额至少1000万元；行业日收益使用前日已确定的合格成员且不按指数去重；60日收益与样本波动需61个端点。按正动量评分选最多3组，股票预算k/3、代理逆波动、单组最多50%、余下固定国债。按当时已公布周历收盘后信号，下一交易日收盘以冻结数量执行，100万元独立起账，买卖各5bp及10bp。

缺行资产不交易，持仓可按过去有效价暂估且明确标记；暂估价格不用于信号。异常已观测价格仍阻断。研究单位及小数份额是工程假设，不能作真实ETF申赎或交易份额认证。没有训练、参数搜索或评价段选择。

## 实际合成验收

最终运行ID：`t11-final-synthetic-v3-20261119`。所有路径相对于仓库，运行根为`artifacts/etf-industry-rotation/`。人工420工作日用于预热和示范，独立账户段为2020-03-17至2020-08-10、每账户105日；它不是2021—2023真实开发，也不是2024后的真实评价。三策略×两成本共六账户均独立审计passed，报告同身份恢复resumed=true；合成运行不能生成真实评价freeze。前一套`t11-final-synthetic-20261119`保留为行业图修正前记录，最终展示以v3为准。

下表全部为**人工公式行情的工程指标**，用于验证扣费路径和报告，不可解释为可投资收益。指标来源为每账户`backtest/attempt-0001/<账户>/metrics.parquet`的all行，没有将行业合成收益当作账户收益。

| 合成策略 | 单边费用 | 总收益 | 扣费夏普 | 累计费用（研究元） |
| --- | ---: | ---: | ---: | ---: |
| rotation | 5bp | -1.8929% | -5.9369 | 3593.07 |
| rotation | 10bp | -2.2507% | -6.6280 | 7170.70 |
| all_industries | 5bp | 2.8244% | 13.5384 | 558.88 |
| all_industries | 10bp | 2.7671% | 12.8432 | 1117.19 |
| treasury_hold | 5bp | 1.0575% | 1.1441 | 499.74 |
| treasury_hold | 10bp | 1.0070% | 1.0881 | 998.97 |

合成曲线平滑导致极端夏普，不是实证证据。三策略仓位不同，夏普差异包含敞口影响，不能认定选股alpha改善。成员重复ETF造成隐含权重；行业信号与实际代理跟踪存在差异。

## 八表五图与身份

报告入口：`artifacts/etf-industry-rotation/t11-final-synthetic-v3-20261119/report/attempt-0001/report.md`，摘要为同目录`report-summary.json`，清单为`manifest.json`。

| 表 | 文件（报告目录下） | 内容 |
| --- | --- | --- |
| 1 | tables/01-evidence.csv | 准入检查与证据记录 |
| 2 | tables/02-coverage.csv | 逐日证券覆盖、资格与排除原因 |
| 3 | tables/03-members-proxies.csv | 前日成员及代理选择、封顶分配 |
| 4 | tables/04-exposures.csv | 目标与实际股债现金及行业敞口 |
| 5 | tables/05-metrics.csv | 全期和逐年净收益指标 |
| 6 | tables/06-trades-fees.csv | 订单、成交与费用 |
| 7 | tables/07-missing-rejections.csv | 缺行暂估、拒单及诊断 |
| 8 | tables/08-identities.csv | 协议、实现、输入数据身份与依赖版本 |

五图为`plots/01-nav`、`02-drawdown`、`03-exposure`、`04-rolling-vol`、`05-industry-weights`，各有SVG与PNG。每图六面板，标明合成、费用及日期；滚动60日不足区间留空，空股票行业面板明确“无股票行业持仓”，国债不作为股票行业。账户完整日序列由独立审计核对，缺失指标点不连线；缺行暂估由表7披露。

报告只沿audits清单的递归依赖读取已绑定产物，核对六个passed审计与传入audit完全一致；无audit、篡改账本/图表、未绑定文件均拒绝成功。失败和blocked只输出状态/缺口，不输出绩效表图。报告产物全部进入自身清单哈希，路径相对run root，源数据不提交Git。

## 验证与使用

219项受影响测试通过（29.66秒），含5项新增报告测试；行业图语义修正后报告专项5项通过（10.51秒）。覆盖审计缺失与篡改、六账户/八表/五图、恢复、真实阻断零读取、失败状态隔离。最终运行含合成全链路、恢复、合成freeze拒绝及真实准入阻断：4.518秒墙钟、6.641秒CPU、进程采样峰值213.30MiB；不是性能上限。证据为`artifacts/etf-industry-rotation/t11-validation-v3-20261119/validation.json`。

```powershell
D:/python/python.exe scripts/run_etf_industry_rotation.py backtest --mode synthetic --out artifacts/etf-industry-rotation/<新的唯一运行ID>
D:/python/python.exe scripts/run_etf_industry_rotation.py audit --mode synthetic --out artifacts/etf-industry-rotation/<同一运行ID>
D:/python/python.exe scripts/report_etf_industry_rotation.py --mode synthetic --out artifacts/etf-industry-rotation/<同一运行ID>
```

同身份重复报告命令会校验并恢复；代码或绑定更改应使用新运行ID，不覆盖旧目录。报告可使用当前环境已有matplotlib；未安装依赖。真实阻断与待补文件见`docs/ETF行业轮动数据证据与准入报告.md`，**真实开发0、评价0、冻结0，不晋升**。全仓诊断见实施进度最终追加记录。

最终v3补充：failed诊断与blocked证据标签明确分开，新增纯失败元数据回归后报告专项6项通过（11.44秒）。v2一次全仓诊断为1287通过、3跳过、2警告、6个旧ETF fixture错误，原因是worktree缺少忽略的`artifacts/runs/lock.json`；完整日志保留，不宣称全仓通过。v3只作标签修正并重跑最终合成/阻断/恢复，v1/v2未删除。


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
