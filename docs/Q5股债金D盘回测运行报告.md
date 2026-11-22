# Q5股债金D盘回测运行报告

日期：2026-11-22。**D盘与各阶段资源准入通过，共享准备完成；run失败封存，T12仍未完成。** T/G/S生成完整666日，五个组合账户数值失败；八账本审计通过各自已保存日期，风险审计只有T/G通过，其余六账户失败。诊断报告未获发布，没有完整八账户金融比较、新收益/夏普/实现CVaR改善或模型晋升结论。

## 1. 运行身份与存储边界

正式仓库仍为`E:/AI+风险管理/github-project`，原始数据、外部包和冻结模型从E盘只读使用。新运行目录为`D:/AI风险管理/q5-stock-bond-gold/research-d-v1`，观测证据为`D:/AI风险管理/q5-stock-bond-gold-evidence/research-d-v1`；缓存、锁、阶段许可、过程日志和报告暂存均跟随D卷。

运行代码冻结为`592ef5d991a2b7d6a463b1bdacebbf89da506967`。本次只增加固定白名单根`D:/AI风险管理/q5-stock-bond-gold`，保留原仓库`artifacts/q5-stock-bond-gold`根；任意外置目录、链接/junction、嵌套运行及覆盖旧目录仍拒绝。Task1限定规格/质量审查及唯一整分支runtime审查均0项问题；执行期间未改运行代码、配置或容差。

旧v3因当时run磁盘预算159.164 GiB高于可用51.612 GiB封存；进程隔离及证据去重后的同轴run预算90.2383 GiB，仍高于当时E盘可用63.9273 GiB。本次按用户指定使用D盘，重新执行preflight→prepare→run；旧失败与技术prepared只读，不导入、不重绑定、不续写。旧v3与旧research-v1清单摘要分别保持`f5a47896a15c35d41e267277938a31bcc039147ac6abdd20b349074f618158d1`、`389775ba996927ea45677d9889de98e64b701885a2fd3059ac8f9cefb121265e`。

## 2. 冻结协议

全5,224股票、2,611源日、2,387评分日、91因子与三模型冻结融合、EMA15/Q5、HMM、252同步场景、2023固定预算、2024-01-02至2026-09-30评价期、每边5bp、八账户及原数值容差保持。生成退出后才独立审计；资源准入保留25%余量，查询实际输出卷。冻结配置原文件SHA256保持`972836d38dc08ca9ab55c30ae247dec1d05bad1b96ea3aca3ec9ccf78dc912be`。

模式为`local_research_unverified`，`data_certified=false`、`promotion_allowed=false`、`live_execution=false`；数据未认证、评价历史非盲。无alpha重训、金融选参、晋升、实盘或后台自动化。目标可行、成交后历史情景风险和未来实现风险须分开解释。

## 3. D盘探针与真实资源准入

固定NTFS卷的小文件持久写入、SHA读回及原子重命名探针通过，只清理本次探针文件，当时可用245.38 GiB。真实preflight14.456秒退出0，扫描10,965,988条索引记录，确认5,224股票、2,611源日。

|阶段|物理内存需求|当时可用物理内存|输出磁盘需求|当时D卷可用|
|---|---:|---:|---:|---:|
|preflight准备准入|5,187,522,560 B|5,898,452,992 B|24,296,171,664 B|263,478,870,016 B|
|run入口准入|4,103,705,600 B|5,885,972,480 B|96,892,676,864 B|250,173,767,680 B|

准备磁盘22.63 GiB与run剩余账户/审计/报告90.2383 GiB是不同阶段预算。run采用完整评价刷新篮子的累计Q5并集加国债/黄金，最大并集3,491资产，是覆盖残留旧仓的保守上界，不是每日真实持仓数。后续run_generate/run_audit各自现场闸门亦通过，安全系数1.25。资源通过不保证数值求解或风险证据通过。

## 4. 共享准备、预算与等价范围

prepare858.8606秒退出0；真实冻结评分2,387日、HMM拟合记录90项。2023年50个计划校准点中48个合格，固定条件CVaR95预算`0.007048885386829322`（约0.7048885%），与旧同输入一致。预算是风险限制参数，不是实现日CVaR。

独立输入审计`audits/inputs.json`为`passed=true`、`engineering_integrity=true`、`source_identity_verified=true`；核对已保存HMM参数/边界，不重新训练HMM或重做alpha推理。prepared时清单SHA256为`006a59a2aba0e524e83f98470d56697908e94114c2ce691bff30f01616ec5339`，source_manifest SHA256为`35108b9fe0f6367149c683ffb539efa0d843ec34968277e71b63a4f34d3f987e`。

`prepared-equivalence.json`在两次生产清单/来源验证基础上比较150项摘要，148相同；两项不同仅为`alpha/frozen_alpha/streaming-resources.jsonl`及引用它的`manifest.json`。这是已验证清单的摘要比较，此步骤未再次独立读取并hash全部科学payload，没有重绑定旧运行。

## 5. 八账户与两类独立审计

|账户|生成状态|账本重建日数|最后账本/监测日期|风险审计|
|---|---|---:|---|---|
|T|completed|666，完整|2026-09-30|passed=true，覆盖完整|
|G|completed|666，完整|2026-09-30|passed=true，覆盖完整|
|S|completed|666，完整|2026-09-30|passed=false，覆盖不完整|
|B0|failed / NUMERICAL_FAILURE|185，截断|2024-10-11|passed=false，覆盖不完整|
|B1|failed / NUMERICAL_FAILURE|472，截断|2025-12-12|passed=false，覆盖不完整|
|R0|failed / NUMERICAL_FAILURE|472，截断|2025-12-12|passed=false，覆盖不完整|
|R1|failed / NUMERICAL_FAILURE|472，截断|2025-12-12|passed=false，覆盖不完整|
|R2|failed / NUMERICAL_FAILURE|472，截断|2025-12-12|passed=false，覆盖不完整|

八份账本审计均`passed=true`，仅证明各自已保存日期的数量、现金、净值重建通过；五个截断账户`execution_completed=false`。T/G/S生成完整不能写成三个已通过全部验收。

五个失败账户共同理由为`full-investment solve not verified; cash branch prohibited`：满仓求解未通过原验收，且没有合格满仓不可行证据授权现金分支。记录出现`PrimalInfeasible`但`full_infeasible_verified=false`，不能当作独立验证的数学不可行。保留失败证据，没有改预算、策略、容差或转现金以走完八账户。

S、B0、B1、R0、R1、R2风险审计均`passed=false`、`engineering_integrity=false`、`risk_coverage_complete=false`，共同错误`EvidenceError: snapshot deterministic q/categories`。独立风险重建未通过，具体根因待后续另行定位；本轮未修运行代码、证书或数据，不能把不完整覆盖当作风险满足。

T当前/冻结CVaR超限均0；G当前超限665次、冻结超限142次，`financial_constraints_always_satisfied=false`。T/G的`passed=true`表示重建证据有效，不能推导G全程满足限额，更不保证未来风险。这些计数是风险审计诊断，不是收益、夏普或实现日CVaR评价。

## 6. 总体失败封存与未发布报告

run前台1768.4772秒退出1。根状态`failed`、`failed_phase=run`、`error_code=PIPELINE`，原因`diagnostic independent audit incomplete: S`。生成失败已记录后仍执行独立审计，风险覆盖不完整使诊断报告未获发布授权。

本次没有`report.md`、`metrics.json`或`comparisons.json`，不绕过审计补算发布绩效。T12仍未完成；五个组合账户截断，没有完整八账户或三组固定风险增量配对结论，也没有新增年化收益、夏普、实现CVaR改善或金融晋升。

最终`manifest.json`920,908 B，`scope=sealed`，SHA256为`a12e1d44f6a4f81785efd3e156474a721b174adcb134ffe24225a32c3224de5a`。本次文档交付只读核对小清单自身摘要及阶段/审计小文件，没有另行全payload重hash或全审计。控制器确认运行进程退出，D卷`.locks`为空；文档采集时D可用249,217,609,728 B（约232.10 GiB）。封存只读，不原地续跑。

## 7. 分阶段原生资源观测

|进程阶段|峰值工作集（RSS）|峰值私有提交（private）|
|---|---:|---:|
|prepare生成|3,465,564,160 B|4,118,142,976 B|
|prepare独立审计|1,528,844,288 B|3,281,477,632 B|
|run入口检查|1,765,556,224 B|3,958,784,000 B|
|run生成|613,670,912 B|2,048,077,824 B|
|run独立审计|1,742,077,952 B|3,497,422,848 B|

均为逐进程原生峰值，不能相加成同时峰值；private不等于物理驻留内存。run父进程原生峰值RSS24,326,144 B，run_audit准入时父RSS23,941,120 B，测量时点不同。supervisor收据`run_generate.json`记录退出时间戳`1795354182.9941618`（returncode=0），`run_audit.json`记录启动`1795354183.0016882`（最终returncode=1），证明生成退出后才启动审计；memory收据只描述worker内部计时，不代替进程退出收据。未将与旧运行不同条件下的峰值差异写成严格改善比例。

## 8. 验证与证据索引

D路径适配124个不同限定测试节点分批有通过记录，重叠8项生命周期复验不另加总；唯一整分支runtime审查`1ebbfd0..592ef5d`为Ready，Critical/Important/Minor均0。本次运行和文档交付未重跑全仓测试，未为失败追加金融候选。

主要本机只读证据：

- D运行根的`status.json`、`resources-preflight.json`、`resources-run.json`、`resources-run_generate.json`、`resources-run_audit.json`、`source_manifest.json`、`manifest.json`、`calibration/budget.json`、`hmm_fits.json`、`audits/inputs.json`、八份`accounts/<arm>/status.json`及`audits/accounts/<arm>.json`、`audits/risk/<arm>.json`。
- D观测根的`preflight-observation.json`、`prepare-observation.json`、`run-observation.json`、`prepared-equivalence.json`；本报告只提取观察摘要，没有将逐秒RSS与原生峰值混写。
- `D:/AI风险管理/q5-stock-bond-gold/.processes/research-d-v1-77f862ee0a9846ef893f424318b175ae/`中的`run_generate.json`、`run_audit.json`、对应memory与result文件。
- 计划内`.superpowers/sdd/2026-11-22-q5-d-drive-run/`保存工程审查和文档保护。8个用户原修改保持；四个脏入口及根AGENTS只追加，根AGENTS不入子仓库，四文档仅暂存HEAD原字节加本次append。
