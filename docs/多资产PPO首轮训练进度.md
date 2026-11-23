# 多资产PPO首轮训练进度

## 本轮范围

用户已授权启动首轮，并确认保留原HMM与252日条件风险窗口。首轮训练有效周信号计划2020-04-17起，截止2021-12-31；2022独立验证。原拟2019起PPO训练因状态预热不足而修订，2019前向选股评分仍生成供历史信号连续处理。

首轮仅固定种子42、固定一组参数，分别训练PPO-Soft和PPO-CVaR；独立Actor/Critic各64×64。按当前特征表输入62维，输出3个高斯原始动作，现金零logit，映射为四类偏好；最终维数以运行manifest为准。

## 当前状态：真实PPO已开始更新（2026-11-23）

- 2019—2022年度共12个监督模型及12个前向评分面板全部完成，最终输入`artifacts/multiasset-ppo/forward-complete-v1/complete.json`已生成并通过文件身份核对。
- PPO-Soft已完成第1/20轮完整训练轨迹及参数更新，89次周度决策，首轮信号2020-04-17，训练截止2021-12-31；检查点`artifacts/multiasset-ppo/first-round-v1/soft/policy/checkpoint-01.pt`已保存。首轮约36.984秒，首次更新前概率比误差0，损失与梯度有限；这是训练诊断，不能当验证收益。
- 后续继续完成PPO-Soft的20轮和2022验证（50次决策），再串行启动PPO-CVaR的20轮和同年验证；当前不能称CVaR分支已完成或已有样本外指标。
- 有限任务父进程PID35084，状态入口`artifacts/multiasset-ppo/first-round-v1/status.json`；它不是循环自动化或实盘服务。任一子阶段失败即停止后续，保留失败目录。运行当前状态以机器状态和日志为准。
- 两分支真实短路径验收均完成3次不同配置偏好；次日执行、现金费用核对与风险记录通过。代码独立终审无Critical/Important；计划起始年份文案已同步修正。
- 前向序列进程树1秒采样峰值RSS约2.308GiB、private约2.794GiB；不是PPO完整训练峰值或资源保证。PPO两分支在任务完成后各自记录实际峰值。

## 前置实施记录（历史进度）

- 新增独立年度监督训练、统一配置器、PPO更新、逐股日度账本环境，既有模型与账户保持。
- 本地国债/黄金2016—2022数据完成接入与基础检查；2022重叠241条收益与旧缓存最大差异均2.22e-16，不代表业务认证完成。
- 首年监督训练已完成：2018内成熟的766,741条样本，原LightGBM/XGBoost/MLP三类，产生2019前向评分。原MLP训练优化器/批量缺出处，使用明确登记的Adam/4096研究默认。
- 年度监督序列2019—2022正在顺序推进，进度见`artifacts/multiasset-ppo/forward-sequence-v1/status.json`。每阶段独立进程，训练/预测前核验来源与检查点；原2023冻结权重不作为早年评分。
- 已完成26项配置器、4项环境、7项PPO组合测试，以及10项前向训练相关测试（分批计数，不称全仓测试）。完整拒单记录、求解最优性、来源与年度轴绑定等审查问题已修复。
- 此条记录写入时尚未开始真实PPO参数更新；不得将已完成监督训练写成PPO训练完成。实际PPO启动/完成将在下节追加。

## 资源与证据

独占输出位于E盘`artifacts/multiasset-ppo/`。年度监督矩阵磁盘映射、分模型进程退出释放内存；已存在D盘缓存只读。`forward-sequence-v1/status.json`初版peak_rss/private只测到Windows虚拟环境启动器，不能当工作进程峰值；真实进程树测量另见`worker-resources.jsonl`及完成后的summary，按同一时点进程树之和统计。

## 解释边界

数据仍为未认证研究口径；原因子/参数来自回顾性复现，不能称恢复原始盲测。2022只验证固定参数，不据结果追加搜索；2024以后绩效不读取。剩余2023验证折、多种子、原HMM规则参照同数据重跑及最终年度评价尚未完成。没有模型晋升、实盘或自动交易。

## 接续入口

- 设计：`docs/superpowers/specs/2026-11-23-multiasset-ppo-first-training-design.md`
- 计划：`docs/superpowers/plans/2026-11-23-multiasset-ppo-first-training.md`
- 年度数据：`scripts/prepare_ppo_forward.py`与`run_ppo_forward_sequence.py`
- PPO：`scripts/run_multiasset_ppo.py --arm soft|cvar --out <新独占目录>`；先`--smoke`真实短轨迹验收。
- 失败目录封存；不能删除失败记录后原地重跑。各账户的manifest、failed.json与policy检查点决定实际状态。
