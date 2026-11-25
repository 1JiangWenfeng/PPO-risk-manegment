# 多资产配置风险管理研究报告：LaTeX v0.6

2026-11-25更新。27页、9图、17表、28个编号公式，使用直接国债Q5共同风险参照下已完成的三方法回测结果。

交付位于仓库 artifacts/deliverables/：多资产配置风险管理研究报告_国债Q5同步版_v0.6.pdf、同版本LaTeX源码ZIP和manifest.json。

## 本版同步范围

风险预算采用HMM股票比例对应的股票Q5篮子，加上剩余比例对应的当期国债Q5等权篮子。正文明确候选名单、等权情景、条件概率及不同账户共用参照的规则。

摘要、全期和分年指标、风险相对降幅、Calmar、仓位、费用、风险复核次数与结论已全部同步。六张实证图从新账本重新绘制，三张架构及时点示意图保持既有样式。股票八类因子简表、国债八因子、PPO网络、奖励和优化方法继续保留。

本版采用的实验已完成三个年度PPO各20轮训练及三账户各666日、142次调仓。监督评分沿用，模型与首次使用边界已核验。编制报告只读取冻结产物，没有追加训练或回测。旧PDF和源码包保留，源码目录持续由Git维护，不复制整个项目。

## 核心结果

| 方法 | 年化收益 | 夏普 | 日CVaR95 | 最大回撤幅度 |
| --- | ---: | ---: | ---: | ---: |
| 满仓目标Q5 | 32.2135% | 1.046075 | 4.975294% | 36.6847% |
| HMM-CVaR | 28.0808% | 1.230226 | 3.346437% | 23.5943% |
| PPO-CVaR | 17.4875% | 1.627170 | 1.590281% | 11.9809% |

评价区间2024-01-02至2026-09-30，每边5bp。夏普无风险率为0；日CVaR95按最差5%概率质量含边界样本计算，实际仓位和年度结果随正文列示。历史非盲评价、种子42、合同现金流研究口径保持，自动监测与调整仍为扩展设计。

## 来源与目录

- 主协议：configs/report-three-methods-treasury-reference.json。
- 冻结账户与模型：artifacts/joint-ppo/treasury-reference-v3/。
- 独立审计汇总：artifacts/joint-ppo/treasury-reference-v3-summary/。
- 全精度轻量指标：docs/experiment-results/report-three-methods-treasury-reference-v1.json。
- main.tex为正文；各_table.tex为生成表格；figures/包含矢量PDF及PNG图。
- figure_sources.json保存汇总、三个账本及三个年度模型绑定的SHA-256；derived_metrics.json保存风险变化公式和输入值。
- 图表生成入口为scripts/build_course_report_figures.py，样式为scripts/report_figure_style.py。生成前核验149项运行文件、审计输出及年度模型指纹。

## 编译与验收

在本目录使用已有CTeX和XeLaTeX连续编译两次：xelatex -disable-installer -interaction=nonstopmode -halt-on-error main.tex。源码包包含全部图表，不需要读取原始数据即可编译。

本机采用Windows中文字体，未安装额外宏包。全文扫描、生成表与汇总数值、源指纹及公式/引用检查通过；无越界、缺字或未解析引用。全篇缩略图及数据表、预算公式、全期结果、附录页面已目视检查。环境原有字号替代及轻微Underfull提示保持，不影响交付。

如需补充成员姓名、学号或课程专用格式，直接修改本目录源码。后续新实证应同步数据来源、全部图表和正文数值，并以独立版本交付。
