# 队友排版修订稿 v1.3

本稿以用户桌面的《多资产配置风险管理研究报告.pdf》为结构和排版参照，实证采用 v1.2 已选定的三组账户。24 页，七部分，9 幅图、12 张表、41 个公式、30 项参考文献。

## 修改范围

- 保留引言、文献综述、理论基础、模型框架、数据与实验、实证结果、结论与展望的七部分结构；采用 Fandol 宋体、11pt 正文、2.5cm 页边距、居中一级标题、章节页眉和三线表。
- 重写背景和文献衔接，纠正“任意凸约束下都是线性规划”等表述；方法按满仓股票、HMM-CVaR、PPO-CVaR分别展开，减少工程操作说明。
- 五状态 HMM 仅用于偏好；共同预算与加宽 PPO 输入仍为三状态。PPO 为62维输入、128—64隐藏层、32,903参数。国债持仓延续规则差别保留。
- 结果表和正文宏从冻结证据生成；七幅实证及网络图逐字节沿用 v1.2，其余两幅结构图使用原有简洁框图形式重绘。没有新训练或回测。

## 源文件

main.tex 为入口；background/theory/methods/experiment/results/conclusion 为分节正文；metrics.tex 与 table-*.tex 为冻结数值；figures 为矢量图。sources.json 记录证据及图表哈希。

在此目录使用 XeLaTeX 连续编译两次：

```powershell
xelatex -disable-installer -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
xelatex -disable-installer -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
```

使用本机已有 ctex、amsmath、amssymb、graphicx、tabularx、array、xcolor、tikz、geometry、url 宏包。未安装新宏包或修改系统字体。中文字体在 fonts/ 中单独读取；编辑源ZIP不附字体二进制。复编时将 FandolSong-Regular.otf、FandolSong-Bold.otf、FandolKai-Regular.otf 放入 fonts/，可从 https://ctan.org/pkg/fandol 取得，遵循字体随附许可。本次字体下载镜像为 https://github.com/loveencounterflow/jizura-fonts/tree/master/fonts 。

build_tables.py 仅在原仓库中重新读取 v1.2 证据并生成表格；独立源码包已经含生成表格，编译无需读取账户数据。check_layout.py 为排版检查，使用 pdfplumber、pypdfium2 与 Pillow。

## 验收

24页逐页缩略图检查通过；无文字越界、缺字、未解析引用或 Overfull 警告。摘要、三组全期及分年指标、仓位、风险计数与 v1.2 一致。桌面原稿及 v1.2 PDF 哈希保持。检查与中间编译文件位于 artifacts/report-team-v13，不写入报告正文。

## 同名修订

2026-11-27：按用户要求同名覆盖v1.3，不另设PDF版本。删除初始资金、金额费用、现金余额和账户表达，保留现金资产类别及5bp费率；组合价值公式改为标准化净值收益。全文简化术语，重写展望并加入风险比例例子。六幅实证图及模型结果保持，网络图仅更新文字。24页、9图、12表、41式不变，全文关键词检查、排版与指标核验通过。
