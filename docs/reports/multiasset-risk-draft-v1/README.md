# 多资产配置风险管理研究报告：LaTeX 初稿

版本 v0.1，2026-11-25。正文使用中文研究报告写法，按九章结构组织；21页，9图、10表、17个编号公式。PDF位于仓库 `artifacts/deliverables/多资产配置风险管理研究报告_初稿_v0.1.pdf`，同目录提供完整LaTeX源码ZIP。

## 内容与来源

- `main.tex`：完整正文、数学公式、引用和图表说明。
- `figures/`：3张架构/时点示意图及6张冻结结果图。
- `*_table.tex`：从已冻结全期、分年结果和年度模型边界生成的表格。
- `figure_sources.json`：图表来源及SHA-256。
- 图表生成入口：仓库 `scripts/build_course_report_figures.py`；仅从冻结账本读取并绘图，不训练或运行新的策略账户。

主要结果来自 `artifacts/joint-ppo/report-three-methods-v1` 及对应 `-summary`。复核18项运行文件哈希、666日净值终值与汇总一致后作图。报告仍为非盲研究、单种子、部分业务口径和合同现金流未认证；未增加统计显著性、SHAP或实盘效果结论。

## 编译

在本目录使用XeLaTeX连续编译两次：

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

依赖 `ctexart`、`amsmath`、`graphicx`，采用CTeX默认字体配置；本机为Windows中文字体。换到其他平台时按当地CTeX字体配置调整即可。无需读取原始金融数据即可编译。

本机实际编译使用 `-disable-installer`，未安装新宏包。已完成目录和参考文献重复编译，PDF文本未发现未解析引用；最终无Overfull及缺字警告。安装环境存在宏包与LaTeX发行版本日期提示、轻微字号替代及一处Underfull排版提示，输出与公式页面已目视检查，不影响交付。

## 后续编辑

小组姓名、学号及课程指定格式尚待补充。后续实验完成后更新来源表和对应图表，再修改结论；不要仅替换摘要中的数值。现阶段未重训、不变更研究基线、不把非盲结果写成正式模型晋升。
